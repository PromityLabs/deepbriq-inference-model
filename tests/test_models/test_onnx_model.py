"""Tests of ONNXModel, the wrapper that runs an ONNX file with ONNX Runtime: loading, inference, device."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from deepbriq_inference_model.models import ONNXModel
from deepbriq_inference_model.models.onnx_model import _nvidia_library_directory
from deepbriq_inference_model.types import ExportType


def test_loading(_mock_resnet_onnxmodel_path: str) -> None:
    """Check that an ONNX file (the pretrained ResNet-18, exported by the test) loads and runs on a batch of 3 images.

    If this failed, the basic path of the package, opening an ONNX file and calling it, would be broken.

    Args:
        _mock_resnet_onnxmodel_path: Path of the ONNX file of ResNet-18.
    """

    model = ONNXModel(str(_mock_resnet_onnxmodel_path), "cpu")
    assert isinstance(model, ONNXModel)
    input = np.random.rand(3, 3, 224, 224).astype(np.float32)
    out = model(input)
    assert out.shape == (3, 1000)


@pytest.mark.parametrize(
    "mock_model_config_main_model",
    [
        ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}),
    ],
    indirect=["mock_model_config_main_model"],
)
@pytest.mark.gpu
def test_to_device(mock_model_config_main_model: ONNXModel):
    """Check that moving an ONNX model to CUDA gives a model that reports the CUDA device.

    If this failed, a user who asks for a GPU would get a model that still thinks it is on another device.

    Args:
        mock_model_config_main_model: The ResNet-18 model stage, built from an ONNX file.
    """

    model = mock_model_config_main_model.model.to("cuda")
    assert model.device == "cuda"
    # The device string is only what was asked for; ONNX Runtime falls back to the CPU when it cannot load CUDA.
    assert (
        "CUDAExecutionProvider" in model.ort_sess.get_providers()
    ), "ONNX Runtime fell back to the CPU"
    model = model.to("cpu")
    assert model.device == "cpu"
    assert model.ort_sess.get_providers()[0] == "CPUExecutionProvider"


class _FakeSession:
    """Stand-in for an ONNX Runtime session: remembers how it was created and answers with fixed arrays.

    Args:
        path: Model file it was asked to open.
        providers: Execution providers it was asked for.
        active_providers: Providers it reports as active (what ONNX Runtime really loaded).
        outputs: Arrays that ``run`` returns.
    """

    created: list = []
    active_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    outputs = [np.ones(2, np.float32)]

    def __init__(self, path, providers):
        """Remember the file and the providers it was asked for, and register this session.

        Args:
            path: Model file that was asked for.
            providers: Execution providers that were asked for.
        """
        self.path = path
        self.providers = providers
        self.fed = None
        type(self).created.append(self)

    def get_inputs(self):
        """Describe the two inputs of the fake model, named like the real model's.

        Returns:
            Two objects with the attribute ``name``: ``A`` and ``B``.
        """
        return [type("Input", (), {"name": "A"})(), type("Input", (), {"name": "B"})()]

    def get_outputs(self):
        """Describe the one output of the fake model.

        Returns:
            One object with the attribute ``name``: ``C``.
        """
        return [type("Output", (), {"name": "C"})()]

    def get_providers(self):
        """Report the providers that ONNX Runtime claims to have loaded.

        Returns:
            The list set in ``active_providers``.
        """
        return type(self).active_providers

    def run(self, names, feeds):
        """Remember what was fed and return the configured outputs.

        Args:
            names: Output names that were asked for (not used).
            feeds: Dictionary from input name to array.

        Returns:
            A copy of the list set in ``outputs``.
        """
        self.fed = feeds
        return list(type(self).outputs)


@pytest.fixture
def fake_session(monkeypatch: pytest.MonkeyPatch) -> type:
    """Replace ONNX Runtime's session by ``_FakeSession``, and reset what it recorded.

    The tests can then check which providers the package asks for without a GPU.

    Args:
        monkeypatch: The pytest fixture that undoes the replacement after the test.

    Returns:
        The fake session class, to read what it recorded.
    """
    import onnxruntime

    _FakeSession.created = []
    _FakeSession.active_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    _FakeSession.outputs = [np.ones(2, np.float32)]
    monkeypatch.setattr(onnxruntime, "InferenceSession", _FakeSession)
    return _FakeSession


@pytest.mark.parametrize(
    "device, expected",
    [
        ("cpu", ["CPUExecutionProvider"]),
        ("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
        (
            "cuda:1",
            [("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"],
        ),
        (
            "CUDA:0",
            [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        ),
    ],
)
def test_the_device_chooses_the_execution_providers(
    fake_session: type, device: str, expected: list
) -> None:
    """A CUDA device asks for the CUDA provider (with the device index when given) and the CPU as the fallback.

    Args:
        fake_session: Replaces the ONNX Runtime session by a fake that records what it was asked.
        device: Device given to the model.
        expected: The execution providers that the model must ask for.
    """
    ONNXModel("model.onnx", device)

    assert fake_session.created[0].providers == expected


def test_the_cuda_libraries_are_loaded_before_the_session_is_created(
    fake_session: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CUDA model loads the CUDA libraries from the NVIDIA folder first; a CPU model loads nothing.

    ONNX Runtime drops its CUDA provider when a library is missing, and it decides that when the session is
    created: a library loaded afterwards is too late. If this failed, a model on a machine where torch has not
    loaded every CUDA library (torch 2.15 does not load ``libcurand``) would run on the CPU.

    Args:
        fake_session: Replaces the ONNX Runtime session by a fake that records what it was asked.
        monkeypatch: The pytest fixture that undoes the replacements after the test.
    """
    import onnxruntime

    sessions_at_each_call = []
    directories = []

    def record_preload(directory=None):
        """Remember the directory and how many sessions existed when ONNX Runtime was asked to preload."""
        directories.append(directory)
        sessions_at_each_call.append(len(fake_session.created))

    monkeypatch.setattr(onnxruntime, "preload_dlls", record_preload)
    monkeypatch.setattr(
        "deepbriq_inference_model.models.onnx_model._nvidia_library_directory",
        lambda: "nvidia/cu13/lib",
    )

    ONNXModel("model.onnx", "cpu")
    assert directories == []
    fake_session.created.clear()
    ONNXModel("model.onnx", "cuda")

    assert directories == ["nvidia/cu13/lib"]
    assert sessions_at_each_call == [0]


def test_the_nvidia_folder_of_the_cuda_13_layout_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder ``cu13/lib`` inside the ``nvidia`` package is found; without one there is no folder.

    CUDA 13 wheels keep every library in that one folder. If this failed, ONNX Runtime would look for each
    library in a folder of its own (the CUDA 12 layout) and not find ``libcurand``.

    Args:
        tmp_path: Temporary directory that plays the ``nvidia`` package.
        monkeypatch: The pytest fixture that undoes the replacement after the test.
    """
    folder = tmp_path / "cu13" / "lib"
    folder.mkdir(parents=True)
    spec = SimpleNamespace(submodule_search_locations=[str(tmp_path)])

    monkeypatch.setattr("importlib.util.find_spec", lambda name: spec)
    assert _nvidia_library_directory() == str(folder)

    folder.rmdir()
    assert _nvidia_library_directory() is None
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert _nvidia_library_directory() is None


def test_a_cuda_provider_that_did_not_load_is_reported(fake_session: type) -> None:
    """ONNX Runtime drops a provider it cannot load without an error; the model says so with a warning.

    Args:
        fake_session: Replaces the ONNX Runtime session by a fake that records what it was asked.
    """
    fake_session.active_providers = ["CPUExecutionProvider"]

    with pytest.warns(RuntimeWarning, match="runs model.onnx on the CPU"):
        ONNXModel("model.onnx", "cuda")


def test_no_warning_when_the_provider_loaded_or_the_cpu_was_asked_for(
    fake_session: type, recwarn: pytest.WarningsRecorder
) -> None:
    """A loaded CUDA provider and a plain CPU model give no warning.

    Args:
        fake_session: Replaces the ONNX Runtime session by a fake that records what it was asked.
        recwarn: The pytest fixture that records the warnings of the test.
    """
    ONNXModel("model.onnx", "cuda")
    fake_session.active_providers = ["CPUExecutionProvider"]
    ONNXModel("model.onnx", "cpu")

    assert not [
        warning for warning in recwarn if issubclass(warning.category, RuntimeWarning)
    ]


def test_arrays_are_fed_by_input_name_and_one_output_is_unwrapped(
    fake_session: type,
) -> None:
    """Positional arrays go to the inputs in order; one output is an array, several are a tuple.

    Args:
        fake_session: Replaces the ONNX Runtime session by a fake that records what it was asked.
    """
    model = ONNXModel("model.onnx", "cpu")
    first, second = np.zeros(1), np.ones(1)

    single = model(first, second)

    assert fake_session.created[0].fed == {"A": first, "B": second}
    assert isinstance(single, np.ndarray)
    fake_session.outputs = [np.zeros(1), np.ones(1)]
    assert isinstance(model(first, second), tuple)


def test_to_the_same_device_gives_the_same_model(fake_session: type) -> None:
    """Moving to the device a model is on returns it; another device builds a new session there.

    Args:
        fake_session: Replaces the ONNX Runtime session by a fake that records what it was asked.
    """
    model = ONNXModel("model.onnx", "cpu")

    assert model.to("cpu") is model
    moved = model.to("cuda")
    assert moved is not model and moved.device == "cuda"
