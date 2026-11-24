"""Tests of how each backend writes itself to a file: ``export_onnx`` and ``export_ts``.

A module is traced into either format and the file gives the module's outputs; a model that already is a file is
copied; a conversion that cannot be done (ONNX to TorchScript and back) is refused with a clear message instead of
producing a wrong file; a module cannot be traced without a sample input.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from deepbriq_inference_model.models import ONNXModel, TorchModel

SAMPLE = (np.linspace(-1, 1, 8, dtype=np.float32).reshape(2, 4),)
EXPORT_PARAMS = {
    "input_names": ["X"],
    "output_names": ["Y"],
    "dynamic_axes": {"X": [0], "Y": [0]},
    "opset_version": 13,
}


@pytest.fixture
def module() -> nn.Module:
    """Give a small linear layer with fixed weights, in evaluation mode.

    Returns:
        The layer, 4 inputs and 3 outputs.
    """
    torch.manual_seed(0)
    return nn.Linear(4, 3).eval()


@pytest.fixture
def expected(module: nn.Module) -> np.ndarray:
    """Compute what the module gives on ``SAMPLE``, as the reference for the exported files.

    Args:
        module: The module.

    Returns:
        The module's outputs.
    """
    with torch.no_grad():
        return module(torch.from_numpy(SAMPLE[0])).numpy()


@pytest.fixture
def onnx_file(module: nn.Module, tmp_path: Path) -> str:
    """Write the module as an ONNX file with its backend.

    Args:
        module: The module.
        tmp_path: Temporary directory of the test.

    Returns:
        Path of the file.
    """
    path = str(tmp_path / "written.onnx")
    TorchModel(module, "cpu").export_onnx(path, SAMPLE, EXPORT_PARAMS)
    return path


@pytest.fixture
def torchscript_file(module: nn.Module, tmp_path: Path) -> str:
    """Write the module as a TorchScript file with its backend.

    Args:
        module: The module.
        tmp_path: Temporary directory of the test.

    Returns:
        Path of the file.
    """
    path = str(tmp_path / "written.pt")
    TorchModel(module, "cpu").export_ts(path, SAMPLE)
    return path


def test_module_written_as_onnx_gives_the_module_outputs(
    onnx_file: str, expected: np.ndarray
) -> None:
    """Check that the ONNX file of a module computes what the module computes (the sample has rows of different values).

    If this failed, a user who saves a module as ONNX would get a model that gives other results.

    Args:
        onnx_file: The module written as ONNX.
        expected: The module's outputs on the sample.
    """
    np.testing.assert_allclose(
        ONNXModel(onnx_file, "cpu")(*SAMPLE), expected, atol=1e-6
    )


def test_module_written_as_torchscript_gives_the_module_outputs(
    torchscript_file: str, expected: np.ndarray
) -> None:
    """Check that the TorchScript file of a module computes what the module computes.

    If this failed, a user who saves a module as TorchScript would get a model that gives other results.

    Args:
        torchscript_file: The module written as TorchScript.
        expected: The module's outputs on the sample.
    """
    np.testing.assert_allclose(
        TorchModel(torchscript_file, "cpu")(*SAMPLE), expected, atol=1e-6
    )


def test_a_model_file_is_copied_as_it_is(
    onnx_file: str, torchscript_file: str, tmp_path: Path
) -> None:
    """Check that exporting a file in its own format writes the same bytes; the sample and the parameters are not needed.

    If this failed, saving an ensemble that was loaded from files would change its models, or would need a sample
    input that such an ensemble does not have.

    Args:
        onnx_file: An ONNX file.
        torchscript_file: A TorchScript file.
        tmp_path: Temporary directory of the test.
    """
    ONNXModel(onnx_file, "cpu").export_onnx(str(tmp_path / "copy.onnx"), None, {})
    TorchModel(torchscript_file, "cpu").export_ts(str(tmp_path / "copy.pt"), None)

    assert (tmp_path / "copy.onnx").read_bytes() == Path(onnx_file).read_bytes()
    assert (tmp_path / "copy.pt").read_bytes() == Path(torchscript_file).read_bytes()


def test_a_file_is_not_converted_to_the_other_format(
    onnx_file: str, torchscript_file: str, tmp_path: Path
) -> None:
    """Check that an ONNX file cannot become TorchScript and a TorchScript file cannot become ONNX: both are refused.

    If this failed, the package would write a file that does not hold the model it claims to, or would fail
    with an error that does not say what is wrong. Nothing may be written on a refusal.

    Args:
        onnx_file: An ONNX file.
        torchscript_file: A TorchScript file.
        tmp_path: Temporary directory of the test.
    """
    with pytest.raises(ValueError, match="ONNXModel cannot be exported as TorchScript"):
        ONNXModel(onnx_file, "cpu").export_ts(str(tmp_path / "x.pt"), SAMPLE)
    with pytest.raises(ValueError, match="TorchScript file cannot be exported as ONNX"):
        TorchModel(torchscript_file, "cpu").export_onnx(
            str(tmp_path / "x.onnx"), SAMPLE, EXPORT_PARAMS
        )
    assert list(tmp_path.glob("x.*")) == []


def test_a_module_needs_a_sample_to_be_traced(
    module: nn.Module, tmp_path: Path
) -> None:
    """Check that tracing a module without a sample input is refused with a message that says so.

    If this failed, the user would see an obscure tracing error instead of the missing sample.

    Args:
        module: The module.
        tmp_path: Temporary directory of the test.
    """
    backend = TorchModel(module, "cpu")
    with pytest.raises(ValueError, match="needs a sample input"):
        backend.export_onnx(str(tmp_path / "x.onnx"), None, EXPORT_PARAMS)
    with pytest.raises(ValueError, match="needs a sample input"):
        backend.export_ts(str(tmp_path / "x.pt"), None)


def test_a_scripted_module_is_saved_without_a_sample(
    module: nn.Module, expected: np.ndarray, tmp_path: Path
) -> None:
    """Check that a module that is already TorchScript is saved as it is, without a sample input.

    Tracing it again would lose its control flow, and a sample is not needed to save it.

    Args:
        module: The module, which the test scripts.
        expected: The module's outputs on the sample.
        tmp_path: Temporary directory of the test.
    """
    path = str(tmp_path / "scripted.pt")

    TorchModel(torch.jit.script(module), "cpu").export_ts(path, None)

    np.testing.assert_allclose(TorchModel(path, "cpu")(*SAMPLE), expected, atol=1e-6)


def test_only_files_count_as_from_file(
    module: nn.Module, onnx_file: str, torchscript_file: str
) -> None:
    """Check that ``from_file`` tells a model that exists as a file (copied on export) from a module (traced on export).

    If this failed, an export would copy a module that cannot be copied, or trace a file again.

    Args:
        module: A module.
        onnx_file: An ONNX file.
        torchscript_file: A TorchScript file.
    """
    assert ONNXModel(onnx_file, "cpu").from_file
    assert TorchModel(torchscript_file, "cpu").from_file
    assert not TorchModel(module, "cpu").from_file


def test_weights_in_an_external_data_file_are_copied_with_the_model(
    onnx_file: str, expected: np.ndarray, tmp_path: Path
) -> None:
    """The weight files that an ONNX file refers to are copied with it, named after the copy, and the copy refers to them.

    The new ONNX exporter of torch keeps the weights of convolutions in ``<name>.onnx.data``; a copy without that file
    is a model that ONNX Runtime and Triton cannot load. Here the weights of a model are moved to a file by ONNX itself.

    Args:
        onnx_file: An ONNX file.
        expected: The expected result.
        tmp_path: Temporary directory of the test.
    """
    import onnx

    source = tmp_path / "source"
    source.mkdir()
    onnx.save_model(
        onnx.load(onnx_file),
        str(source / "model.onnx"),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )
    assert (source / "weights.bin").is_file()
    target = tmp_path / "target"
    target.mkdir()

    ONNXModel(str(source / "model.onnx"), "cpu").export_onnx(
        str(target / "copy.onnx"), None, {}
    )

    assert (target / "copy.onnx.data").read_bytes() == (
        source / "weights.bin"
    ).read_bytes()
    assert not (target / "weights.bin").exists()
    np.testing.assert_allclose(
        ONNXModel(str(target / "copy.onnx"), "cpu")(*SAMPLE), expected, atol=1e-6
    )


def test_a_model_that_says_nothing_cannot_be_exported_in_any_format(
    tmp_path: Path,
) -> None:
    """A backend that does not implement the exports is refused by name, in both formats.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from deepbriq_inference_model.models.model import Model

    class Opaque(Model):
        """A backend with no export methods of its own."""

        from_file = False

        def __call__(self, *args):
            """Unused.

            Args:
                *args: Further arguments of the real call (not used).
            """

        def to(self, device):
            """Unused.

            Args:
                device: Device name.
            """

    with pytest.raises(ValueError, match="Opaque cannot be exported as ONNX"):
        Opaque().export_onnx(str(tmp_path / "x.onnx"), None, {})
    with pytest.raises(ValueError, match="Opaque cannot be exported as TorchScript"):
        Opaque().export_ts(str(tmp_path / "x.pt"), None)


def test_two_stages_with_weight_files_of_the_same_name_keep_their_own_weights(
    tmp_path: Path,
) -> None:
    """Weight files that share a name in two source directories do not overwrite each other in one target directory.

    Every stage of a Triton repository has ``model.onnx`` and ``model.onnx.data``; saving stages from there into one
    directory used to leave one ``model.onnx.data``, and the other stage ran with the first one's weights (a wrong
    result, no error). The two modules differ clearly, so swapped weights change the outputs.

    Args:
        tmp_path: Temporary directory of the test.
    """
    import onnx

    sources = []
    for index, seed in enumerate((1, 2)):
        torch.manual_seed(seed)
        layer = nn.Linear(4, 3).eval()
        directory = tmp_path / f"stage{index}"
        directory.mkdir()
        TorchModel(layer, "cpu").export_onnx(
            str(directory / "plain.onnx"), SAMPLE, EXPORT_PARAMS
        )
        onnx.save_model(
            onnx.load(str(directory / "plain.onnx")),
            str(directory / "model.onnx"),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx.data",
            size_threshold=0,
        )
        sources.append((directory / "model.onnx", layer))
    target = tmp_path / "target"
    target.mkdir()

    for index, (source, _) in enumerate(sources):
        ONNXModel(str(source), "cpu").export_onnx(
            str(target / f"stage{index}.onnx"), None, {}
        )

    for index, (_, layer) in enumerate(sources):
        with torch.no_grad():
            expected = layer(torch.from_numpy(SAMPLE[0])).numpy()
        np.testing.assert_allclose(
            ONNXModel(str(target / f"stage{index}.onnx"), "cpu")(*SAMPLE),
            expected,
            atol=1e-6,
        )
