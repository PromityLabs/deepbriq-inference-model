"""Tests of ModelConfig, the description of one pipeline stage (model, export type, inputs, outputs).

They save a ModelConfig, check the written model file and config, load it back, and compare its outputs
with the original nn.Module on the ResNet-18 example.
"""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch
from torch import nn

from deepbriq_inference_model.model_config import (
    ModelConfig,
    backend_of,
    onnx_export_arguments,
)
from deepbriq_inference_model.model_ensemble import ModelEnsemble
from deepbriq_inference_model.models import ONNXModel, TorchModel
from deepbriq_inference_model.tensor_config import FLEX, TensorConfig
from deepbriq_inference_model.types import ExportType, ModelType

# How far the scores of ResNet-18 from ONNX Runtime may differ from the scores of torch, in absolute terms. The two
# libraries use different CPU kernels, and which kernel runs depends on the processor (a GitHub runner differs from our
# host in the fifth digit of a score). Float32 has 7 digits; 20 layers lose about one more, so 1e-4 leaves a margin.
# Scores of different images differ by 0.1 or more, 1000 times the tolerance, so a wrong model still fails.
SCORE_TOLERANCE = 1e-4


@pytest.mark.parametrize(
    "mock_model_config_main_model, expected_ext, expected_dict",
    [
        (
            ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}),
            ".onnx",
            {
                "type": "ONNX",
                "model": "model.onnx",
                "inputs": {
                    "IMAGE__2": {
                        "name": "IMAGE__2",
                        "shape": (-1, 3, -1, -1),
                        "dtype": "float32",
                    }
                },
                "outputs": {
                    "OUTPUT__1": {
                        "name": "OUTPUT__1",
                        "shape": (-1, 1000),
                        "dtype": "float32",
                    }
                },
                "batch": True,
            },
        ),
        (
            ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}),
            ".pt",
            {
                "type": "TORCH",
                "model": "model.pt",
                "inputs": {
                    "IMAGE__2": {
                        "name": "IMAGE__2",
                        "shape": (-1, 3, -1, -1),
                        "dtype": "float32",
                    }
                },
                "outputs": {
                    "OUTPUT__1": {
                        "name": "OUTPUT__1",
                        "shape": (-1, 1000),
                        "dtype": "float32",
                    }
                },
                "batch": True,
            },
        ),
    ],
    indirect=["mock_model_config_main_model"],
)
def test_model_config_save_load(
    mock_model_config_main_model: ModelConfig,
    tmp_path: Path,
    expected_ext: str,
    expected_dict: Dict[str, Any],
) -> None:
    """Check that saving a stage writes a model file with the right extension and returns the right ``config.json`` entry.

    The entry must hold the type, the file name, the tensors and the batch flag, and the checksum of the file.
    The entry is then loaded again to check that it describes a loadable stage. If this failed, a saved ensemble
    would not load, or would load with the wrong tensors.

    Args:
        mock_model_config_main_model: The ResNet-18 model stage; the fixture is parametrized.
        tmp_path: Temporary directory of the test.
        expected_ext: Expected extension of the model file.
        expected_dict: Expected entry, without the checksums.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    sample_input = torch.rand((3, 224, 224), generator=torch.Generator().manual_seed(0))
    sample_input = torch.unsqueeze(sample_input, 0).numpy()
    config_dict = mock_model_config_main_model._save((sample_input,), tmp_path, "model")
    output_path = (tmp_path / "model").with_suffix(expected_ext)

    assert output_path.exists()
    # The checksum is checked against the file itself, not against a stored value: the file's bytes are not fixed.
    checksums = config_dict.pop("sha256")
    assert (
        checksums[output_path.name]
        == hashlib.sha256(output_path.read_bytes()).hexdigest()
    )
    assert expected_dict == config_dict

    config_dict["sha256"] = checksums
    loaded = mock_model_config_main_model._load(config_dict, tmp_path, "cpu")
    assert isinstance(loaded, ModelConfig)


@pytest.mark.parametrize(
    "mock_model_config_main_model, expected_ext, expected_type",
    [
        (
            {"export_type": ExportType.ONNX, "model_type": "ONNXModel"},
            ".onnx",
            ONNXModel,
        ),
        (
            {"export_type": ExportType.TORCH, "model_type": "TorchModel"},
            ".pt",
            TorchModel,
        ),
        (
            {"export_type": ExportType.ONNX, "model_type": "NNModule"},
            ".onnx",
            ONNXModel,
        ),
    ],
    indirect=["mock_model_config_main_model"],
)
def test_model_config_save_load_from_path(
    mock_model_config_main_model: ModelConfig,
    tmp_path: Path,
    expected_ext: str,
    expected_type: ModelType,
) -> None:
    """Tests if saving ModelConfig creates the correct model file and if config dict
    is returned correctly. Then loads the file just created and tests if it is
    of the correct type

    Args:
        mock_model_config_main_model (ModelConfig): Mock ModelConfig of resnet 18 model.
            Obtained using parameterized fixture.
        tmp_path (Path): Temporary directory - built-in fixture.
        expected_ext (str): Expected model extension after saving.
        expected_type (ModelType): Expected type of model after loading.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    sample_input = torch.rand((3, 224, 224), generator=torch.Generator().manual_seed(0))
    sample_input = torch.unsqueeze(sample_input, 0).numpy()
    mock_model_config_main_model._save((sample_input,), tmp_path, "model")
    output_path = (tmp_path / "model").with_suffix(expected_ext)

    model_conf = ModelConfig(
        ExportType.ONNX,
        output_path,
        True,
        (TensorConfig("IMAGE__2", (-1, 3, -1, -1), "float32"),),
        (TensorConfig("OUTPUT__1", (-1, 1000), "float32"),),
    )
    assert isinstance(model_conf, ModelConfig)
    assert isinstance(model_conf.model, expected_type)


@pytest.mark.parametrize(
    "mock_model_config_main_model",
    [
        ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}),
        ({"export_type": ExportType.ONNX, "model_type": "TorchModel"}),
        ({"export_type": ExportType.ONNX, "model_type": "NNModule"}),
        ({"export_type": ExportType.TORCH, "model_type": "ONNXModel"}),
        ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}),
        ({"export_type": ExportType.TORCH, "model_type": "NNModule"}),
    ],
    indirect=["mock_model_config_main_model"],
)
@pytest.mark.parametrize(
    "sample",
    [
        (np.random.rand(3, 224, 224).astype(np.float32)),
        (np.ones((3, 100, 100), dtype=np.float32)),
        (np.zeros((3, 200, 200), dtype=np.float32)),
    ],
)
def test_model_config_infer(
    mock_model_config_main_model: ModelConfig,
    mock_resnet_nn_module: nn.Module,
    sample: np.ndarray,
) -> None:
    """Check that a stage gives the same scores as the original module, for one image and for a batch.

    The stage is built from a module, a TorchScript file and an ONNX file, with both export types. If this failed,
    a model would give different results after it was wrapped in a stage.

    Args:
        mock_model_config_main_model: The ResNet-18 model stage; the fixture is parametrized.
        mock_resnet_nn_module: The original module.
        sample: One image of any size.
    """

    expanded = np.expand_dims(sample, 0)

    original_out = mock_resnet_nn_module(expanded)
    model_config_out = mock_model_config_main_model._inference((expanded,))

    assert np.allclose(
        original_out.detach().numpy(), model_config_out, atol=SCORE_TOLERANCE
    )

    batched = np.array([sample for _ in range(4)])

    original_out = mock_resnet_nn_module(batched)
    model_config_out = mock_model_config_main_model._inference((batched,))

    assert np.allclose(
        original_out.detach().numpy(), model_config_out, atol=SCORE_TOLERANCE
    )


def test_model_configs_do_not_share_export_params() -> None:
    """Two stages given the same export_params dict each get their own tensor names.

    The dict used to be filled in place, so the names of the last config overwrote those of the others and
    a stage was exported with another stage's input names.
    """
    shared = {"opset_version": 17}

    def config(input_name: str, output_name: str) -> ModelConfig:
        """Build a one-stage config with the given tensor names, on the shared ``export_params``.

        Args:
            input_name: Declared name of the input.
            output_name: Declared name of the output.

        Returns:
            The config.
        """
        return ModelConfig(
            ExportType.ONNX,
            nn.Identity(),
            True,
            (TensorConfig(input_name, (-1, 3), "float32"),),
            (TensorConfig(output_name, (-1, 3), "float32"),),
            "cpu",
            shared,
        )

    first = config("first_in", "first_out")
    second = config("second_in", "second_out")

    assert first.export_params["input_names"] == ["first_in"]
    assert second.export_params["output_names"] == ["second_out"]
    assert shared == {"opset_version": 17}


class Normalize(nn.Module):
    """Standardises each row; like torchvision's Normalize it branches on the data (a zero spread is refused)."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Subtract the mean of each row and divide by its spread.

        Args:
            values: Rows of numbers, shape (rows, columns).

        Returns:
            The standardised rows.

        Raises:
            ValueError: When a row has no spread (all values equal). Tracing with such a row fails.
        """
        spread = values.std(dim=1, keepdim=True)
        if (spread == 0).any():
            raise ValueError("a row has no spread")
        return (values - values.mean(dim=1, keepdim=True)) / spread


class Noise(nn.Module):
    """Adds new random noise on every call, so that no export can reproduce what the module gave before."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Return the values plus unit noise.

        Args:
            values: Rows of numbers.
        """
        return values + torch.randn_like(values)


def _stage(module: nn.Module, export_params: dict[str, Any]) -> ModelConfig:
    """Build an ONNX stage that takes rows of 6 numbers around ``module``.

    Args:
        module: The module to wrap.
        export_params: The ``export_params`` of the stage.

    Returns:
        The stage.
    """
    return ModelConfig(
        ExportType.ONNX,
        module,
        True,
        (TensorConfig("ROWS", (-1, 6), "float32"),),
        (TensorConfig("OUT", (-1, 6), "float32"),),
        "cpu",
        export_params,
    )


# Both test modules branch on data or draw random numbers, which only the legacy ONNX exporter takes.
LEGACY = {"dynamo": False}
ROWS = (np.arange(24, dtype=np.float32).reshape(4, 6) ** 2,)


def test_onnx_exporter_is_chosen_by_the_export_params(tmp_path: Path) -> None:
    """A model that branches on data is exported with ``dynamo=False``, the legacy exporter, on every torch.

    The new exporter of torch (the default from 2.9) cannot trace such a branch. Where torch has no ``dynamo``
    argument (before 2.5) the key is dropped, so one configuration works on every toolchain. Only on the newest
    toolchain does this test tell a dropped key from a passed one (the default is the legacy exporter before 2.9).

    Args:
        tmp_path: Directory for the model file.
    """
    entry = _stage(Normalize(), {"dynamo": False})._save(ROWS, str(tmp_path), "model")

    got = ONNXModel(str(tmp_path / entry["model"]), "cpu")(*ROWS)
    np.testing.assert_allclose(got.mean(axis=1), 0, atol=1e-5)
    np.testing.assert_allclose(got.std(axis=1, ddof=1), 1, atol=1e-4)


@pytest.mark.parametrize(
    "params, has_dynamo, expected",
    [
        ({"opset_version": 11}, True, {"opset_version": 11}),
        ({"dynamo": False}, True, {"dynamo": False}),
        ({"dynamo": False}, False, {}),
        ({"quantization": True, "opset_version": 11}, True, {"opset_version": 13}),
        ({"quantization": True, "opset_version": 17}, True, {"opset_version": 17}),
        ({"quantization": True}, True, {}),
        ({"quantization": None, "opset_version": 11}, True, {"opset_version": 11}),
    ],
    ids=[
        "default-untouched",
        "dynamo-kept",
        "dynamo-dropped",
        "quantization-raises-opset",
        "quantization-keeps-higher-opset",
        "quantization-leaves-torch-default",
        "quantization-off",
    ],
)
def test_onnx_export_arguments(
    params: dict[str, Any], has_dynamo: bool, expected: dict[str, Any]
) -> None:
    """The keyword arguments for ``torch.onnx.export`` follow the stage's export parameters.

    Args:
        params: The export parameters of a stage.
        has_dynamo: Whether the installed torch has the ``dynamo`` argument.
        expected: The arguments that torch must receive: ``quantization`` never, ``dynamo`` only where it exists, a
            given opset raised to at least 13 when quantizing, and no opset when none is given (torch's default).
    """
    assert onnx_export_arguments(params, has_dynamo) == expected


def test_an_export_that_computes_something_else_is_refused(tmp_path: Path) -> None:
    """A stage whose written file does not give the module's outputs is refused, and ``verify=False`` allows it.

    The noise module cannot be reproduced by any file, which is the situation of an export that dropped or
    froze part of a model; the message names the file and the output.

    Args:
        tmp_path: Directory for the model file.
    """
    with pytest.raises(
        ValueError, match=r"model\.onnx computes something else.*output 0"
    ):
        _stage(Noise(), LEGACY)._save(ROWS, str(tmp_path), "model")

    _stage(Noise(), LEGACY)._save(ROWS, str(tmp_path), "model", verify=False)


def test_a_stage_given_as_a_file_is_not_verified(tmp_path: Path) -> None:
    """A stage that already is a file is copied without the comparison: there is no module to compare with.

    Args:
        tmp_path: Directory for the model files.
    """
    written = _stage(Normalize(), LEGACY)._save(ROWS, str(tmp_path), "first")
    copied = _stage(str(tmp_path / written["model"]), LEGACY)

    copied._save(None, str(tmp_path), "second")

    assert (tmp_path / "second.onnx").read_bytes() == (
        tmp_path / "first.onnx"
    ).read_bytes()


def test_a_backend_is_made_from_a_module_or_a_file(tmp_path: Path) -> None:
    """A module becomes a TorchModel in evaluation mode, a path the backend of its file, anything else is refused.

    Args:
        tmp_path: Directory for the model file.
    """
    module = nn.Dropout(0.5)
    saved = _stage(Normalize(), LEGACY)._save(ROWS, str(tmp_path), "model")

    assert isinstance(backend_of(module, "cpu"), TorchModel)
    assert not module.training
    assert isinstance(backend_of(tmp_path / saved["model"], "cpu"), ONNXModel)
    with pytest.raises(TypeError, match="Can't load model from"):
        backend_of(42, "cpu")


@pytest.mark.parametrize(
    "inputs, outputs, message",
    [
        ((4, 2), (3, 2), "All outputs must have the same batch size"),
        ((0, 2), (0, 2), "Batch size can't equal to 0"),
    ],
    ids=["outputs of another size", "zero"],
)
def test_the_batch_size_of_a_batched_stage_must_be_one_positive_number(
    inputs: tuple[int, ...], outputs: tuple[int, ...], message: str
) -> None:
    """A batched stage's inputs and outputs share one batch size, which cannot be zero (FLEX, -1, is allowed).

    Args:
        inputs: Declared shapes of the inputs.
        outputs: Declared shapes of the outputs.
        message: Part of the expected error message.
    """
    stage = ModelConfig(
        ExportType.TORCH,
        nn.Identity(),
        True,
        (TensorConfig("A", inputs, "float32"),),
        (TensorConfig("B", outputs, "float32"),),
    )

    with pytest.raises(ValueError, match=message):
        stage.batch_size


def test_inputs_of_a_batched_stage_must_share_the_batch_size() -> None:
    """Two inputs that declare other batch sizes cannot belong to one batch."""
    stage = ModelConfig(
        ExportType.TORCH,
        nn.Identity(),
        True,
        (TensorConfig("A", (2, 2), "float32"), TensorConfig("C", (3, 2), "float32")),
        (TensorConfig("B", (2, 2), "float32"),),
    )

    with pytest.raises(ValueError, match="All inputs must have the same batch size"):
        stage.batch_size


def test_an_unbatched_stage_has_batch_size_zero_and_a_flexible_one_is_flex() -> None:
    """Without a batch axis the batch size is 0; a batched stage that leaves it open reports FLEX."""
    unbatched = ModelConfig(
        ExportType.TORCH,
        nn.Identity(),
        False,
        (TensorConfig("A", (2,), "float32"),),
        (TensorConfig("B", (2,), "float32"),),
    )
    flexible = ModelConfig(
        ExportType.TORCH,
        nn.Identity(),
        True,
        (TensorConfig("A", (FLEX, 2), "float32"),),
        (TensorConfig("B", (FLEX, 2), "float32"),),
    )

    assert unbatched.batch_size == 0
    assert flexible.batch_size == FLEX


def test_a_model_of_another_kind_is_refused() -> None:
    """Only a module or a file can be a model; the error lists what is accepted."""
    with pytest.raises(TypeError, match="Can't load model from"):
        ModelConfig(ExportType.TORCH, 42, True, (), ())


def test_a_scripted_function_is_a_model_too() -> None:
    """A TorchScript function (not a module, so it has no evaluation mode) becomes a TorchModel as it is."""

    @torch.jit.script
    def double(values: torch.Tensor) -> torch.Tensor:
        """Double the values.

        Args:
            values: Any tensor.

        Returns:
            Twice the values.
        """
        return values * 2

    assert isinstance(backend_of(double, "cpu"), TorchModel)


def test_a_refused_export_leaves_the_previous_files_untouched(tmp_path: Path) -> None:
    """The files are checked before they replace anything: a refused export keeps the old file and leaves no debris.

    Args:
        tmp_path: Directory of the model files.
    """
    _stage(Normalize(), LEGACY)._save(ROWS, str(tmp_path), "model")
    before = (tmp_path / "model.onnx").read_bytes()

    with pytest.raises(ValueError, match="computes something else"):
        _stage(Noise(), LEGACY)._save(ROWS, str(tmp_path), "model")

    assert (tmp_path / "model.onnx").read_bytes() == before
    assert [path.name for path in tmp_path.iterdir()] == ["model.onnx"]


def test_a_stage_that_is_a_file_is_compared_with_its_copy(tmp_path: Path) -> None:
    """Copying a file stage is verified too: the copy must compute what the original computes.

    Args:
        tmp_path: Temporary directory of the test.
    """
    written = _stage(Normalize(), LEGACY)._save(ROWS, str(tmp_path), "first")
    copied = _stage(str(tmp_path / written["model"]), LEGACY)

    copied._save(ROWS, str(tmp_path / "other"), "second")

    assert (tmp_path / "other" / "second.onnx").is_file()


def test_the_declared_names_of_an_onnx_file_must_be_its_names(tmp_path: Path) -> None:
    """ONNX Runtime pairs arrays with a file's inputs by order and Triton by name; declared names that differ from the
    file's, or are in another order, would give different results in the two places, so the stage is refused.

    Args:
        tmp_path: Temporary directory of the test.
    """
    entry = _stage(Normalize(), LEGACY)._save(ROWS, str(tmp_path), "model")
    path = str(tmp_path / entry["model"])

    def stage(inputs: str, outputs: str) -> ModelConfig:
        """Build a stage over the ONNX file with the given declared tensor names.

        Args:
            inputs: Declared name of the input.
            outputs: Declared name of the output.

        Returns:
            The stage.
        """
        return ModelConfig(
            ExportType.ONNX,
            path,
            True,
            (TensorConfig(inputs, (-1, 6), "float32"),),
            (TensorConfig(outputs, (-1, 6), "float32"),),
        )

    stage("ROWS", "OUT")
    with pytest.raises(
        ValueError, match=r"has inputs \['ROWS'\], the stage declares \['OTHER'\]"
    ):
        stage("OTHER", "OUT")
    with pytest.raises(
        ValueError, match=r"has outputs \['OUT'\], the stage declares \['OTHER'\]"
    ):
        stage("ROWS", "OTHER")


@pytest.mark.parametrize("kind", ["input", "output"])
def test_two_tensors_with_one_name_are_refused(kind: str) -> None:
    """A stage that declares one name twice is refused, because config.json keeps tensors by name and would drop one.

    Args:
        kind: Whether the repeated name is among the inputs or among the outputs.
    """
    one = TensorConfig("X", (-1, 6), "float32")
    other = TensorConfig("Y", (-1, 6), "float32")
    inputs, outputs = (
        ((one, one), (other,)) if kind == "input" else ((one,), (other, other))
    )
    repeated = "X" if kind == "input" else "Y"

    with pytest.raises(
        ValueError,
        match=re.escape(f"duplicate {kind} names in a stage: ['{repeated}']"),
    ):
        ModelConfig(ExportType.TORCH, nn.Identity(), True, inputs, outputs)


class Double(nn.Module):
    """Doubles every value; it gives a file that differs from the one of ``Normalize``."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Return twice the values.

        Args:
            values: Rows of numbers.

        Returns:
            The doubled rows.
        """
        return values * 2


def _two_stage_ensemble(preprocess: nn.Module, model: nn.Module) -> ModelEnsemble:
    """Build an ensemble of a preprocess and a model stage that both take and give rows of 6 numbers.

    The output of the preprocess has the name of the input of the model, as the ensemble requires.

    Args:
        preprocess: Module of the preprocess stage.
        model: Module of the model stage.

    Returns:
        The ensemble, named ``pair``.
    """
    raw = TensorConfig("RAW", (-1, 6), "float32")
    rows = TensorConfig("ROWS", (-1, 6), "float32")
    preprocess_stage = ModelConfig(
        ExportType.ONNX, preprocess, True, (raw,), (rows,), "cpu", LEGACY
    )
    return ModelEnsemble(
        "pair", _stage(model, LEGACY), preprocess_stage, sample_input=ROWS
    )


def test_a_stage_that_fails_its_check_leaves_the_earlier_stages_and_the_config_as_they_were(
    tmp_path: Path,
) -> None:
    """Saving again with a model stage that fails its check replaces no file, so the saved ensemble still loads.

    The preprocess is written before the model; if its new file were moved into place at once, it would no longer
    match the checksum recorded in the old config.json and the ensemble that worked would refuse to load.

    Args:
        tmp_path: Directory that holds the saved ensemble.
    """
    _two_stage_ensemble(Normalize(), Normalize()).save(str(tmp_path))
    saved = tmp_path / "pair"
    before = {path.name: path.read_bytes() for path in saved.iterdir()}

    with pytest.raises(ValueError, match="computes something else"):
        _two_stage_ensemble(Double(), Noise()).save(str(tmp_path))

    assert {path.name: path.read_bytes() for path in saved.iterdir()} == before
    ModelEnsemble.load(str(saved))
