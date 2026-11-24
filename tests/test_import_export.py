"""Unit tests of writing a stage to a file and loading it back: the file name and format, the wrapper that a file
loads as (TorchModel or ONNXModel), and quantization, on the ResNet-18 example and the catalogue's single-layer model.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from deepbriq_inference_model import ModelConfig
from deepbriq_inference_model.import_export import load_model
from deepbriq_inference_model.models import ONNXModel, TorchModel
from deepbriq_inference_model.types import ExportType


@pytest.mark.parametrize(
    "mock_model_config_main_model, expected_extension",
    [
        ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}, ".onnx"),
        ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}, ".pt"),
        ({"export_type": ExportType.TORCH, "model_type": "NNModule"}, ".pt"),
        ({"export_type": ExportType.ONNX, "model_type": "NNModule"}, ".onnx"),
    ],
    indirect=["mock_model_config_main_model"],
)
def test_save_stage(
    mock_model_config_main_model: ModelConfig,
    tmp_path: Path,
    expected_extension: str,
) -> None:
    """A stage is written in the format of its export type, from a module or from a model file (ResNet-18).

    Args:
        mock_model_config_main_model: Fixture providing the parameterized ModelConfig of the ResNet-18 model.
        tmp_path: Built-in fixture providing the temporary dir.
        expected_extension: Expected model file extension after the save.
    """
    sample_input = (np.random.rand(1, 3, 224, 224).astype(np.float32),)

    entry = mock_model_config_main_model._save(sample_input, str(tmp_path), "model")

    assert entry["model"] == f"model{expected_extension}"
    assert (tmp_path / entry["model"]).exists()


@pytest.mark.parametrize(
    "mock_model_config_main_model, expected",
    [
        ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}, ONNXModel),
        ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}, TorchModel),
    ],
    indirect=["mock_model_config_main_model"],
)
def test_load_model_nn_module(mock_model_config_main_model, expected) -> None:
    """Tests if models can be correctly loaded on resnet-18 example.

    Args:
        mock_model_config_main_model ([type]): Fixture providing the
        parameterized ModelConfig of the Resnet-18 model.
        expected ([type]): Expected model type after loading.
    """
    path_to_saved_model = mock_model_config_main_model.model.model_path
    loaded_model = load_model(path_to_saved_model)

    assert isinstance(loaded_model, expected)


def _export_single_io(out_dir: Path, quantization: Any) -> str:
    """Export the catalogue's single-layer model to ONNX with the given quantization setting.

    Args:
        out_dir: Directory for the model file.
        quantization: Value of the "quantization" export parameter.

    Returns:
        Path of the written ONNX file.
    """
    from tests.matrix.catalogue import build_catalogue, build_modules

    entry = build_catalogue()["single_io"]
    stage = ModelConfig(
        ExportType.ONNX,
        build_modules(entry)["model"],
        True,
        entry.model.inputs,
        entry.model.outputs,
        "cpu",
        {"quantization": quantization, "opset_version": 13},
    )
    saved = stage._save(entry.sample, str(out_dir), "model")
    return str(out_dir / saved["model"])


@pytest.mark.parametrize(
    "quantization, expected",
    [
        (
            True,
            {"activation_type": "QUInt8", "weight_type": "QUInt8", "per_channel": True},
        ),
        (
            {"weight_type": "QInt8", "per_channel": False},
            {"activation_type": "QUInt8", "weight_type": "QInt8", "per_channel": False},
        ),
    ],
)
def test_quantization_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    quantization: Any,
    expected: Dict[str, Any],
) -> None:
    """Quantization uses uint8 activations and weights per channel by default, and every default can be overridden.

    Unsigned weights avoid the saturation of signed weights in ONNX Runtime's CPU kernels on x86 without VNNI
    (ONNX Runtime documentation, "Quantize ONNX models"). ``per_channel`` used to be forced, so passing it raised a
    ``TypeError``.

    Args:
        tmp_path: Directory for the model file.
        monkeypatch: Replaces ``quantize_static`` with a recorder that copies the model unchanged.
        quantization: Value of the "quantization" export parameter.
        expected: Arguments ``quantize_static`` must receive.
    """
    import shutil

    import deepbriq_inference_model.quantization as quantization_module

    received: Dict[str, Any] = {}

    def record(model_input: str, model_output: str, **arguments: Any) -> None:
        """Remember the arguments and write the unquantized model as the output.

        Args:
            model_input: The input of the call.
            model_output: The output of the call.
            **arguments: The keyword arguments of the quantization (recorded).
        """
        received.update(arguments)
        shutil.copyfile(model_input, model_output)

    monkeypatch.setattr(quantization_module, "quantize_static", record)
    _export_single_io(tmp_path, quantization)

    assert {key: received[key] for key in expected} == {
        key: value if key == "per_channel" else quantization_module.QuantType[value]
        for key, value in expected.items()
    }


def test_default_quantization_matches_float_model(tmp_path: Path) -> None:
    """A model quantized with the defaults gives the float model's outputs within a few 8-bit steps on the CPU.

    With signed weights (the old default) ONNX Runtime's CPU kernels saturate on x86 without VNNI, and this
    model's outputs were off by 26 % of their range on such a CPU. On CPUs with VNNI, or on
    ARM, the old default was correct too, so there the test cannot tell the two apart.

    Args:
        tmp_path: Directory for the model file.
    """
    import torch

    from tests.matrix.artefacts import QUANTIZED_ATOL_FRACTION
    from tests.matrix.catalogue import build_catalogue, build_modules

    entry = build_catalogue()["single_io"]
    items = np.stack([item[0] for item in entry.items])
    with torch.no_grad():
        expected = build_modules(entry)["model"](torch.from_numpy(items)).numpy()

    quantized = ONNXModel(_export_single_io(tmp_path, True), "cpu")

    np.testing.assert_allclose(
        quantized(items),
        expected,
        rtol=0,
        atol=QUANTIZED_ATOL_FRACTION * float(np.abs(expected).max()),
    )


def test_load_model_refuses_an_unknown_extension() -> None:
    """A file that is neither .onnx nor TorchScript is refused by name of the problem, before it is opened."""
    with pytest.raises(ValueError, match="Could not infer proper model format"):
        load_model("model.h5")


@pytest.mark.parametrize(
    "value, default, expected",
    [
        (None, "QUInt8", "QUInt8"),
        ("QInt8", "QUInt8", "QInt8"),
        ("QUInt8", "QInt8", "QUInt8"),
    ],
)
def test_quantization_type_from_none_or_a_name(value, default, expected) -> None:
    """A quantization type is the default when absent, and a ``QuantType`` given by name or as it is.

    Args:
        value: What the user gave.
        default: The default type, by name.
        expected: The type that results, by name.
    """
    from onnxruntime.quantization import QuantType

    from deepbriq_inference_model.quantization import _quant_type

    assert _quant_type(value, QuantType[default]) is QuantType[expected]
    assert _quant_type(QuantType[expected], QuantType[default]) is QuantType[expected]


def test_quantization_type_refuses_an_unknown_name_and_other_kinds() -> None:
    """A misspelt type name is a ValueError and a value of another kind a TypeError, both naming the value."""
    from onnxruntime.quantization import QuantType

    from deepbriq_inference_model.quantization import _quant_type

    with pytest.raises(ValueError, match="Unsupported ONNX quantization type: QInt7"):
        _quant_type("QInt7", QuantType.QInt8)
    with pytest.raises(TypeError, match="Unsupported ONNX quantization type"):
        _quant_type(8, QuantType.QInt8)
