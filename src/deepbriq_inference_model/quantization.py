"""Static quantization of an exported ONNX model (the ``quantization`` key of ``export_params``)."""

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ._optional import ONNXRUNTIME_PACKAGES, backend_import
from .types import ArraysType

with backend_import(ONNXRUNTIME_PACKAGES, "onnx", "onnxruntime"):
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantType,
        quantize_static,
    )


class CalibrationDataReaderImpl(CalibrationDataReader):
    """Feed one sample input to the calibration of a static quantization.

    Static quantization runs the model on example data to learn the range of every activation. Here the example
    data is the single sample input of the ensemble.

    Attributes:
        data: Iterator over the one batch of arrays.
        input_names: Input names of the model, in the order of the arrays.
    """

    def __init__(
        self,
        data: ArraysType,
        input_names: list[str],
    ) -> None:
        """Remember the sample and the names of the inputs it belongs to.

        Args:
            data: The arrays of the sample input (NumPy arrays or torch tensors).
            input_names: Input names of the model, in the order of ``data``.
        """
        self.data = iter([data])
        self.input_names = input_names

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Give the next calibration batch; ONNX Runtime calls this until it gets None.

        Returns:
            A dictionary from input name to array, or None when the sample has been given already.
        """
        try:
            batch = next(self.data)
        except StopIteration:
            return None

        return {
            input_name: (
                input_data.cpu().numpy()
                if isinstance(input_data, torch.Tensor)
                else input_data
            )
            for input_name, input_data in zip(self.input_names, batch)
        }


def _quant_type(value: Any, default: QuantType) -> QuantType:
    """Turn a setting of ``quantization`` into an ONNX Runtime ``QuantType``.

    Args:
        value: None, a ``QuantType``, or the name of one (for example ``"QUInt8"``).
        default: The type used when ``value`` is None.

    Returns:
        The quantization type.

    Raises:
        ValueError: When the name is not a ``QuantType``.
        TypeError: When the value is of another kind.
    """
    if value is None:
        return default
    if isinstance(value, QuantType):
        return value
    if isinstance(value, str):
        try:
            return QuantType[value]
        except KeyError as exc:
            raise ValueError(f"Unsupported ONNX quantization type: {value}") from exc
    raise TypeError(f"Unsupported ONNX quantization type: {type(value)}")


def quantize_onnx_model(
    model_path: str,
    quantization_params: Any,
    sample_input: ArraysType,
    sample_input_names: list[str],
) -> None:
    """Quantize an ONNX file in place, calibrating on the sample input.

    Called by ``ModelConfig._export_file`` after an ONNX stage was written, when ``export_params`` has a
    ``quantization`` entry.

    Args:
        model_path: ONNX file; replaced by the quantized model.
        quantization_params: ``True`` for the defaults, or a dict of ``quantize_static`` arguments
            plus ``activation_type``, ``weight_type`` and ``per_channel``.
        sample_input: Inputs of the calibration run.
        sample_input_names: Input names of the model, in the order of ``sample_input``.

    Raises:
        ValueError: When ``activation_type`` or ``weight_type`` is a name that is not a ``QuantType``.
        TypeError: When ``activation_type`` or ``weight_type`` is of an unsupported kind.
    """
    if not isinstance(quantization_params, dict):
        quantization_params = {}
    else:
        quantization_params = dict(quantization_params)

    activation_type = _quant_type(
        quantization_params.pop("activation_type", None),
        QuantType.QUInt8,
    )
    # Unsigned weights by default: with signed weights (U8S8, and S8S8, which ONNX Runtime runs the
    # same way), ONNX Runtime's CPU kernels on x86 without VNNI add pairs of products in 16 bits,
    # which saturate and give wrong outputs. U8U8 has no such issue on any CPU (ONNX Runtime docs,
    # "Quantize ONNX models", data type selection).
    weight_type = _quant_type(
        quantization_params.pop("weight_type", None),
        QuantType.QUInt8,
    )
    per_channel = quantization_params.pop("per_channel", True)

    with tempfile.TemporaryDirectory(prefix="onnx_quant_") as tmp_dir:
        quantized_model_path = str(Path(tmp_dir) / Path(model_path).name)
        quantize_static(
            model_input=model_path,
            model_output=quantized_model_path,
            calibration_data_reader=CalibrationDataReaderImpl(
                sample_input,
                sample_input_names,
            ),
            activation_type=activation_type,
            weight_type=weight_type,
            per_channel=per_channel,
            **quantization_params,
        )
        shutil.move(quantized_model_path, model_path)
