"""Shared type aliases, the supported dtypes and the ``ExportType`` of a stage (ONNX or TorchScript)."""

import typing
from enum import Enum
from typing import Literal

import numpy as np
import torch

from .models.onnx_model import ONNXModel
from .models.torch_model import TorchModel, TorchModuleType

ArraysType = tuple[np.ndarray | torch.Tensor, ...]
DTypeStr = Literal["uint8", "int32", "int64", "float16", "float32", "float64"]
SUPPORTED_DTYPES_NAMES = typing.get_args(DTypeStr)
SUPPORTED_DTYPES = [
    np.__dict__[dtype_name] for dtype_name in SUPPORTED_DTYPES_NAMES
] + [torch.__dict__[dtype_name] for dtype_name in SUPPORTED_DTYPES_NAMES]
ModelInputType = np.ndarray | list[np.ndarray] | torch.Tensor | list[torch.Tensor]
ModelOutputType = ModelInputType | tuple[ModelInputType, ...]
BackendModelType = ONNXModel | TorchModel
ModelType = BackendModelType | TorchModuleType
TorchModules = typing.get_args(TorchModuleType)


class ExportType(Enum):
    """The file format of one exported stage.

    Attributes:
        TORCH: TorchScript file (``.pt``), run with PyTorch.
        ONNX: ONNX file (``.onnx``), run with ONNX Runtime.
    """

    TORCH = "TORCH"
    ONNX = "ONNX"
