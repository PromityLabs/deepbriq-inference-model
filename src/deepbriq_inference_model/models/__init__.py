"""The backend models. ``TritonModel`` is loaded on first use, so that importing the package does not import tritonclient."""

from typing import Any

from .infer_model import InferenceModel
from .onnx_model import ONNXModel
from .torch_model import TorchModel, TorchModuleType, to_numpy, to_torch


def __getattr__(name: str) -> Any:
    """Load ``TritonModel`` on first use, so that importing the package does not import tritonclient.

    Python calls this hook when ``deepbriq_inference_model.models.<name>`` is not found in the package.

    Args:
        name: Attribute that was looked up on the package.

    Returns:
        The class ``TritonModel``.

    Raises:
        AttributeError: When ``name`` is any other attribute.
        ImportError: When tritonclient is not installed.
    """
    if name == "TritonModel":
        from .._optional import backend_import

        with backend_import("tritonclient[grpc,http]", "tritonclient"):
            from .triton_model import TritonModel
        return TritonModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
