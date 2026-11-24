"""Load a model file as a backend model. Writing files is done by the backends themselves (``export_onnx``, ``export_ts``).

``load_model`` picks ``ONNXModel`` or ``TorchModel`` from the file extension.
"""

from .models import ONNXModel, TorchModel
from .types import BackendModelType


def load_model(model_path: str, device: str = "cpu") -> BackendModelType:
    """Load a model file as ``ONNXModel`` or ``TorchModel``, chosen by the file extension.

    Called by ``ModelConfig`` when a stage is given as a path (and when a saved ensemble is loaded).

    Args:
        model_path: Path to the model file. ``.onnx`` gives an ``ONNXModel``; ``.pt`` and ``.pth``
            give a ``TorchModel`` (TorchScript).
        device: Device to run the model on, for example ``"cpu"`` or ``"cuda:0"``.

    Returns:
        The loaded model.

    Raises:
        ValueError: When the extension is none of ``.onnx``, ``.pt``, ``.pth``.
    """
    if model_path.endswith(".onnx"):
        return ONNXModel(model_path, device)
    if model_path.endswith((".pt", ".pth")):
        return TorchModel(model_path, device)
    raise ValueError("Could not infer proper model format from provided model path")
