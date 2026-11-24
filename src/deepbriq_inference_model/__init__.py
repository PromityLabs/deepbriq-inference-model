"""deepbriq-inference-model: export a model with its pre- and postprocessing, and run it locally or on Triton."""

# Defined before the imports below: model_ensemble reads it while this package is still being imported.
__version__ = "0.1.0"

from .model_config import ModelConfig
from .model_ensemble import ModelEnsemble
from .models.named_outputs import NamedOutputs
from .tensor_config import FLEX, TensorConfig
from .types import ExportType

# The public names.
__all__ = [
    "FLEX",
    "ExportType",
    "ModelConfig",
    "ModelEnsemble",
    "NamedOutputs",
    "TensorConfig",
    "__version__",
]
