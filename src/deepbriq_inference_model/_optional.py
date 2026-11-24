"""Backends (ONNX Runtime, Triton client): imported when used, with a clear message when missing."""

from contextlib import contextmanager
from collections.abc import Iterator

ONNXRUNTIME_PACKAGES = "onnxruntime (CPU) or onnxruntime-gpu"


@contextmanager
def backend_import(package: str, *modules: str) -> Iterator[None]:
    """Turn a missing backend into an ImportError that says how to install it.

    Wrap the import of a backend (ONNX Runtime, tritonclient) in this context manager. The package
    imports these backends only when a feature needs them, so that ``import deepbriq_inference_model``
    does not import them.

    Args:
        package: What to install with pip to get the backend, as the error message names it.
        *modules: Top-level module names that belong to the backend. A missing module of any other
            name is a different problem and passes through unchanged.

    Yields:
        None. The ``with`` block runs the import.

    Raises:
        ImportError: When a module of the backend is missing inside the ``with`` block.
        ModuleNotFoundError: When a module that is not named in ``modules`` is missing, unchanged.
    """
    try:
        yield
    except ModuleNotFoundError as error:
        if error.name and error.name.split(".")[0] in modules:
            raise ImportError(
                f"{error.name} is not installed, but this feature needs it. "
                f"Install {package} with pip."
            ) from error
        raise


def onnxruntime_installed() -> bool:
    """Say whether ONNX Runtime can be imported.

    ONNX Runtime is not a dependency of the package: the application installs one of its two builds,
    ``onnxruntime`` (CPU) or ``onnxruntime-gpu``, which must not be installed side by side. Saving uses this to
    skip, with a warning, the check of an exported ONNX file when neither build is there.

    Returns:
        True when ``import onnxruntime`` succeeds.
    """
    try:
        import onnxruntime  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True
