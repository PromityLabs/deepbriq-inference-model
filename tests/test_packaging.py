"""Tests of how the package is delivered: optional backends and the import of the public name.

The package imports ONNX Runtime and the Triton client only when a feature needs them. ONNX Runtime is not even a
dependency: the application installs its CPU or its GPU build. So the package must import without them, must say
what to install when a feature needs one, and must save an ensemble without ONNX Runtime.

Each check runs in a fresh Python process: what is imported is a property of a clean interpreter, and a
backend is hidden by putting ``None`` in ``sys.modules``, which makes its import fail like a missing package.
"""

import subprocess
import sys
import textwrap

import pytest


def _run(code: str) -> subprocess.CompletedProcess:
    """Run Python code in a fresh interpreter, so that what the test imports does not depend on earlier tests.

    Args:
        code: The program text; leading indentation is removed.

    Returns:
        The finished process with its output.
    """
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_import_does_not_load_optional_backends() -> None:
    """``import deepbriq_inference_model`` loads neither ONNX Runtime nor the Triton client of its own accord.

    Without this an install that misses one of them could not even import the package. What ``import torch.onnx``
    loads is not the package's doing (torch 2.4 imports ``onnx`` and ``onnxruntime`` when they are installed),
    so the check counts only the modules that the package adds to those that torch has loaded already.
    """
    result = _run("""
        import sys
        import torch
        import torch.onnx
        backends = ("onnxruntime", "onnx", "tritonclient")
        loaded_by_torch = {name for name in backends if name in sys.modules}
        import deepbriq_inference_model
        from deepbriq_inference_model import ModelConfig, ModelEnsemble, TensorConfig, ExportType
        from deepbriq_inference_model.models import TorchModel
        loaded = [name for name in backends if name in sys.modules and name not in loaded_by_torch]
        assert not loaded, loaded
        """)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "hidden, statement, package",
    [
        (
            "onnxruntime",
            "from deepbriq_inference_model.models import ONNXModel; ONNXModel('x.onnx', 'cpu')",
            "onnxruntime-gpu",
        ),
        (
            "tritonclient",
            "from deepbriq_inference_model.models import TritonModel",
            "tritonclient[grpc,http]",
        ),
        (
            "onnxruntime",
            "from deepbriq_inference_model.quantization import quantize_onnx_model",
            "onnxruntime-gpu",
        ),
    ],
    ids=["onnx-model", "triton-model", "quantization"],
)
def test_missing_backend_says_what_to_install(
    hidden: str, statement: str, package: str
) -> None:
    """A feature whose backend is missing fails with an ImportError that says what to install.

    Args:
        hidden: Names of the modules that are hidden from the import.
        statement: The import statement that is run.
        package: A package that the error must name.
    """
    result = _run(f"""
        import sys
        sys.modules[{hidden!r}] = None
        try:
            {statement}
        except ImportError as error:
            assert {package!r} in str(error), str(error)
        else:
            raise SystemExit("no ImportError")
        """)
    assert result.returncode == 0, result.stderr + result.stdout


def test_save_without_onnxruntime_writes_the_files_and_warns(tmp_path) -> None:
    """Without ONNX Runtime an ONNX stage is still exported and saved; only its check is skipped, with a warning.

    Args:
        tmp_path: Directory that receives the saved ensemble.
    """
    result = _run(f"""
        import sys
        sys.modules["onnxruntime"] = None
        import numpy as np
        from torch import nn
        from deepbriq_inference_model import ExportType, ModelConfig, ModelEnsemble, TensorConfig

        stage = ModelConfig(
            ExportType.ONNX, nn.ReLU(), False,
            (TensorConfig("X", (3,), "float32"),), (TensorConfig("Y", (3,), "float32"),),
        )
        sample = (np.array([-1.0, 0.0, 2.0], dtype=np.float32),)
        ModelEnsemble("relu", stage, sample_input=sample).save({str(tmp_path)!r})
        """)
    assert result.returncode == 0, result.stderr + result.stdout
    assert (
        "NOT CHECKED" in result.stderr and "onnxruntime-gpu" in result.stderr
    ), result.stderr
    assert (tmp_path / "relu" / "config.json").is_file()


def test_unrelated_missing_module_is_not_hidden() -> None:
    """A missing module that is not a backend keeps its own error, instead of a misleading hint."""
    from deepbriq_inference_model._optional import backend_import

    with pytest.raises(ModuleNotFoundError, match="no_such_module_anywhere"):
        with backend_import("onnxruntime", "onnxruntime"):
            import no_such_module_anywhere  # noqa: F401


def test_triton_model_imports_without_cuda_python() -> None:
    """Without cuda-python, TritonModel still imports; only CUDA shared memory says that cuda-python is missing.

    tritonclient raises RuntimeError, not ImportError, when cuda-python is missing, and the package used to import
    tritonclient's CUDA module at the top of the allocator module, so TritonModel could not be imported at all.
    """
    result = _run("""
        import importlib.abc, sys

        class HideCuda(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "cuda" or name.startswith("cuda."):
                    raise ModuleNotFoundError(f"No module named {name!r}", name=name)

        sys.meta_path.insert(0, HideCuda())
        from deepbriq_inference_model.models import TritonModel
        from deepbriq_inference_model.models.shared_memory_allocator import create_shared_memory_allocator

        create_shared_memory_allocator("system_shared_memory", object(), "prefix", 8, 16)
        try:
            create_shared_memory_allocator("cuda_shared_memory", object(), "prefix", 8, 16)
        except ImportError as error:
            assert "pip install cuda-python" in str(error), str(error)
        else:
            raise SystemExit("no ImportError")
        """)
    assert result.returncode == 0, result.stderr + result.stdout


def test_triton_model_is_found_lazily_and_other_names_are_not() -> None:
    """``TritonModel`` is loaded from ``deepbriq_inference_model.models`` on first use; another missing name is an AttributeError."""
    import deepbriq_inference_model.models as models

    assert models.TritonModel.__name__ == "TritonModel"
    with pytest.raises(AttributeError, match="no attribute 'nothing_like_this'"):
        models.nothing_like_this
