"""Run an ONNX file with ONNX Runtime (CUDA when asked for it, else CPU)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import warnings
from pathlib import Path
from collections.abc import Iterator
from typing import Any

import numpy as np

from .._optional import ONNXRUNTIME_PACKAGES, backend_import
from .model import Model, ReturnType


def _graph_tensors(graph: Any) -> Iterator[Any]:
    """Walk all tensors (``TensorProto``) of an ONNX graph.

    These are its initializers, the tensors held by node attributes, and the same inside nested graphs (the
    branches of ``If``, the body of ``Loop``). Used by ``onnx_weight_files`` and ``ONNXModel.export_onnx``.

    ONNX Runtime reads the external data of all of them, so a check that looked only at the initializers of the main
    graph could be passed by a tensor that hides in a branch.

    Args:
        graph: An ONNX ``GraphProto``.

    Yields:
        The tensors, in the order of the graph.
    """
    yield from graph.initializer
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t"):
                yield attribute.t
            yield from attribute.tensors
            if attribute.HasField("sparse_tensor"):
                yield attribute.sparse_tensor.values
            if attribute.HasField("g"):
                yield from _graph_tensors(attribute.g)
            for nested in attribute.graphs:
                yield from _graph_tensors(nested)


def _nvidia_library_directory() -> str | None:
    """Find the folder that holds the CUDA libraries installed as pip packages of NVIDIA (CUDA 13 layout).

    CUDA 13 wheels put all libraries into one folder, ``nvidia/cu13/lib`` in site-packages. ONNX Runtime
    looks for them in one folder per library (the CUDA 12 layout) and does not find ``libcurand``.

    Returns:
        The path of the folder, or None when no NVIDIA package of this layout is installed.
    """
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        for folder in sorted(Path(root).glob("cu*/lib")):
            return str(folder)
    return None


def _preload_cuda_libraries(ort: Any) -> None:
    """Load the CUDA libraries of the ONNX Runtime CUDA provider before it is asked for.

    Without this ONNX Runtime drops the provider and runs on the CPU when torch has not loaded every CUDA
    library it needs (torch 2.15 does not load ``libcurand``).

    Args:
        ort: The imported ``onnxruntime`` module.
    """
    ort.preload_dlls(directory=_nvidia_library_directory())


def onnx_weight_files(model_path: str) -> list[str]:
    """List the files next to an ONNX file that hold some of its weights.

    Used to checksum the files of a saved stage (``integrity.stage_checksums``) and to refuse a model file that
    points outside its directory (``ONNXModel``).

    The new ONNX exporter of torch writes the weights of a convolution or a large layer to ``<name>.onnx.data``
    and leaves only its name in the ``.onnx`` file. The file is parsed, not run, and the weights are not read.

    Args:
        model_path: The ``.onnx`` file.

    Returns:
        The file names as the ``.onnx`` file gives them, relative to the directory of the model file, sorted.
    """
    with backend_import("onnx", "onnx"):
        import onnx
        from onnx.external_data_helper import ExternalDataInfo, uses_external_data

    model = onnx.load(model_path, load_external_data=False)
    return sorted(
        {
            ExternalDataInfo(tensor).location
            for tensor in _graph_tensors(model.graph)
            if uses_external_data(tensor)
        }
    )


class ONNXModel(Model):
    """A backend that runs an ONNX file with ONNX Runtime.

    Attributes:
        device: Device the model was asked to run on, for example ``"cpu"`` or ``"cuda:0"``.
        model_path: Path of the ``.onnx`` file.
        ort_sess: The ONNX Runtime session.
        input_names: Input names in the file, in the order that arrays must be given.
        output_names: Output names in the file, in order.
    """

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        """Open an ONNX file with ONNX Runtime on a device.

        Args:
            model_path: Path of the ``.onnx`` file.
            device: ``"cpu"``, ``"cuda"`` or ``"cuda:<index>"``. With CUDA the CUDA libraries are loaded first and the CPU stays as the fallback.

        Raises:
            ValueError: When the file names a weight file (external data) outside its own directory.
            ImportError: When ONNX Runtime is not installed.
        """

        with backend_import(ONNXRUNTIME_PACKAGES, "onnxruntime"):
            import onnxruntime as ort

        providers: list[str | tuple[str, dict[str, int]]] = []

        if "cuda" in device.lower():
            _preload_cuda_libraries(ort)
            if ":" in device:
                id = int(device.split(":")[1])
                providers.append(
                    (
                        "CUDAExecutionProvider",
                        {
                            "device_id": id,
                        },
                    )
                )
            else:
                providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self.device = device
        self.model_path = model_path
        # Before ONNX Runtime opens the file: a version of it that does not confine external data reads any file.
        self._require_weight_files_inside_directory()
        self.ort_sess = ort.InferenceSession(self.model_path, providers=providers)
        self.input_names = [inp.name for inp in self.ort_sess.get_inputs()]
        self.output_names = [out.name for out in self.ort_sess.get_outputs()]
        if (
            "cuda" in device.lower()
            and "CUDAExecutionProvider" not in self.ort_sess.get_providers()
        ):
            # ONNX Runtime drops a provider it cannot load (missing CUDA libraries) without an error: say so.
            warnings.warn(
                f"ONNXModel was asked for device {device!r} but ONNX Runtime runs {self.model_path} on the CPU "
                "(its CUDA provider did not load)",
                RuntimeWarning,
                stacklevel=2,
            )

    def __call__(self, *args: np.ndarray) -> ReturnType:
        """Run the model on arrays, matching them to the file's inputs by position.

        Args:
            *args: Input arrays, in the order of ``input_names``.

        Returns:
            One array when the model has one output, otherwise a tuple of arrays.
        """
        input_dict = dict(zip(self.input_names, args))
        ret = self.ort_sess.run(None, input_dict)
        if len(ret) == 1:
            return ret[0]
        return tuple(ret)

    @property
    def from_file(self) -> bool:
        """Whether the model is a file that already exists.

        Returns:
            Always True: an ONNX model is always a file.
        """
        return True

    def _external_data_files(self) -> list[str]:
        """List the files next to the model file that hold some of its weights (see ``onnx_weight_files``).

        Returns:
            The file names, relative to the directory of the model file.
        """
        return onnx_weight_files(self.model_path)

    def _require_weight_files_inside_directory(self) -> None:
        """Refuse a model file whose weights live outside its own directory.

        The ``.onnx`` file names its weight files itself, and a crafted file can name ``../x`` or an absolute path:
        loading it would read that file, and ``save`` would copy it. Symbolic links are followed before the
        comparison, so a link that leaves the directory is refused as well, and one that stays inside is accepted.

        Raises:
            ValueError: Naming the first weight file that resolves outside the directory of the model file.
        """
        if not Path(self.model_path).is_file():
            return  # ONNX Runtime reports a missing file with its own error
        directory = Path(self.model_path).resolve().parent
        for name in self._external_data_files():
            if not (directory / name).resolve().is_relative_to(directory):
                raise ValueError(
                    f"{Path(self.model_path).name} names the weight file {name!r}, which is outside "
                    f"the model directory {directory}"
                )

    def export_onnx(
        self,
        path: str,
        sample_input: tuple[np.ndarray, ...] | None,
        export_params: dict[str, Any],
    ) -> None:
        """Write the model as an ONNX file by copying the file and the files with its weights.

        Nothing is traced, so the sample and the parameters are not used.

        The weight files are renamed after the copy (``<copy name>.data``, with a number when there are several)
        and the copy refers to the new names: stages saved into one directory often have weight files of the
        same name (``model.onnx.data``), and a copy that kept the name would take the weights of another stage.
        Copying a file onto itself does nothing.

        Args:
            path: The file to write.
            sample_input: Not used.
            export_params: Not used.
        """
        if os.path.exists(path) and os.path.samefile(self.model_path, path):
            return
        weight_files = self._external_data_files()
        if not weight_files:
            shutil.copyfile(self.model_path, path)
            return
        import onnx
        from onnx.external_data_helper import ExternalDataInfo, uses_external_data

        source_dir = Path(self.model_path).parent
        new_names = {
            name: (
                f"{Path(path).name}.data"
                if len(weight_files) == 1
                else f"{Path(path).name}.{index}.data"
            )
            for index, name in enumerate(weight_files)
        }
        for name, new_name in new_names.items():
            shutil.copyfile(source_dir / name, Path(path).parent / new_name)
        model = onnx.load(self.model_path, load_external_data=False)
        for tensor in _graph_tensors(model.graph):
            if uses_external_data(tensor):
                for entry in tensor.external_data:
                    if entry.key == "location":
                        entry.value = new_names[ExternalDataInfo(tensor).location]
        onnx.save_model(model, path)

    def to(self, device: str) -> ONNXModel:
        """Return the model on a device.

        Args:
            device: Device to use.

        Returns:
            This object when it is on ``device`` already, otherwise a new ``ONNXModel`` on it.
        """
        return self if self.device == device else ONNXModel(self.model_path, device)
