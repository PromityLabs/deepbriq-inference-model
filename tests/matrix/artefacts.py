"""Export artefacts of the version matrix: writing, reading and comparing them.

One artefact is one catalogue model exported by one toolchain in one export mode, stored in
``<root>/<toolchain>/<model>/<mode>/``:

- ``descriptor.json``: model, mode, toolchain and its versions, export device, Triton model name, export error if any;
- ``io.npz``: the test items and their module outputs (keys ``item<i>_in<j>``, ``item<i>_out<j>``). The module
  outputs are what the original torch modules give when called directly on the items, before any export and
  without the package; every matrix cell is compared with them;
- ``ensemble/<name>/``: written by ``ModelEnsemble.save``;
- ``triton/``: a Triton model repository written by ``ModelEnsemble.export_triton``.

The root is ``DEEPBRIQ_MODEL_ARTEFACTS`` (default ``build/matrix``), the toolchain name
``DEEPBRIQ_MODEL_TOOLCHAIN`` (default ``dev``); the scripts in ``tests/infra`` set both.
"""

import json
import os
import platform
import re
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from deepbriq_inference_model import ModelConfig, ModelEnsemble
from deepbriq_inference_model.types import ExportType
from tests.matrix.catalogue import Entry, Item, build_modules, module_outputs

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTEFACTS_ENV = "DEEPBRIQ_MODEL_ARTEFACTS"
TOOLCHAIN_ENV = "DEEPBRIQ_MODEL_TOOLCHAIN"

# Export mode: (export type, how the stage is given to ModelConfig).
# "module" is the nn.Module, "file" the file written by the "onnx" mode. "torchscript" writes every stage as a
# TorchScript file, which Triton runs with its PyTorch backend (the ONNX modes use ONNX Runtime).
EXPORT_MODES: Dict[str, Tuple[ExportType, str]] = {
    "onnx": (ExportType.ONNX, "module"),
    "torchscript": (ExportType.TORCH, "module"),
    "onnx_quantized": (ExportType.ONNX, "module"),
    "onnx_copy": (ExportType.ONNX, "file"),
}
# The models that the run stages (local and Triton) load and call. The other catalogue models exist to probe the
# exporter of torch and are only exported: the run stages test the package's own calling code, which these four
# reach (one input and output, several inputs and outputs, a three-stage chain, integer and float64 data), and
# the quantized single_io.
RUN_MODELS = ("single_io", "multi_io", "pre_model_post", "int32_float64")
# Static quantization of the main stage with the package's defaults. An empty dict would silently disable
# quantization, because import_export.py tests the value for truth.
QUANTIZATION = True
# On CUDA, torch (cuDNN) and ONNX Runtime compute float32 convolutions in TF32 by default, which keeps 10 mantissa
# bits (unit roundoff 4.9e-4); the catalogue model wide_conv deviated by 1.3e-4 of its output range.
TF32_ATOL_FRACTION = 1e-3
# Static quantization keeps activations in 8 bits, one step being 1/255 (0.4 %) of the calibrated range. Input,
# weight and output rounding over a few layers add up to a few steps; 2 % (five steps) of the output range is
# the bound for a correct export calibrated on representative data. Chosen before measuring, not fitted.
QUANTIZED_ATOL_FRACTION = 2e-2
# float64 is computed exactly as IEEE arithmetic on the CPU and on the GPU (TF32 does not apply to it): 1e-12 is
# four orders above its machine epsilon (2.2e-16) and eight below float32's, so a pipeline that rounds float64
# data to float32 on the way is seen.
FLOAT64_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Artefact:
    """A written artefact, as read back from its directory.

    Attributes:
        path: The artefact directory.
        descriptor: Content of ``descriptor.json``.
        items: Test items.
        expected: Module outputs, one tuple per item.
    """

    path: Path
    descriptor: Dict[str, Any]
    items: List[Item]
    expected: List[Item]

    @property
    def ensemble_dir(self) -> Path:
        """Give the directory of the saved ensemble, the one that ``ModelEnsemble.load`` reads.

        Returns:
            ``<artefact>/ensemble/<Triton model name>``.
        """
        return self.path / "ensemble" / self.descriptor["triton_name"]

    @property
    def label(self) -> str:
        """Give a short identifier for test ids and reports.

        Returns:
            The text ``toolchain/model/mode``.
        """
        return f"{self.descriptor['toolchain']}/{self.descriptor['model']}/{self.descriptor['mode']}"


def artefacts_root() -> Path:
    """Give the root directory of all artefacts, from the environment.

    Returns:
        The directory in ``DEEPBRIQ_MODEL_ARTEFACTS``, or ``build/matrix`` of the repository when it is not set.
    """
    return Path(os.environ.get(ARTEFACTS_ENV, REPO_ROOT / "build" / "matrix")).resolve()


def toolchain_name() -> str:
    """Give the name of the toolchain that runs this process, from the environment.

    Returns:
        The value of ``DEEPBRIQ_MODEL_TOOLCHAIN``, or ``dev`` when it is not set.
    """
    return os.environ.get(TOOLCHAIN_ENV, "dev")


def toolchain_versions() -> Dict[str, str]:
    """Versions of the packages that take part in export and local inference.

    Returns:
        Package name to version string.
    """
    import onnx
    import onnxruntime
    import torchvision

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
        "numpy": np.__version__,
    }


def triton_name(toolchain: str, model: str, mode: str) -> str:
    """Model name that is unique across the matrix and valid in a Triton repository.

    Args:
        toolchain: Toolchain name.
        model: Catalogue model name.
        mode: Export mode.

    Returns:
        The three parts joined by "__", with characters other than letters, digits and "_" replaced.
    """
    return re.sub(r"[^A-Za-z0-9_]", "_", f"{toolchain}__{model}__{mode}")


def _model_configs(
    entry: Entry, mode: str, sources: Dict[str, Any], device: str
) -> Dict[str, ModelConfig]:
    """ModelConfigs of all stages for one export mode.

    Args:
        entry: Catalogue entry.
        mode: Export mode, a key of EXPORT_MODES.
        sources: Stage object by role: a module, a scripted module or a file path.
        device: Device of every stage, ``cpu`` or ``cuda``: where the stage is when it is exported.

    Returns:
        ModelConfig by role, on the device.
    """
    export_type, _ = EXPORT_MODES[mode]
    configs = {}
    for role, stage in entry.stages().items():
        export_params = dict(stage.export_params)
        if mode == "onnx_quantized" and role == "model":
            export_params["quantization"] = QUANTIZATION
        configs[role] = ModelConfig(
            export_type,
            sources[role],
            stage.batch,
            stage.inputs,
            stage.outputs,
            device,
            export_params,
        )
    return configs


def _ensemble(
    entry: Entry, name: str, configs: Dict[str, ModelConfig]
) -> ModelEnsemble:
    """Build the ensemble of an entry from its stage configs.

    Args:
        entry: Catalogue entry; gives the sample input.
        name: Name of the ensemble.
        configs: Stage configs by role, as made by ``_model_configs``.

    Returns:
        The ensemble.
    """
    return ModelEnsemble(
        name,
        configs["model"],
        configs.get("preprocess"),
        configs.get("postprocess"),
        entry.sample,
    )


def _stage_sources(
    entry: Entry, mode: str, scratch_dir: Path, device: str
) -> Dict[str, Any]:
    """Objects that the export mode hands to ModelConfig, by stage role.

    For the copy mode the stages are first exported by the "onnx" mode into
    ``scratch_dir``, and the written files are the sources.

    Args:
        entry: Catalogue entry.
        mode: Export mode.
        scratch_dir: Directory for the files of the copy modes.
        device: Device on which the files of the copy modes are exported.

    Returns:
        Module or file path by role.
    """
    _, source_kind = EXPORT_MODES[mode]
    modules = build_modules(entry)
    if source_kind == "module":
        return modules

    source_configs = _model_configs(entry, "onnx", modules, device)
    _ensemble(entry, "source", source_configs).save(str(scratch_dir))
    config = json.loads((scratch_dir / "source" / "config.json").read_text())
    return {
        role: str(scratch_dir / "source" / config[role]["model"])
        for role in entry.stages()
    }


def write_artefact(
    entry: Entry, mode: str, toolchain: str, out_dir: Path, device: str
) -> Dict[str, Any]:
    """Export one catalogue model in one mode and write the artefact directory.

    The descriptor and the inputs are written even when the export fails; the error is then stored
    in the descriptor, so the run stage can report it instead of guessing.

    Args:
        entry: Catalogue entry.
        mode: Export mode.
        toolchain: Toolchain name recorded in the descriptor and the Triton name.
        out_dir: Artefact directory; created, and replaced files are overwritten.
        device: Device the stages are on while they are exported, ``cpu`` or ``cuda``. The module outputs are
            always computed on the CPU.

    Returns:
        The descriptor.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    name = triton_name(toolchain, entry.name, mode)
    modules = build_modules(entry)
    expected = [module_outputs(entry, modules, item) for item in entry.items]
    _save_io(out_dir / "io.npz", entry.items, expected)

    descriptor: Dict[str, Any] = {
        "model": entry.name,
        "mode": mode,
        "toolchain": toolchain,
        "versions": toolchain_versions(),
        "export_device": device,
        "triton_name": name,
        "error": None,
    }
    try:
        with tempfile.TemporaryDirectory() as scratch_dir:
            sources = _stage_sources(entry, mode, Path(scratch_dir), device)
            configs = _model_configs(entry, mode, sources, device)
            _ensemble(entry, name, configs).save(str(out_dir / "ensemble"))
        ModelEnsemble.load(str(out_dir / "ensemble" / name), "cpu").export_triton(
            str(out_dir / "triton")
        )
    except Exception:
        descriptor["error"] = traceback.format_exc(limit=-3)
    (out_dir / "descriptor.json").write_text(json.dumps(descriptor, indent=4))
    return descriptor


def _save_io(path: Path, items: Sequence[Item], expected: Sequence[Item]) -> None:
    """Store items and expected outputs in one ``.npz`` file, under the keys ``item<i>_in<j>`` and ``item<i>_out<j>``.

    Args:
        path: The file to write.
        items: The test items.
        expected: The module outputs, one tuple per item.
    """
    arrays = {}
    for item_index, (item, outputs) in enumerate(zip(items, expected)):
        arrays.update(
            {f"item{item_index}_in{index}": array for index, array in enumerate(item)}
        )
        arrays.update(
            {
                f"item{item_index}_out{index}": array
                for index, array in enumerate(outputs)
            }
        )
    np.savez(path, **arrays)


def _load_io(path: Path) -> Tuple[List[Item], List[Item]]:
    """Read items and expected outputs written by ``_save_io``.

    Args:
        path: The ``.npz`` file.

    Returns:
        The items and the expected outputs, in the order they were written.
    """
    with np.load(path) as stored:
        keys = list(stored.keys())

        def group(item_index: int, kind: str) -> Item:
            """Collect the arrays ``item<i>_<kind><j>`` of one item, in input or output order.

            Args:
                item_index: Position of the item.
                kind: ``in`` for the inputs, ``out`` for the outputs.

            Returns:
                The arrays of the item.
            """
            prefix = f"item{item_index}_{kind}"
            count = sum(key.startswith(prefix) for key in keys)
            return tuple(stored[f"{prefix}{index}"] for index in range(count))

        item_count = len({key.split("_")[0] for key in keys})
        return [group(i, "in") for i in range(item_count)], [
            group(i, "out") for i in range(item_count)
        ]


def read_artefact(path: Path) -> Artefact:
    """Read an artefact directory.

    Args:
        path: Directory that holds ``descriptor.json``.

    Returns:
        The artefact.
    """
    descriptor = json.loads((path / "descriptor.json").read_text())
    items, expected = _load_io(path / "io.npz")
    return Artefact(path, descriptor, items, expected)


def discover_artefacts(root: Path) -> List[Artefact]:
    """All artefacts below the root, sorted by path.

    Args:
        root: Artefacts root directory; may be missing.

    Returns:
        The artefacts found.
    """
    return [
        read_artefact(path.parent)
        for path in sorted(root.glob("*/*/*/descriptor.json"))
    ]


def outputs_as_items(outputs: Any, output_count: int) -> List[Item]:
    """Convert the per-item results of ModelEnsemble or TritonModel to a list of items.

    Both return a list of per-item arrays for one output, and a tuple of such lists for several.

    Args:
        outputs: Result of the call.
        output_count: Number of outputs of the model.

    Returns:
        One tuple of arrays per item.
    """
    per_output = (outputs,) if output_count == 1 else tuple(outputs)
    return [
        tuple(np.asarray(values[index]) for values in per_output)
        for index in range(len(per_output[0]))
    ]


def tolerance(
    descriptor: Dict[str, Any], reference: np.ndarray, device: str
) -> Dict[str, float]:
    """Choose the comparison tolerance of an output against the module output, which is computed on the CPU.

    Statically quantized models are bounded by a few 8-bit steps of the output range.
    Float32 outputs computed on CUDA may carry TF32 rounding, bounded relative to the output range; float64
    outputs are compared to rounding error of float64 itself.

    Args:
        descriptor: Descriptor of the artefact; its export mode is used.
        reference: The module output that is compared against.
        device: Device that computed the output, ``cpu`` or ``cuda``.

    Returns:
        Keyword arguments for ``np.testing.assert_allclose``.
    """
    if np.issubdtype(reference.dtype, np.integer):
        return {"rtol": 0, "atol": 0}
    if descriptor["mode"] == "onnx_quantized":
        return {
            "rtol": 0,
            "atol": QUANTIZED_ATOL_FRACTION * float(np.abs(reference).max()),
        }
    if reference.dtype == np.float64:
        return {"rtol": FLOAT64_TOLERANCE, "atol": FLOAT64_TOLERANCE}
    if reference.dtype == np.float16:
        return {"rtol": 1e-3, "atol": 1e-3}
    if device == "cuda":
        return {
            "rtol": 1e-4,
            "atol": TF32_ATOL_FRACTION * float(np.abs(reference).max()),
        }
    return {"rtol": 1e-4, "atol": 1e-5}


def assert_items_close(
    got: List[Item],
    expected: List[Item],
    descriptor: Dict[str, Any],
    device: str = "cpu",
) -> None:
    """Compare items output by output.

    Args:
        got: Items to check.
        expected: Reference items.
        descriptor: Descriptor of the artefact, for the tolerance.
        device: Device that computed the items, for the tolerance.

    Raises:
        AssertionError: On a different number of items or outputs, a shape or dtype mismatch, or values
            outside the tolerance.
    """
    assert len(got) == len(expected), f"{len(got)} items, expected {len(expected)}"
    for item_index, (got_item, expected_item) in enumerate(zip(got, expected)):
        assert len(got_item) == len(
            expected_item
        ), f"item {item_index}: {len(got_item)} outputs"
        for output_index, (value, reference) in enumerate(zip(got_item, expected_item)):
            where = f"item {item_index}, output {output_index}"
            assert (
                value.shape == reference.shape
            ), f"{where}: shape {value.shape}, expected {reference.shape}"
            assert (
                value.dtype == reference.dtype
            ), f"{where}: dtype {value.dtype}, expected {reference.dtype}"
            np.testing.assert_allclose(
                value,
                reference,
                err_msg=where,
                **tolerance(descriptor, reference, device),
            )
