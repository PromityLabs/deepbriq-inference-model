"""One stage of an ensemble: its model, batching, input and output tensors, and export settings.

A ``ModelConfig`` is built from a model object or a model file. ``_save`` exports the stage to ONNX or TorchScript
and returns its entry of ``config.json``; ``_load`` rebuilds a stage from that entry and refuses a model file
outside the model directory. The tensor names and dynamic axes go into the config's own copy of ``export_params``.
``ModelEnsemble`` holds up to three of these (preprocessing, model, postprocessing).
"""

from __future__ import annotations

import inspect
import os
import logging
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from deepbriq_inference_model.models.torch_model import TorchModuleType

from ._optional import onnxruntime_installed
from .export_check import first_disagreement
from .import_export import load_model
from .integrity import require_checksums, stage_checksums
from .models import ONNXModel, TorchModel
from .tensor_config import FLEX, TensorConfig
from .types import BackendModelType, ExportType, ArraysType, TorchModules

logger = logging.getLogger(__name__)

# Logged every time an ONNX file is saved without the check, because ONNX Runtime is missing.
UNCHECKED_ONNX_WARNING = """
┌────────────────────────────────────────────────────────────────┐
│ Exported ONNX files were saved, but NOT CHECKED.               │
│                                                                │
│ ONNX Runtime is not installed, so the files could not be run   │
│ and compared with your PyTorch modules. To check them, install │
│ one of the two builds of ONNX Runtime and save again:          │
│                                                                │
│     pip install onnxruntime        # CPU                       │
│     pip install onnxruntime-gpu    # NVIDIA GPU                │
└────────────────────────────────────────────────────────────────┘"""

IOConfigType = tuple[TensorConfig, ...]
# torch.onnx.export has the argument ``dynamo`` (new or legacy exporter) from torch 2.5; before, only the legacy one exists.
TORCH_ONNX_HAS_DYNAMO = "dynamo" in inspect.signature(torch.onnx.export).parameters
# ONNX opset that static quantization needs at least.
QUANTIZATION_OPSET = 13


def onnx_export_arguments(
    export_params: dict[str, Any], torch_has_dynamo: bool
) -> dict[str, Any]:
    """Build the keyword arguments of ``torch.onnx.export`` from the ``export_params`` of a stage.

    Called by ``ModelConfig._export_file`` just before the ONNX file is written.

    ``quantization`` is not an argument of torch (it is applied to the file afterwards) and needs opset 13 or later: a
    lower ``opset_version`` given by the stage is raised. Without ``opset_version`` torch uses its own default, which is
    higher in every supported torch. ``dynamo`` selects the new exporter (``True``) or the legacy one (``False``); where
    torch has no such argument the legacy exporter is the only one, so the key is dropped and the same config works there.

    Args:
        export_params: The ``export_params`` of the stage, with the tensor names filled in.
        torch_has_dynamo: Whether the installed ``torch.onnx.export`` accepts ``dynamo``.

    Returns:
        The arguments to pass on.
    """
    arguments = {
        key: value for key, value in export_params.items() if key != "quantization"
    }
    if export_params.get("quantization") and "opset_version" in arguments:
        arguments["opset_version"] = max(arguments["opset_version"], QUANTIZATION_OPSET)
    if not torch_has_dynamo:
        arguments.pop("dynamo", None)
    return arguments


# The fields that config.json holds for every stage.
STAGE_FIELDS = ("type", "model", "inputs", "outputs", "batch")


def require_field(config: dict, field: str, where: str) -> Any:
    """Return the value of a field of a parsed ``config.json``; a missing field is an error that names it.

    Used when a saved ensemble is loaded, so that a damaged file gives a clear message and not a ``KeyError``.

    Args:
        config: A parsed JSON object.
        field: The field that must be present.
        where: What the object is, for the message ("a stage", "the ensemble").

    Returns:
        The value of the field.

    Raises:
        ValueError: When the field is missing.
    """
    if field not in config:
        raise ValueError(f"config.json: {where} has no field {field!r}")
    return config[field]


def backend_of(model: TorchModuleType | str | Path, device: str) -> BackendModelType:
    """Choose the backend that runs a model given as a module or as the path of a model file.

    Called once for each stage when its ``ModelConfig`` is built.

    Args:
        model: A torch module (put in evaluation mode), or the path of an ``.onnx`` or ``.pt`` file.
        device: Device to run on.

    Returns:
        ``ONNXModel`` or ``TorchModel``.

    Raises:
        TypeError: When the model is none of these.
        ValueError: When a path has another extension than ``.onnx``, ``.pt`` or ``.pth``.
    """
    if isinstance(model, (str, Path)):
        return load_model(str(model), device=device)
    if isinstance(model, TorchModules):
        if isinstance(model, nn.Module):
            model.eval()
        return TorchModel(model, device)
    raise TypeError(
        f"Can't load model from {type(model)}, provide {TorchModules} or path ({str} or {Path}) to model."
    )


def run_checked(
    model: BackendModelType,
    sample_input: ArraysType,
    input_configs: IOConfigType,
    output_configs: IOConfigType,
) -> ArraysType:
    """Run a stage on a sample input and check the inputs and the outputs against the declared tensors.

    Args:
        model: The backend model of the stage.
        sample_input: Sample input, one array for each declared input.
        input_configs: Declarations of the inputs.
        output_configs: Declarations of the outputs.

    Returns:
        The outputs, always as a tuple.

    Raises:
        ValueError: When the sample input or the outputs do not match their declarations.
    """
    TensorConfig.validate(input_configs, sample_input)
    outputs = model(*sample_input)
    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    TensorConfig.validate(output_configs, outputs)
    return outputs


@dataclass
class ModelConfig:
    """One stage of a ``ModelEnsemble``: a model, how it is batched, and its declared tensors.

    The stage can run the model (through ``inference_model``) and write it to a file (``_save``). When the stage
    is given a path, the file is loaded and ``model`` is replaced by the loaded backend model.

    Attributes:
        export_type: Format to write the model in (ONNX or TorchScript).
        model: A torch module, or the path of a model file (``.onnx``, ``.pt``, ``.pth``).
        batch: Whether the model takes a batch: its tensors then have the batch size as the first dimension.
        inputs: Declarations of the model inputs.
        outputs: Declarations of the model outputs.
        device: Device to run on, for example ``"cpu"`` or ``"cuda:0"``.
        inference_model: The backend that runs this stage, made from ``model``. Not a parameter of ``__init__``.
        export_params: Keyword arguments for the export (for example ``opset_version``, ``dynamo``,
            ``quantization``). The config works on its own copy and adds the tensor names and the dynamic axes.
            Without ``opset_version`` torch writes its own default opset.
    """

    export_type: ExportType
    model: TorchModuleType | str | Path
    batch: bool
    inputs: IOConfigType
    outputs: IOConfigType
    device: str = "cpu"
    inference_model: BackendModelType = field(init=False)
    export_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Build the backend of the stage and fill ``export_params`` with the tensor names and dynamic axes.

        Raises:
            ValueError: When two inputs or two outputs share a name, or an ONNX file has other tensor names than
                declared (see ``_check_onnx_names``).
            TypeError: When ``model`` is neither a supported module nor a path.
        """
        # Tensors are stored by name in config.json, so a repeated name would silently drop a tensor on save.
        for kind, tensors in (("input", self.inputs), ("output", self.outputs)):
            names = [tensor.name for tensor in tensors]
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                raise ValueError(f"duplicate {kind} names in a stage: {repeated}")

        self.inference_model = backend_of(self.model, self.device)
        if isinstance(self.model, (str, Path)):
            self.model = self.inference_model
        self._check_onnx_names()

        # Own copy: configs of several stages may be given the same dict, and each needs its own tensor names.
        self.export_params = dict(self.export_params)
        self.export_params["input_names"] = [inp.name for inp in self.inputs]
        self.export_params["output_names"] = [out.name for out in self.outputs]
        self.export_params["dynamic_axes"] = defaultdict(list)
        for io in self.inputs + self.outputs:
            for i, dim in enumerate(io.shape):
                if dim == FLEX:
                    self.export_params["dynamic_axes"][io.name].append(i)

    def _check_onnx_names(self) -> None:
        """Refuse an ONNX file whose tensor names differ from the declared ones.

        ONNX Runtime pairs the arrays of a call with the inputs of the file in the file's order, and Triton pairs them
        by the declared names; when the two differ the same call gives different results locally and on a server.

        Raises:
            ValueError: When the declared names are not the names of the file, in the same order.
        """
        backend = self.inference_model
        if not isinstance(backend, ONNXModel):
            return
        declared = {
            "inputs": [tensor.name for tensor in self.inputs],
            "outputs": [tensor.name for tensor in self.outputs],
        }
        in_file = {"inputs": backend.input_names, "outputs": backend.output_names}
        for kind in declared:
            if declared[kind] != in_file[kind]:
                raise ValueError(
                    f"the ONNX file {backend.model_path} has {kind} {in_file[kind]}, the stage declares "
                    f"{declared[kind]}: names and order must be equal"
                )

    @property
    def batch_size(self) -> int:
        """The declared batch size of the stage, or 0 when the stage takes no batch.

        Returns:
            The first dimension that all inputs and outputs share; ``FLEX`` (-1) when the batch size is free.

        Raises:
            ValueError: When the inputs and outputs do not share the first dimension, or it is 0.
        """
        if self.batch is False:
            return 0

        batch_size = self.inputs[0].shape[0]
        for model_in in self.inputs:
            if model_in.shape[0] != batch_size:
                raise ValueError("All inputs must have the same batch size")

        for model_out in self.outputs:
            if model_out.shape[0] != batch_size:
                raise ValueError("All outputs must have the same batch size")

        if batch_size == 0:
            raise ValueError("Batch size can't equal to 0 if self.batch is True")
        return batch_size

    def _save(
        self,
        sample_input: ArraysType | None,
        model_dir: str,
        model_name: str,
        verify: bool = True,
    ) -> dict[str, Any]:
        """Write the stage to a file in a directory and describe it.

        Args:
            sample_input: Sample input to check the declared tensors and to trace a module; ``None`` when there is none,
                which is enough for a stage that already is a file.
            model_dir: Directory of the file.
            model_name: The file name without its extension.
            verify: Whether to run the written file on the sample and compare it with the module it came from.

        Returns:
            The entry of this stage in ``config.json``.

        Raises:
            ValueError: When the sample or its outputs do not match the declared tensors, or the written file
                computes something else than the module.
        """
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        # The files are written and checked in a directory of their own and moved into place only when the check
        # passed, so a refused export never replaces a good file (a live Triton repository, a saved ensemble).
        with tempfile.TemporaryDirectory(dir=model_dir, prefix=".writing-") as staging:
            entry = self._write_checked(sample_input, staging, model_name, verify)
            self._move_into_place(staging, model_dir)
        return entry

    def _write_checked(
        self,
        sample_input: ArraysType | None,
        staging: str,
        model_name: str,
        verify: bool,
    ) -> dict[str, Any]:
        """Write the stage to a staging directory, check the file and describe it; nothing is replaced yet.

        Called by ``_save`` for one stage, and by ``ModelEnsemble`` for every stage of an ensemble before any file
        is moved, so a refused stage leaves all earlier files in place.

        Args:
            sample_input: As in ``_save``.
            staging: Directory that receives the file.
            model_name: The file name without its extension.
            verify: As in ``_save``.

        Returns:
            The entry of this stage in ``config.json``.

        Raises:
            ValueError: As in ``_save``.
        """
        expected = None if sample_input is None else self._inference(sample_input)
        staged = Path(self._export_file(str(Path(staging) / model_name), sample_input))
        if verify and expected is not None:
            self._verify_export(str(staged), sample_input, expected)
        return {
            "type": self.export_type.value,
            "model": staged.name,
            "inputs": TensorConfig.serialize(*self.inputs),
            "outputs": TensorConfig.serialize(*self.outputs),
            "batch": self.batch,
            "sha256": stage_checksums(staged, self.export_type),
        }

    @staticmethod
    def _move_into_place(staging: str, model_dir: str) -> None:
        """Move the files of a staging directory into the directory of the stage, replacing files of the same name.

        Args:
            staging: Directory that ``_write_checked`` wrote to; it must be on the same file system as ``model_dir``.
            model_dir: The directory of the stage.
        """
        for written in Path(staging).iterdir():
            os.replace(written, Path(model_dir) / written.name)

    def _export_file(
        self, path_without_extension: str, sample_input: ArraysType | None
    ) -> str:
        """Ask the backend to write its model in the format of ``export_type``; quantize an ONNX file when asked.

        Called by ``_save`` for the file that is checked and then moved into place.

        Args:
            path_without_extension: Where to write; the extension is added.
            sample_input: Sample input, or ``None``.

        Returns:
            The path of the written file.
        """
        if self.export_type == ExportType.TORCH:
            path = f"{path_without_extension}.pt"
            self.inference_model.export_ts(path, sample_input)
            return path
        path = f"{path_without_extension}.onnx"
        arguments = onnx_export_arguments(self.export_params, TORCH_ONNX_HAS_DYNAMO)
        self.inference_model.export_onnx(path, sample_input, arguments)
        quantization = self.export_params.get("quantization")
        if quantization:
            from .quantization import quantize_onnx_model

            quantize_onnx_model(
                path, quantization, sample_input, self.export_params["input_names"]
            )
        return path

    def _verify_export(
        self, path: str, sample_input: ArraysType, expected: ArraysType
    ) -> None:
        """Run a file written from a module on the sample and compare it with the module's own outputs.

        Not done for a quantized stage (an approximation). A stage that was a file is compared with its own file, which
        shows a copy that lost or mixed up its weight files. An ONNX file is not checked, with a warning, when ONNX
        Runtime is not installed: the file is written all the same.

        Args:
            path: The file that was written.
            sample_input: The input the module was run on.
            expected: The outputs of the module on it.

        Raises:
            ValueError: When an output of the file differs from the module's.
        """
        if self.export_params.get("quantization"):
            return

        if path.endswith(".onnx") and not onnxruntime_installed():
            logger.warning(UNCHECKED_ONNX_WARNING)
            return

        got = load_model(path, device=self.device)(*sample_input)
        got = got if isinstance(got, tuple) else (got,)
        problem = first_disagreement(expected, got)
        if problem:
            raise ValueError(
                f"the exported file {Path(path).name} computes something else than the model: {problem}"
            )

    @staticmethod
    def _load(config_dict: dict, model_dir: str, device: str) -> ModelConfig:
        """Rebuild a stage from its entry in ``config.json``.

        Called by ``ModelEnsemble.load`` for each stage. Every check here happens before the model file is
        parsed or run, because loading a model file can execute code.

        Args:
            config_dict: The entry of the stage in ``config.json``.
            model_dir: Directory that holds ``config.json`` and the model file.
            device: Device to run on.

        Returns:
            The stage.

        Raises:
            ValueError: When a field is missing or malformed, the model file lies outside the directory, or a file
                does not match the ``sha256`` recorded for it.
            FileNotFoundError: When the model file does not exist.
        """
        fields = {
            name: require_field(config_dict, name, "a stage") for name in STAGE_FIELDS
        }
        if not isinstance(fields["model"], str):
            raise ValueError(
                f"config.json: model of a stage must be a file name, got {fields['model']!r}"
            )
        if not isinstance(fields["batch"], bool):
            raise ValueError(
                f"config.json: batch of a stage must be true or false, got {fields['batch']!r}"
            )
        model_type = ExportType(fields["type"])
        directory = Path(model_dir).resolve()
        model_path = (directory / fields["model"]).resolve()
        # The config only names a file of its own directory. A name that leads out ("../x", an absolute path, a
        # symbolic link to another place; resolve() follows links) would make loading read any model file of the
        # host, and loading a model file can run code.
        if not model_path.is_relative_to(directory):
            raise ValueError(
                f"model file {config_dict['model']!r} of config.json is outside the model directory {directory}"
            )
        if not model_path.is_file():
            raise FileNotFoundError(
                f"model file {fields['model']!r} of config.json does not exist in {directory}"
            )
        if "sha256" in config_dict:
            # Checked before the file is parsed or run. A config.json without checksums (written by hand) loads unchecked.
            require_checksums(directory, config_dict["sha256"])
        try:
            inputs = TensorConfig.deserialize(fields["inputs"])
            outputs = TensorConfig.deserialize(fields["outputs"])
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError(
                f"config.json: the tensors of a stage are malformed ({type(error).__name__}: {error})"
            ) from error
        return ModelConfig(
            model_type, str(model_path), fields["batch"], inputs, outputs, device
        )

    def _inference(self, sample_input: ArraysType) -> ArraysType:
        """Run the stage on a sample input and check it against the declared tensors.

        Args:
            sample_input: Sample input, one array for each declared input.

        Returns:
            The outputs as a tuple.

        Raises:
            ValueError: When the sample input or the outputs do not match their declarations.
        """
        return run_checked(
            self.inference_model, sample_input, self.inputs, self.outputs
        )
