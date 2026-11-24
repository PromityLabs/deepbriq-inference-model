"""The ensemble of a model with its preprocessing and postprocessing, as one saveable, loadable, callable unit.

``ModelEnsemble(name, model, preprocess, postprocess, sample_input)`` checks that the stages fit together,
``save(directory)`` writes ``<directory>/<name>/config.json`` and one model file per stage (ONNX or TorchScript),
``export_triton(repository)`` writes a Triton model repository, ``load(directory, device)`` reads a saved ensemble back,
and calling the ensemble runs the chain locally. An ensemble built from modules and a loaded one are called the same
way: NumPy arrays (or lists of them, one per item) in, lists of NumPy arrays out.
"""

from __future__ import annotations

import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Dict
from collections.abc import Callable

import numpy as np

from . import __version__
from ._optional import backend_import
from .model_config import IOConfigType, ModelConfig, require_field
from .models import InferenceModel
from .limits import check_call_limits, check_positive_limit
from .models.named_outputs import pack_outputs
from .tensor_config import FLEX
from .types import ExportType, ModelInputType, ModelOutputType, ArraysType

# Largest batch that Triton forms for a stage whose batch size is flexible (``export_triton`` can change it).
MAX_BATCH_SIZE = 32
# Batch size that stands in for a flexible one when a stage is traced with a sample.
EXAMPLE_BATCH_SIZE = 2


def _batch_tensors(tensors: ArraysType, batch_size: int) -> ArraysType:
    """Turn the tensors of one item into a batch by repeating the item.

    Used to build the sample input of a batched model from the output of an unbatched preprocessing stage.

    Args:
        tensors: The arrays of one item.
        batch_size: How many copies to stack along a new first axis.

    Returns:
        The arrays with a new first axis of length ``batch_size``.
    """
    return tuple(np.stack([t] * batch_size) for t in tensors)


def _debatch_tensors(tensors: ArraysType) -> ArraysType:
    """Take the first item out of a batch. The reverse of ``_batch_tensors`` for one item.

    Used to build the sample input of an unbatched postprocessing stage from the output of a batched model.

    Args:
        tensors: Arrays with the batch on the first axis.

    Returns:
        The arrays of the first item, without the batch axis.
    """
    return tuple(t[0] for t in tensors)


class ModelEnsemble:
    """A model with optional preprocessing and postprocessing, saved, loaded and run as one unit.

    The constructor checks that the stages fit together (batch axes, tensor names, dtypes and shapes where they
    meet). ``save`` and ``export_triton`` write the stages to files, ``load`` reads a saved ensemble, and calling
    the ensemble runs the chain locally. An ensemble built from modules and a loaded one are called the same way.

    Attributes:
        model_name: Name of the ensemble. It is the directory name used by ``save`` and ``export_triton``.
        model: The stage with the model.
        preprocess: The stage that runs before the model, or None.
        postprocess: The stage that runs after the model, or None.
        sample_input: Example input used to trace the stages when they are exported, or None.
        max_items_per_call: Largest number of items in one call, or None for no limit.
        max_bytes_per_call: Largest size of the input data of one call in bytes, or None for no limit.
    """

    def __init__(
        self,
        model_name: str,
        model: ModelConfig,
        preprocess: ModelConfig | None = None,
        postprocess: ModelConfig | None = None,
        sample_input: ArraysType | None = None,
        max_items_per_call: int | None = None,
        max_bytes_per_call: int | None = None,
    ) -> None:
        """Check that the stages fit together and build the chain that runs them.

        Args:
            model_name: Name of the ensemble. It must be usable as a directory name.
            model: The stage with the model.
            preprocess: The stage that runs before the model. Defaults to None (no preprocessing).
            postprocess: The stage that runs after the model. Defaults to None (no postprocessing).
            sample_input: Example input, one array for each input of the first stage. It is needed to export
                stages that are modules. Defaults to None.
            max_items_per_call: Largest number of items in one call; a larger call raises a ``ValueError``
                before any data is copied. Defaults to None (no limit).
            max_bytes_per_call: Largest size of the input data of one call in bytes, checked the same way.
                Defaults to None (no limit).

        Raises:
            ValueError: When the name is a path, a limit is not a positive integer, or the stages do not fit together.
        """
        if model_name in ("", ".", "..") or model_name != Path(model_name).name:
            raise ValueError(
                f"model_name {model_name!r} cannot be a directory name: it must not be empty or contain a path"
            )
        self.model_name = model_name
        self.model = model
        self.preprocess = preprocess
        self.postprocess = postprocess
        self.sample_input = sample_input
        check_positive_limit("max_items_per_call", max_items_per_call)
        check_positive_limit("max_bytes_per_call", max_bytes_per_call)
        self.max_items_per_call = max_items_per_call
        self.max_bytes_per_call = max_bytes_per_call
        model_batch_size = self.model.batch_size
        if self.preprocess is not None:
            model_batch_size = self._check_neighbour(
                "Preprocessing",
                self.preprocess,
                self.preprocess.outputs,
                self.model.inputs,
                model_batch_size,
            )
        if self.postprocess is not None:
            self._check_neighbour(
                "Postprocess",
                self.postprocess,
                self.postprocess.inputs,
                self.model.outputs,
                model_batch_size,
            )

        self._inference_model = self._to_inference_model()

    def _check_batching(
        self,
        role: str,
        stage: ModelConfig,
        stage_side: IOConfigType,
        model_side: IOConfigType,
        model_batch_size: int,
    ) -> int:
        """Check that a stage next to the model fits it, whatever each of them does with the batch axis.

        A batched stage needs a batched model and, when it fixes the batch size, a model that does not fix another.
        An unbatched stage next to an unbatched model must exchange equal shapes, and next to a batched model it
        must exchange tensors that the model sees with one more dimension (the chain stacks the items).

        Args:
            role: Name of the stage in the messages ("Preprocessing" or "Postprocess").
            stage: The stage next to the model.
            stage_side: The tensors of the stage that meet the model (its outputs before the model, its inputs after).
            model_side: The tensors of the model that meet the stage.
            model_batch_size: The batch size fixed so far for the model (``FLEX`` when none is).

        Returns:
            The batch size fixed for the model after this stage.

        Raises:
            ValueError: When the stage does not fit the model.
        """
        if stage.batch:
            if not self.model.batch:
                raise ValueError(f"{role} batch works only if model supports batching")
            if stage.batch_size != FLEX:
                if model_batch_size != FLEX:
                    raise ValueError(
                        f"Specified specific batch size both in model and {role.lower()}"
                    )
                return stage.batch_size
            return model_batch_size
        if not self.model.batch:
            self._check_same_shapes(stage_side, model_side)
        elif not self._second_adds_dimension(stage_side, model_side):
            raise ValueError("Model does not support batching")
        return model_batch_size

    def _check_neighbour(
        self,
        role: str,
        stage: ModelConfig,
        stage_side: IOConfigType,
        model_side: IOConfigType,
        model_batch_size: int,
    ) -> int:
        """Check that a stage next to the model fits it: the batch axes (see ``_check_batching``) and the tensors.

        The tensors that meet must have the same names and dtypes in the same order: the chain passes them by
        position, but a Triton ensemble wires its steps by name, so a pair that differs works locally and is refused
        by the server.

        Args:
            role: Name of the stage in the messages ("Preprocessing" or "Postprocess").
            stage: The stage next to the model.
            stage_side: The tensors of the stage that meet the model.
            model_side: The tensors of the model that meet the stage.
            model_batch_size: The batch size fixed so far for the model (``FLEX`` when none is).

        Returns:
            The batch size fixed for the model after this stage.

        Raises:
            ValueError: When the stage does not fit the model.
        """
        model_batch_size = self._check_batching(
            role, stage, stage_side, model_side, model_batch_size
        )
        if len(stage_side) != len(model_side):
            raise ValueError(
                f"{role} gives {len(stage_side)} tensors where the model takes {len(model_side)}"
            )
        for one, other in zip(stage_side, model_side):
            if one.name != other.name or one.dtype != other.dtype:
                raise ValueError(
                    f"{role} tensor {one.name!r} ({one.dtype}) meets model tensor {other.name!r} ({other.dtype}): "
                    "names and dtypes must be equal"
                )
        return model_batch_size

    @staticmethod
    def _check_same_shapes(first: IOConfigType, second: IOConfigType) -> None:
        """Check that two neighbouring stages exchange tensors of the same number and shape.

        Used next to a model without a batch dimension, which adds none (``FLEX`` matches any size).

        Args:
            first: Tensor configs on one side of the connection.
            second: Tensor configs on the other side.

        Raises:
            ValueError: When the number of tensors or a shape differs.
        """
        if len(first) != len(second):
            raise ValueError("Number of tensors does not match")
        for one, other in zip(first, second):
            if not (
                len(one.shape) == len(other.shape)
                and all(
                    a == b or FLEX in (a, b) for a, b in zip(one.shape, other.shape)
                )
            ):
                raise ValueError(f"Shape mismatch: {one.shape} and {other.shape}")

    def _second_adds_dimension(self, first: IOConfigType, second: IOConfigType) -> bool:
        """Tell whether the model side has exactly one dimension more than the stage side (the batch axis).

        Used next to a batched model, to see how an unbatched stage meets it. A stage that has the batch
        axis too must agree with the model's batch size.

        Args:
            first: Tensor configs of the stage that meets the model.
            second: Tensor configs of the model.

        Returns:
            True when each model tensor has one dimension more than the stage tensor (the chain stacks the items).
            False when both have the same number of dimensions and the first one equals the model batch size.

        Raises:
            ValueError: When the number of tensors differs, the numbers of dimensions differ by anything but zero
                or one, or the batch dimension disagrees with the model.
        """
        if len(first) != len(second):
            raise ValueError(
                f"Number of inputs does not match, got: {len(first)} and {len(second)}"
            )
        if len(second[0].shape) == len(first[0].shape):
            batch_dim = self.model.batch_size
            for i, (pre_o, model_i) in enumerate(zip(first, second)):
                if len(pre_o.shape) != len(model_i.shape):
                    raise ValueError(
                        f"Shape mismatch at input #{i}, "
                        f"got: {pre_o.shape} and {model_i.shape}"
                    )
                if pre_o.shape[0] != batch_dim:
                    raise ValueError(
                        "Batch dimension not suiting with model batch dimension"
                    )
            return False
        else:
            for pre_o, model_i in zip(first, second):
                if len(pre_o.shape) + 1 != len(model_i.shape):
                    raise ValueError(
                        f"Got {len(model_i.shape)} and {len(pre_o.shape)} dimensions"
                    )
            return True

    def _stages(self) -> dict[str, ModelConfig]:
        """List the stages that exist, in the order they run.

        Returns:
            The stages by role ("preprocess", "model", "postprocess"); a missing stage is left out.
        """
        stages = {
            "preprocess": self.preprocess,
            "model": self.model,
            "postprocess": self.postprocess,
        }
        return {role: stage for role, stage in stages.items() if stage is not None}

    def _stage_samples(self) -> dict[str, ArraysType | None]:
        """The sample input of each stage: the ensemble's sample, passed through the stages before it.

        Between stages the sample is batched or debatched the way the chain does it. Without a sample (an ensemble
        loaded from files) every stage gets ``None``; a stage that is a file does not need one.

        Returns:
            The sample by role ("preprocess", "model", "postprocess"); None for a role without a sample.
        """
        sample = self.sample_input
        samples = {"preprocess": sample}
        if sample is not None and self.preprocess is not None:
            sample = self.preprocess._inference(sample)
            if not self.preprocess.batch and self.model.batch:
                batch_size = self.model.batch_size
                sample = _batch_tensors(
                    sample, EXAMPLE_BATCH_SIZE if batch_size == FLEX else batch_size
                )
        samples["model"] = sample
        if sample is not None and self.postprocess is not None:
            sample = self.model._inference(sample)
            if not self.postprocess.batch and self.model.batch:
                sample = _debatch_tensors(sample)
        samples["postprocess"] = sample
        return samples

    def _export_stages(
        self, place: Callable[[str], tuple[str, str]], verify: bool
    ) -> dict[str, Dict]:
        """Write every stage to the place chosen for its role.

        Used by ``save`` (all files in one directory) and ``export_triton`` (one directory per stage).

        Args:
            place: Gives ``(directory, file name without extension)`` for a role.
            verify: Whether to run each written file on its sample and compare it with its module.

        Returns:
            The entry of each stage in ``config.json``, by role.

        Raises:
            ValueError: When a stage cannot be exported (see ``ModelConfig._save``).
        """
        samples = self._stage_samples()
        entries, staged = {}, []
        # Every stage is written and checked in a staging directory before any file is moved, so a stage that
        # fails its check leaves the files of the earlier stages (and their config) as they were.
        with ExitStack() as stack:
            for role, stage in self._stages().items():
                directory, file_name = place(role)
                Path(directory).mkdir(parents=True, exist_ok=True)
                staging = stack.enter_context(
                    tempfile.TemporaryDirectory(dir=directory, prefix=".writing-")
                )
                entries[role] = stage._write_checked(
                    samples[role], staging, file_name, verify
                )
                staged.append((staging, directory))
            for staging, directory in staged:
                ModelConfig._move_into_place(staging, directory)
        return entries

    def save(self, out_path: str, verify: bool = True) -> None:
        """Write ``<out_path>/<name>/config.json`` and the model file of every stage.

        Stages built from modules are traced with the sample input of the ensemble; stages that already are files are
        copied, so an ensemble loaded from disk can be saved again without a sample.

        Args:
            out_path: Directory that gets a subdirectory named like the ensemble.
            verify: Whether to run each written file on the sample and compare it with the module it came from.

        Raises:
            ValueError: When a stage built from a module has no sample input, or a written file computes something else
                than its module.
        """
        out_dir = Path(out_path) / self.model_name
        entries = self._export_stages(lambda role: (str(out_dir), role), verify)
        config = {"version": __version__, "name": self.model_name, **entries}
        (out_dir / "config.json").write_text(json.dumps(config, indent=4))

    def export_triton(
        self,
        repository_path: str,
        verify: bool = True,
        max_batch_size: int = MAX_BATCH_SIZE,
    ) -> None:
        """Write a Triton model repository: a model per stage and the ensemble ``<name>_ensemble`` that chains them.

        Uses tritonclient. An ONNX file declares its own tensor shapes and Triton refuses a configuration
        that disagrees, so the shapes of an ONNX stage are read from its file (see ``triton_config.onnx_shapes``).

        Args:
            repository_path: The model repository directory.
            verify: As in ``save``.
            max_batch_size: Largest batch that Triton forms for a stage whose batch size is flexible.

        Raises:
            ValueError: As in ``save``; also when an ONNX file has other tensor ranks than the stage declares.
        """
        with backend_import("tritonclient[grpc,http]", "tritonclient"):
            from .triton_config import (
                onnx_shapes,
                to_ensemble_protobuf,
                to_triton_protobuf,
            )

        root = Path(repository_path)
        names = {
            "preprocess": f"{self.model_name}_preprocess",
            "model": self.model_name,
            "postprocess": f"{self.model_name}_postprocess",
        }
        entries = self._export_stages(
            lambda role: (str(root / names[role] / "1"), "model"), verify
        )
        for role, stage in self._stages().items():
            model_file = root / names[role] / "1" / entries[role]["model"]
            shapes = (
                onnx_shapes(str(model_file))
                if stage.export_type == ExportType.ONNX
                else {}
            )
            (root / names[role] / "config.pbtxt").write_text(
                to_triton_protobuf(stage, names[role], shapes, max_batch_size)
            )
        ensemble_dir = root / f"{self.model_name}_ensemble"
        (ensemble_dir / "1").mkdir(parents=True, exist_ok=True)
        steps = [(names[role], stage) for role, stage in self._stages().items()]
        (ensemble_dir / "config.pbtxt").write_text(
            to_ensemble_protobuf(steps, ensemble_dir.name)
        )

    @staticmethod
    def load(
        directory_path: str,
        device: str = "cpu",
        max_items_per_call: int | None = None,
        max_bytes_per_call: int | None = None,
    ) -> ModelEnsemble:
        """Read an ensemble that ``save`` wrote.

        Args:
            directory_path: The directory of the ensemble, the one that holds ``config.json``.
            device: Device of the model stage; preprocessing and postprocessing always run on the CPU.
            max_items_per_call: Largest number of items in one call, or None for no limit (see ``__init__``).
            max_bytes_per_call: Largest size of the input data of one call in bytes, or None for no limit.

        Returns:
            The loaded ensemble.

        Raises:
            ValueError: When config.json lacks a field or a field has the wrong form, a model file named in it
                lies outside the directory, or a file does not match the checksum recorded for it.
            FileNotFoundError: When ``config.json`` or a model file named in it does not exist.
        """
        config_dict = json.loads((Path(directory_path) / "config.json").read_text())
        stages = {}
        for role in ("preprocess", "model", "postprocess"):
            if role == "model":
                require_field(config_dict, "model", "the ensemble")
            if role in config_dict:
                stage_device = device if role == "model" else "cpu"
                stages[role] = ModelConfig._load(
                    config_dict[role], str(directory_path), stage_device
                )
        return ModelEnsemble(
            require_field(config_dict, "name", "the ensemble"),
            max_items_per_call=max_items_per_call,
            max_bytes_per_call=max_bytes_per_call,
            **stages,
        )

    def _to_inference_model(self) -> InferenceModel:
        """Chain the backend models of the stages (the same for an ensemble of modules and a loaded one).

        Returns:
            The chain that ``__call__`` runs.
        """
        preprocess, postprocess = self.preprocess, self.postprocess
        return InferenceModel(
            self.model.inference_model,
            self.model.batch,
            preprocess.inference_model if preprocess else None,
            preprocess.batch if preprocess else False,
            postprocess.inference_model if postprocess else None,
            postprocess.batch if postprocess else False,
        )

    def _check_inputs(self, inputs: tuple[ModelInputType, ...]) -> None:
        """Refuse a call that is too large, or whose inputs are not NumPy arrays of the declared dtype and shape.

        The same checks run for every kind of ensemble and before any data is copied. A list holds one item per
        element; an array is a batch for a batched first stage and one item for an unbatched one.

        Args:
            inputs: The arguments of the call: arrays, or lists of arrays (one per item).

        Raises:
            ValueError: Naming the input and the fault (type, dtype, shape), or the limit that is exceeded.
        """
        first_stage = self.preprocess or self.model
        item_counts, total_bytes = [], 0
        for tensor, value in zip(first_stage.inputs, inputs):
            is_list = isinstance(value, list)
            item_counts.append(len(value) if is_list or first_stage.batch else 1)
            for array in value if is_list else [value]:
                # Only NumPy arrays are measured and checked, so any other type (a torch tensor, a list) would
                # pass the limits unseen; it is refused here, before a backend converts it.
                if not isinstance(array, np.ndarray):
                    raise ValueError(
                        f"input {tensor.name!r} must be a NumPy array, got {type(array).__name__}"
                    )
                tensor.require_dtype(array)
                total_bytes += array.nbytes
                item_shape = (
                    array.shape[1:]
                    if first_stage.batch and not is_list
                    else array.shape
                )
                tensor.require_item_shape(item_shape, first_stage.batch)
        check_call_limits(
            max(item_counts, default=0),
            total_bytes,
            self.max_items_per_call,
            self.max_bytes_per_call,
        )

    def __call__(self, *x: ModelInputType) -> ModelOutputType:
        """Run the chain on the inputs: preprocessing, model and postprocessing, as the ensemble has them.

        Args:
            *x: One argument per input of the first stage: a list with one array per item, or one array.

        Returns:
            One list of arrays (one per item) for each output; the list itself when there is one output. With
            several outputs a ``NamedOutputs``: a tuple that unpacks by position and also reads by output name,
            ``result["boxes"]``. Empty lists (no items) give empty results without running any model.

        Raises:
            ValueError: When the number of arguments is not the number of inputs, an array has another dtype
                or shape than the input declares, or the call exceeds ``max_items_per_call`` or ``max_bytes_per_call``.
        """
        first_stage = self.preprocess or self.model
        output_names = [
            tensor.name for tensor in (self.postprocess or self.model).outputs
        ]
        if len(x) != len(first_stage.inputs):
            raise ValueError(
                f"the ensemble takes {len(first_stage.inputs)} input(s), got {len(x)}"
            )
        self._check_inputs(x)
        if all(isinstance(value, list) and not value for value in x):
            return pack_outputs([[] for _ in output_names], output_names)
        result = self._inference_model(*x)
        return pack_outputs(
            result if isinstance(result, tuple) else (result,), output_names
        )
