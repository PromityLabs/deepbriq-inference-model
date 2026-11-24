"""Run preprocessing, model and postprocessing locally, batching and debatching between stages.

A call takes one argument per model input. Each argument is either a list (one element per item; the items are
stacked into a batch for a batched stage) or a NumPy array (taken as it is: the first axis is the batch of a
batched stage, a single item for an unbatched one). The results come back as lists with one entry per item.
"""

from dataclasses import dataclass
from typing import List

import numpy as np

from deepbriq_inference_model.types import (
    BackendModelType,
    ModelInputType,
    ModelOutputType,
)


def batch_all(*arrays: list[np.ndarray]) -> tuple[np.ndarray, ...]:
    """Stack the items of each tensor into one array with the items on the first axis.

    Args:
        *arrays: One list for each tensor, with one array per item. All items of a tensor need the same shape.

    Returns:
        One stacked array for each tensor.
    """
    return tuple(np.stack(arrs) for arrs in arrays)


def debatch_all(*arrays: np.ndarray) -> tuple[list[np.ndarray], ...]:
    """Split each batched array into its items. The reverse of ``batch_all``.

    Args:
        *arrays: One array for each tensor, with the items on the first axis. All arrays need the same length.

    Returns:
        One list for each tensor, with one array per item.

    Raises:
        ValueError: When no array is given, or the arrays have different lengths.
    """
    if len(arrays) <= 0:
        raise ValueError("Empty input arrays")
    batch_size = arrays[0].shape[0]
    if not all(arr.shape[0] == batch_size for arr in arrays):
        raise ValueError("Not all input arrays have the same batch size, can't debatch")
    ret: tuple[list[np.ndarray], ...] = tuple([] for _ in range(len(arrays)))
    for i in range(batch_size):
        for j, arr in enumerate(arrays):
            ret[j].append(arr[i])
    return ret


@dataclass
class InferenceModel:
    """The local chain of preprocessing, model and postprocessing.

    ``ModelEnsemble`` builds one of these from its stages and calls it. The chain hands the data from one stage
    to the next in the form each stage needs (items or a batch).

    Attributes:
        _model: The main model.
        model_batch: Whether the main model takes a batch.
        _preprocess: Model that runs before the main model, or None.
        preprocess_batch: Whether the preprocessing takes a batch.
        _postprocess: Model that runs after the main model, or None.
        postprocess_batch: Whether the postprocessing takes a batch.
    """

    _model: BackendModelType
    model_batch: bool = True
    _preprocess: BackendModelType | None = None
    preprocess_batch: bool = False
    _postprocess: BackendModelType | None = None
    postprocess_batch: bool = False

    @staticmethod
    def _validate(*inputs: ModelInputType, batch: bool = False) -> None:
        """Check that the inputs are lists or arrays and that they hold the same number of items.

        Called by ``__call__`` before any stage runs.

        Args:
            *inputs: The arguments of the call, one for each model input.
            batch (bool, optional): Whether the arrays are taken as a batch (first axis = items). Arrays that
                are one item each need no common length. Defaults to False.

        Raises:
            ValueError: When there is no input, an input is neither a list nor an array, or the lengths differ.
        """
        if len(inputs) <= 0:
            raise ValueError("Empty input")
        if not all(isinstance(inp, (np.ndarray, list)) for inp in inputs):
            raise ValueError("All inputs must be either the lists or the numpy arrays")
        if isinstance(inputs[0], list):
            if not all(len(inp) == len(inputs[0]) for inp in inputs):
                raise ValueError("All inputs must have the same length")
        elif batch:
            if not all(len(inp) == len(inputs[0]) for inp in inputs):
                raise ValueError(
                    f"Mismatch in batched input shapes: {[inp.shape for inp in inputs]}"
                )

    @staticmethod
    def _run_stage(
        model: BackendModelType | None,
        batch: bool,
        values: tuple[ModelInputType, ...],
        is_batch: bool,
    ) -> tuple[tuple[ModelInputType, ...], bool]:
        """Run one stage on data in the form the stage needs, converting only when the form differs.

        The data of the chain is held either as items (a list per tensor, one entry per item) or as a batch (an
        array per tensor, items on the first axis). A batched stage runs once on a batch and gives a batch; an
        unbatched stage runs once per item and gives items. Neighbouring stages of the same kind hand the data
        over as it is.

        Args:
            model: The stage's model, or None for a stage that is not there (the data passes through).
            batch: Whether the stage takes a batch.
            values: The data, one entry per tensor.
            is_batch: Whether ``values`` is a batch (True) or items (False).

        Returns:
            The outputs of the stage and whether they are a batch.
        """
        if model is None:
            return values, is_batch
        if batch:
            values = values if is_batch else batch_all(*values)
            outputs = model(*values)
            return (outputs if isinstance(outputs, tuple) else (outputs,)), True
        values = debatch_all(*values) if is_batch else values
        results = []
        for item in zip(*values):
            outputs = model(*item)
            results.append(outputs if isinstance(outputs, tuple) else (outputs,))
        return tuple(map(list, zip(*results))), False

    def __call__(self, *x: ModelInputType) -> ModelOutputType:
        """Run preprocessing, model and postprocessing, handing data over in the form each stage needs.

        Args:
            *x: One argument per input: lists (one entry per item) or arrays (taken as a batch by a batched first
                stage, as a single item by an unbatched one).

        Returns:
            One list per output with one entry per item, whatever the batch flags of the stages; the list itself
            when there is one output.

        Raises:
            ValueError: When the inputs are empty, are neither lists nor arrays, or hold different numbers of items.
        """
        stages = [
            (self._preprocess, self.preprocess_batch),
            (self._model, self.model_batch),
            (self._postprocess, self.postprocess_batch),
        ]
        first_batch = next(batch for model, batch in stages if model is not None)
        is_array = isinstance(x[0], np.ndarray) if x else False
        self._validate(*x, batch=is_array and first_batch)
        if is_array and not first_batch:
            x = tuple([value] for value in x)
        is_batch = is_array and first_batch
        for model, batch in stages:
            x, is_batch = self._run_stage(model, batch, x, is_batch)
        if is_batch:
            x = debatch_all(*x)
        return x[0] if len(x) == 1 else x
