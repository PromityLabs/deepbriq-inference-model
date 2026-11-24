"""Declaration of one input or output tensor of a stage (name, shape, dtype) and the check of arrays against it.

A shape entry of ``-1`` (``FLEX``) means that any size is accepted in that dimension. Six dtypes are supported:
uint8, int32, int64, float16, float32 and float64 (see ``DTypeStr`` in ``types``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import zip_longest
from collections.abc import Sequence
from typing import Any, Dict, cast

import numpy as np
import torch
from .types import SUPPORTED_DTYPES, SUPPORTED_DTYPES_NAMES, DTypeStr, ArraysType


def dtype_2_str(dt: np.dtype | torch.dtype) -> DTypeStr:
    """Convert a NumPy or PyTorch dtype to its name as plain text, for example ``"float32"``.

    The name is what ``TensorConfig`` stores and what ``config.json`` holds.

    Args:
        dt: A NumPy dtype, a NumPy scalar type such as ``np.uint8``, or a torch dtype.

    Returns:
        The type name in plain text.

    Raises:
        ValueError: When the dtype is not one of the six supported ones.
    """
    if isinstance(dt, type) and issubclass(dt, np.generic):
        dt = np.dtype(dt)  # a NumPy scalar type such as np.uint8
    for type_ in SUPPORTED_DTYPES:
        if type_ == dt:
            return cast(DTypeStr, dt.__str__().split(".")[-1])
    raise ValueError("Unsupported data type")


def str_2_np_dtype(dt_name: DTypeStr) -> np.dtype:
    """Convert a dtype name such as ``"float32"`` to the NumPy dtype. The reverse of ``dtype_2_str``.

    Args:
        dt_name: Type name in plain text.

    Returns:
        The NumPy dtype.

    Raises:
        ValueError: When the name is not one of the six supported ones.
    """

    if dt_name in SUPPORTED_DTYPES_NAMES:
        return np.__dict__[dt_name]

    raise ValueError("Unsupported data type")


# A dimension of this size is flexible: any size is accepted there (the batch axis, the height of an image, the number
# of detections). It is -1 in the files and in Triton configs, so configs written with -1 keep working.
FLEX = -1


def shape_fits(declared: Sequence[int], shape: Sequence[int]) -> bool:
    """Tell whether a shape fits a declared one: the same number of dimensions and equal sizes except at ``FLEX``.

    Used by ``TensorConfig.require_item_shape`` for the inputs of an ensemble, and by ``TritonModel`` for the inputs
    of a model on a server (its declared shapes come from the server's model metadata).

    Args:
        declared: The declared shape; ``FLEX`` (-1) accepts any size in its dimension.
        shape: The shape of an array or tensor.

    Returns:
        True when the shape fits.
    """
    return len(shape) == len(declared) and all(
        want == FLEX or want == got for want, got in zip(declared, shape)
    )


@dataclass
class TensorConfig:
    """Declaration of one input or output tensor of a stage.

    A stage lists its inputs and outputs as ``TensorConfig`` objects. They decide the tensor names in the
    exported file and in the Triton ``config.pbtxt``, and the arrays of a call are checked against them.

    Attributes:
        name: Tensor name. It must be a non-empty string; for an ONNX file it must equal the name in the file.
        shape: Tensor shape. ``FLEX`` (-1) in a position means any size there. A list is converted to a tuple.
        dtype: Element type, as a name (``"float32"``) or as a NumPy or torch dtype, which is converted to the name.
    """

    name: str
    shape: tuple[int, ...]
    dtype: DTypeStr | np.dtype

    def __post_init__(self) -> None:
        """Convert the dtype to its name and the shape to a tuple, and refuse a declaration that cannot be one.

        Raises:
            ValueError: Naming the field: the name is not a non-empty string, the shape is not a list or tuple
                of integers that are zero or more or ``FLEX``, or the dtype is not one of the supported ones.
        """
        if not isinstance(self.dtype, str):
            self.dtype = dtype_2_str(self.dtype)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(
                f"tensor name must be a non-empty string, got {self.name!r}"
            )
        if not isinstance(self.shape, (list, tuple)) or not all(
            isinstance(dim, int)
            and not isinstance(dim, bool)
            and (dim >= 0 or dim == FLEX)
            for dim in self.shape
        ):
            raise ValueError(
                f"shape of tensor {self.name!r} must be a list of integers that are 0 or more, or {FLEX} "
                f"for any size, got {self.shape!r}"
            )
        self.shape = tuple(self.shape)
        if self.dtype not in SUPPORTED_DTYPES_NAMES:
            raise ValueError(
                f"dtype of tensor {self.name!r} must be one of {list(SUPPORTED_DTYPES_NAMES)}, got {self.dtype!r}"
            )

    def _validate(self, tensor: np.ndarray) -> None:
        """Check that an array has the dtype and the shape of this declaration.

        Called by ``validate`` once for each tensor of a call.

        Args:
            tensor: Array to check.

        Raises:
            ValueError: When the dtype differs, or the number of dimensions or a fixed dimension differs.
        """
        actual_dtype = dtype_2_str(tensor.dtype)
        if actual_dtype != self.dtype:
            raise ValueError(
                f"Mismatch in tensors dtype, got: {actual_dtype}, expected: {self.dtype}"
            )
        for expected, got in zip_longest(self.shape, tensor.shape, fillvalue=None):
            # NOTE if dims will be none it will fail for loop in validate
            if not (expected is not None and got is not None):
                raise ValueError(
                    "Mismatch in tensor dimensions, "
                    f"got: {tensor.shape}, expected: {self.shape}"
                )
            if expected == FLEX:
                continue
            if expected != got:
                raise ValueError(
                    "Mismatch in tensor dimensions, "
                    f"got: {tensor.shape}, expected: {self.shape}"
                )

    def require_dtype(self, array: Any) -> None:
        """Refuse a NumPy array whose dtype is not the dtype of this tensor; other kinds of values are not checked.

        Called by ``ModelEnsemble`` on every input before the call is run, so a wrong dtype fails with a message
        that names the input instead of a conversion error deep in a backend.

        Args:
            array: A value given for this tensor.

        Raises:
            ValueError: When the array has another dtype; the message names the tensor and both dtypes.
        """
        if isinstance(array, np.ndarray) and array.dtype != np.dtype(self.dtype):
            raise ValueError(
                f"input {self.name!r} must be {self.dtype}, got {array.dtype}"
            )

    def require_item_shape(self, item_shape: tuple[int, ...], batched: bool) -> None:
        """Refuse a shape that does not fit the declared one.

        A shape does not fit when it has another number of dimensions, or another size in a dimension that is
        declared fixed. ``FLEX`` accepts any size.

        Args:
            item_shape: The shape of one item, without a batch axis.
            batched: Whether the stage of this tensor takes a batch; its declared shape then starts with the batch
                axis, which an item does not have.

        Raises:
            ValueError: Naming the tensor, the declared shape and the shape given.
        """
        declared = self.shape[1:] if batched else self.shape
        if not shape_fits(declared, item_shape):
            raise ValueError(
                f"input {self.name!r} must have shape {declared} ({FLEX} is any size), got {tuple(item_shape)}"
            )

    @staticmethod
    def serialize(*tconfigs: TensorConfig) -> Dict:
        """Turn tensor declarations into the dictionary that ``config.json`` holds.

        Args:
            *tconfigs: The declarations of the inputs (or of the outputs) of a stage.

        Returns:
            A dictionary from tensor name to its fields (``name``, ``shape``, ``dtype``).
        """
        return {t.name: asdict(t) for t in tconfigs}

    @staticmethod
    def deserialize(serialized_tconfigs: dict) -> tuple[TensorConfig, ...]:
        """Rebuild tensor declarations from the dictionary made by ``serialize``.

        Args:
            serialized_tconfigs: Dictionary from tensor name to the fields of a ``TensorConfig``.

        Returns:
            The declarations, in the order of the dictionary.

        Raises:
            ValueError: When a field of an entry is not valid (see ``__post_init__``).
            TypeError: When an entry lacks a field or has an unknown one.
        """
        deserialized = [TensorConfig(**v) for k, v in serialized_tconfigs.items()]
        return tuple(deserialized)

    @staticmethod
    def validate(expected: tuple[TensorConfig, ...], got: ArraysType) -> None:
        """Check that the arrays of a call match the declarations, one array for each declaration.

        Used on the sample input and on the outputs of a stage when it is saved, so that a declaration that does
        not describe the model is found at export time.

        Args:
            expected: The declarations, as a tuple.
            got: The arrays, in the order of the declarations.

        Raises:
            ValueError: When ``expected`` is not a tuple, the counts differ, or an array does not match its
                declaration.
        """
        if not isinstance(expected, tuple):
            raise ValueError("TensorConfig must be specified as a tuple")
        if len(got) != len(expected):
            raise ValueError(
                "Mismatch in IO arrays number, "
                f"expected: {expected}, got: {[g.shape for g in got]}"
            )
        for e, g in zip(expected, got):
            e._validate(g)
