"""Tests of TensorConfig, the description of one tensor (name, shape with -1 for dynamic sizes, dtype):
serialisation to and from dicts, and validation of arrays against it.
"""

from typing import Dict, Tuple

import numpy as np
import pytest
import torch

from deepbriq_inference_model.model_config import IOConfigType
from deepbriq_inference_model.tensor_config import (
    TensorConfig,
    dtype_2_str,
    str_2_np_dtype,
)
from deepbriq_inference_model.types import SUPPORTED_DTYPES_NAMES
from deepbriq_inference_model.types import ArraysType


@pytest.fixture
def deserialized_ref() -> Tuple[TensorConfig, TensorConfig]:
    """Fixture that creates sample tensor configs.

    Returns:
        Tuple[TensorConfig, TensorConfig]: Sample tensor configs.
    """
    return (
        TensorConfig(name="first", shape=(-1, -1, 3), dtype="uint8"),
        TensorConfig(name="second", shape=(33, 33, 3), dtype="float32"),
    )


@pytest.fixture
def serialized_ref() -> Dict[str, Dict]:
    """Fixture that creates sample serialized tensor config .
    Returns:
        Dict[str,Dict]: Sample serialized tensor configs.
    """
    return {
        "first": {"name": "first", "shape": (-1, -1, 3), "dtype": "uint8"},
        "second": {"name": "second", "shape": (33, 33, 3), "dtype": "float32"},
    }


def test_serialize(
    deserialized_ref: Tuple[TensorConfig, TensorConfig], serialized_ref: Dict[str, Dict]
) -> None:
    """Tests serialization.

    Args:
        deserialized_ref (Tuple[TensorConfig, TensorConfig]): Tensor config
        to be serialized.
        serialized_ref (Dict[str,Dict]): Reference serialized tensors.
    """

    serialized = TensorConfig.serialize(*deserialized_ref)
    assert serialized == serialized_ref


def test_deserialized(
    deserialized_ref: Tuple[TensorConfig, TensorConfig], serialized_ref: Dict[str, Dict]
) -> None:
    """Tests deserialization.

    Args:
        deserialized_ref (Tuple[TensorConfig, TensorConfig]): Reference
        deserialized tensors.
        serialized_ref (Dict[str,Dict]): Tensor config to be deserialized.
    """

    deserialized = TensorConfig.deserialize(serialized_ref)
    assert deserialized == deserialized_ref


@pytest.mark.parametrize(
    "tensor_config, sample_input",
    [
        (
            (TensorConfig("test_batched_fixed_size", (-1, 3, 200, 200), "float32"),),
            (np.ones((10, 3, 200, 200), dtype=np.float32),),
        ),
        (
            (TensorConfig("test_batched_imgs_any_size", (-1, 3, -1, -1), "uint8"),),
            (np.ones((4, 3, 123, 1412), dtype=np.uint8),),
        ),
        (
            (TensorConfig("test_exact_dims", (10, 90, 200, 6), "uint8"),),
            (np.ones((10, 90, 200, 6), dtype=np.uint8),),
        ),
        (
            (TensorConfig("test_single_val", (1,), "int32"),),
            (np.ones((1,), dtype=np.int32),),
        ),
        (
            (
                TensorConfig("double_input_1", (-1, 3, 200, 200), "float32"),
                TensorConfig("double_input_2", (5, 5), "int32"),
            ),
            (
                np.ones((10, 3, 200, 200), dtype=np.float32),
                np.ones((5, 5), dtype=np.int32),
            ),
        ),
    ],
)
def test_validation(tensor_config: IOConfigType, sample_input: ArraysType) -> None:
    """Tests TensorConfig validate method.

    Args:
        tensor_config (IOConfigType): Tensor config defining IO.
        sample_input (IOType): Value of IO tensor.
    """
    TensorConfig.validate(tensor_config, sample_input)


SINGLE_FAULTS = {
    "declarations_not_a_tuple": (
        TensorConfig("a", (-1, 3), "float32"),
        (np.ones((4, 3), dtype=np.float32),),
        "must be specified as a tuple",
    ),
    "too_few_tensors": (
        (TensorConfig("a", (-1, 3), "float32"), TensorConfig("b", (-1, 3), "float32")),
        (np.ones((4, 3), dtype=np.float32),),
        "Mismatch in IO arrays number",
    ),
    "too_many_tensors": (
        (TensorConfig("a", (-1, 3), "float32"),),
        (np.ones((4, 3), dtype=np.float32), np.ones((4, 3), dtype=np.float32)),
        "Mismatch in IO arrays number",
    ),
    "wrong_dtype": (
        (TensorConfig("a", (-1, 3), "float32"),),
        (np.ones((4, 3), dtype=np.int32),),
        "Mismatch in tensors dtype",
    ),
    "one_dimension_too_few": (
        (TensorConfig("a", (-1, 3, 200), "float32"),),
        (np.ones((4, 3), dtype=np.float32),),
        "Mismatch in tensor dimensions",
    ),
    "one_dimension_too_many": (
        (TensorConfig("a", (-1, 3), "float32"),),
        (np.ones((4, 3, 1), dtype=np.float32),),
        "Mismatch in tensor dimensions",
    ),
    "wrong_fixed_size": (
        (TensorConfig("a", (-1, 3), "float32"),),
        (np.ones((4, 4), dtype=np.float32),),
        "Mismatch in tensor dimensions",
    ),
}


@pytest.mark.parametrize("case", SINGLE_FAULTS)
def test_validate_refuses_each_fault_alone(case: str) -> None:
    """Each kind of mismatch is refused when it is the only fault, with the message that names it.

    With several faults in one call, the check for one kind could vanish unnoticed. Declarations that are not a
    tuple, a wrong number of dimensions, a wrong dtype, a wrong count and a wrong fixed size each get a case.

    Args:
        case: Arrays and the part of the message that the fault must give.
    """
    expected, got, message = SINGLE_FAULTS[case]

    with pytest.raises(ValueError, match=message):
        TensorConfig.validate(expected, got)


def test_numpy_scalar_dtype() -> None:
    """A numpy scalar type is accepted as dtype and stored as its name.

    These cases used to sit in the parametrisations above, where the TypeError broke the collection
    of the whole module.
    """
    assert TensorConfig("numpy_dtype", (-1, 3), np.uint8).dtype == "uint8"


@pytest.mark.parametrize(
    "unsupported_dtype",
    [np.dtype(bool), np.dtype(np.int8), np.dtype("U3"), torch.bool, torch.int8],
    ids=lambda dtype: str(dtype),
)
def test_unsupported_dtype_is_refused(unsupported_dtype: object) -> None:
    """Types outside the six supported ones (uint8, int32, int64, float16, float32, float64) are refused.

    bool, int8 and strings cannot be described, exported or sent to Triton. A clear error at this point
    keeps them from failing later inside a backend.

    Args:
        unsupported_dtype: A dtype that the package does not support.
    """
    with pytest.raises(ValueError, match="Unsupported data type"):
        dtype_2_str(unsupported_dtype)


@pytest.mark.parametrize(
    "dtype, array_dtype, accepted",
    [
        ("float32", np.float32, True),
        ("float32", np.float64, False),
        ("uint8", np.uint8, True),
        ("uint8", np.float32, False),
        ("int64", np.int32, False),
    ],
)
def test_require_dtype_compares_numpy_dtypes(
    dtype: str, array_dtype: type, accepted: bool
) -> None:
    """A NumPy array of another dtype is refused with a message that names the tensor and both dtypes.

    Args:
        dtype: The declared dtype.
        array_dtype: The dtype of the array given.
        accepted: Whether the array is accepted.
    """
    tensor = TensorConfig("IMAGE", (-1, 3), dtype)  # type: ignore[arg-type]
    array = np.zeros((2, 3), dtype=array_dtype)

    if accepted:
        tensor.require_dtype(array)
    else:
        with pytest.raises(
            ValueError,
            match=f"input 'IMAGE' must be {dtype}, got {np.dtype(array_dtype)}",
        ):
            tensor.require_dtype(array)


def test_numpy_dtype_from_its_name() -> None:
    """Every supported name gives its NumPy dtype and an unknown name is refused."""
    for name in SUPPORTED_DTYPES_NAMES:
        assert str_2_np_dtype(name) == np.dtype(name)
    with pytest.raises(ValueError, match="Unsupported data type"):
        str_2_np_dtype("complex64")
