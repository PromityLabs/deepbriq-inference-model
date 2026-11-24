"""Tests of how the local chain checks its inputs: what it accepts and the message for each wrong call.

The chain stacks the items of a list into a batch, takes an array as it is, and refuses calls whose inputs disagree
about the number of items. Backend models are plain functions here, so no export or runtime is involved.
"""

import numpy as np
import pytest

from deepbriq_inference_model.models.infer_model import InferenceModel, debatch_all


def test_debatch_returns_one_list_per_array() -> None:
    """Arrays with the same first axis are split into the items they hold, array by array."""
    first, second = np.arange(6).reshape(3, 2), np.arange(3)

    split = debatch_all(first, second)

    assert [len(items) for items in split] == [3, 3]
    np.testing.assert_array_equal(split[0][2], first[2])
    assert split[1][1] == 1


@pytest.mark.parametrize(
    "arrays, message",
    [
        ((), "Empty input arrays"),
        ((np.zeros((3, 2)), np.zeros((2, 2))), "same batch size"),
        ((np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((2, 2))), "same batch size"),
    ],
    ids=["none", "two different", "last one different"],
)
def test_debatch_refuses_what_cannot_be_split_alike(arrays, message) -> None:
    """No arrays, or arrays that disagree about the number of items, are refused.

    Args:
        arrays: The arrays to split.
        message: Part of the expected error message.
    """
    with pytest.raises(ValueError, match=message):
        debatch_all(*arrays)


@pytest.mark.parametrize(
    "inputs, message",
    [
        ((), "Empty input"),
        (((1, 2),), "either the lists or the numpy arrays"),
        (([np.zeros(2)], np.zeros(2), (1,)), "either the lists or the numpy arrays"),
        (([np.zeros(2)] * 3, [np.zeros(2)] * 2), "same length"),
        (([np.zeros(2)] * 3, [np.zeros(2)] * 3, [np.zeros(2)] * 2), "same length"),
    ],
    ids=[
        "none",
        "tuple",
        "tuple among others",
        "lists of other length",
        "last list shorter",
    ],
)
def test_inputs_of_a_call_must_be_lists_or_arrays_of_one_length(
    inputs, message
) -> None:
    """Inputs of another kind, or lists that disagree about the number of items, are refused by name of the fault.

    Args:
        inputs: The arguments of the call.
        message: Part of the expected error message.
    """
    with pytest.raises(ValueError, match=message):
        InferenceModel._validate(*inputs, batch=True)


def test_batched_arrays_must_agree_about_the_number_of_items() -> None:
    """Two batch arrays with another first axis do not describe the same items."""
    with pytest.raises(ValueError, match="Mismatch in batched input shapes"):
        InferenceModel._validate(np.zeros((3, 2)), np.zeros((4, 2)), batch=True)


def test_a_list_is_stacked_for_a_batched_stage_and_run_item_by_item_for_an_unbatched_one() -> (
    None
):
    """Items of a list become one batch for a batched stage; an unbatched stage sees each item alone."""
    seen = []

    def batched(values):
        """Remember the shape of what arrives and double it.

        Args:
            values: The data that reaches the stage.

        Returns:
            Twice the values.
        """
        seen.append(("batched", values.shape))
        return values * 2

    def single(values):
        """Remember the shape of what arrives and add one.

        Args:
            values: The data that reaches the stage.

        Returns:
            The values plus one.
        """
        seen.append(("single", values.shape))
        return values + 1

    items = [np.full(2, 1.0), np.full(2, 2.0), np.full(2, 3.0)]

    got = InferenceModel(batched, True, single, False, single, False)(items)

    assert [np.asarray(item).tolist() for item in got] == [
        [5.0, 5.0],
        [7.0, 7.0],
        [9.0, 9.0],
    ]
    assert seen.count(("batched", (3, 2))) == 1
    assert seen.count(("single", (2,))) == 6
