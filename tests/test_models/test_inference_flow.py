"""Tests of the batching flow of InferenceModel, with plain Python functions as backends.

No model files and no test assets are needed, so these run in the fast layer. They pin what the heavier tests
only see through real models: the items of a call come back in the order they went in, whether they are given as
a list or as one array, and stages with and without a batch dimension can follow each other.
"""

import numpy as np

from deepbriq_inference_model.models.infer_model import InferenceModel

# Three items that differ from each other by far more than any rounding, so that a swap or a repeat shows.
ITEMS = [np.full((2, 3), value, dtype=np.float32) for value in (1.0, 20.0, 300.0)]


def _add_one(item: np.ndarray) -> np.ndarray:
    """Add one: a stage without a batch dimension, which sees one item.

    Args:
        item: One item.

    Returns:
        The item plus one.
    """
    return item + 1


def _double(batch: np.ndarray) -> np.ndarray:
    """Double: a stage with a batch dimension, which sees all items of the call with the items on the first axis.

    Args:
        batch: The items.

    Returns:
        Twice the values.
    """
    return batch * 2


def _first_row(item: np.ndarray) -> np.ndarray:
    """Cut one item down to its first row: a stage without a batch dimension.

    Args:
        item: One item.

    Returns:
        The first row of the item.
    """
    return item[0]


def test_list_call_returns_the_items_in_order_through_all_three_stages() -> None:
    """A list call goes through unbatched preprocess, batched model and unbatched postprocess, items in order.

    The result for item i must be computed from item i: ((item + 1) * 2)[0]. Reversing or repeating the items
    of the batch, or mixing up the debatching, changes the values.
    """
    pipeline = InferenceModel(
        _model=_double,
        model_batch=True,
        _preprocess=_add_one,
        preprocess_batch=False,
        _postprocess=_first_row,
        postprocess_batch=False,
    )

    results = pipeline(ITEMS)

    assert len(results) == len(ITEMS)
    for item, result in zip(ITEMS, results):
        np.testing.assert_array_equal(result, ((item + 1) * 2)[0])


def test_array_call_returns_the_items_in_order() -> None:
    """One array with the items on its first axis is a batch for a batched stage; the items come back in order."""
    pipeline = InferenceModel(_model=_double, model_batch=True)

    results = pipeline(np.stack(ITEMS))

    assert len(results) == len(ITEMS)
    for item, result in zip(ITEMS, results):
        np.testing.assert_array_equal(result, item * 2)


def test_model_without_batch_dimension_runs_item_by_item_in_order() -> None:
    """A model flagged ``batch=False`` sees one item at a time and its results are not split again.

    The call used to split the model's output by its first axis in every case, which crashed with an
    AttributeError for a model that already returns one result per item.
    """
    pipeline = InferenceModel(_model=_add_one, model_batch=False)

    results = pipeline(ITEMS)

    assert len(results) == len(ITEMS)
    for item, result in zip(ITEMS, results):
        np.testing.assert_array_equal(result, item + 1)


def test_chain_of_stages_without_batch_dimension_keeps_items_in_order() -> None:
    """Unbatched preprocess, model and postprocess pass each item through all three stages, in order."""
    pipeline = InferenceModel(
        _model=_double,
        model_batch=False,
        _preprocess=_add_one,
        preprocess_batch=False,
        _postprocess=_first_row,
        postprocess_batch=False,
    )

    results = pipeline(ITEMS)

    for item, result in zip(ITEMS, results):
        np.testing.assert_array_equal(result, ((item + 1) * 2)[0])


def test_neighbouring_batched_stages_hand_the_batch_over_without_splitting_it() -> None:
    """Three batched stages run once each and the second and third receive the very array that came before.

    The chain used to split the model's output into items and stack it again for a batched postprocess. Passing the
    array object itself shows that no conversion happens between stages of the same kind.
    """
    seen: list[np.ndarray] = []
    produced: list[np.ndarray] = []

    def stage(batch: np.ndarray) -> np.ndarray:
        """Remember what arrives and what leaves, and double it.

        Args:
            batch: The data that reaches the stage.

        Returns:
            Twice the values.
        """
        seen.append(batch)
        produced.append(batch * 2)
        return produced[-1]

    pipeline = InferenceModel(stage, True, stage, True, stage, True)

    pipeline(ITEMS)

    assert len(seen) == 3
    assert seen[0].shape == (3, 2, 3)
    assert seen[1] is produced[0] and seen[2] is produced[1]


def test_a_batched_last_stage_still_returns_one_entry_per_item() -> None:
    """Whatever the flags of the stages, the result is a list with one entry per item, in the order of the items.

    A batched postprocess after a batched model used to return the batch as one array. Both call forms (a list
    and one array) are checked.
    """
    pipeline = InferenceModel(_double, True, _double, True, _double, True)

    for call in (ITEMS, np.stack(ITEMS)):
        results = pipeline(call)

        assert isinstance(results, list) and len(results) == len(ITEMS)
        for item, result in zip(ITEMS, results):
            np.testing.assert_array_equal(result, item * 8)


def _recording_stages(shapes: list[tuple[str, tuple[int, ...]]]):
    """Make a batched stage that doubles and an unbatched stage that adds one; both record the shape they receive.

    Args:
        shapes: The list that the stages append ``(name, shape)`` to.

    Returns:
        The batched stage and the unbatched stage.
    """

    def batched(batch: np.ndarray) -> np.ndarray:
        """Remember the shape of the batch and double it.

        Args:
            batch: The data that reaches the stage.

        Returns:
            Twice the values.
        """
        shapes.append(("batched", batch.shape))
        return batch * 2

    def single(item: np.ndarray) -> np.ndarray:
        """Remember the shape of the item and add one.

        Args:
            item: The data that reaches the stage.

        Returns:
            The item plus one.
        """
        shapes.append(("single", item.shape))
        return item + 1

    return batched, single


def test_batched_stages_then_a_stage_without_batch_split_once_for_the_last_stage() -> (
    None
):
    """Preprocess and model batched, postprocess unbatched: the batch is split once, for the last stage only."""
    shapes: list[tuple[str, tuple[int, ...]]] = []
    batched, single = _recording_stages(shapes)

    results = InferenceModel(batched, True, batched, True, single, False)(ITEMS)

    assert shapes == [("batched", (3, 2, 3))] * 2 + [("single", (2, 3))] * 3
    for item, result in zip(ITEMS, results):
        np.testing.assert_array_equal(result, item * 4 + 1)


def test_an_unbatched_model_between_batched_stages_gets_single_items_and_the_next_stage_the_stacked_batch() -> (
    None
):
    """Preprocess batched, model unbatched, postprocess batched: items in the middle, a stacked batch at both ends."""
    shapes: list[tuple[str, tuple[int, ...]]] = []
    batched, single = _recording_stages(shapes)

    results = InferenceModel(single, False, batched, True, batched, True)(ITEMS)

    assert shapes == (
        [("batched", (3, 2, 3))] + [("single", (2, 3))] * 3 + [("batched", (3, 2, 3))]
    )
    for item, result in zip(ITEMS, results):
        np.testing.assert_array_equal(result, (item * 2 + 1) * 2)
