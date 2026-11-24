"""Tests of ``NamedOutputs`` and ``pack_outputs``: the result type of a call with several outputs.

Callers unpack results by position and must keep working; new code reads them by output name. A mistake here
would silently hand a caller the wrong output, so the tests use outputs that all differ.
"""

import copy
import pickle

import numpy as np
import pytest

from deepbriq_inference_model import NamedOutputs
from deepbriq_inference_model.models.named_outputs import pack_outputs

OUTPUTS = ([np.array([1.0])], [np.array([2.0, 2.0])], [np.array([3.0, 3.0, 3.0])])
NAMES = ("boxes", "scores", "labels")


def _named() -> NamedOutputs:
    """Build a ``NamedOutputs`` of three outputs with different shapes, so that a swapped pair is noticed.

    Returns:
        The result with the names ``boxes``, ``scores`` and ``labels``.
    """
    return NamedOutputs(OUTPUTS, NAMES)


def test_it_unpacks_and_indexes_by_position_like_a_tuple() -> None:
    """Existing callers write ``boxes, scores, labels = model(x)`` and ``model(x)[1]``; both must give the same as a tuple."""
    boxes, scores, labels = _named()

    assert boxes is OUTPUTS[0] and scores is OUTPUTS[1] and labels is OUTPUTS[2]
    assert _named()[1] is OUTPUTS[1]
    assert _named()[-1] is OUTPUTS[2]
    assert _named()[1:] == OUTPUTS[1:]
    assert len(_named()) == 3
    assert isinstance(_named(), tuple)


def test_a_name_gives_the_output_of_that_name() -> None:
    """Reading by name returns the output at the position of that name, for every name."""
    result = _named()

    for position, name in enumerate(NAMES):
        assert result[name] is OUTPUTS[position]
    assert result.names == NAMES


def test_an_unknown_name_is_an_error_that_lists_the_names() -> None:
    """A misspelt name raises ``KeyError`` and the message tells which names exist."""
    with pytest.raises(KeyError, match="'box'.*boxes.*scores.*labels"):
        _named()["box"]


@pytest.mark.parametrize(
    "names, message",
    [
        (("a", "b"), "3 outputs for 2 names"),
        (("a", "b", "a"), "not distinct"),
    ],
)
def test_names_must_fit_the_outputs(names: tuple[str, ...], message: str) -> None:
    """Fewer or more names than outputs, or a repeated name, would make reading by name ambiguous: refused.

    Args:
        names: Names that do not fit the outputs.
        message: Part of the expected error message.
    """
    with pytest.raises(ValueError, match=message):
        NamedOutputs(OUTPUTS, names)


@pytest.mark.parametrize(
    "duplicate", [copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))]
)
def test_copies_keep_the_names(duplicate) -> None:
    """Copying or pickling (for example to send a result to another process) keeps the names.

    Args:
        duplicate: A function that copies or pickles its argument.
    """
    result = duplicate(NamedOutputs(([1], [2]), ("a", "b")))

    assert result["b"] == [2]
    assert result.names == ("a", "b")


def test_a_single_output_stays_a_plain_list() -> None:
    """One output is returned as its list, as before: callers write ``outputs = model(x)`` and index the items."""
    only = [np.zeros(2)]

    assert pack_outputs([only], ["y"]) is only


def test_several_outputs_are_packed_with_their_names() -> None:
    """Two or more outputs become a ``NamedOutputs`` carrying the names in the same order."""
    result = pack_outputs(list(OUTPUTS), NAMES)

    assert isinstance(result, NamedOutputs)
    assert result["scores"] is OUTPUTS[1]
