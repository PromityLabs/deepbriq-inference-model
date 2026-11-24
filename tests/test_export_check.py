"""Tests of the comparison that decides whether an exported file computes what its module computes."""

import numpy as np
import pytest

from deepbriq_inference_model.export_check import (
    ATOL_FRACTION,
    RTOL,
    first_disagreement,
)

VALUES = np.array([[1.0, -2.0], [4.0, 8.0]], dtype=np.float32)


def test_equal_outputs_agree() -> None:
    """Check that identical outputs, and outputs that differ only by float rounding, agree.

    If this failed, every export would be refused because of harmless rounding.
    """
    rounding = VALUES * (1 + 1e-6)

    assert first_disagreement((VALUES,), (VALUES.copy(),)) is None
    assert first_disagreement((VALUES,), (rounding,)) is None


def test_a_difference_beyond_the_tolerance_is_named() -> None:
    """A change of one value by 1 % of the largest value (ten times the tolerance) is found and located."""
    changed = VALUES.copy()
    changed[1, 1] += 10 * ATOL_FRACTION * float(np.abs(VALUES).max())

    message = first_disagreement((VALUES, VALUES), (VALUES, changed))

    assert message is not None and message.startswith("output 1 differs")


def test_a_difference_within_the_tolerance_agrees() -> None:
    """A change of half the tolerance does not count: the bounds are set before looking at any export."""
    changed = VALUES.copy()
    changed[0, 0] += 0.5 * (RTOL * abs(VALUES[0, 0]) + ATOL_FRACTION * 8.0)

    assert first_disagreement((VALUES,), (changed,)) is None


def test_an_all_zero_output_must_stay_zero() -> None:
    """With no scale to be relative to, any value other than zero is a difference."""
    zeros = np.zeros(3, dtype=np.float32)

    assert first_disagreement((zeros,), (zeros.copy(),)) is None
    assert first_disagreement((zeros,), (zeros + 1e-9,)) is not None


@pytest.mark.parametrize(
    "got, expected_text",
    [
        ((VALUES, VALUES), "2 outputs, the model gives 1"),
        ((VALUES[:1],), "shape (1, 2), the model gives (2, 2)"),
    ],
    ids=["count", "shape"],
)
def test_other_count_or_shape_is_named(
    got: tuple[np.ndarray, ...], expected_text: str
) -> None:
    """A different number of outputs or a different shape is reported before any value is compared.

    Args:
        got: The outputs to compare.
        expected_text: Part of the expected message.
    """
    message = first_disagreement((VALUES,), got)

    assert message is not None and expected_text in message


def test_integer_outputs_must_be_equal() -> None:
    """Integers (class ids) are compared exactly: a tolerance on them could hide a wrong class."""
    classes = np.array([3, 1, 2], dtype=np.int64)

    assert first_disagreement((classes,), (classes.copy(),)) is None
    assert first_disagreement((classes,), (classes + [0, 0, 1],)) is not None


@pytest.mark.parametrize(
    "got",
    [
        np.array([1.0, np.nan, 3.0], np.float32),
        np.array([np.nan, np.nan, np.nan], np.float32),
        np.array([1.0, np.inf, 3.0], np.float32),
    ],
    ids=["one NaN", "all NaN", "an infinity"],
)
def test_a_file_that_gives_non_finite_numbers_where_the_model_does_not_is_refused(
    got,
) -> None:
    """NaN and infinity compare false with everything, so without a rule of their own they would pass any check.

    Args:
        got: The outputs to compare.
    """
    expected = np.array([1.0, 2.0, 3.0], np.float32)

    assert first_disagreement((expected,), (got,)) is not None


def test_non_finite_numbers_where_the_model_has_them_agree() -> None:
    """A model that gives NaN or an infinity at a place is matched by a file that gives it there, and only there."""
    expected = np.array([1.0, np.nan, np.inf, 4.0], np.float32)

    assert first_disagreement((expected,), (expected.copy(),)) is None
    assert (
        first_disagreement(
            (expected,), (np.array([1.0, 2.0, np.inf, 4.0], np.float32),)
        )
        is not None
    )


def test_another_dtype_of_an_output_is_named() -> None:
    """float16 for float32 passes a value comparison by rounding; the dtype itself is compared too."""
    message = first_disagreement((VALUES,), (VALUES.astype(np.float16),))

    assert message is not None and "dtype float16" in message
