"""Checks of the catalogue's test data: can the matrix tests detect a wrong result at all?

The matrix compares each exported model against the module outputs within a tolerance. That comparison proves
something only when a wrong result falls outside the tolerance. Two kinds of wrong results matter most:

- items mixed up (the output of one item returned for another), e.g. by a batching or ordering bug;
- inputs read in the wrong layout (flipped axes, channel order), e.g. by a conversion bug.

These tests run the modules only (CPU, no export, no assets) and fail when the catalogue data are
too weak to expose either error by a clear margin.
"""

from typing import List

import numpy as np
import pytest

from tests.matrix.artefacts import EXPORT_MODES, tolerance
from tests.matrix.catalogue import (
    Entry,
    Item,
    build_catalogue,
    build_modules,
    module_outputs,
)

CATALOGUE = build_catalogue()
DEVICES = ("cpu", "cuda")
# A wrong result must exceed the widest tolerance by this factor, so that it fails clearly, not by luck.
SEPARATION_FACTOR = 5.0


def widest_allowance(entry: Entry, reference: np.ndarray) -> float:
    """Find the largest deviation any matrix cell of the entry accepts for one output.

    Args:
        entry: Catalogue entry; decides whether the quantized mode applies.
        reference: Module output of one item.

    Returns:
        ``atol + rtol * max|reference|`` of the loosest tolerance over export modes and devices.
    """
    modes = [
        mode for mode in EXPORT_MODES if mode != "onnx_quantized" or entry.quantized
    ]
    allowances = []
    for mode in modes:
        for device in DEVICES:
            limits = tolerance({"mode": mode}, reference, device)
            allowances.append(
                limits["atol"] + limits["rtol"] * float(np.abs(reference).max())
            )
    return max(allowances)


def separation(entry: Entry, got: Item, reference: Item) -> List[float]:
    """Measure how clearly ``got`` differs from ``reference``, per output, in units of the widest allowance.

    Args:
        entry: Catalogue entry.
        got: Outputs of some other input.
        reference: Outputs of the item.

    Returns:
        Ratio of deviation to allowance for each output; infinite when an integer output differs,
        because integer outputs are compared exactly, and when the shapes differ, because shapes are too.
    """
    ratios = []
    for value, expected in zip(got, reference):
        if value.shape != expected.shape:
            ratios.append(np.inf)
            continue
        deviation = float(np.abs(value.astype(np.float64) - expected).max())
        if np.issubdtype(expected.dtype, np.integer):
            ratios.append(np.inf if deviation > 0 else 0.0)
        else:
            ratios.append(deviation / widest_allowance(entry, expected))
    return ratios


def outputs_of(entry: Entry, items: List[Item]) -> List[Item]:
    """Run the entry's seeded modules directly on items.

    Args:
        entry: Catalogue entry.
        items: Inputs to run.

    Returns:
        The module outputs, one tuple per item.
    """
    modules = build_modules(entry)
    return [module_outputs(entry, modules, item) for item in items]


@pytest.mark.parametrize("name", CATALOGUE)
def test_items_distinguishable(name: str) -> None:
    """Every output tells every two test items apart, so a mix-up of items fails the comparison.

    Each output must do so on its own: an output equal for all items (e.g. the same class) proves nothing.

    Args:
        name: Catalogue entry.
    """
    entry = CATALOGUE[name]
    outputs = outputs_of(entry, entry.items)
    for first in range(len(outputs)):
        for second in range(first + 1, len(outputs)):
            ratio = min(separation(entry, outputs[second], outputs[first]))
            assert (
                ratio >= SEPARATION_FACTOR
            ), f"items {first} and {second} differ by only {ratio:.2f} tolerances"


@pytest.mark.parametrize("name", CATALOGUE)
def test_layout_matters(name: str) -> None:
    """Reversing the last axis of every input changes the outputs clearly.

    The last axis is the width of a CHW image, the channels of an HWC image and the features of a vector,
    so this catches an export or conversion that reads the input in the wrong order.

    Args:
        name: Catalogue entry.
    """
    entry = CATALOGUE[name]
    flipped = [
        tuple(np.flip(array, -1).copy() for array in item) for item in entry.items
    ]
    for index, (original, reversed_) in enumerate(
        zip(outputs_of(entry, entry.items), outputs_of(entry, flipped))
    ):
        ratio = max(separation(entry, reversed_, original))
        assert (
            ratio >= SEPARATION_FACTOR
        ), f"item {index}: flipped input differs by only {ratio:.2f} tolerances"


@pytest.mark.parametrize(
    "name",
    [
        name
        for name, entry in CATALOGUE.items()
        if any(
            -1 in output.shape[1 if stage.batch else 0 :]
            for stage in [list(entry.stages().values())[-1]]
            for output in stage.outputs
        )
    ],
)
def test_output_lengths_vary(name: str) -> None:
    """An entry whose last stage has an output of data-dependent length gives items of different lengths.

    Otherwise the matrix would not check that the package keeps outputs of different lengths apart, as a
    detector's boxes are.

    Args:
        name: Catalogue entry with a dynamic output dimension besides the batch.
    """
    entry = CATALOGUE[name]
    shapes = {
        tuple(output.shape for output in item)
        for item in outputs_of(entry, entry.items)
    }
    assert len(shapes) > 1, f"all items give outputs of shapes {shapes}"


def test_float64_tolerance_sees_rounding_to_float32() -> None:
    """The float64 outputs differ from their float32-rounded copies by more than the float64 tolerance.

    The entry exists to test float64 handling. If the values were exactly representable in float32, or the
    tolerance were as loose as float32's, a pipeline that quietly rounds float64 data to float32 would pass.
    """
    entry = CATALOGUE["int32_float64"]
    outputs = outputs_of(entry, entry.items)
    checked = 0
    for item_outputs in outputs:
        for reference in item_outputs:
            if reference.dtype != np.float64:
                continue
            rounded = reference.astype(np.float32).astype(np.float64)
            allowed = tolerance({"mode": "onnx"}, reference, "cpu")
            limit = allowed["atol"] + allowed["rtol"] * float(np.abs(reference).max())
            deviation = float(np.abs(rounded - reference).max())
            assert (
                deviation >= SEPARATION_FACTOR * limit
            ), f"float32 rounding moves the output by only {deviation / limit:.2f} tolerances"
            checked += 1
    assert checked, "the entry has no float64 output"
