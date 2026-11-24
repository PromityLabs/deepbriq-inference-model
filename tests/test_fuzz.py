"""Property tests with generated inputs for the parts of the package that read, parse or compute with untrusted values.

Each test states a rule that must hold for every input of its kind, and Hypothesis looks for an input that breaks it
(and shrinks it to a small one). The targets are the configuration of a stage, the declaration of a tensor, the layout
of inputs in shared memory, the bookkeeping of the shared-memory cache and the result type with names. The number of
examples comes from the profile in the environment variable ``HYPOTHESIS_PROFILE``: ``ci`` (200 per test, the
default) or ``nightly`` (20000).
"""

import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from hypothesis import HealthCheck, given, settings, strategies as st
from torch import nn

from deepbriq_inference_model import FLEX, NamedOutputs, TensorConfig
from deepbriq_inference_model.model_config import ModelConfig
from deepbriq_inference_model.models.shared_memory_allocator import (
    SHARED_MEMORY_ALIGNMENT_BYTES,
    SharedMemoryAllocator,
    aligned_layout,
)

settings.register_profile(
    "ci", max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile(
    "nightly",
    max_examples=20000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


# --- the configuration of a stage -----------------------------------------------------------------------------

JSON_VALUES = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False)
    | st.text(max_size=12),
    lambda inner: st.lists(inner, max_size=4)
    | st.dictionaries(st.text(max_size=8), inner, max_size=4),
    max_leaves=12,
)
TENSOR_ENTRIES = st.dictionaries(
    st.text(min_size=1, max_size=6),
    st.fixed_dictionaries(
        {"name": JSON_VALUES, "shape": JSON_VALUES, "dtype": JSON_VALUES}
    ),
    max_size=3,
)
FILE_NAMES = st.sampled_from(
    ["model.pt", "../model.pt", "/etc/hostname", "sub/../model.pt", ""]
) | st.text(max_size=10)


@pytest.fixture(scope="module")
def model_directory() -> Iterator[Path]:
    """Give a directory with one real TorchScript file ``model.pt``, so that a stage entry that names it can load.

    Yields:
        The directory, removed after the test.
    """
    with tempfile.TemporaryDirectory(prefix="fuzz-model-") as directory:
        torch.jit.script(nn.Identity()).save(str(Path(directory) / "model.pt"))
        yield Path(directory)


@given(
    st.fixed_dictionaries(
        {
            "type": st.sampled_from(["TORCH"]) | st.text(max_size=6),
            "model": FILE_NAMES | JSON_VALUES,
            "inputs": TENSOR_ENTRIES | JSON_VALUES,
            "outputs": TENSOR_ENTRIES | JSON_VALUES,
            "batch": st.booleans() | JSON_VALUES,
        },
        optional={"sha256": JSON_VALUES},
    )
)
def test_a_stage_entry_is_loaded_or_refused_with_a_clear_error(
    model_directory: Path, entry: dict
) -> None:
    """Whatever a ``config.json`` stage entry holds, loading either works or raises ``ValueError`` or ``FileNotFoundError``.

    No other exception may escape (a ``KeyError`` or ``TypeError`` from a malformed field would be a poor message),
    and a stage that loads must use a file inside the model directory.

    Args:
        model_directory: A directory with a TorchScript file ``model.pt``.
        entry: A generated entry of ``config.json`` for a stage.
    """
    try:
        stage = ModelConfig._load(entry, str(model_directory), "cpu")
    except (ValueError, FileNotFoundError):
        return

    assert (
        Path(stage.model.model_path).resolve().is_relative_to(model_directory.resolve())
    )


# --- the declaration of a tensor --------------------------------------------------------------------------------

DECLARED_DIMS = st.one_of(st.just(FLEX), st.integers(0, 6))


@given(
    st.one_of(JSON_VALUES, st.just("x")),
    JSON_VALUES,
    st.one_of(JSON_VALUES, st.sampled_from(["float32", "uint8", "object", "bool"])),
)
def test_a_tensor_declaration_is_made_or_refused_with_a_value_error(
    name: object, shape: object, dtype: object
) -> None:
    """Any name, shape and dtype give a valid ``TensorConfig`` or a ``ValueError``; a valid one has a tuple shape of sizes.

    Args:
        name: A generated tensor name.
        shape: A generated shape.
        dtype: A generated dtype.
    """
    try:
        tensor = TensorConfig(name, shape, dtype)  # type: ignore[arg-type]
    except ValueError:
        return

    assert isinstance(tensor.name, str) and tensor.name
    assert isinstance(tensor.shape, tuple)
    assert all(
        isinstance(dim, int) and (dim >= 0 or dim == FLEX) for dim in tensor.shape
    )


@given(
    st.lists(DECLARED_DIMS, max_size=5),
    st.lists(st.integers(0, 6), max_size=5),
    st.booleans(),
)
def test_an_item_shape_fits_exactly_when_rank_and_fixed_sizes_agree(
    declared: list, item_shape: list, batched: bool
) -> None:
    """``require_item_shape`` accepts an item exactly when it has the declared rank and every fixed size equal.

    For a batched stage the first declared dimension is the batch axis, which an item does not have. The expected
    answer is computed here in a different way from the code under test: by comparing the lists dimension by dimension.

    Args:
        declared: A generated declared shape.
        item_shape: A generated shape of one item.
        batched: Whether the stage takes a batch.
    """
    if batched and not declared:
        return  # a batched stage needs at least the batch axis
    tensor = TensorConfig("x", tuple(declared), "float32")
    wanted = declared[1:] if batched else declared
    fits = len(wanted) == len(item_shape) and all(
        w in (FLEX, g) for w, g in zip(wanted, item_shape)
    )

    if fits:
        tensor.require_item_shape(tuple(item_shape), batched)
    else:
        with pytest.raises(ValueError):
            tensor.require_item_shape(tuple(item_shape), batched)


# --- the layout of inputs in shared memory ------------------------------------------------------------------------


@given(st.lists(st.integers(0, 2**40), max_size=20))
def test_inputs_are_placed_aligned_in_order_and_without_overlap(sizes: list) -> None:
    """Every offset is a multiple of the alignment, inputs do not overlap, and the padding is below one alignment each.

    The total is at least the sum of the sizes and less than the sum plus one alignment per input, whatever the sizes
    (including sizes of 2**40 bytes: Python integers do not overflow, and this keeps it so).

    Args:
        sizes: Generated sizes of the inputs in bytes.
    """
    alignment = SHARED_MEMORY_ALIGNMENT_BYTES

    offsets, total = aligned_layout(sizes)

    assert len(offsets) == len(sizes)
    assert all(offset % alignment == 0 for offset in offsets) and total % alignment == 0
    for position in range(len(sizes) - 1):
        assert offsets[position] + sizes[position] <= offsets[position + 1]
    assert sum(sizes) <= total < sum(sizes) + alignment * max(len(sizes), 1)


# --- the shared-memory cache ---------------------------------------------------------------------------------------


class _BookkeepingAllocator(SharedMemoryAllocator):
    """An allocator without backend memory: only the cache's own bookkeeping runs."""

    def _create_buffer(self, size_bytes, key):
        """Return a placeholder buffer: only the bookkeeping of the cache is tested.

        Args:
            size_bytes: Size in bytes.
            key: The device key (not used).
        """
        return object()

    def _destroy_buffer(self, handle):
        """Do nothing: there is no real buffer to destroy.

        Args:
            handle: The handle of a buffer that ``_create_buffer`` returned.
        """
        pass

    def _write_buffer(self, handle, offset_bytes, values):
        """Do nothing: no data is stored.

        Args:
            handle: The handle of a buffer that ``_create_buffer`` returned.
            offset_bytes: Offset in bytes.
            values: The values (not stored).
        """
        pass


OPERATIONS = st.lists(
    st.one_of(
        st.tuples(st.just("acquire"), st.integers(1, 10).map(lambda units: units * 16)),
        st.tuples(st.just("release"), st.integers(0, 50)),
    ),
    max_size=60,
)


@given(OPERATIONS, st.integers(1, 6).map(lambda units: units * 64))
def test_the_cache_never_hands_out_overlapping_ranges_or_exceeds_its_limit(
    operations: list, maximum: int
) -> None:
    """After any sequence of acquires and releases no two live ranges overlap, the cache stays within its maximum, and
    giving everything back leaves every page free.

    An acquire that cannot be served (the cache is full, or the size can never fit) is skipped; it must fail with
    ``TimeoutError`` or ``ValueError`` at once, not wait.

    Args:
        operations: A generated list of acquire and release operations.
        maximum: Generated size limit of the cache in bytes.
    """
    allocator = _BookkeepingAllocator(64, maximum)
    live: list = []

    for operation, value in operations:
        if operation == "acquire":
            try:
                live.append(allocator.acquire(value, timeout_seconds=0.0))
            except (TimeoutError, ValueError):
                continue
        elif live:
            allocator.release(live.pop(value % len(live)))
        for first in range(len(live)):
            for second in range(first + 1, len(live)):
                one, other = live[first], live[second]
                if one._buffer is other._buffer:
                    assert (
                        one.offset_bytes + one.size_bytes <= other.offset_bytes
                        or other.offset_bytes + other.size_bytes <= one.offset_bytes
                    )
        assert allocator._allocated_size_bytes <= maximum

    for allocation in live:
        allocator.release(allocation)
    assert not any(allocator._buffer_is_in_use(buffer) for buffer in allocator._buffers)


# --- results with names ---------------------------------------------------------------------------------------------


@given(st.lists(st.text(max_size=5), max_size=6))
def test_named_outputs_agree_by_position_and_by_name_and_refuse_repeated_names(
    names: list,
) -> None:
    """With distinct names every output is found at its position and by its name; a repeated name is refused.

    Args:
        names: Generated output names, which may repeat.
    """
    outputs = [[index] for index in range(len(names))]

    if len(set(names)) != len(names):
        with pytest.raises(ValueError):
            NamedOutputs(outputs, names)
        return
    result = NamedOutputs(outputs, names)

    assert all(result[name] is result[position] for position, name in enumerate(names))
