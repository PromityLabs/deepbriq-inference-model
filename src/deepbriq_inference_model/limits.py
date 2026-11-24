"""Limits on the size of one call, checked before any data is copied.

A call that carries external data has no natural bound: one request can hold a million items or a tensor of many
gigabytes, and the package copies the data at least once (stacking, dtype conversion, shared memory). The caller
(for example an application that calls the package) sets the bounds it can afford; ``TritonModel`` and ``ModelEnsemble`` check them first.
"""


def check_positive_limit(name: str, value: int | None) -> None:
    """Refuse a limit that is neither None (no limit) nor a positive integer.

    Args:
        name: Name of the constructor parameter, used in the message.
        value: The limit.

    Raises:
        ValueError: When the value is not None and not an integer above zero (``True`` is refused too).
    """
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer or None, got {value!r}")


def check_call_limits(
    item_count: int,
    total_bytes: int,
    max_items_per_call: int | None,
    max_bytes_per_call: int | None,
) -> None:
    """Refuse a call with more items or more bytes than the caller allows.

    Args:
        item_count: Number of items of the call.
        total_bytes: Size of all input data of the call in bytes.
        max_items_per_call: Largest number of items, or None for no limit.
        max_bytes_per_call: Largest size of the input data in bytes, or None for no limit.

    Raises:
        ValueError: Naming the parameter that is exceeded and both numbers.
    """
    if max_items_per_call is not None and item_count > max_items_per_call:
        raise ValueError(
            f"the call has {item_count} items, more than max_items_per_call={max_items_per_call}"
        )
    if max_bytes_per_call is not None and total_bytes > max_bytes_per_call:
        raise ValueError(
            f"the call carries {total_bytes} bytes, more than max_bytes_per_call={max_bytes_per_call}"
        )
