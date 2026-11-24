"""A cache of shared-memory pages that ``TritonModel`` uses to send input data to a Triton server.

Shared memory lets a client hand a request's data to a server on the same machine without copying it through the
network connection. Registering a page with the server is slow, so the cache registers pages once and hands out
byte ranges of them for each request. There are two kinds of page: system shared memory (files in ``/dev/shm``)
and CUDA shared memory (GPU memory).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import secrets
import time
from threading import Condition, Lock
from typing import Any
from collections.abc import Sequence

from tritonclient.utils import shared_memory as system_shared_memory

_CUDA_IMPORT_ERROR: RuntimeError | None = None
try:
    from tritonclient.utils import cuda_shared_memory
except RuntimeError as error:
    # tritonclient raises RuntimeError (not ImportError) when cuda-python is missing. Only CUDA shared memory
    # needs it, so a CPU-only install must still import this module; the CUDA allocator reports the problem.
    cuda_shared_memory = None
    _CUDA_IMPORT_ERROR = error

# Every input of a request starts at a multiple of this many bytes, and every request is padded to a multiple of
# it, so that the ranges the cache hands out start aligned too. A GPU kernel that reads a value from an address
# that is not a multiple of its size fails with "misaligned address" (CUDA error 716) and leaves the server's
# CUDA context unusable. 8 bytes is the widest Triton numeric type (INT64, FP64); 16 also covers vector loads.
SHARED_MEMORY_ALIGNMENT_BYTES = 16


def aligned_layout(sizes_bytes: Sequence[int]) -> tuple[list[int], int]:
    """Place several inputs one after another, each starting at a multiple of the alignment.

    Every size is padded up to the alignment, so the range ends aligned as well. ``TritonModel`` calls this to
    compute how much shared memory one request needs.

    Args:
        sizes_bytes: Size of each input in bytes.

    Returns:
        The offset of each input from the start of the range, and the size of the range in bytes.
    """
    alignment = SHARED_MEMORY_ALIGNMENT_BYTES
    offsets = []
    total_bytes = 0
    for size_bytes in sizes_bytes:
        offsets.append(total_bytes)
        total_bytes += -(-size_bytes // alignment) * alignment
    return offsets, total_bytes


@dataclass
class SharedMemoryAllocation:
    """A byte range checked out from one shared-memory page.

    Made by ``SharedMemoryAllocator.acquire`` and given back with ``release``.

    Attributes:
        handle: The backend's handle of the page (its name and region), needed to register inputs with the server.
        offset_bytes: Where the range starts inside the page.
        size_bytes: Length of the range.
        key: The CUDA device index of the page, or None for system shared memory.
    """

    handle: Any
    offset_bytes: int
    size_bytes: int
    key: int | None
    _buffer: Any


@dataclass
class _CachedBuffer:
    """One shared-memory page of the cache and the parts of it that are free.

    Attributes:
        handle: The backend's handle of the page.
        size_bytes: Size of the page.
        key: The CUDA device index of the page, or None for system shared memory.
        free_ranges: The free parts as sorted ``(offset, size)`` pairs; neighbouring free parts are joined.
    """

    handle: Any
    size_bytes: int
    key: int | None
    free_ranges: list[tuple[int, int]]


class _CudaSharedMemoryRegionView:
    """Non-owning CUDA shared-memory region view with an adjusted base address.

    Triton's helper that copies a tensor into CUDA shared memory writes at the start of a region. This view
    pretends that the region starts ``offset_bytes`` later, so a value can be written in the middle of a page.
    """

    def __init__(self, region: Any, offset_bytes: int) -> None:
        """Wrap a region with a shifted start.

        Args:
            region: The tritonclient CUDA shared-memory region.
            offset_bytes: How far the new start lies from the start of the region.
        """
        self._region = region
        self._base_addr = region._base_addr + offset_bytes

    def __getattr__(self, name: str) -> Any:
        """Pass every other attribute on to the wrapped region.

        Args:
            name: The attribute that is not found on the view.

        Returns:
            The attribute of the wrapped region.
        """
        return getattr(self._region, name)


class SharedMemoryAllocator(ABC):
    """Bounded, grow-only cache of backend shared-memory pages.

    ``acquire`` hands out a byte range of a page, ``write`` copies data into it and ``release`` gives it back.
    The cache creates a new page when no free range fits, up to a total size, and never frees a page before
    ``close``. The subclasses create, write and destroy pages of one kind (system or CUDA).
    """

    def __init__(
        self,
        min_size_bytes: int,
        max_size_bytes: int,
        headers: dict[str, str] | None = None,
        client_timeout: float | None = None,
    ) -> None:
        """Create an empty cache.

        Args:
            min_size_bytes: Smallest page the cache creates.
            max_size_bytes: Total size of all pages that the cache may hold.
            headers: HTTP or gRPC headers sent with every register and unregister call (for example a token that
                a Triton server requires for its shared-memory API); None sends none.
            client_timeout: Deadline in seconds of every register and unregister call of a gRPC client, so a server
                that does not answer cannot block the cache (and every thread that waits for it) for ever; None sets
                none (an HTTP client has its own network timeout and takes no such argument).

        Raises:
            ValueError: When a size is not positive or the maximum is below the minimum.
        """
        if min_size_bytes <= 0:
            raise ValueError("shared memory minimum size must be greater than 0")
        if max_size_bytes < min_size_bytes:
            raise ValueError(
                "shared memory maximum size must be greater than or equal to the minimum"
            )

        self._min_size_bytes = min_size_bytes
        self._max_size_bytes = max_size_bytes
        self._headers = headers
        self._client_timeout = client_timeout
        self._condition = Condition()
        self._buffers: list[_CachedBuffer] = []
        self._allocated_size_bytes = 0

    def acquire(
        self,
        size_bytes: int,
        key: int | None = None,
        timeout_seconds: float | None = None,
    ) -> SharedMemoryAllocation:
        """Check out a byte range large enough for one request.

        A free range is reused first. If none fits, the cache atomically grows
        by a larger page without exceeding its byte limit; otherwise the caller
        waits for a completion to return a range.

        Args:
            size_bytes: Size of the range, already padded to the alignment.
            key: The device that the range belongs to for CUDA shared memory, otherwise None.
            timeout_seconds: How long to wait for a range that another request gives back; None waits without
                limit. A wait that nobody can end (every request of the call is waiting for its own range)
                would otherwise block the calling thread for ever.

        Returns:
            The checked-out range; give it back with ``release``.

        Raises:
            ValueError: When the size is not positive, the request is larger than the whole cache, or no range can
                ever fit.
            TimeoutError: When no range became free within ``timeout_seconds``.
        """
        if size_bytes <= 0:
            raise ValueError("shared memory allocation size must be greater than 0")
        if size_bytes > self._max_size_bytes:
            raise ValueError(
                f"a request of {size_bytes} bytes (inputs padded to a multiple of "
                f"{SHARED_MEMORY_ALIGNMENT_BYTES}) is larger than shared_memory_max_size_bytes "
                f"({self._max_size_bytes}); raise shared_memory_max_size_bytes to at least {size_bytes}"
            )

        deadline = (
            None if timeout_seconds is None else time.monotonic() + timeout_seconds
        )
        with self._condition:
            while True:
                allocation = self._find_available_allocation(size_bytes, key)
                if allocation is not None:
                    return allocation

                buffer = self._try_create_buffer(size_bytes, key)
                if buffer is not None:
                    self._buffers.append(buffer)
                    self._allocated_size_bytes += buffer.size_bytes
                    return self._allocate_from_buffer(buffer, size_bytes)

                if not any(self._buffer_is_in_use(buffer) for buffer in self._buffers):
                    raise ValueError(
                        f"a request of {size_bytes} bytes does not fit in the shared memory cache: it holds "
                        f"{self._allocated_size_bytes} of {self._max_size_bytes} bytes in pages that are all "
                        "idle but cannot be freed or joined. Raise shared_memory_max_size_bytes to at least "
                        f"{self._allocated_size_bytes + size_bytes}, or set shared_memory_min_size_bytes equal "
                        "to shared_memory_max_size_bytes, so that one page of the maximum size serves every request"
                    )
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(
                        f"no shared memory range of {size_bytes} bytes became free within {timeout_seconds} s; "
                        f"the cache holds {self._allocated_size_bytes} of {self._max_size_bytes} bytes "
                        "(shared_memory_max_size_bytes) and every range is in use"
                    )
                self._condition.wait(remaining)

    def release(self, allocation: SharedMemoryAllocation) -> None:
        """Return the range of a completed request to the cache and wake up the requests that wait for a range.

        Args:
            allocation: The range that ``acquire`` gave out.
        """
        with self._condition:
            self._release_range(
                allocation._buffer, allocation.offset_bytes, allocation.size_bytes
            )
            # Every waiter checks its own condition again: a request that fits must not sleep behind one that
            # does not, and a waiter that gives up must not leave the others asleep.
            self._condition.notify_all()

    def write(
        self,
        allocation: SharedMemoryAllocation,
        values: Sequence[Any],
        relative_offset_bytes: int = 0,
    ) -> None:
        """Copy request values, one after another, into a checked-out backend buffer.

        Args:
            allocation: The range the values go to.
            values: Values to copy, written back to back.
            relative_offset_bytes: Where in the range the first value starts.
        """
        self._write_buffer(
            allocation.handle, allocation.offset_bytes + relative_offset_bytes, values
        )

    def close(self, timeout_seconds: float | None = None) -> None:
        """Wait for requests to finish, then destroy all cached buffers.

        Every buffer is destroyed even when destroying one fails; the first error is raised at the end.

        Args:
            timeout_seconds: How long to wait for ranges that are still checked out; ``None`` waits without limit.

        Raises:
            TimeoutError: When a range is still checked out after the wait; nothing is destroyed then, the owner
                of the range may still use its memory.
            Exception: The first error that destroying a page raised, after all pages were tried.
        """
        with self._condition:
            in_use = lambda: any(  # noqa: E731
                self._buffer_is_in_use(buffer) for buffer in self._buffers
            )
            if not self._condition.wait_for(lambda: not in_use(), timeout_seconds):
                raise TimeoutError(
                    f"shared memory ranges are still checked out after {timeout_seconds} s: a request did not give "
                    "its range back"
                )
            first_error: Exception | None = None
            for buffer in self._buffers:
                try:
                    self._destroy_buffer(buffer.handle)
                except Exception as error:
                    first_error = first_error or error
            self._buffers = []
            self._allocated_size_bytes = 0
            if first_error is not None:
                raise first_error

    def _call_options(self) -> dict[str, Any]:
        """Build the keywords ``headers`` and ``client_timeout`` for a register or unregister call.

        Returns:
            A dictionary with each keyword that is set; empty when none is.
        """
        options: dict[str, Any] = {}
        if self._headers:
            options["headers"] = self._headers
        if self._client_timeout is not None:
            options["client_timeout"] = self._client_timeout
        return options

    def _find_available_allocation(
        self, size_bytes: int, key: int | None
    ) -> SharedMemoryAllocation | None:
        """Take a range from the smallest free range that fits (best fit), or report that none does.

        Args:
            size_bytes: Size of the range.
            key: The device the range must belong to, or None for system shared memory.

        Returns:
            The checked-out range, or None when no free range of a page with this key is large enough.
        """
        candidates = []
        for buffer in self._buffers:
            if buffer.key != key:
                continue
            for offset_bytes, free_size_bytes in buffer.free_ranges:
                if free_size_bytes >= size_bytes:
                    candidates.append((free_size_bytes, buffer, offset_bytes))
        if not candidates:
            return None
        _, buffer, offset_bytes = min(candidates, key=lambda candidate: candidate[0])
        return self._allocate_from_buffer(buffer, size_bytes, offset_bytes)

    def _try_create_buffer(
        self, size_bytes: int, key: int | None
    ) -> _CachedBuffer | None:
        """Create a new page if the size limit of the cache allows it.

        The page is at least the minimum size and large enough for the request, but never goes over the limit.

        Args:
            size_bytes: Size of the range that the page must hold.
            key: The device of the page, or None for system shared memory.

        Returns:
            The new page, or None when the remaining capacity is smaller than ``size_bytes``.
        """
        remaining_size_bytes = self._max_size_bytes - self._allocated_size_bytes
        if remaining_size_bytes < size_bytes:
            return None

        buffer_size_bytes = min(
            max(self._min_size_bytes, size_bytes), remaining_size_bytes
        )
        return _CachedBuffer(
            self._create_buffer(buffer_size_bytes, key),
            buffer_size_bytes,
            key,
            [(0, buffer_size_bytes)],
        )

    @staticmethod
    def _buffer_is_in_use(buffer: _CachedBuffer) -> bool:
        """Tell whether any range of a page is checked out.

        Args:
            buffer: The page.

        Returns:
            True when the free ranges do not cover the whole page.
        """
        return (
            sum(size_bytes for _, size_bytes in buffer.free_ranges) != buffer.size_bytes
        )

    @staticmethod
    def _release_range(
        buffer: _CachedBuffer, offset_bytes: int, size_bytes: int
    ) -> None:
        """Mark a range of a page as free and join it with free neighbours.

        Args:
            buffer: The page.
            offset_bytes: Start of the range.
            size_bytes: Length of the range.
        """
        ranges = buffer.free_ranges + [(offset_bytes, size_bytes)]
        ranges.sort()
        merged_ranges = []
        for range_offset, range_size in ranges:
            if (
                merged_ranges
                and merged_ranges[-1][0] + merged_ranges[-1][1] == range_offset
            ):
                previous_offset, previous_size = merged_ranges[-1]
                merged_ranges[-1] = (previous_offset, previous_size + range_size)
            else:
                merged_ranges.append((range_offset, range_size))
        buffer.free_ranges = merged_ranges

    @staticmethod
    def _allocate_from_buffer(
        buffer: _CachedBuffer, size_bytes: int, offset_bytes: int | None = None
    ) -> SharedMemoryAllocation:
        """Check out a range from a free range of a page.

        Args:
            buffer: The page.
            size_bytes: Length of the range.
            offset_bytes: Start of the free range to take it from; None takes the first free range that fits.

        Returns:
            The checked-out range.

        Raises:
            RuntimeError: When the page has no such free range (a fault in the cache itself).
        """
        for range_idx, (range_offset, range_size) in enumerate(buffer.free_ranges):
            if offset_bytes is None:
                offset_bytes = range_offset
            if range_offset != offset_bytes or range_size < size_bytes:
                continue

            remaining_size_bytes = range_size - size_bytes
            if remaining_size_bytes:
                buffer.free_ranges[range_idx] = (
                    range_offset + size_bytes,
                    remaining_size_bytes,
                )
            else:
                del buffer.free_ranges[range_idx]
            return SharedMemoryAllocation(
                buffer.handle, offset_bytes, size_bytes, buffer.key, buffer
            )
        raise RuntimeError("shared memory allocator lost an available range")

    @abstractmethod
    def _create_buffer(self, size_bytes: int, key: int | None) -> Any:
        """Allocate and register one backend buffer.

        Args:
            size_bytes: Size of the page.
            key: The CUDA device index, or None for system shared memory.

        Returns:
            The backend's handle of the page.
        """

    @abstractmethod
    def _destroy_buffer(self, handle: Any) -> None:
        """Unregister and destroy one backend buffer.

        Args:
            handle: The handle that ``_create_buffer`` returned.
        """

    @abstractmethod
    def _write_buffer(
        self, handle: Any, offset_bytes: int, values: Sequence[Any]
    ) -> None:
        """Copy values into one backend buffer.

        Args:
            handle: The handle that ``_create_buffer`` returned.
            offset_bytes: Where in the page the first value starts.
            values: The values, written back to back.
        """


def _region_name(prefix: str, backend: str) -> str:
    """Make a name for a new region that another process cannot guess: the prefix, the backend and 16 random hex digits.

    System regions use the name as their key too, so a guessable name would let another process with the same
    user id open the region.

    Args:
        prefix: Fixed start of every name of this client.
        backend: ``system`` or ``cuda``.

    Returns:
        The region name.
    """
    return f"{prefix}_{backend}_{secrets.token_hex(8)}"


class _SystemSharedMemoryAllocator(SharedMemoryAllocator):
    """Pages in POSIX shared memory (files in ``/dev/shm``) that Triton maps by key.

    Attributes:
        _triton_client: The client that registers the regions with the server.
        _prefix: Fixed start of the region names.
    """

    def __init__(
        self,
        triton_client: Any,
        prefix: str,
        min_size: int,
        max_size: int,
        headers: dict[str, str] | None = None,
        client_timeout: float | None = None,
    ) -> None:
        """Create an empty cache of system shared memory pages.

        Args:
            triton_client: The tritonclient object that registers the regions with the server.
            prefix: Fixed start of the region names.
            min_size: Smallest page in bytes.
            max_size: Largest total size in bytes.
            headers: Headers for every register and unregister call, or None.
            client_timeout: Deadline of every register and unregister call (gRPC only), or None.
        """
        super().__init__(min_size, max_size, headers, client_timeout)
        self._triton_client = triton_client
        self._prefix = prefix

    def _create_buffer(self, size_bytes: int, key: int | None) -> dict[str, Any]:
        """Create a region in ``/dev/shm`` and register it with the server.

        Args:
            size_bytes: Size of the page.
            key: Not used.

        Returns:
            The name and the region of the page.
        """
        region_name = _region_name(self._prefix, "system")
        region_key = f"/{region_name}"
        # create_only: a region of this key that exists already belongs to someone else, so it is an error.
        region = system_shared_memory.create_shared_memory_region(
            region_name, region_key, size_bytes, create_only=True
        )
        try:
            self._triton_client.register_system_shared_memory(
                region_name, region_key, size_bytes, **self._call_options()
            )
        except BaseException:
            system_shared_memory.destroy_shared_memory_region(region)
            raise
        return {"name": region_name, "region": region}

    def _destroy_buffer(self, handle: dict[str, Any]) -> None:
        """Unregister a system shared memory region from the server and remove it.

        Args:
            handle: The name and the region that ``_create_buffer`` returned.
        """
        try:
            self._triton_client.unregister_system_shared_memory(
                handle["name"], **self._call_options()
            )
        finally:
            system_shared_memory.destroy_shared_memory_region(handle["region"])

    def _write_buffer(
        self, handle: dict[str, Any], offset_bytes: int, values: Sequence[Any]
    ) -> None:
        """Copy NumPy arrays into a system shared memory region.

        Args:
            handle: The name and the region that ``_create_buffer`` returned.
            offset_bytes: Where in the region the first array starts.
            values: The arrays, written back to back.
        """
        system_shared_memory.set_shared_memory_region(
            handle["region"], values, offset=offset_bytes
        )


# tritonclient copies DLPack tensors through one CUDA stream per device that it creates on first use
# without a lock; two threads copying at once can each create one, and the replaced stream is destroyed
# while still in use (segmentation fault). The copy waits for its stream anyway, so copies are serialised.
_DLPACK_COPY_LOCK = Lock()


class _CudaSharedMemoryAllocator(SharedMemoryAllocator):
    """Pages in GPU memory that Triton maps through a CUDA IPC handle.

    Attributes:
        _triton_client: The client that registers the regions with the server.
        _prefix: Fixed start of the region names.
    """

    def __init__(
        self,
        triton_client: Any,
        prefix: str,
        min_size: int,
        max_size: int,
        headers: dict[str, str] | None = None,
        client_timeout: float | None = None,
    ) -> None:
        """Create an empty cache of CUDA shared memory pages.

        Args:
            triton_client: The tritonclient object that registers the regions with the server.
            prefix: Fixed start of the region names.
            min_size: Smallest page in bytes.
            max_size: Largest total size in bytes.
            headers: Headers for every register and unregister call, or None.
            client_timeout: Deadline of every register and unregister call (gRPC only), or None.

        Raises:
            ImportError: When tritonclient has no CUDA support (``cuda-python`` is not installed).
        """
        if cuda_shared_memory is None:
            raise ImportError(
                "CUDA shared memory needs the CUDA support of tritonclient (cuda-python). "
                "Install it with: pip install cuda-python"
            ) from _CUDA_IMPORT_ERROR
        super().__init__(min_size, max_size, headers, client_timeout)
        self._triton_client = triton_client
        self._prefix = prefix

    def _create_buffer(self, size_bytes: int, key: int | None) -> dict[str, Any]:
        """Allocate a region in GPU memory and register its CUDA handle with the server.

        Args:
            size_bytes: Size of the page.
            key: Index of the CUDA device that holds the page.

        Returns:
            The name and the region of the page.

        Raises:
            ValueError: When ``key`` is None.
        """
        if key is None:
            raise ValueError("CUDA shared memory requires a CUDA device")
        region_name = _region_name(self._prefix, "cuda")
        region = cuda_shared_memory.create_shared_memory_region(
            region_name, size_bytes, key
        )
        try:
            self._triton_client.register_cuda_shared_memory(
                region_name,
                cuda_shared_memory.get_raw_handle(region),
                key,
                size_bytes,
                **self._call_options(),
            )
        except BaseException:
            cuda_shared_memory.destroy_shared_memory_region(region)
            raise
        return {"name": region_name, "region": region}

    def _destroy_buffer(self, handle: dict[str, Any]) -> None:
        """Unregister a CUDA shared memory region from the server and free it.

        Args:
            handle: The name and the region that ``_create_buffer`` returned.
        """
        try:
            self._triton_client.unregister_cuda_shared_memory(
                handle["name"], **self._call_options()
            )
        finally:
            cuda_shared_memory.destroy_shared_memory_region(handle["region"])

    def _write_buffer(
        self, handle: dict[str, Any], offset_bytes: int, values: Sequence[Any]
    ) -> None:
        """Copy CUDA tensors into a CUDA shared memory region.

        Args:
            handle: The name and the region that ``_create_buffer`` returned.
            offset_bytes: Where in the region the first tensor starts.
            values: The tensors, written back to back.
        """
        region = handle["region"]
        if offset_bytes:
            # Triton's DLPack helper writes at the region base. Do not copy the
            # owning region: its destructor would attempt to free the adjusted,
            # non-base CUDA address.
            region = _CudaSharedMemoryRegionView(region, offset_bytes)
        # The copy needs bytes only. Flat views avoid tritonclient's contiguity check, which refuses every
        # tensor with a dimension of size 1: torch gives such a dimension the stride 1, which that check does not accept.
        flat_values = [value.reshape(-1) for value in values]
        with _DLPACK_COPY_LOCK:
            cuda_shared_memory.set_shared_memory_region_from_dlpack(region, flat_values)


def create_shared_memory_allocator(
    transfer_mode: str,
    triton_client: Any,
    prefix: str,
    min_size: int,
    max_size: int,
    headers: dict[str, str] | None = None,
    client_timeout: float | None = None,
) -> SharedMemoryAllocator:
    """Create the shared-memory allocator for one Triton transfer backend.

    Args:
        transfer_mode: ``system_shared_memory`` or ``cuda_shared_memory``.
        triton_client: The tritonclient object that registers the regions with the server.
        prefix: Fixed start of the region names.
        min_size: Smallest page in bytes.
        max_size: Largest total size in bytes.
        headers: Headers for every register and unregister call, or None.
        client_timeout: Deadline of every register and unregister call (gRPC only), or None.

    Returns:
        The allocator of the mode.

    Raises:
        ValueError: When the mode does not use shared memory.
    """
    if transfer_mode == "system_shared_memory":
        return _SystemSharedMemoryAllocator(
            triton_client, prefix, min_size, max_size, headers, client_timeout
        )
    if transfer_mode == "cuda_shared_memory":
        return _CudaSharedMemoryAllocator(
            triton_client, prefix, min_size, max_size, headers, client_timeout
        )
    raise ValueError(f"transfer mode does not use shared memory: {transfer_mode}")
