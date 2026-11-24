"""Unit tests of the shared memory cache that holds the inputs of Triton requests.

The cache hands out byte ranges of registered shared memory buffers: it reuses free ranges, shares a
buffer between small requests, grows by new buffers up to a byte limit, and makes a request wait at the
limit until another request returns its range. A fake allocator records buffers instead of creating
real shared memory, so no server or GPU is needed.
"""

import threading
import time

import pytest

from deepbriq_inference_model.models.shared_memory_allocator import (
    SharedMemoryAllocator,
    aligned_layout,
)


class _FakeAllocator(SharedMemoryAllocator):
    """Cache whose buffers are plain dicts: records which buffers were created and destroyed.

    Args:
        min_size_bytes: Smallest buffer the cache creates.
        max_size_bytes: Limit on the bytes of all buffers together.
    """

    def __init__(self, min_size_bytes, max_size_bytes):
        """Create the empty cache and the lists of created and destroyed buffers.

        Args:
            min_size_bytes: Smallest buffer the cache creates.
            max_size_bytes: Limit on the bytes of all buffers together.
        """
        super().__init__(min_size_bytes, max_size_bytes)
        self.created = []
        self.destroyed = []

    def _create_buffer(self, size_bytes, key):
        """Record and return a new buffer of the given size.

        Args:
            size_bytes: Size of the buffer.
            key: Device key given by the allocator.

        Returns:
            The handle: a dictionary with the size and the key.
        """
        handle = {"size_bytes": size_bytes, "key": key}
        self.created.append(handle)
        return handle

    def _destroy_buffer(self, handle):
        """Record that a buffer was destroyed.

        Args:
            handle: The handle of a buffer that ``_create_buffer`` returned.
        """
        self.destroyed.append(handle)

    def _write_buffer(self, handle, offset_bytes, values):
        """Accept the values without storing them; the tests check only the ranges.

        Args:
            handle: The handle of a buffer that ``_create_buffer`` returned.
            offset_bytes: Offset in bytes.
            values: The values (not stored).
        """
        pass


def test_shared_memory_allocator_reuses_larger_cached_buffer():
    """A released buffer is reused for a later request that fits in it, instead of creating a new one."""
    allocator = _FakeAllocator(8, 32)

    first = allocator.acquire(4)
    allocator.release(first)
    second = allocator.acquire(6)

    assert first.handle is second.handle
    assert [handle["size_bytes"] for handle in allocator.created] == [8]
    allocator.release(second)
    allocator.close()


def test_shared_memory_allocator_shares_a_page_between_smaller_requests():
    """Check that two requests that fit in one buffer get adjacent ranges of it, and only one buffer is created.

    If this failed, the cache would register a new page with the server for every request, which is slow and
    would use up the size limit.
    """
    allocator = _FakeAllocator(16, 16)

    first = allocator.acquire(4)
    second = allocator.acquire(6)

    assert first.handle is second.handle
    assert (first.offset_bytes, second.offset_bytes) == (0, 4)
    assert [handle["size_bytes"] for handle in allocator.created] == [16]
    allocator.release(first)
    allocator.release(second)
    allocator.close()


def test_shared_memory_allocator_grows_for_larger_request():
    """A request larger than the free space gets a new buffer of its own size, below the limit."""
    allocator = _FakeAllocator(8, 32)

    first = allocator.acquire(4)
    second = allocator.acquire(12)

    assert first.size_bytes == 4
    assert second.size_bytes == 12
    assert [handle["size_bytes"] for handle in allocator.created] == [8, 12]
    allocator.release(first)
    allocator.release(second)
    allocator.close()


def test_shared_memory_allocator_waits_at_maximum_until_buffer_is_released():
    """At the byte limit, a request waits until another request returns its range, then gets it."""
    allocator = _FakeAllocator(8, 8)
    first = allocator.acquire(8)
    acquired = threading.Event()

    def acquire_second():
        """Second request: blocks at the limit, signals when served."""
        second = allocator.acquire(4)
        acquired.set()
        allocator.release(second)

    thread = threading.Thread(target=acquire_second, daemon=True)
    thread.start()
    time.sleep(0.05)
    assert not acquired.is_set()

    allocator.release(first)
    assert acquired.wait(timeout=1)
    thread.join(timeout=1)
    allocator.close()


def test_aligned_layout_starts_every_input_at_a_multiple_of_sixteen():
    """Inputs of 12, 32 and 3 bytes are placed at 0, 16 and 48, and the range is padded to 64 bytes.

    A GPU kernel reading a float64 that follows a 12-byte int32 input from byte 12 fails with CUDA error 716,
    so every input must start at a multiple of the alignment (16 bytes, covering the 8-byte types).
    """
    offsets, total_bytes = aligned_layout([12, 32, 3])

    assert offsets == [0, 16, 48]
    assert total_bytes == 64
    assert aligned_layout([]) == ([], 0)


def test_release_wakes_every_waiter_so_a_request_that_fits_is_served():
    """A small request does not sleep behind a bigger one that cannot be served yet.

    Two requests wait for a full cache: a big one that needs both pages, and a small one that needs one. When
    one page is released, only the small one can run. If a release woke just the first waiter (the big one),
    that waiter would go back to sleep and the small one would sleep for ever although memory is free.
    """
    allocator = _FakeAllocator(8, 16)
    first = allocator.acquire(8)
    second = allocator.acquire(8)
    served = []

    def acquire_big():
        """Needs 16 bytes in one page: cannot be served while the cache has pages of 8."""
        try:
            allocator.acquire(16)
        except ValueError:
            pass

    def acquire_small():
        """Needs 8 bytes: served as soon as one page is free."""
        served.append(allocator.acquire(8))

    def waiters():
        """Count the threads that wait inside the allocator (CPython's Condition keeps them in a deque).

        Returns:
            The number of waiting threads.
        """
        return len(allocator._condition._waiters)

    big_thread = threading.Thread(target=acquire_big, daemon=True)
    big_thread.start()
    _wait_for(lambda: waiters() == 1)
    small_thread = threading.Thread(target=acquire_small, daemon=True)
    small_thread.start()
    _wait_for(lambda: waiters() == 2)

    allocator.release(first)
    small_thread.join(timeout=5)

    assert len(served) == 1, "the small request was not served although a page was free"
    allocator.release(served[0])
    allocator.release(second)
    big_thread.join(timeout=5)


def _wait_for(condition, timeout_seconds=5.0):
    """Wait until the condition holds; fail the test, instead of hanging, when it does not within the timeout.

    Args:
        condition: A function that returns True while the test must wait.
        timeout_seconds: How long to wait at most.
    """
    deadline = time.monotonic() + timeout_seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for a thread"
        time.sleep(0.001)


def test_error_of_a_request_that_does_not_fit_says_which_setting_to_change():
    """The error names the settings to change and the size that is needed.

    Pages of 4 and 20 bytes exist and are idle, with a limit of 32; a request of 30 needs a new page, which the
    limit does not allow (24 + 30 = 54). Nothing is wrong with the pages, so the message must send the reader
    to the configuration, not to a bug.
    """
    allocator = _FakeAllocator(4, 32)
    allocator.release(allocator.acquire(4))
    allocator.release(allocator.acquire(20))

    with pytest.raises(ValueError) as error:
        allocator.acquire(30)

    message = str(error.value)
    assert "30 bytes" in message and "24 of 32" in message
    assert "shared_memory_max_size_bytes to at least 54" in message
    assert (
        "shared_memory_min_size_bytes equal to shared_memory_max_size_bytes" in message
    )


def test_error_of_a_request_above_the_maximum_names_the_setting():
    """A request larger than the whole limit says which setting to raise, and to what."""
    allocator = _FakeAllocator(4, 32)

    with pytest.raises(
        ValueError, match=r"raise shared_memory_max_size_bytes to at least 40"
    ):
        allocator.acquire(40)


import importlib.abc
import importlib.util
import sys
from types import SimpleNamespace

import deepbriq_inference_model.models.shared_memory_allocator as allocator_module


def test_close_raises_the_first_error_after_destroying_every_buffer():
    """All buffers are destroyed before the first failure is raised: nothing stays registered because one failed."""

    class Failing(_FakeAllocator):
        """Fails to destroy every buffer, with an error that names the buffer."""

        def _destroy_buffer(self, handle):
            """Record, then fail.

            Args:
                handle: The buffer to destroy.

            Raises:
                OSError: Always, with the number of the attempt.
            """
            super()._destroy_buffer(handle)
            raise OSError(f"cannot destroy {len(self.destroyed)}")

    allocator = Failing(8, 24)
    allocator.release(allocator.acquire(8))
    allocator.release(allocator.acquire(16))

    with pytest.raises(OSError, match="cannot destroy 1"):
        allocator.close()

    assert len(allocator.destroyed) == 2


class _FakeCudaModule:
    """Stand-in for tritonclient's CUDA shared memory module: records regions, can fail the registration."""

    def __init__(self):
        """Create the lists of created and destroyed regions and of copies."""
        self.created, self.destroyed, self.copies = [], [], []

    def create_shared_memory_region(self, name, size, device):
        """Create a fake region that remembers its name and device.

        Args:
            name: Name of the region.
            size: Size of the region.
            device: CUDA device index.

        Returns:
            An object with the region's name, a base address and the device.
        """
        self.created.append((name, size, device))
        return SimpleNamespace(name=name, _base_addr=1000, _device_id=device)

    def get_raw_handle(self, region):
        """Give a raw handle for the registration.

        Args:
            region: The fake region.

        Returns:
            A fixed byte string.
        """
        return b"handle"

    def destroy_shared_memory_region(self, region):
        """Remember the destroyed region.

        Args:
            region: The fake region.
        """
        self.destroyed.append(region.name)

    def set_shared_memory_region_from_dlpack(self, region, values):
        """Remember which base address the copy went to and how many values.

        Args:
            region: The fake region.
            values: The tensors that are copied.
        """
        self.copies.append((region._base_addr, len(values)))


class _FakeTritonClient:
    """Records registrations; can be told to fail them."""

    def __init__(self, fail=False):
        """Create the lists of registered and released regions.

        Args:
            fail: Whether the registration fails.
        """
        self.fail, self.registered, self.unregistered = fail, [], []

    def register_cuda_shared_memory(self, name, raw_handle, device, size):
        """Record the registration or fail it.

        Args:
            name: Name of the region.
            raw_handle: The raw handle of the region.
            device: CUDA device index.
            size: Size of the region.

        Raises:
            RuntimeError: When ``fail`` is set, as a server that refuses the registration.
        """
        if self.fail:
            raise RuntimeError("registration refused")
        self.registered.append(name)

    def unregister_cuda_shared_memory(self, name):
        """Record the release.

        Args:
            name: Name of the region.
        """
        self.unregistered.append(name)


@pytest.fixture
def fake_cuda(monkeypatch):
    """Install the fake CUDA module in the allocator module, so that CUDA allocators run without a GPU.

    Args:
        monkeypatch: The pytest fixture that undoes the replacement after the test.

    Returns:
        The fake module, to read what the allocator created.
    """
    module = _FakeCudaModule()
    monkeypatch.setattr(allocator_module, "cuda_shared_memory", module)
    return module


def test_cuda_pages_are_created_registered_written_and_destroyed(fake_cuda):
    """A CUDA page is made on the requested device, registered, written at its offset and freed on close.

    Args:
        fake_cuda: Replaces the CUDA module of tritonclient by a fake.
    """
    client = _FakeTritonClient()
    allocator = allocator_module.create_shared_memory_allocator(
        "cuda_shared_memory", client, "prefix", 32, 32
    )
    values = [SimpleNamespace(reshape=lambda *_: "flat")]

    first = allocator.acquire(16, 1)
    second = allocator.acquire(16, 1)
    allocator.write(first, values, 0)
    allocator.write(second, values, 4)
    allocator.release(first)
    allocator.release(second)
    allocator.close()

    assert [created[2] for created in fake_cuda.created] == [1]
    assert len(client.registered) == 1 and client.unregistered == client.registered
    # The copy goes to the base of the page for the first range, and 16 + 4 bytes further for the second.
    assert [address for address, _ in fake_cuda.copies] == [1000, 1020]
    assert fake_cuda.destroyed == client.registered


def test_a_cuda_page_needs_a_device(fake_cuda):
    """Check that a request without a CUDA device (key None) cannot get a CUDA page.

    If this failed, a page would be created on an arbitrary device and the server would read the wrong memory.

    Args:
        fake_cuda: Replaces the CUDA module of tritonclient by a fake.
    """
    allocator = allocator_module.create_shared_memory_allocator(
        "cuda_shared_memory", _FakeTritonClient(), "prefix", 16, 32
    )

    with pytest.raises(ValueError, match="requires a CUDA device"):
        allocator.acquire(16, None)


def test_a_failed_registration_destroys_the_region(fake_cuda):
    """If the server refuses the registration the region just created is destroyed, not leaked.

    Args:
        fake_cuda: Replaces the CUDA module of tritonclient by a fake.
    """
    allocator = allocator_module.create_shared_memory_allocator(
        "cuda_shared_memory", _FakeTritonClient(fail=True), "prefix", 16, 32
    )

    with pytest.raises(RuntimeError, match="registration refused"):
        allocator.acquire(16, 0)

    assert len(fake_cuda.destroyed) == 1


def test_a_system_page_whose_registration_fails_is_destroyed(monkeypatch):
    """The same holds for system memory: the region made before a refused registration is destroyed.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    destroyed = []
    monkeypatch.setattr(
        allocator_module.system_shared_memory,
        "create_shared_memory_region",
        lambda name, key, size, create_only=False: SimpleNamespace(name=name),
    )
    monkeypatch.setattr(
        allocator_module.system_shared_memory,
        "destroy_shared_memory_region",
        lambda region: destroyed.append(region.name),
    )

    class Refusing:
        """A client that refuses every registration."""

        def register_system_shared_memory(self, *args):
            """Refuse the registration.

            Args:
                *args: The registration arguments (not used).

            Raises:
                RuntimeError: Always.
            """
            raise RuntimeError("no")

    allocator = allocator_module.create_shared_memory_allocator(
        "system_shared_memory", Refusing(), "prefix", 16, 32
    )

    with pytest.raises(RuntimeError, match="no"):
        allocator.acquire(16)

    assert len(destroyed) == 1


def test_without_cuda_python_the_cuda_allocator_says_how_to_install_it(monkeypatch):
    """tritonclient raises RuntimeError at import when cuda-python is missing; only the CUDA allocator then fails.

    The module is executed again under another name with an import hook that raises like tritonclient does, so
    the real module and the classes other tests hold stay as they are.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """

    class Hook(importlib.abc.MetaPathFinder):
        """Raises a RuntimeError when the CUDA shared memory module of tritonclient is imported."""

        def find_spec(self, name, path, target=None):
            """Fail for the one module, let every other import through.

            Args:
                name: Name of the module that is imported.
                path: Search path of the parent package (not used).
                target: Module that is reloaded (not used).

            Returns:
                None, so that the other finders handle the module.

            Raises:
                RuntimeError: For ``tritonclient.utils.cuda_shared_memory``, as tritonclient does when
                    ``cuda-python`` is missing.
            """
            if name == "tritonclient.utils.cuda_shared_memory":
                raise RuntimeError("cuda-python is missing")
            return None

    monkeypatch.delitem(
        sys.modules, "tritonclient.utils.cuda_shared_memory", raising=False
    )
    monkeypatch.delattr(
        sys.modules["tritonclient.utils"], "cuda_shared_memory", raising=False
    )
    monkeypatch.setattr(sys, "meta_path", [Hook(), *sys.meta_path])
    spec = importlib.util.spec_from_file_location(
        "allocator_copy", allocator_module.__file__
    )
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)

    assert copy.cuda_shared_memory is None
    with pytest.raises(ImportError, match=r"pip install cuda-python") as caught:
        copy.create_shared_memory_allocator("cuda_shared_memory", None, "p", 16, 32)
    assert "cuda-python is missing" in str(caught.value.__cause__)


def test_close_waits_for_a_range_that_is_still_checked_out():
    """Closing while a request holds its range blocks until the range is released, then destroys the buffers."""
    allocator = _FakeAllocator(8, 16)
    allocation = allocator.acquire(8)
    closed = threading.Event()
    thread = threading.Thread(
        target=lambda: (allocator.close(), closed.set()), daemon=True
    )
    thread.start()

    assert not closed.wait(timeout=0.2)
    allocator.release(allocation)

    assert closed.wait(timeout=5)
    assert len(allocator.destroyed) == 1


def test_pages_are_kept_apart_by_key():
    """A range is only reused for the same key (the CUDA device): another key gets a page of its own."""
    allocator = _FakeAllocator(8, 16)

    allocator.release(allocator.acquire(8, key=0))
    other = allocator.acquire(8, key=1)

    assert [handle["key"] for handle in allocator.created] == [0, 1]
    assert other.handle["key"] == 1


def test_free_ranges_of_one_page_are_used_in_turn():
    """After two of three ranges of a page are released, both free ranges are handed out again, at their offsets."""
    allocator = _FakeAllocator(24, 24)
    first, middle, last = (allocator.acquire(8) for _ in range(3))
    allocator.release(first)
    allocator.release(last)

    offsets = sorted(allocator.acquire(8).offset_bytes for _ in range(2))

    assert offsets == [0, 16]
    assert middle.offset_bytes == 8


def test_the_cache_never_registers_more_bytes_than_its_maximum():
    """A new page is cut to the capacity that is left, even when the minimum page size is larger.

    The maximum is the promise that bounds /dev/shm and GPU memory. With a minimum page of 16 and 8 bytes left, the
    second page has 8 bytes, not 16.
    """
    allocator = _FakeAllocator(16, 24)

    allocator.acquire(16)
    allocator.acquire(8)

    assert [handle["size_bytes"] for handle in allocator.created] == [16, 8]


def test_the_smallest_free_range_that_fits_is_used():
    """A request goes to the smallest free range that is large enough, so that the large range stays whole."""
    allocator = _FakeAllocator(8, 64)
    small = allocator.acquire(8)
    large = allocator.acquire(16)
    allocator.release(small)
    allocator.release(large)

    chosen = allocator.acquire(8)

    assert chosen.handle["size_bytes"] == 8
