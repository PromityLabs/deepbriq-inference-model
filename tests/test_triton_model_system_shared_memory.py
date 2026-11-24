"""Unit tests of TritonModel's request handling with fake Triton clients: system shared memory and ordering.

In the system_shared_memory transfer mode TritonModel creates a pool of shared memory regions
(slots), registers them with the server, writes each input into a free slot and blocks while all slots
are in use. These tests replace the Triton clients (gRPC and HTTP) and the shared memory functions by
fakes that record what happens, and complete requests by hand, so that ordering and blocking can be
checked without a server.
"""

import threading
import time

import numpy as np
import pytest
import torch
import tritonclient.grpc as tritongrpcclient
import tritonclient.http as tritonhttpclient
from tritonclient.utils import InferenceServerException

import deepbriq_inference_model.models.shared_memory_allocator as shared_allocator_module
from deepbriq_inference_model.models import TritonModel


class _FakeInferInput:
    """Stand-in for tritonclient's InferInput: keeps the data or the shared memory location it is given.

    Args:
        name: Input name.
        shape: Input shape.
        datatype: Triton data type string.
    """

    def __init__(self, name, shape, datatype):
        """Remember the name, the shape and the type of the input.

        Args:
            name: Input name.
            shape: Shape.
            datatype: Triton data type string.
        """
        self.name = name
        self.shape = shape
        self.datatype = datatype
        self.shared_memory = None

    def set_data_from_numpy(self, array):
        """Keep the array that would be sent in the request body.

        Args:
            array: The array.
        """
        self.array = array

    def set_shared_memory(self, region_name, byte_size, offset):
        """Keep the shared memory region, size and offset the input points to.

        Args:
            region_name: Name of the region.
            byte_size: Size in bytes.
            offset: Offset in bytes.
        """
        self.shared_memory = (region_name, byte_size, offset)


class _FakeInferRequestedOutput:
    """Stand-in for tritonclient's InferRequestedOutput: only the output name.

    Args:
        name: Output name.
    """

    def __init__(self, name):
        """Remember the name of the output.

        Args:
            name: Output name.
        """
        self.name = name


class _FakeInferResult:
    """Result of a fake request: one output with fixed values.

    Args:
        output_name: Name of the only output.
        values: Its values.
    """

    def __init__(self, output_name, values):
        """Remember the name and the values of the only output.

        Args:
            output_name: Name of the only output.
            values: Its values.
        """
        self.output_name = output_name
        self.values = values

    def as_numpy(self, output_name):
        """Give the output values; the test fails when another output is asked for.

        Args:
            output_name: Name of the output.

        Returns:
            The values.
        """
        assert output_name == self.output_name
        return self.values


class _FakeCudaRegion:
    """Stand-in for a tritonclient CUDA shared memory region: a name and a base address of 0."""

    def __init__(self, name):
        """Create a region with the given name and a base address of 0.

        Args:
            name: Name of the region.
        """
        self.name = name
        self._base_addr = 0
        self._device_id = 0

    def __copy__(self):
        """Refuse to be copied: copying would free the shared region twice."""
        raise AssertionError("CUDA shared-memory regions must not be copied")


class _FakeGrpcClient:
    """Stand-in for tritonclient's gRPC client that records calls and holds requests until the test completes them.

    Requests are not answered on their own: ``async_infer`` stores the callback, and the test calls
    ``finish_next`` or ``finish_at`` to complete a chosen request, in any order.

    Args:
        **kwargs: Constructor arguments, kept in ``self.kwargs``.
    """

    def __init__(self, **kwargs):
        """Keep the constructor arguments.

        Args:
            **kwargs: Constructor arguments, kept in ``self.kwargs``.
        """
        self.kwargs = kwargs
        # The deadline (client_timeout) of each call that takes one, as (call name, deadline).
        self.client_timeouts = []
        self.registered_regions = []
        self.unregistered_regions = []
        self.registered_cuda_regions = []
        self.unregistered_cuda_regions = []
        self.async_infer_calls = []
        self.pending_callbacks = []

    def get_model_metadata(self, model_name, model_version="", client_timeout=None):
        """Give the metadata of a model with one FP32 input and one FP32 output of shape [1, 2], as gRPC does.

        Args:
            model_name: Name of the model.
            model_version: Version (not used).
            client_timeout: Deadline of the call, recorded.

        Returns:
            An object with the attributes of a gRPC metadata answer.
        """
        self.client_timeouts.append(("get_model_metadata", client_timeout))
        return type(
            "ModelMetadata",
            (),
            {
                "name": model_name,
                "platform": "python",
                "versions": ["1"],
                "inputs": [
                    type(
                        "InputMetadata",
                        (),
                        {
                            "name": "INPUT__0",
                            "datatype": "FP32",
                            "shape": [1, 2],
                        },
                    )()
                ],
                "outputs": [
                    type(
                        "OutputMetadata",
                        (),
                        {
                            "name": "OUTPUT__0",
                            "datatype": "FP32",
                            "shape": [1, 2],
                        },
                    )()
                ],
            },
        )()

    def register_system_shared_memory(
        self, name, key, byte_size, offset=0, headers=None, client_timeout=None
    ):
        """Record the registration of a shared memory region.

        Args:
            name: Name of the region.
            key: Key of the region.
            byte_size: Size of the region in bytes.
            offset: Offset of the region in bytes.
            headers: Headers of the call (not used).
            client_timeout: Deadline of the call, recorded.
        """
        self.client_timeouts.append(("register_system_shared_memory", client_timeout))
        self.registered_regions.append((name, key, byte_size, offset))

    def unregister_system_shared_memory(
        self, name="", headers=None, client_timeout=None
    ):
        """Record the release of a shared memory region.

        Args:
            name: Name of the region.
            headers: Headers of the call (not used).
            client_timeout: Deadline of the call, recorded.
        """
        self.client_timeouts.append(("unregister_system_shared_memory", client_timeout))
        self.unregistered_regions.append(name)

    def register_cuda_shared_memory(
        self, name, raw_handle, device_id, byte_size, headers=None, client_timeout=None
    ):
        """Remember a registered CUDA region.

        Args:
            name: Name of the region.
            raw_handle: The raw handle of the region.
            device_id: CUDA device index.
            byte_size: Size of the region in bytes.
            headers: Headers of the call (not used).
            client_timeout: Deadline of the call, recorded.
        """
        self.client_timeouts.append(("register_cuda_shared_memory", client_timeout))
        self.registered_cuda_regions.append((name, raw_handle, device_id, byte_size))

    def unregister_cuda_shared_memory(self, name="", headers=None, client_timeout=None):
        """Remember a released CUDA region.

        Args:
            name: Name of the region.
            headers: Headers of the call (not used).
            client_timeout: Deadline of the call, recorded.
        """
        self.client_timeouts.append(("unregister_cuda_shared_memory", client_timeout))
        self.unregistered_cuda_regions.append(name)

    def async_infer(self, model_name, inputs, callback, outputs=None, **kwargs):
        """Record the request and keep its callback pending until the test completes it.

        Args:
            model_name: Name of the model.
            inputs: The inputs of the request.
            callback: Function that gets the result.
            outputs: The requested outputs (not used).
            **kwargs: Further arguments of the real call (not used).
        """
        self.async_infer_calls.append((model_name, inputs, outputs, kwargs))
        self.pending_callbacks.append(callback)

    def finish_next(self, values):
        """Complete the oldest pending request with the given output values.

        Args:
            values: The values of the answer.
        """
        self.finish_at(0, values)

    def fail_next(self, error):
        """Complete the oldest pending request with an error, as tritonclient does when a deadline passes.

        Args:
            error: The error to raise.
        """
        self.pending_callbacks.pop(0)(None, error)

    def finish_at(self, index, values):
        """Complete the pending request at ``index`` (in sending order) with the given output values.

        Args:
            index: Position of the request.
            values: The values of the answer.
        """
        callback = self.pending_callbacks.pop(index)
        callback(_FakeInferResult("OUTPUT__0", values), None)


class _FakeHttpRequest:
    """Pending HTTP request of the fake client; its result has fixed values.

    Args:
        values: Output values of the result.
        timeouts: List that receives the timeout of every ``get_result`` call.
    """

    def __init__(self, values, timeouts):
        """Remember the values and the list that records the timeouts.

        Args:
            values: Its values.
            timeouts: List that receives the timeout of every ``get_result`` call.
        """
        self.values = values
        self.timeouts = timeouts

    def get_result(self, block=True, timeout=None):
        """Give the result at once, and remember the timeout it was asked with.

        Args:
            block: Whether to wait (not used).
            timeout: The timeout of the call; recorded in ``timeouts``.

        Returns:
            The fake result.
        """
        self.timeouts.append(timeout)
        return _FakeInferResult("OUTPUT__0", self.values)


class _FakeHttpClient:
    """Stand-in for tritonclient's HTTP client: answers every request with zeros.

    Args:
        **kwargs: Constructor arguments, kept in ``self.kwargs``.
    """

    def __init__(self, **kwargs):
        """Keep the constructor arguments and start the records of the requests.

        Args:
            **kwargs: Constructor arguments, kept in ``self.kwargs``.
        """
        self.kwargs = kwargs
        self.result_timeouts = []
        self.async_infer_kwargs = []
        self.request_ids = []

    def get_model_metadata(self, model_name, model_version=""):
        """Give the metadata of a model with one FP32 input and one FP32 output of shape [1, 2], as HTTP does.

        Args:
            model_name: Name of the model.
            model_version: Version (not used).

        Returns:
            A dictionary with the name, the inputs and the outputs.
        """
        tensor = {"datatype": "FP32", "shape": [1, 2]}
        return {
            "name": model_name,
            "inputs": [{"name": "INPUT__0", **tensor}],
            "outputs": [{"name": "OUTPUT__0", **tensor}],
        }

    def register_system_shared_memory(
        self, name, key, byte_size, offset=0, headers=None
    ):
        """Accept a shared memory registration.

        Args:
            name: Name of the region.
            key: Key of the region.
            byte_size: Size of the region in bytes.
            offset: Offset of the region in bytes.
            headers: Headers of the call (not used).
        """
        pass

    def unregister_system_shared_memory(self, name="", headers=None):
        """Accept a shared memory release.

        Args:
            name: Name of the region.
            headers: Headers of the call (not used).
        """
        pass

    def async_infer(self, model_name, inputs, request_id=None, outputs=None, **kwargs):
        """Return a request whose result is a (1, 2) array of zeros; remember the extra arguments.

        Args:
            model_name: Name of the model.
            inputs: The inputs of the request.
            request_id: Id of the request.
            outputs: The requested outputs (not used).
            **kwargs: Further arguments of the real call (not used).
        """
        self.async_infer_kwargs.append(kwargs)
        self.request_ids.append(request_id)
        return _FakeHttpRequest(
            np.zeros((1, 2), dtype=np.float32), self.result_timeouts
        )


def _wait_while(condition, timeout_seconds=5.0):
    """Wait while the condition holds; fail the test, instead of hanging, when it still holds after the timeout.

    Args:
        condition: Callable returning True while the test has to keep waiting.
        timeout_seconds: How long to wait at most.
    """
    deadline = time.monotonic() + timeout_seconds
    while condition():
        assert time.monotonic() < deadline, "timed out waiting for the model call"
        time.sleep(0.001)


def _patch_client(monkeypatch, client_module, fake_client):
    """Make a tritonclient module (grpc or http) create the given fake client and fake inputs and outputs.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
        client_module: The tritonclient module (``grpc`` or ``http``).
        fake_client: The fake that the module's client constructor returns.
    """
    monkeypatch.setattr(
        client_module,
        "InferenceServerClient",
        lambda **kwargs: fake_client,
    )
    monkeypatch.setattr(client_module, "InferInput", _FakeInferInput)
    monkeypatch.setattr(
        client_module, "InferRequestedOutput", _FakeInferRequestedOutput
    )


def _patch_system_shared_memory(monkeypatch):
    """Replace tritonclient's system shared memory functions by recorders.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.

    Returns:
        Lists of created, written and destroyed regions, filled while the test runs.
    """
    shm_events = {
        "created": [],
        "written": [],
        "destroyed": [],
    }
    monkeypatch.setattr(
        shared_allocator_module.system_shared_memory,
        "create_shared_memory_region",
        lambda name, key, byte_size, create_only=False: shm_events["created"].append(
            (name, key, byte_size)
        )
        or {"name": name, "key": key, "byte_size": byte_size},
    )
    monkeypatch.setattr(
        shared_allocator_module.system_shared_memory,
        "set_shared_memory_region",
        lambda handle, input_values, offset=0: shm_events["written"].append(
            (handle["name"], tuple(value.shape for value in input_values), offset)
        ),
    )
    monkeypatch.setattr(
        shared_allocator_module.system_shared_memory,
        "destroy_shared_memory_region",
        lambda handle: shm_events["destroyed"].append(handle["name"]),
    )
    return shm_events


@pytest.fixture
def fake_grpc_setup(monkeypatch):
    """A fake gRPC client installed in tritonclient, with recorded shared memory.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.

    Returns:
        The fake client and the shared memory events.
    """
    fake_client = _FakeGrpcClient()
    _patch_client(monkeypatch, tritongrpcclient, fake_client)
    return fake_client, _patch_system_shared_memory(monkeypatch)


@pytest.fixture
def fake_http_setup(monkeypatch):
    """A fake HTTP client installed in tritonclient, with recorded shared memory.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.

    Returns:
        The fake client and the shared memory events.
    """
    fake_client = _FakeHttpClient()
    _patch_client(monkeypatch, tritonhttpclient, fake_client)
    return fake_client, _patch_system_shared_memory(monkeypatch)


def test_triton_model_registers_cpu_shared_memory_pool(fake_grpc_setup):
    """The pool creates and registers all its regions, uses one per request, and frees all on close.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, shm_events = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_min_size_bytes=16,
        shared_memory_max_size_bytes=32,
    )

    data = np.ones((1, 2), dtype=np.float32)
    result_holder = []

    thread = threading.Thread(
        target=lambda: result_holder.extend(model(data)), daemon=True
    )
    thread.start()

    _wait_while(lambda: not fake_client.pending_callbacks)

    fake_client.finish_next(data)
    thread.join(timeout=1)
    model.close()

    assert len(shm_events["created"]) == 1
    assert len(fake_client.registered_regions) == 1
    assert shm_events["written"] == [
        (shm_events["created"][0][0], ((1, 2),), 0),
    ]
    assert len(result_holder) == 1
    assert np.array_equal(result_holder[0], data)
    assert len(shm_events["destroyed"]) == 1


def test_triton_model_accepts_cpu_torch_tensors_for_system_shared_memory(
    fake_grpc_setup,
):
    """A CPU torch tensor is written into shared memory like a NumPy array.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, shm_events = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=16,
    )

    tensor = torch.ones((1, 2), dtype=torch.float32)
    result_holder = []

    thread = threading.Thread(
        target=lambda: result_holder.extend(model(tensor)), daemon=True
    )
    thread.start()

    _wait_while(lambda: not fake_client.pending_callbacks)

    fake_client.finish_next(tensor.numpy())
    thread.join(timeout=1)
    model.close()

    assert shm_events["written"] == [
        (shm_events["created"][0][0], ((1, 2),), 0),
    ]
    assert len(result_holder) == 1
    assert np.array_equal(result_holder[0], tensor.numpy())


def test_triton_model_blocks_when_all_cpu_shared_memory_slots_are_in_use(
    fake_grpc_setup,
):
    """With one slot, a second call waits until the first request is complete, then runs.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, _ = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_min_size_bytes=16,
        shared_memory_max_size_bytes=16,
    )

    first_input = np.ones((1, 2), dtype=np.float32)
    second_input = np.full((1, 2), 2.0, dtype=np.float32)
    first_done = threading.Event()
    second_started = threading.Event()

    def run_first():
        """First call; signals when it returns."""
        model(first_input)
        first_done.set()

    def run_second():
        """Second call; signals when it starts, then blocks on the busy slot."""
        second_started.set()
        model(second_input)

    first_thread = threading.Thread(target=run_first, daemon=True)
    second_thread = threading.Thread(target=run_second, daemon=True)

    first_thread.start()
    _wait_while(lambda: len(fake_client.pending_callbacks) != 1)

    second_thread.start()
    second_started.wait(timeout=1)
    time.sleep(0.05)

    assert len(fake_client.async_infer_calls) == 1

    fake_client.finish_next(first_input)
    _wait_while(lambda: len(fake_client.pending_callbacks) != 1)

    assert first_done.wait(timeout=1)

    fake_client.finish_next(second_input)
    first_thread.join(timeout=1)
    second_thread.join(timeout=1)
    model.close()

    assert len(fake_client.async_infer_calls) == 2


def test_triton_model_grows_cpu_shared_memory_pool_up_to_maximum(fake_grpc_setup):
    """A second concurrent request gets a new buffer while the cache is below its maximum size.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, shm_events = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_min_size_bytes=16,
        shared_memory_max_size_bytes=32,
    )

    first_input = np.ones((1, 2), dtype=np.float32)
    second_input = np.full((1, 2), 2.0, dtype=np.float32)
    first_thread = threading.Thread(target=lambda: model(first_input), daemon=True)
    second_thread = threading.Thread(target=lambda: model(second_input), daemon=True)

    first_thread.start()
    _wait_while(lambda: len(fake_client.pending_callbacks) != 1)

    second_thread.start()
    _wait_while(lambda: len(fake_client.pending_callbacks) != 2)

    assert len(shm_events["created"]) == 2
    assert len(fake_client.registered_regions) == 2

    fake_client.finish_next(first_input)
    fake_client.finish_next(second_input)
    first_thread.join(timeout=1)
    second_thread.join(timeout=1)
    model.close()


def test_triton_model_shares_a_cpu_shared_memory_page_between_requests(
    fake_grpc_setup,
):
    """Two concurrent requests that fit in one buffer use it at different offsets instead of a new buffer.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, shm_events = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_min_size_bytes=32,
        shared_memory_max_size_bytes=32,
    )
    first_input = np.ones((1, 2), dtype=np.float32)
    second_input = np.full((1, 2), 2.0, dtype=np.float32)
    first_thread = threading.Thread(target=lambda: model(first_input), daemon=True)
    second_thread = threading.Thread(target=lambda: model(second_input), daemon=True)

    first_thread.start()
    _wait_while(lambda: len(fake_client.pending_callbacks) != 1)
    second_thread.start()
    _wait_while(lambda: len(fake_client.pending_callbacks) != 2)

    assert len(shm_events["created"]) == 1
    assert [call[1][0].shared_memory[2] for call in fake_client.async_infer_calls] == [
        0,
        shared_allocator_module.SHARED_MEMORY_ALIGNMENT_BYTES,
    ]

    fake_client.finish_next(first_input)
    fake_client.finish_next(second_input)
    first_thread.join(timeout=1)
    second_thread.join(timeout=1)
    model.close()


def test_triton_model_uses_dlpack_to_fill_cuda_shared_memory_pool(
    fake_grpc_setup, monkeypatch
):
    """CUDA inputs are copied into a tritonclient CUDA region through DLPack, at their own offsets.

    The region is created and registered by tritonclient, so Triton gets a handle it can open; torch's own
    IPC handle is not used.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    fake_client, _ = fake_grpc_setup
    cuda_events = {"created": [], "written": [], "destroyed": []}

    monkeypatch.setattr(
        shared_allocator_module.cuda_shared_memory,
        "create_shared_memory_region",
        lambda name, byte_size, device_id: cuda_events["created"].append(
            (name, byte_size, device_id)
        )
        or _FakeCudaRegion(name),
    )
    monkeypatch.setattr(
        shared_allocator_module.cuda_shared_memory,
        "get_raw_handle",
        lambda handle: f"raw-{handle.name}",
    )
    monkeypatch.setattr(
        shared_allocator_module.cuda_shared_memory,
        "set_shared_memory_region_from_dlpack",
        lambda handle, values: cuda_events["written"].append(
            (handle.name, handle._base_addr, tuple(value.shape for value in values))
        ),
    )
    monkeypatch.setattr(
        shared_allocator_module.cuda_shared_memory,
        "destroy_shared_memory_region",
        lambda handle: cuda_events["destroyed"].append(handle.name),
    )

    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="cuda_shared_memory",
        shared_memory_min_size_bytes=32,
        shared_memory_max_size_bytes=32,
    )
    data = np.ones((1, 2), dtype=np.float32)

    inputs, _, first_cleanup = model._build_shared_memory_request((data,), device_id=0)
    second_inputs, _, second_cleanup = model._build_shared_memory_request(
        (data,), device_id=0
    )

    assert inputs[0].shared_memory[1:] == (data.nbytes, 0)
    assert second_inputs[0].shared_memory[1:] == (
        data.nbytes,
        shared_allocator_module.SHARED_MEMORY_ALIGNMENT_BYTES,
    )
    # Flat copies: tritonclient refuses DLPack tensors with a dimension of size 1 (torch gives it the stride 1).
    assert cuda_events["written"] == [
        (cuda_events["created"][0][0], 0, ((2,),)),
        (
            cuda_events["created"][0][0],
            shared_allocator_module.SHARED_MEMORY_ALIGNMENT_BYTES,
            ((2,),),
        ),
    ]
    assert fake_client.registered_cuda_regions[0][2:] == (0, 32)

    first_cleanup()
    second_cleanup()
    model.close()
    assert cuda_events["destroyed"] == [cuda_events["created"][0][0]]


def test_triton_model_aligns_inputs_in_shared_memory(fake_grpc_setup):
    """Every input of every request starts at a multiple of the shared memory alignment (16 bytes), whatever the sizes of the others.

    An int32 input of 12 bytes followed by a float64 input used to put the float64 at byte 12; on the GPU
    that fails with CUDA error 716 ("misaligned address") and breaks the server's CUDA context.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, shm_events = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=1024,
    )
    model.input_dicts = [
        {"name": "COUNTS", "datatype": "INT32"},
        {"name": "MEASURES", "datatype": "FP64"},
    ]
    counts = np.ones((1, 3), dtype=np.int32)
    measures = np.ones((1, 4), dtype=np.float64)

    first, _, first_cleanup = model._build_shared_memory_request(
        (counts, measures), None
    )
    second, _, second_cleanup = model._build_shared_memory_request(
        (counts, measures), None
    )
    try:
        offsets = [infer_input.shared_memory[2] for infer_input in first + second]
        assert all(
            offset % shared_allocator_module.SHARED_MEMORY_ALIGNMENT_BYTES == 0
            for offset in offsets
        ), offsets
        # Input sizes are kept, so Triton reads exactly the bytes written.
        assert [infer_input.shared_memory[1] for infer_input in first] == [12, 32]
        # Each input is written where its InferInput points.
        assert [event[2] for event in shm_events["written"]] == offsets
    finally:
        # Return the ranges also when an assertion fails: close() waits for them.
        first_cleanup()
        second_cleanup()
        model.close()


def test_triton_model_del_handles_failed_initialization(monkeypatch):
    """A client that fails during construction raises the original error, not one from cleanup.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """

    class _BrokenGrpcClient:
        """gRPC client whose metadata request fails.

        Args:
            **kwargs: Constructor arguments, kept in ``self.kwargs``.
        """

        def __init__(self, **kwargs):
            """Keep the constructor arguments.

            Args:
                **kwargs: Constructor arguments, kept in ``self.kwargs``.
            """
            self.kwargs = kwargs

        def get_model_metadata(self, model_name, model_version="", client_timeout=None):
            """Fail as an unreachable server would.

            Args:
                model_name: Name of the model (not used).
                model_version: Version (not used).
                client_timeout: Deadline of the call (not used).

            Raises:
                RuntimeError: Always.
            """
            raise RuntimeError("metadata fetch failed")

    monkeypatch.setattr(
        tritongrpcclient,
        "InferenceServerClient",
        lambda **kwargs: _BrokenGrpcClient(**kwargs),
    )

    with pytest.raises(RuntimeError, match="metadata fetch failed"):
        TritonModel(
            "dns:///backend:8001",
            "demo",
            protocol="grpc",
            transfer_mode="system_shared_memory",
            shared_memory_max_size_bytes=8,
        )


def test_triton_model_grpc_keeps_request_order(fake_grpc_setup):
    """Results come back in the order of the inputs, even when the server answers the second request first.

    Callers unpack results by position, so a different order silently pairs an input with the result of
    another input.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, _ = fake_grpc_setup
    model = TritonModel("dns:///backend:8001", "demo", protocol="grpc")

    first = np.ones((1, 2), dtype=np.float32)
    second = np.full((1, 2), 2.0, dtype=np.float32)
    result_holder = []

    thread = threading.Thread(
        target=lambda: result_holder.extend(model([first, second])), daemon=True
    )
    thread.start()
    _wait_while(lambda: len(fake_client.pending_callbacks) != 2)

    fake_client.finish_at(1, second)
    fake_client.finish_at(0, first)
    thread.join(timeout=1)

    assert [result[0, 0] for result in result_holder] == [1.0, 2.0]


def test_triton_model_http_more_items_than_shared_memory_slots(fake_http_setup):
    """Over HTTP, a call whose items do not fit in the shared memory cache together finishes instead of waiting forever.

    The items are sent one after another and each answer is read before the next item takes a range, so one range
    is in use at a time (the call used to wait for ever for a range that its own earlier items held). The fake server answers every item,
    the cache holds one item of 8 bytes, and three items are sent.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    model = TritonModel(
        "backend:8000",
        "demo",
        protocol="http",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=16,
    )
    items = [np.full((1, 2), value, dtype=np.float32) for value in (1, 2, 3)]
    results = []

    worker = threading.Thread(target=lambda: results.append(model(items)), daemon=True)
    worker.start()
    worker.join(timeout=5)
    try:
        assert (
            not worker.is_alive()
        ), "3 items of 8 bytes in a 16-byte cache did not finish"
        assert len(results[0]) == 3
    finally:
        model.close()


class _FailingFirstHttpClient(_FakeHttpClient):
    """HTTP fake whose first request fails when its result is read, as when the server answers with an error."""

    def __init__(self, **kwargs):
        """Keep the constructor arguments and count the requests that are sent.

        Args:
            **kwargs: Constructor arguments, kept in ``self.kwargs``.
        """
        super().__init__(**kwargs)
        self.requests_sent = 0

    def async_infer(self, model_name, inputs, request_id=None, outputs=None, **kwargs):
        """Return a request that raises on the first call and a normal one afterwards.

        Args:
            model_name: Name of the model.
            inputs: The inputs of the request.
            request_id: Id of the request.
            outputs: The requested outputs (not used).
            **kwargs: Further arguments of the real call (not used).
        """
        self.requests_sent += 1
        if self.requests_sent > 1:
            return super().async_infer(model_name, inputs, request_id, outputs)

        class _FailingRequest:
            """A pending request whose answer is a server error."""

            def get_result(self, block=True, timeout=None):
                """Raise the error the server answered with.

                Args:
                    block: Whether to wait (not used).
                    timeout: The timeout of the call (not used).

                Raises:
                    InferenceServerException: Always.
                """
                raise InferenceServerException("server error")

        return _FailingRequest()


def test_triton_model_http_error_releases_shared_memory_of_all_requests(monkeypatch):
    """A call that fails over HTTP gives back the shared memory of every request, so close() finishes.

    When the first request of a call fails, the others used to keep their shared memory checked out, and
    close() waited for it forever: a failing test or service hung instead of reporting the error.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    fake_client = _FailingFirstHttpClient()
    _patch_client(monkeypatch, tritonhttpclient, fake_client)
    _patch_system_shared_memory(monkeypatch)
    model = TritonModel(
        "backend:8000",
        "demo",
        protocol="http",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=1024,
    )
    items = [np.ones((1, 2), dtype=np.float32) for _ in range(3)]

    with pytest.raises(InferenceServerException, match="server error"):
        model(items)

    closer = threading.Thread(target=model.close, daemon=True)
    closer.start()
    closer.join(timeout=1)
    try:
        assert (
            not closer.is_alive()
        ), "close() waits for shared memory that was never released"
    finally:
        # Release what the failed call left checked out, so that the waiting thread can finish.
        allocator = model._shared_memory_allocator
        with allocator._condition:
            for buffer in allocator._buffers:
                buffer.free_ranges = [(0, buffer.size_bytes)]
            allocator._condition.notify_all()
        closer.join(timeout=1)


def _start_call(model, data, outcome):
    """Run ``model(data)`` in a daemon thread; the result or the raised error is appended to ``outcome``.

    A daemon thread cannot keep the test process alive when the test fails before the call finishes.

    Args:
        model: The ``TritonModel`` to call.
        data: The argument of the call.
        outcome: The list that gets the result or the error.

    Returns:
        The started thread.
    """

    def run():
        """Call the model; keep the result, or the error it raised."""
        try:
            outcome.append(model(data))
        except Exception as error:
            outcome.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


@pytest.mark.parametrize(
    "timeout_arguments, expected_timeout",
    [
        pytest.param({}, 15.0, id="default"),
        pytest.param({"timeout_seconds": 2.5}, 2.5, id="given"),
    ],
)
@pytest.mark.parametrize("protocol", ["grpc", "http"])
def test_triton_model_applies_the_timeout_to_every_request(
    request, protocol, timeout_arguments, expected_timeout
):
    """Every request is sent with the model's timeout: 15 seconds by default.

    Without a timeout a server that never answers blocks the caller forever; there is always one. gRPC gets the deadline when
    the request is sent, HTTP when its result is awaited.

    Args:
        request: The pytest request; ``request.param`` is the parameter of the current run.
        protocol: ``http`` or ``grpc``.
        timeout_arguments: Arguments that set the timeout of the client.
        expected_timeout: The timeout that every request must get.
    """
    fake_client, _ = request.getfixturevalue(f"fake_{protocol}_setup")
    model = TritonModel("backend:8000", "demo", protocol=protocol, **timeout_arguments)
    outcome = []

    thread = _start_call(model, np.ones((1, 2), dtype=np.float32), outcome)
    if protocol == "grpc":
        _wait_while(lambda: not fake_client.pending_callbacks)
        fake_client.finish_next(np.zeros((1, 2), dtype=np.float32))
    thread.join(timeout=5)

    assert not thread.is_alive() and not isinstance(outcome[0], Exception)
    if protocol == "grpc":
        assert [
            call[3]["client_timeout"] for call in fake_client.async_infer_calls
        ] == [expected_timeout]
    else:
        assert fake_client.result_timeouts == [expected_timeout]


def test_triton_model_grpc_deadline_error_reaches_the_caller_and_frees_the_cache(
    fake_grpc_setup,
):
    """When gRPC reports that the deadline passed, the call raises that error and its cache range is free again.

    The cache holds one request. If the failed request kept its range, the second call would wait for it
    forever.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, _ = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=16,
    )
    data = np.ones((1, 2), dtype=np.float32)
    first_outcome, second_outcome = [], []

    first = _start_call(model, data, first_outcome)
    _wait_while(lambda: len(fake_client.pending_callbacks) != 1)
    fake_client.fail_next(InferenceServerException("Deadline Exceeded"))
    first.join(timeout=5)

    assert isinstance(first_outcome[0], InferenceServerException)
    assert "Deadline Exceeded" in str(first_outcome[0])

    second = _start_call(model, data, second_outcome)
    _wait_while(lambda: len(fake_client.pending_callbacks) != 1)
    fake_client.finish_next(data)
    second.join(timeout=5)
    assert np.array_equal(second_outcome[0][0], data)
    model.close()


def test_http_item_that_cannot_be_sent_releases_the_items_already_sent(monkeypatch):
    """When item 2 of a call cannot be sent over HTTP, the shared memory of item 1 is given back.

    The failed call used to keep item 1's range for ever: after enough bad calls the cache was full and the
    next call, and close(), waited without end.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """

    class FailsOnSecondSend(_FakeHttpClient):
        """HTTP fake that cannot send its second request."""

        def async_infer(
            self, model_name, inputs, request_id=None, outputs=None, **kwargs
        ):
            """Send the first request; fail like a broken connection on the second.

            Args:
                model_name: Name of the model.
                inputs: The inputs of the request.
                request_id: Id of the request.
                outputs: The requested outputs.
                **kwargs: Other arguments (not used).

            Returns:
                The request of the parent fake, for the first call.

            Raises:
                RuntimeError: On the second call.
            """
            self.sent = getattr(self, "sent", 0) + 1
            if self.sent == 2:
                raise RuntimeError("connection reset")
            return super().async_infer(model_name, inputs, request_id, outputs)

    _patch_client(monkeypatch, tritonhttpclient, FailsOnSecondSend())
    _patch_system_shared_memory(monkeypatch)
    model = TritonModel(
        "backend:8000",
        "demo",
        protocol="http",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=1024,
    )
    items = [np.ones((1, 2), dtype=np.float32) for _ in range(2)]

    with pytest.raises(RuntimeError, match="connection reset"):
        model(items)

    allocator = model._shared_memory_allocator
    try:
        assert not any(
            allocator._buffer_is_in_use(buffer) for buffer in allocator._buffers
        ), "the range of the item already sent is still checked out"
    finally:
        # Hand back whatever the call left checked out, so that a regression fails this test instead of
        # hanging in close().
        for buffer in allocator._buffers:
            buffer.free_ranges = [(0, buffer.size_bytes)]
        model.close()


def test_compression_reaches_every_grpc_request(fake_grpc_setup):
    """``compression="gzip"`` is passed to the gRPC client with every request.

    The end-to-end test with a real server compares outputs only, which are the same when the option is
    ignored; this test sees the option itself.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, _ = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001", "demo", protocol="grpc", compression="gzip"
    )
    outcome = []

    thread = _start_call(model, [np.ones((1, 2), dtype=np.float32)] * 2, outcome)
    _wait_while(lambda: len(fake_client.pending_callbacks) != 2)
    fake_client.finish_next(np.zeros((1, 2), dtype=np.float32))
    fake_client.finish_next(np.zeros((1, 2), dtype=np.float32))
    thread.join(timeout=5)

    assert [
        call[3]["compression_algorithm"] for call in fake_client.async_infer_calls
    ] == [
        "gzip",
        "gzip",
    ]


def test_compression_reaches_every_http_request(fake_http_setup):
    """``compression="gzip"`` is passed to the HTTP client, for the request body and for the response.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, _ = fake_http_setup
    model = TritonModel("backend:8000", "demo", protocol="http", compression="gzip")

    model([np.ones((1, 2), dtype=np.float32)] * 2)

    assert (
        fake_client.async_infer_kwargs
        == [
            {
                "request_compression_algorithm": "gzip",
                "response_compression_algorithm": "gzip",
            }
        ]
        * 2
    )


def test_cuda_shared_memory_refuses_a_tensor_of_the_wrong_dtype(
    fake_grpc_setup, monkeypatch
):
    """A tensor whose dtype is not the model input's is refused, instead of being reinterpreted by the server.

    The model input is FP32. An int32 tensor has the same size, so the server would read its bytes as floats
    and answer with a wrong result and no error. The check runs before the CUDA copy, so CPU tensors show it;
    building a request at all is made a failure of the test.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="cuda_shared_memory",
        shared_memory_max_size_bytes=64,
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def no_request(*arguments, **options):
        """Fail the test: a request must not be built for a tensor of the wrong dtype.

        Args:
            *arguments: Arguments of the request (not used).
            **options: Further arguments of the request (not used).
        """
        pytest.fail("a request was built for a tensor of the wrong dtype")

    model._build_shared_memory_request = no_request
    wrong = torch.ones((1, 2), dtype=torch.int32)

    with pytest.raises(
        ValueError, match=r"input 'INPUT__0' of the model is FP32.*int32"
    ):
        model._build_torch_request(wrong)


@pytest.mark.parametrize("protocol", ["grpc", "http"])
def test_a_call_without_items_sends_nothing_and_gives_empty_outputs(
    fake_grpc_setup, fake_http_setup, protocol
):
    """No items give an empty list for the single output; no request is sent.

    The call used to fail with an IndexError while it looked at the first item of the first input.

    Args:
        fake_grpc_setup: Fake gRPC client.
        fake_http_setup: Fake HTTP client.
        protocol: Protocol under test.
    """
    fake_client = (fake_grpc_setup if protocol == "grpc" else fake_http_setup)[0]
    model = TritonModel("localhost:1", "demo", protocol=protocol)

    assert model([]) == []

    assert not getattr(
        fake_client, "async_infer_calls", []
    ) and not fake_client.__dict__.get("request_ids", [])


def test_request_mode_refuses_tensors_that_are_not_on_the_cpu(fake_http_setup):
    """A torch tensor outside host memory (the meta device stands in for a GPU here) is refused in the request mode with a message that names the mode and the way out.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    model = TritonModel("localhost:1", "demo")

    with pytest.raises(
        ValueError, match="transfer_mode='request' does not support CUDA tensors"
    ):
        model(torch.zeros(1, 2, device="meta"))


def test_http_request_ids_are_unique_across_threads(fake_http_setup):
    """Threads sharing one client never send two requests with the same id (the counter is atomic).

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client = fake_http_setup[0]
    model = TritonModel("localhost:1", "demo")
    data = [np.zeros((1, 2), dtype=np.float32)] * 25

    threads = [
        threading.Thread(target=lambda: model(data), daemon=True) for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert len(fake_client.request_ids) == 200
    assert len(set(fake_client.request_ids)) == 200


@pytest.mark.parametrize(
    "arguments, message",
    [
        ((), "No inputs provided to the model"),
        (
            (np.zeros((1, 2), np.float32), [np.zeros((1, 2), np.float32)]),
            "all inputs as lists or just a single",
        ),
        (
            ([np.zeros((1, 2), np.float32)], (1, 2)),
            "all inputs as lists or just a single",
        ),
        (
            ([np.zeros((1, 2), np.float32)] * 2, [np.zeros((1, 2), np.float32)] * 3),
            "same number of items",
        ),
    ],
    ids=["no input", "array next to a list", "tuple as input", "lists of other length"],
)
def test_a_call_with_inputs_that_do_not_belong_together_is_refused(
    fake_http_setup, arguments, message
):
    """Inputs must be all lists or all arrays (one request), with the same number of items each.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
        arguments: The arguments of the call.
        message: Part of the expected error message.
    """
    model = TritonModel("localhost:1", "demo")

    with pytest.raises(ValueError, match=message):
        model(*arguments)


def test_a_torch_tensor_on_the_cpu_is_sent_like_an_array(fake_http_setup):
    """A CPU tensor is converted to NumPy and sent in the request body, as an array would be.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    model = TritonModel("localhost:1", "demo")

    result = model(torch.ones(1, 2))

    assert len(result) == 1


def test_modes_and_sizes_that_make_no_sense_are_refused(fake_http_setup):
    """An unknown transfer mode, a protocol that does not exist, shared memory sizes that make no sense and a zero
    timeout are named in the error.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    with pytest.raises(ValueError, match="Cannot find transfer_mode nonsense"):
        TritonModel("localhost:1", "demo", transfer_mode="nonsense")
    with pytest.raises(ValueError, match="Cannot find protocol carrier"):
        TritonModel("localhost:1", "demo", protocol="carrier")
    with pytest.raises(
        ValueError, match="shared_memory_min_size_bytes must be greater than 0"
    ):
        TritonModel(
            "localhost:1",
            "demo",
            transfer_mode="system_shared_memory",
            shared_memory_min_size_bytes=0,
            shared_memory_max_size_bytes=16,
        )
    with pytest.raises(
        ValueError, match="shared_memory_max_size_bytes must be greater than or equal"
    ):
        TritonModel(
            "localhost:1",
            "demo",
            transfer_mode="system_shared_memory",
            shared_memory_min_size_bytes=2,
            shared_memory_max_size_bytes=1,
        )
    with pytest.raises(ValueError, match="shared_memory_max_size_bytes is required"):
        TritonModel("localhost:1", "demo", transfer_mode="system_shared_memory")
    with pytest.raises(ValueError, match="size limits can only be set"):
        TritonModel("localhost:1", "demo", shared_memory_max_size_bytes=8)
    with pytest.raises(ValueError, match="timeout_seconds must be greater than 0"):
        TritonModel("localhost:1", "demo", timeout_seconds=0)


@pytest.fixture
def cuda_model(monkeypatch, fake_http_setup):
    """Give a ``TritonModel`` in the CUDA shared memory mode, with a fake CUDA module behind its allocator.

    Args:
        monkeypatch: The pytest fixture that undoes the replacement after the test.
        fake_http_setup: Replaces the HTTP client by a fake.

    Returns:
        The client.
    """
    monkeypatch.setattr(
        shared_allocator_module,
        "cuda_shared_memory",
        type("FakeCuda", (), {})(),
    )
    return TritonModel(
        "localhost:1",
        "demo",
        transfer_mode="cuda_shared_memory",
        shared_memory_max_size_bytes=64,
    )


def test_cuda_mode_takes_only_tensors_on_a_cuda_device(cuda_model):
    """Arrays and CPU tensors are refused in the CUDA mode with the reason: the data must already be on the GPU.

    Args:
        cuda_model: A ``TritonModel`` in the CUDA shared memory mode, on fakes.
    """
    with pytest.raises(ValueError, match="requires torch.Tensor inputs"):
        cuda_model(np.zeros((1, 2), np.float32))
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        cuda_model._request_builder(torch.zeros(1, 2))


def test_cuda_mode_refuses_a_tensor_of_another_dtype_than_the_input(cuda_model):
    """The bytes are sent as they are, so a float64 tensor for a float32 input is refused and the input named.

    Args:
        cuda_model: A ``TritonModel`` in the CUDA shared memory mode, on fakes.
    """
    with pytest.raises(ValueError, match="input 'INPUT__0' of the model is FP32"):
        cuda_model._check_tensor_dtypes((torch.zeros(1, 2, dtype=torch.float64),))

    cuda_model._check_tensor_dtypes((torch.zeros(1, 2, dtype=torch.float32),))


def test_cuda_tensors_of_one_call_must_share_a_device(cuda_model):
    """Inputs of one request that sit on two GPUs cannot go into one shared memory range.

    Args:
        cuda_model: A ``TritonModel`` in the CUDA shared memory mode, on fakes.
    """
    first = type(
        "T", (), {"device": type("D", (), {"index": 0})(), "dtype": torch.float32}
    )()
    second = type(
        "T", (), {"device": type("D", (), {"index": 1})(), "dtype": torch.float32}
    )()

    with pytest.raises(ValueError, match="must be on the same device"):
        cuda_model._build_torch_request(first, second)


def test_a_failure_while_filling_a_request_gives_the_range_back(
    fake_http_setup, monkeypatch
):
    """If writing an input fails, the range is released, so the cache does not lose capacity to the failure.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    model = TritonModel(
        "localhost:1",
        "demo",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=64,
    )
    released = []
    real_release = model._shared_memory_allocator.release

    def release_and_record(allocation):
        """Record the release and do it, so the cache is free again when the model is closed.

        Args:
            allocation: The range that is released.
        """
        released.append(allocation)
        real_release(allocation)

    monkeypatch.setattr(model._shared_memory_allocator, "release", release_and_record)
    monkeypatch.setattr(
        model._shared_memory_allocator,
        "write",
        lambda *args: (_ for _ in ()).throw(OSError("disk full")),
    )

    with pytest.raises(OSError, match="disk full"):
        model._build_shared_memory_request((np.zeros(2, np.float32),), None)

    assert len(released) == 1


def test_a_failure_to_send_an_item_cleans_up_and_raises(fake_http_setup):
    """When the client refuses to send an item over HTTP, its own range is released and the error reaches the caller.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client = fake_http_setup[0]
    fake_client.async_infer = lambda *args, **kwargs: (_ for _ in ()).throw(
        OSError("connection reset")
    )
    model = TritonModel(
        "localhost:1",
        "demo",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=64,
    )

    with pytest.raises(OSError, match="connection reset"):
        model([np.zeros((1, 2), np.float32)])

    model.close()


def test_a_failure_to_send_an_item_over_grpc_cleans_up_and_raises(fake_grpc_setup):
    """The same over gRPC: the error is raised and the shared memory range of the item is given back.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client = fake_grpc_setup[0]
    fake_client.async_infer = lambda *args, **kwargs: (_ for _ in ()).throw(
        OSError("connection reset")
    )
    model = TritonModel(
        "localhost:1",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=64,
    )

    with pytest.raises(OSError, match="connection reset"):
        model([np.zeros((1, 2), np.float32)])

    model.close()


def test_the_first_error_among_grpc_results_is_raised(fake_grpc_setup):
    """If any request of a call failed, the call raises that error, not a partial result.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client = fake_grpc_setup[0]
    model = TritonModel("localhost:1", "demo", protocol="grpc")
    data = [np.zeros((1, 2), np.float32)] * 2
    outcome = []
    thread = threading.Thread(target=lambda: _record(outcome, model, data), daemon=True)
    thread.start()
    _wait_while(lambda: len(fake_client.pending_callbacks) < 2)

    fake_client.finish_at(0, np.zeros((1, 2), np.float32))
    fake_client.fail_next(InferenceServerException("model is gone"))
    thread.join(timeout=5)

    assert isinstance(outcome[0], InferenceServerException)


def _record(outcome, model, data):
    """Call the model and store the result or the exception, for a test that runs the call in a thread.

    Args:
        outcome: The list that gets the result or the error.
        model: The ``TritonModel`` to call.
        data: The argument of the call.
    """
    try:
        outcome.append(model(data))
    except Exception as error:
        outcome.append(error)


def test_a_failed_answer_stops_the_http_call_and_gives_the_memory_back(
    fake_http_setup,
):
    """Item 1 is sent and its answer fails: the error reaches the caller, item 2 is never sent, and the cache is free.

    Items go one at a time over HTTP, so a failure of one item must not leave its range checked out (``close``
    would then wait for it) and must not start the next item.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client = fake_http_setup[0]
    sent = []

    class Doomed:
        """A request whose result fails when asked for."""

        def get_result(self, block=True, timeout=None):
            """Fail like a connection that dropped.

            Args:
                block: Whether to wait (not used).
                timeout: The timeout of the call (not used).

            Raises:
                OSError: Always.
            """
            sent.append("asked")
            raise OSError("dropped")

    def async_infer(model_name, inputs, request_id=None, outputs=None, **kwargs):
        """Accept the first item; a second item would be a bug.

        Args:
            model_name: Name of the model (not used).
            inputs: The inputs of the request (not used).
            request_id: Id of the request (not used).
            outputs: The requested outputs (not used).
            **kwargs: Other arguments (not used).

        Returns:
            A request whose ``get_result`` fails.
        """
        sent.append("sent")
        return Doomed()

    fake_client.async_infer = async_infer
    model = TritonModel(
        "localhost:1",
        "demo",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=64,
    )

    with pytest.raises(OSError, match="dropped"):
        model([np.zeros((1, 2), np.float32)] * 2)

    assert sent == ["sent", "asked"]
    model.close()


def test_a_gRPC_model_sends_one_request_at_a_time(fake_grpc_setup):
    """Threads sharing a gRPC model are never inside the client's ``async_infer`` together.

    tritonclient keeps the future of the request it is sending in an attribute of the client; two threads in
    ``async_infer`` at once can attach one thread's callback to the other thread's request, and then a call returns
    the result of another call. The fake client counts how many threads are inside at the same time.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client = fake_grpc_setup[0]
    inside, most = [0], [0]
    guard = threading.Lock()

    def async_infer(model_name, inputs, callback, outputs=None, **kwargs):
        """Count the threads in here, linger so that a second one would arrive, then answer.

        Args:
            model_name: Name of the model.
            inputs: The inputs of the request.
            callback: Function that gets the result.
            outputs: The requested outputs (not used).
            **kwargs: Further arguments of the real call (not used).
        """
        with guard:
            inside[0] += 1
            most[0] = max(most[0], inside[0])
        time.sleep(0.02)
        with guard:
            inside[0] -= 1
        callback(_FakeInferResult("OUTPUT__0", np.zeros((1, 2), np.float32)), None)

    fake_client.async_infer = async_infer
    model = TritonModel("localhost:1", "demo", protocol="grpc")
    data = [np.zeros((1, 2), np.float32)] * 3

    threads = [
        threading.Thread(target=lambda: model(data), daemon=True) for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert most[0] == 1


def test_closing_with_a_range_still_checked_out_fails_instead_of_waiting_for_ever(
    fake_http_setup,
):
    """A range that is never given back makes ``close`` raise after twice the request timeout, with nothing destroyed.

    It used to wait without limit, and a failed test whose model was collected later hung the whole run in
    ``__del__``. The range is released afterwards, so the model closes cleanly.

    Args:
        fake_http_setup: Replaces the HTTP client by a fake; gives the fake client and the recorded shared memory events.
    """
    model = TritonModel(
        "localhost:1",
        "demo",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=64,
        timeout_seconds=0.05,
    )
    allocation = model._shared_memory_allocator.acquire(16)

    with pytest.raises(TimeoutError, match="still checked out"):
        model.close()

    model._shared_memory_allocator.release(allocation)
    model.close()


def test_every_grpc_call_has_a_deadline(fake_grpc_setup):
    """The metadata request and the registration and release of shared memory carry the timeout of the model.

    A gRPC call has no deadline unless one is given: a server that accepts the connection and never answers
    would block the constructor, or the cache lock with every thread that waits for it, for ever.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, _ = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=32,
        timeout_seconds=7,
    )
    data = np.ones((1, 2), dtype=np.float32)
    thread = threading.Thread(target=lambda: model(data), daemon=True)
    thread.start()
    _wait_while(lambda: not fake_client.pending_callbacks)
    fake_client.finish_next(data)
    thread.join(timeout=1)
    model.close()

    calls = {call for call, _ in fake_client.client_timeouts}
    assert calls == {
        "get_model_metadata",
        "register_system_shared_memory",
        "unregister_system_shared_memory",
    }
    assert {deadline for _, deadline in fake_client.client_timeouts} == {7}


def test_deleting_a_model_does_not_wait_for_a_range_in_use(fake_grpc_setup):
    """``__del__`` returns at once when a request still holds a range, instead of waiting twice the timeout.

    The wait would block whichever thread runs the garbage collector, at an unpredictable moment. The explicit
    ``close`` keeps its wait.

    Args:
        fake_grpc_setup: Replaces the gRPC client by a fake; gives the fake client and the recorded shared memory events.
    """
    fake_client, _ = fake_grpc_setup
    model = TritonModel(
        "dns:///backend:8001",
        "demo",
        protocol="grpc",
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=32,
        timeout_seconds=30,
    )
    data = np.ones((1, 2), dtype=np.float32)
    thread = threading.Thread(target=lambda: model(data), daemon=True)
    thread.start()
    _wait_while(lambda: not fake_client.pending_callbacks)

    started = time.monotonic()
    model.__del__()
    waited = time.monotonic() - started

    fake_client.finish_next(data)
    thread.join(timeout=1)
    model.close()
    assert waited < 5, "__del__ waited for the range in use (the wait would be 60 s)"
