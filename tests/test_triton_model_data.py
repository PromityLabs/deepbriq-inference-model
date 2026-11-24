"""Tests of the data that TritonModel sends and receives, with a fake server that computes a function of its inputs.

The other fake-client tests check requests, cleanup and ordering of calls but answer constants. Here the fake server
decodes what it receives (from the request body or from the shared memory it was pointed to) and answers
``X = 2 * A`` and ``Y = B + 1``, so a swapped input, a swapped output, a reversed list of items, a dropped dtype
conversion or a wrong shared memory offset changes the answer. The model has two inputs of different dtype and two
outputs of different dtype, and every item of a call differs from the others.
"""

import time
import warnings

import numpy as np
import pytest
import torch
import tritonclient.grpc as tritongrpcclient
import tritonclient.http as tritonhttpclient

import deepbriq_inference_model.models.shared_memory_allocator as allocator_module
from deepbriq_inference_model.models import TritonModel

NUMPY_TYPES = {"FP32": np.float32, "INT32": np.int32}


class _Input:
    """Stand-in for InferInput: keeps the array of a request body, or where in shared memory the data is."""

    def __init__(self, name, shape, datatype):
        """Remember the name, the shape and the type of the input.

        Args:
            name: Input name.
            shape: Shape.
            datatype: Triton data type string.
        """
        self.name, self.shape, self.datatype = name, tuple(shape), datatype
        self.array = None
        self.shared = None

    def set_data_from_numpy(self, array):
        """Keep the array that would travel in the request body.

        Args:
            array: The array.
        """
        self.array = array

    def set_shared_memory(self, region, size, offset):
        """Keep the region name, the byte size and the offset the input points to.

        Args:
            region: Name of the shared memory region.
            size: Size in bytes.
            offset: Offset in bytes.
        """
        self.shared = (region, size, offset)


class _Output:
    """Stand-in for InferRequestedOutput."""

    def __init__(self, name):
        """Remember the name of the output.

        Args:
            name: Output name.
        """
        self.name = name


class _Result:
    """The answer of the fake server: output arrays by name."""

    def __init__(self, arrays):
        """Remember the output arrays.

        Args:
            arrays: Output arrays by name.
        """
        self.arrays = arrays

    def as_numpy(self, name):
        """Give the array of an output.

        Args:
            name: Name of the output.

        Returns:
            The array.
        """
        return self.arrays[name]


class _FakeServer:
    """A Triton client that answers X = 2 * A and Y = B + 1 for every request, whatever the protocol."""

    def __init__(self, protocol, regions):
        """Remember the protocol and the shared memory regions, and start an empty record of headers.

        Args:
            protocol: ``http`` or ``grpc``.
            regions: Shared memory regions by name, filled by the fake shared memory functions.
        """
        self.protocol, self.regions = protocol, regions
        # The ``headers`` of every call that the client made to the server, by method name.
        self.headers_seen = []

    def get_model_metadata(self, model_name, model_version="", **kwargs):
        """Give the metadata of the fake model: inputs A (FP32) and B (INT32), outputs X (FP32) and Y (INT32).

        Args:
            model_name: Name of the model.
            model_version: Version (not used).
            **kwargs: Other arguments of the call; ``headers`` is recorded.

        Returns:
            A dictionary for HTTP, an object with the same fields for gRPC.
        """
        self.headers_seen.append(("metadata", kwargs.get("headers")))
        spec = [("A", "FP32"), ("B", "INT32")], [("X", "FP32"), ("Y", "INT32")]
        if self.protocol == "http":
            return {
                "inputs": [
                    {"name": n, "datatype": t, "shape": [-1]} for n, t in spec[0]
                ],
                "outputs": [
                    {"name": n, "datatype": t, "shape": [-1]} for n, t in spec[1]
                ],
            }
        make = lambda n, t: type(
            "T", (), {"name": n, "datatype": t, "shape": [-1]}
        )()  # noqa: E731
        return type(
            "M",
            (),
            {
                "name": model_name,
                "platform": "x",
                "versions": ["1"],
                "inputs": [make(n, t) for n, t in spec[0]],
                "outputs": [make(n, t) for n, t in spec[1]],
            },
        )()

    def register_system_shared_memory(self, *args, **kwargs):
        """Accept the registration.

        Args:
            *args: Further arguments of the real call (not used).
            **kwargs: Further arguments of the real call (not used).
        """
        self.headers_seen.append(("register", kwargs.get("headers")))

    def unregister_system_shared_memory(self, *args, **kwargs):
        """Accept the release.

        Args:
            *args: Further arguments of the real call (not used).
            **kwargs: Further arguments of the real call (not used).
        """
        self.headers_seen.append(("unregister", kwargs.get("headers")))

    def _answer(self, inputs):
        """Decode the inputs of a request and compute the outputs: X is twice A, Y is B plus one.

        Args:
            inputs: The inputs of the request, with their data in the body or in shared memory.

        Returns:
            The result object that the client reads.
        """
        decoded = {}
        for item in inputs:
            if item.array is not None:
                # A real server reads the body as the declared type; another dtype would be garbage or an error.
                assert item.array.dtype == NUMPY_TYPES[item.datatype], item.name
                decoded[item.name] = item.array
            else:
                region, size, offset = item.shared
                raw = bytes(self.regions[region][offset : offset + size])
                decoded[item.name] = np.frombuffer(
                    raw, NUMPY_TYPES[item.datatype]
                ).reshape(item.shape)
        return _Result({"X": decoded["A"] * 2, "Y": decoded["B"] + 1})

    def async_infer(
        self, model_name, inputs, callback=None, outputs=None, request_id=None, **kwargs
    ):
        """Answer a request: for gRPC through the callback at once, for HTTP with a request that holds the answer.

        Args:
            model_name: Name of the model (not used).
            inputs: The inputs of the request.
            callback: Function that gets the result (gRPC).
            outputs: The requested outputs (not used).
            request_id: Id of the request (not used).
            **kwargs: Other arguments of the call; ``headers`` is recorded.

        Returns:
            None for gRPC, an object with ``get_result`` for HTTP.
        """
        self.headers_seen.append(("infer", kwargs.get("headers")))
        result = self._answer(inputs)
        if self.protocol == "grpc":
            callback(result, None)
            return None
        return type(
            "Request", (), {"get_result": lambda self, block=True, timeout=None: result}
        )()


@pytest.fixture(params=["http", "grpc"])
def protocol(request):
    """Give the protocol that the test runs with.

    Args:
        request: Carries the parameter.

    Returns:
        ``http`` or ``grpc``.
    """
    return request.param


@pytest.fixture
def fake_server(monkeypatch, protocol):
    """Install the fake server and a shared memory that really stores the bytes written to it.

    Args:
        monkeypatch: The pytest fixture that undoes the replacement after the test.
        protocol: ``http`` or ``grpc``.

    Returns:
        The fake server, to read what it received.
    """
    regions = {}
    server = _FakeServer(protocol, regions)
    module = tritonhttpclient if protocol == "http" else tritongrpcclient
    monkeypatch.setattr(module, "InferenceServerClient", lambda **kwargs: server)
    monkeypatch.setattr(module, "InferInput", _Input)
    monkeypatch.setattr(module, "InferRequestedOutput", _Output)
    memory = allocator_module.system_shared_memory
    monkeypatch.setattr(
        memory,
        "create_shared_memory_region",
        lambda name, key, size, create_only=False: regions.setdefault(
            name, bytearray(size)
        )
        is None
        or {"name": name},
    )

    def write(handle, values, offset=0):
        """Store the bytes of each value at the offset, like the real region does.

        Args:
            handle: The region.
            values: The arrays to store, one after another.
            offset: Where the first value starts.
        """
        for value in values:
            data = np.ascontiguousarray(value).tobytes()
            regions[handle["name"]][offset : offset + len(data)] = data
            offset += len(data)

    monkeypatch.setattr(memory, "set_shared_memory_region", write)
    monkeypatch.setattr(memory, "destroy_shared_memory_region", lambda handle: None)
    return server


def _items(count=3):
    """Make test items that all differ: A of two floats, B of three integers.

    Args:
        count: Number of items.

    Returns:
        The list of A arrays and the list of B arrays.
    """
    return (
        [np.array([k + 1.5, -k - 0.25], np.float32) for k in range(count)],
        [np.arange(3, dtype=np.int32) + 10 * k for k in range(count)],
    )


def _model(protocol, mode):
    """Create a ``TritonModel`` on the fake server in the given transfer mode.

    Args:
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode.

    Returns:
        The client.
    """
    options = {} if mode == "request" else {"shared_memory_max_size_bytes": 256}
    return TritonModel(
        "fake:1", "demo", protocol=protocol, transfer_mode=mode, **options
    )


MODES = ["request", "system_shared_memory"]


@pytest.mark.parametrize("mode", MODES)
def test_every_item_gets_its_own_result_for_the_right_input_and_output(
    fake_server, protocol, mode
):
    """Three different items give three results: output X of A doubled and output Y of B plus one, in item order.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
    """
    a, b = _items()
    model = _model(protocol, mode)

    x, y = model(a, b)

    assert len(x) == len(y) == 3
    for k in range(3):
        np.testing.assert_array_equal(x[k], a[k] * 2)
        np.testing.assert_array_equal(y[k], b[k] + 1)
    model.close()


@pytest.mark.parametrize("mode", MODES)
def test_a_dtype_that_loses_nothing_is_converted_before_it_is_sent(
    fake_server, protocol, mode
):
    """A float16 array for the FP32 input and an int16 array for the INT32 input are converted before they are sent.

    The server decodes the bytes with the dtype it declares, so a missing conversion gives garbage, not an error.
    Both conversions are safe in NumPy's sense: every value is kept.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
    """
    a, b = _items()
    model = _model(protocol, mode)
    a16 = [item.astype(np.float16) for item in a]
    b16 = [item.astype(np.int16) for item in b]

    x, y = model(a16, b16)

    for k in range(3):
        np.testing.assert_array_equal(x[k], a16[k].astype(np.float32) * 2)
        np.testing.assert_array_equal(y[k], b16[k].astype(np.int32) + 1)
    model.close()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "wrong_a, wrong_b, input_name",
    [
        (np.float64, np.int32, "'A'"),
        (np.float32, np.int64, "'B'"),
        (np.object_, np.int32, "'A'"),
    ],
    ids=["float64-for-float32", "int64-for-int32", "object-for-float32"],
)
def test_a_dtype_that_can_lose_values_is_refused(
    fake_server, protocol, mode, wrong_a, wrong_b, input_name
):
    """A conversion that can change values (float64 to float32, int64 to int32, objects to numbers) is an error.

    ``300.0`` sent to a uint8 input used to arrive as 44 and NaN as 0, without a message.
    The message names the input and both dtypes, and nothing is sent.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
        wrong_a: A value for input A that cannot be converted without loss, or None.
        wrong_b: A value for input B that cannot be converted without loss, or None.
        input_name: Name of the input that the message must name.
    """
    a, b = _items()
    model = _model(protocol, mode)

    with pytest.raises(ValueError, match=f"input {input_name}.*can lose values"):
        model(
            [item.astype(wrong_a) for item in a], [item.astype(wrong_b) for item in b]
        )
    model.close()


@pytest.mark.parametrize("mode", MODES)
def test_cpu_tensors_are_sent_like_arrays_and_in_order(fake_server, protocol, mode):
    """Lists of CPU tensors give the same results, item by item, as lists of arrays.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
    """
    a, b = _items()
    model = _model(protocol, mode)

    x, y = model(
        [torch.from_numpy(item) for item in a], [torch.from_numpy(item) for item in b]
    )

    for k in range(3):
        np.testing.assert_array_equal(x[k], a[k] * 2)
        np.testing.assert_array_equal(y[k], b[k] + 1)
    model.close()


def test_a_single_array_is_one_request(fake_server, protocol):
    """One array per input (not lists) is one request and gives one item of each output.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
    """
    a, b = _items(1)
    model = _model(protocol, "request")

    x, y = model(a[0], b[0])

    np.testing.assert_array_equal(x[0], a[0] * 2)
    np.testing.assert_array_equal(y[0], b[0] + 1)


@pytest.mark.parametrize("mode", MODES)
def test_outputs_can_be_read_by_name_and_by_position(fake_server, protocol, mode):
    """The result of a call with two outputs unpacks by position and reads by the names the server declares.

    Reading by name must give the same arrays as the position of that name (X first, Y second), and the call
    with no items must carry the names too.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
    """
    a, b = _items()
    model = _model(protocol, mode)

    result = model(a, b)
    empty = model([], [])

    assert result.names == ("X", "Y") == empty.names
    for k in range(3):
        np.testing.assert_array_equal(result["X"][k], a[k] * 2)
        np.testing.assert_array_equal(result["Y"][k], b[k] + 1)
    assert result["X"] is result[0] and result["Y"] is result[1]
    model.close()


@pytest.mark.parametrize("mode", MODES)
def test_a_call_that_does_not_fit_the_model_metadata_is_refused_before_anything_is_sent(
    fake_server, protocol, mode
):
    """A wrong number of inputs, or an item of another shape than the metadata gives, raises a clear ``ValueError``.

    The server would pair the inputs by name and ignore an extra one, and it answers a wrong shape with an error of
    its own. The fake model has the inputs A and B of shape ``[-1]``, so a third input and an item with two
    dimensions are both wrong; no request may reach the server.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
    """
    a, b = _items()
    model = _model(protocol, mode)

    with pytest.raises(ValueError, match=r"takes 2 input\(s\) \['A', 'B'\], got 3"):
        model(a, b, b)
    with pytest.raises(ValueError, match=r"input 'B' must have shape \(-1,\)"):
        model(a, [item[None] for item in b])

    assert not [call for call, _ in fake_server.headers_seen if call == "infer"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("tensors_first", [True, False])
def test_numpy_arrays_and_torch_tensors_in_one_call_are_refused(
    fake_server, protocol, mode, tensors_first
):
    """A call that mixes NumPy arrays and torch tensors raises one clear ``ValueError``, whichever comes first.

    The request is built from the kind of the first value, so a mixed call used to fail with an
    ``AttributeError`` (tensors first) or be sent wrongly (arrays first).

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
        tensors_first: Whether the tensors come before the arrays in the call.
    """
    a, b = _items()
    model = _model(protocol, mode)

    if tensors_first:
        arguments = ([torch.from_numpy(array) for array in a], b)
    else:
        arguments = (a, [torch.from_numpy(array) for array in b])

    with pytest.raises(ValueError, match="all as NumPy arrays or all as torch tensors"):
        model(*arguments)
    model.close()


# --- limits, headers, verbose mode, answers of the server, a client that never answers ---------------------------


@pytest.mark.parametrize("mode", MODES)
def test_a_call_over_the_item_limit_is_refused_before_anything_is_sent(
    fake_server, protocol, mode
):
    """Three items with ``max_items_per_call=2`` raise a ``ValueError`` that names the parameter; two items pass.

    The check runs before the data is copied, so one oversized request from outside cannot use up memory
    (threat: no limit on the size of a call).

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
    """
    a, b = _items(3)
    model = TritonModel(
        "fake:1",
        "demo",
        protocol=protocol,
        transfer_mode=mode,
        max_items_per_call=2,
        **({} if mode == "request" else {"shared_memory_max_size_bytes": 256}),
    )

    with pytest.raises(ValueError, match="3 items, more than max_items_per_call=2"):
        model(a, b)
    assert "infer" not in [kind for kind, _ in fake_server.headers_seen]
    x, _ = model(a[:2], b[:2])

    assert len(x) == 2
    model.close()


def test_a_call_over_the_byte_limit_is_refused_and_the_limit_itself_passes(
    fake_server, protocol
):
    """The bytes of all inputs count: one item is 2 floats and 3 ints (20 bytes); a limit of 20 passes, 19 refuses.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
    """
    a, b = _items(1)

    TritonModel("fake:1", "demo", protocol=protocol, max_bytes_per_call=20)(a, b)
    with pytest.raises(ValueError, match="20 bytes, more than max_bytes_per_call=19"):
        TritonModel("fake:1", "demo", protocol=protocol, max_bytes_per_call=19)(a, b)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "3"])
def test_a_limit_that_is_not_a_positive_integer_is_refused_at_construction(
    fake_server, protocol, bad
):
    """A limit of zero, a negative one, a float, a bool or a string is a mistake of the caller, reported at once.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        bad: A value that is not a positive integer.
    """
    with pytest.raises(
        ValueError, match="max_items_per_call must be a positive integer"
    ):
        TritonModel("fake:1", "demo", protocol=protocol, max_items_per_call=bad)


def test_headers_go_with_every_call_to_the_server_including_shared_memory(
    fake_server, protocol
):
    """The headers reach the metadata request, the registration, every inference and the release of shared memory.

    A server that keeps its shared-memory API behind a secret header needs it on the registration too.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
    """
    a, b = _items(2)
    headers = {"x-token": "secret"}
    model = TritonModel(
        "fake:1",
        "demo",
        protocol=protocol,
        transfer_mode="system_shared_memory",
        shared_memory_max_size_bytes=256,
        headers=headers,
    )

    model(a, b)
    model.close()

    kinds = {kind for kind, _ in fake_server.headers_seen}
    assert kinds == {"metadata", "register", "infer", "unregister"}
    assert all(seen == headers for _, seen in fake_server.headers_seen)


def test_the_verbose_environment_variable_warns_that_request_data_is_printed(
    fake_server, protocol, monkeypatch
):
    """With ``DEEPBRIQ_TRITON_VERBOSE=1`` a model warns that the data of the requests is printed; without it, it is quiet.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    monkeypatch.setenv("DEEPBRIQ_TRITON_VERBOSE", "1")
    with pytest.warns(UserWarning, match="including the data of the inputs"):
        TritonModel("fake:1", "demo", protocol=protocol)

    monkeypatch.delenv("DEEPBRIQ_TRITON_VERBOSE")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TritonModel("fake:1", "demo", protocol=protocol)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "answer, message",
    [
        (lambda x, y: {"X": x.astype(np.float64), "Y": y}, "output 'X' should be FP32"),
        (lambda x, y: {"X": x[None], "Y": y}, "output 'X' should have shape"),
        (lambda x, y: {"X": x, "Y": None}, "the response has no output 'Y'"),
    ],
    ids=["wrong-dtype", "wrong-rank", "missing-output"],
)
def test_an_answer_that_does_not_match_the_metadata_is_refused(
    fake_server, protocol, mode, monkeypatch, answer, message
):
    """A server that returns another dtype, another rank, or leaves out an output is refused, naming the output.

    The metadata says X is FP32 of rank 1; an answer that differs would go on into the pipeline looking plausible.

    Args:
        fake_server: The fake Triton server that answers the requests.
        protocol: ``http`` or ``grpc``.
        mode: Transfer mode of the client.
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
        answer: The faulty array that the fake server answers with.
        message: Part of the expected error message.
    """
    original = fake_server._answer
    monkeypatch.setattr(
        fake_server,
        "_answer",
        lambda inputs: _Result(
            answer(original(inputs).arrays["X"], original(inputs).arrays["Y"])
        ),
    )
    a, b = _items(2)
    model = _model(protocol, mode)

    with pytest.raises(ValueError, match=message):
        model(a, b)
    model.close()


@pytest.mark.parametrize("protocol", ["grpc"], indirect=True)
def test_a_grpc_client_that_never_calls_back_ends_in_a_timeout_error(
    fake_server, monkeypatch
):
    """If the client never calls back, the call raises ``TimeoutError`` after twice the request timeout.

    Every request carries a deadline after which gRPC calls back with an error; the bound is for a client that does
    not, so a worker thread cannot wait for ever.

    Args:
        fake_server: The fake Triton server that answers the requests.
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    monkeypatch.setattr(fake_server, "async_infer", lambda *args, **kwargs: None)
    a, b = _items(1)
    model = TritonModel("fake:1", "demo", protocol="grpc", timeout_seconds=0.1)

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="1 of 1 gRPC requests did not answer"):
        model(a, b)

    assert time.monotonic() - started < 2.0
