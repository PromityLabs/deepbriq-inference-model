"""Run stage of the version matrix, Triton.

Run in the environment of the client: the artefacts are served by the Triton image that the pipeline names
(fixture ``triton_server``) and called through ``TritonModel`` with every protocol, transfer mode and input form.
What does not depend on the model (the order of gRPC results, threads that share a client, timeouts) runs on the
existing ensemble and on a delay model of tests/data that makes the server finish the items in reverse order.
"""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator, List, Tuple

import numpy as np
import pytest
import torch
from tritonclient.utils import InferenceServerException

from deepbriq_inference_model.models import TritonModel
from deepbriq_inference_model.models.shared_memory_allocator import aligned_layout
from tests.conftest import EXISTING_MODEL_REPOSITORY
from tests.infra import triton
from tests.matrix.artefacts import (
    RUN_MODELS,
    Artefact,
    artefacts_root,
    assert_items_close,
    discover_artefacts,
    outputs_as_items,
)
from tests.matrix.catalogue import (
    WRONG_INPUTS,
    Item,
    build_catalogue,
    build_modules,
    module_outputs,
    many_items,
)

CATALOGUE = build_catalogue()
# Copy modes write the same files as their base mode, so Triton serves only the base modes.
SERVED_MODES = ("onnx", "onnx_quantized", "torchscript")
ARTEFACTS = [
    artefact
    for artefact in discover_artefacts(artefacts_root())
    if artefact.descriptor["mode"] in SERVED_MODES
    and artefact.descriptor["model"] in RUN_MODELS
]
TRANSFERS = [
    pytest.param("request", "numpy", id="request-numpy"),
    pytest.param("request", "torch_cpu", id="request-torch_cpu"),
    pytest.param("system_shared_memory", "numpy", id="system_shm-numpy"),
    pytest.param("system_shared_memory", "torch_cpu", id="system_shm-torch_cpu"),
    pytest.param(
        "cuda_shared_memory",
        "torch_cuda",
        id="cuda_shm-torch_cuda",
        marks=pytest.mark.gpu,
    ),
]
# Shared memory cache of the clients: larger than all inputs of any call of these tests together, so
# that HTTP, which holds every input until all requests of a call are sent, cannot wait for space.
CACHE_BYTES = 64 * 2**20
# Python-backend model of tests/data/model_repository that echoes its input after waiting that many
# milliseconds. A call has one item per model instance, so all items run at the same time.
ORDER_MODEL = "delayed_echo"
ORDER_ITEMS = int(
    re.search(
        r"count:\s*(\d+)",
        (EXISTING_MODEL_REPOSITORY / ORDER_MODEL / "config.pbtxt").read_text(),
    ).group(1)
)
ORDER_STEP_MS = 50.0


def _as_form(array: np.ndarray, form: str) -> Any:
    """Convert one input array to an input form.

    Args:
        array: The array.
        form: ``numpy``, ``torch_cpu`` or ``torch_cuda``.

    Returns:
        The array itself, or a torch tensor on the CPU or on the GPU.
    """
    if form == "numpy":
        return array
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    return tensor.cuda() if form == "torch_cuda" else tensor


def _client(
    server: triton.Server,
    protocol: str,
    model: str,
    transfer: str = "request",
    cache_bytes: int = CACHE_BYTES,
    **options: Any,
) -> TritonModel:
    """Create a ``TritonModel`` for an endpoint of the test server.

    Args:
        server: The server.
        protocol: ``http`` or ``grpc``.
        model: Model name.
        transfer: Transfer mode.
        cache_bytes: Size limit of the shared memory cache; used only with the shared memory modes.
        **options: Further TritonModel arguments.

    Returns:
        The client.
    """
    url = server.http_url if protocol == "http" else server.grpc_url
    if transfer != "request":
        options["shared_memory_max_size_bytes"] = cache_bytes
    return TritonModel(url, model, protocol, transfer_mode=transfer, **options)


@pytest.fixture
def client_factory() -> Iterator:
    """Give a function that creates ``TritonModel`` clients, and close them after the test.

    Closing the clients releases their shared memory on the server, so that one test does not use up the
    memory of the next.

    Yields:
        The function ``create(*arguments, **options)``, which takes the arguments of ``_client``.
    """
    clients: List[TritonModel] = []

    def create(*arguments: Any, **options: Any) -> TritonModel:
        """Create a client with the arguments of ``_client`` and remember it for closing.

        Args:
            *arguments: Arguments of ``_client``.
            **options: Further ``TritonModel`` arguments.

        Returns:
            The client.
        """
        clients.append(_client(*arguments, **options))
        return clients[-1]

    yield create
    for client in clients:
        client.close()


def _require_ready(server: triton.Server, model: str) -> None:
    """Fail the test with the server's load errors when the model is not ready.

    The message lists every model of the same artefact that failed to load, because an ensemble is
    unavailable when one of its steps is.

    Args:
        server: The server.
        model: Name of the model that the test needs.
    """
    states = triton.model_states(server)
    if states.get(model, {}).get("state") == "READY":
        return
    artefact_prefix = model.removesuffix("_ensemble")
    failures = {
        name: state
        for name, state in states.items()
        if name.startswith(artefact_prefix) and state["state"] != "READY"
    }
    pytest.fail(f"{model} not ready on {server.image}: {failures}")


def _targets() -> List[Any]:
    """List the cells of the Triton run as ``(artefact, target)`` pairs.

    Returns:
        The ensemble of every artefact, and the bare model of the single-stage ones, as pytest parameter sets.
    """
    params = []
    for artefact in ARTEFACTS:
        targets = ["ensemble"] + (
            ["model"]
            if len(CATALOGUE[artefact.descriptor["model"]].stages()) == 1
            else []
        )
        for target in targets:
            params.append(
                pytest.param(artefact, target, id=f"{artefact.label}-{target}")
            )
    return params


def _requests(artefact: Artefact, target: str, form: str) -> Tuple[Any, ...]:
    """Build the arguments of a call: one request for each item.

    Args:
        artefact: The artefact whose test items are sent.
        target: ``ensemble`` sends each item as it is; ``model`` adds a batch dimension of one.
        form: Input form, see ``_as_form``.

    Returns:
        One list of per-item inputs for each model input.
    """
    items: List[Item] = artefact.items
    if target == "model":
        items = [tuple(array[np.newaxis] for array in item) for item in items]
    return tuple([_as_form(array, form) for array in values] for values in zip(*items))


@pytest.mark.run
def test_artefacts_present(triton_server: triton.Server) -> None:
    """Check that the export stage has run and left artefacts for this toolchain.

    Without artefacts the parametrised run-stage tests would collect nothing, and pytest would end with
    exit code 0 although nothing was checked.

    Args:
        triton_server: Running server; makes this an e2e test, so it runs in the e2e step.
    """
    assert (
        ARTEFACTS
    ), f"no artefacts in {artefacts_root()}; run tests/infra/export_onnx.sh first"
    assert (
        CALL_ARTEFACTS
    ), f"no single_io artefact in the ONNX mode in {artefacts_root()}"


@pytest.mark.run
@pytest.mark.parametrize("transfer, form", TRANSFERS)
@pytest.mark.parametrize("protocol", ["http", "grpc"])
@pytest.mark.parametrize("artefact, target", _targets())
def test_triton(
    triton_server: triton.Server,
    client_factory: Any,
    artefact: Artefact,
    target: str,
    protocol: str,
    transfer: str,
    form: str,
) -> None:
    """Check that Triton serves the exported model and reproduces the module outputs.

    If this failed, a model that passes the local checks would give other results when a user serves it on
    Triton with this protocol, transfer mode or input form.

    Args:
        triton_server: Running server, one per Triton image.
        client_factory: Creates clients that are closed after the test.
        artefact: Exported artefact of any toolchain.
        target: ``ensemble`` (the Triton ensemble) or ``model`` (the main stage alone).
        protocol: ``http`` or ``grpc``.
        transfer: Transfer mode of TritonModel.
        form: Input form: numpy, torch_cpu or torch_cuda.
    """
    if artefact.descriptor["error"] is not None:
        pytest.skip(
            f"export failed in {artefact.descriptor['toolchain']}, see the export stage"
        )
    name = artefact.descriptor["triton_name"] + (
        "_ensemble" if target == "ensemble" else ""
    )
    _require_ready(triton_server, name)

    client = client_factory(triton_server, protocol, name, transfer)
    outputs = outputs_as_items(
        client(*_requests(artefact, target, form)), len(artefact.expected[0])
    )
    if target == "model":
        outputs = [tuple(array[0] for array in item) for item in outputs]
    assert_items_close(outputs, artefact.expected, artefact.descriptor, "cuda")


@pytest.mark.run
@pytest.mark.parametrize(
    "transfer, form, cached_items",
    [
        pytest.param("request", "numpy", ORDER_ITEMS, id="request"),
        pytest.param("system_shared_memory", "numpy", ORDER_ITEMS, id="system_shm"),
        pytest.param("system_shared_memory", "numpy", 1, id="system_shm-one_item"),
        pytest.param(
            "cuda_shared_memory",
            "torch_cuda",
            ORDER_ITEMS,
            id="cuda_shm",
            marks=pytest.mark.gpu,
        ),
    ],
)
def test_grpc_result_order(
    triton_server: triton.Server,
    client_factory: Any,
    transfer: str,
    form: str,
    cached_items: int,
) -> None:
    """Check that, over gRPC, the results of a call come back in the order of its inputs.

    Callers send several items in one call and pair each result with its item by position, so a
    swap gives one item another item's result without any error. The items wait
    400, 350, ..., 50 ms on the server and run at the same time, so the server finishes them in reverse
    order on every run; only a client that puts each result back at its input's position passes.

    With a shared memory cache that holds every input the items overlap on the server. With a cache for
    one input the client waits for space and the items run one after another, as in a deployment that
    sizes the cache for a single request.

    Args:
        triton_server: Running server.
        client_factory: Creates clients that are closed after the test.
        transfer: Transfer mode.
        form: Input form: numpy, or torch_cuda for cuda_shared_memory.
        cached_items: Number of inputs the shared memory cache holds at once (unused with request).
    """
    _require_ready(triton_server, ORDER_MODEL)
    delays = [
        np.array([ORDER_STEP_MS * (ORDER_ITEMS - index)], dtype=np.float32)
        for index in range(ORDER_ITEMS)
    ]
    client = client_factory(
        triton_server,
        "grpc",
        ORDER_MODEL,
        transfer,
        cache_bytes=cached_items * aligned_layout([delays[0].nbytes])[1],
    )

    echoes = client([_as_form(delay, form) for delay in delays])
    np.testing.assert_array_equal(np.concatenate(echoes), np.concatenate(delays))


@pytest.mark.run
@pytest.mark.parametrize(
    "transfer, form",
    [
        pytest.param("request", "numpy", id="request"),
        pytest.param("system_shared_memory", "numpy", id="system_shm"),
        pytest.param(
            "cuda_shared_memory", "torch_cuda", id="cuda_shm", marks=pytest.mark.gpu
        ),
    ],
)
def test_grpc_threads_share_one_client(
    triton_server: triton.Server,
    client_factory: Any,
    transfer: str,
    form: str,
) -> None:
    """Check that threads that call one gRPC ``TritonModel`` at the same time each get exactly their own results, in order.

    The threads share the client's shared memory cache and its result handling. Each of 4 threads sends 2
    items, the first waiting longer, with delays that differ from those of every other thread, so a result
    handed to the wrong thread or in the wrong order,
    or a shared memory range overwritten by another thread before the server read it, shows as a wrong
    value. The 8 items together fill the 8 instances of the delay model, so the calls overlap. Over HTTP a
    client must not be shared between threads: tritonclient's HTTP client is not thread-safe.

    Args:
        triton_server: Running server.
        client_factory: Creates clients that are closed after the test.
        transfer: Transfer mode.
        form: Input form: numpy, or torch_cuda for cuda_shared_memory.
    """
    _require_ready(triton_server, ORDER_MODEL)
    threads = 4
    items_per_thread = ORDER_ITEMS // threads
    calls = [
        [
            np.array(
                [ORDER_STEP_MS * (thread * items_per_thread + items_per_thread - item)],
                np.float32,
            )
            for item in range(items_per_thread)
        ]
        for thread in range(threads)
    ]
    client = client_factory(triton_server, "grpc", ORDER_MODEL, transfer)

    def call(delays: List[np.ndarray]) -> np.ndarray:
        """Make the call of one thread.

        Args:
            delays: The delays (in milliseconds) that this thread sends, one for each item.

        Returns:
            The echoes of the server as one array.
        """
        return np.concatenate(client([_as_form(delay, form) for delay in delays]))

    with ThreadPoolExecutor(max_workers=threads) as pool:
        echoes = list(pool.map(call, calls))

    for sent, got in zip(calls, echoes):
        np.testing.assert_array_equal(got, np.concatenate(sent))


# single_io in the ONNX mode, whichever torch exported it, served as an ensemble (as
# a service uses it): call edge cases do not depend on the model, but the error of a wrong input comes from the backend.
CALL_ARTEFACTS = [
    pytest.param(artefact, id=artefact.label)
    for artefact in ARTEFACTS
    if artefact.descriptor["model"] == "single_io"
    and artefact.descriptor["mode"] == "onnx"
]
# Item counts of a call: none, one as a list, one as an array, and more than the maximum batch size (32)
# that the package writes into the Triton config.
ITEM_COUNTS = {"no_items": 0, "one_item_list": 1, "one_item_array": 1, "many_items": 33}


@pytest.mark.run
@pytest.mark.parametrize("protocol", ["http", "grpc"])
@pytest.mark.parametrize("case", ITEM_COUNTS)
@pytest.mark.parametrize("artefact", CALL_ARTEFACTS)
def test_triton_call_item_counts(
    triton_server: triton.Server,
    client_factory: Any,
    artefact: Artefact,
    case: str,
    protocol: str,
) -> None:
    """Check that Triton gives each item its own module output, for none, one or many items in a call.

    No items give empty outputs, one item works as a list and as a single array, and 33 items, more than
    the maximum batch size of the written config, come back in their order.

    Args:
        triton_server: Running server.
        client_factory: Creates clients that are closed after the test.
        artefact: single_io exported by the client toolchain.
        case: Key of ITEM_COUNTS.
        protocol: ``http`` or ``grpc``.
    """
    entry = CATALOGUE["single_io"]
    items = many_items(ITEM_COUNTS[case])
    modules = build_modules(entry)
    expected = [module_outputs(entry, modules, item) for item in items]
    name = artefact.descriptor["triton_name"] + "_ensemble"
    _require_ready(triton_server, name)
    client = client_factory(triton_server, protocol, name)
    if case == "one_item_array":
        got = outputs_as_items(client(items[0][0]), 1)
    elif items:
        got = outputs_as_items(client([item[0] for item in items]), 1)
    else:
        got = []
        assert client([]) == [], "no items must give no outputs"
    assert_items_close(got, expected, artefact.descriptor, "cuda")


@pytest.mark.run
@pytest.mark.parametrize("protocol", ["http", "grpc"])
@pytest.mark.parametrize("case", WRONG_INPUTS)
@pytest.mark.parametrize("artefact", CALL_ARTEFACTS)
def test_triton_call_wrong_input(
    triton_server: triton.Server,
    client_factory: Any,
    artefact: Artefact,
    case: str,
    protocol: str,
) -> None:
    """Check that a call with a wrong dtype, shape or number of inputs fails with a ``ValueError`` that says what is wrong.

    The client reads the expected inputs from the server's model metadata, so it can check them before
    sending anything.

    Args:
        triton_server: Running server.
        client_factory: Creates clients that are closed after the test.
        artefact: single_io exported by the client toolchain.
        case: Key of WRONG_INPUTS.
        protocol: ``http`` or ``grpc``.
    """
    make_wrong, message = WRONG_INPUTS[case]
    wrong = make_wrong(many_items(1)[0])
    name = artefact.descriptor["triton_name"] + "_ensemble"
    _require_ready(triton_server, name)
    client = client_factory(triton_server, protocol, name)
    with pytest.raises(ValueError, match=message):
        client(*[[array] for array in wrong])


SLOW_REQUEST_MS = 1500.0
REQUEST_TIMEOUT_SECONDS = 0.3
FOLLOW_UP_TIMEOUT_SECONDS = 15.0
# The shared memory cache of that test holds one padded request, so the follow-up call needs the range back.
ONE_REQUEST_CACHE_BYTES = aligned_layout([4])[1]


@pytest.mark.run
@pytest.mark.parametrize("protocol", ["http", "grpc"])
@pytest.mark.parametrize("transfer", ["request", "system_shared_memory"])
def test_timeout_fails_a_slow_request_and_leaves_the_client_usable(
    triton_server: triton.Server, client_factory: Any, protocol: str, transfer: str
) -> None:
    """Check that a request that takes much longer than the timeout makes the call raise, and the client works afterwards.

    The delay model answers after the delay it is sent: 1.5 s against a 0.3 s timeout. Without a timeout the
    call would wait the 1.5 s and return the echo, so the error shows that the timeout is applied. The
    cache holds one request, so the follow-up call shows that the failed request gave back its shared
    memory. The follow-up waits until the server has finished the abandoned request: the client cannot
    cancel it, and over HTTP it still occupies the client's only connection.

    Args:
        triton_server: Running server.
        client_factory: Creates clients that are closed after the test.
        protocol: ``http`` or ``grpc``.
        transfer: Transfer mode.
    """
    _require_ready(triton_server, ORDER_MODEL)
    client = client_factory(
        triton_server,
        protocol,
        ORDER_MODEL,
        transfer,
        cache_bytes=ONE_REQUEST_CACHE_BYTES,
        timeout_seconds=REQUEST_TIMEOUT_SECONDS,
    )
    slow = np.array([SLOW_REQUEST_MS], dtype=np.float32)
    fast = np.array([1.0], dtype=np.float32)

    with pytest.raises(
        InferenceServerException,
        match="Deadline Exceeded|failed to obtain inference response",
    ):
        client([slow])

    # The follow-up waits for the server to finish the abandoned request (with a margin of the same size), and
    # then has a generous timeout of its own: only a range that is still checked out can make it fail.
    time.sleep(2 * SLOW_REQUEST_MS / 1000.0)
    client.timeout_seconds = FOLLOW_UP_TIMEOUT_SECONDS
    np.testing.assert_array_equal(client([fast])[0], fast)
