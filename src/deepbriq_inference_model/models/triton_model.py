"""A client for one model on a Triton Inference Server (HTTP or gRPC).

A call takes one argument per model input. A list holds one request per element, and the results come back as
a list in the same order; a single NumPy array or tensor is one request. Inputs travel in the request body
(``request``) or through shared memory (``system_shared_memory``, ``cuda_shared_memory``); the shared memory
comes from a cache (``shared_memory_allocator``). Every request is bounded by ``timeout_seconds``. Uses
tritonclient. The environment variable ``DEEPBRIQ_TRITON_VERBOSE=1`` makes the clients print
every request and response, including the data of the inputs: use it for debugging only.
"""

from typing import Any, Literal
from collections.abc import Callable
import torch
import numpy as np
import tritonclient.grpc as tritongrpcclient
import tritonclient.http as tritonhttpclient
from tritonclient.utils import triton_to_np_dtype
from functools import partial
import itertools
import threading
import time
import warnings
from tritonclient.utils import InferenceServerException
from deepbriq_inference_model.limits import check_call_limits, check_positive_limit
from deepbriq_inference_model.tensor_config import shape_fits
from deepbriq_inference_model.types import ModelInputType, ModelOutputType
from deepbriq_inference_model.models.named_outputs import pack_outputs
from deepbriq_inference_model.models.shared_memory_allocator import (
    SharedMemoryAllocator,
    aligned_layout,
    create_shared_memory_allocator,
)
import logging
import os

logger = logging.getLogger(__name__)

MS = 0.001  # Sleep even for 1 millisecond gives significant boost in performance.
DEFAULT_TIMEOUT_SECONDS = (
    15.0  # Longest time one request may take before the call fails.
)
# Set to 1, true or yes to make the Triton clients log every request and response (tritonclient's verbose mode).
VERBOSE_ENV = "DEEPBRIQ_TRITON_VERBOSE"


def _verbose_from_environment() -> bool:
    """Tell whether the environment asks for verbose Triton client logging (``DEEPBRIQ_TRITON_VERBOSE``).

    Returns:
        True when the variable is set to ``1``, ``true`` or ``yes`` (any case).
    """
    return os.environ.get(VERBOSE_ENV, "").lower() in ("1", "true", "yes")


class TritonModel:
    """A client for one model that runs on a Triton Inference Server.

    The constructor connects to the server and reads the model's metadata (input and output names, dtypes and
    shapes). A call sends one request for each item and collects the answers. It is the remote counterpart of
    ``ModelEnsemble.__call__``: the same lists and arrays go in, and the same lists of arrays come out.

    Attributes:
        TransferMode: The allowed values of ``transfer_mode``.
        url: Address of the server.
        model_name: Name of the model on the server.
        protocol: ``"http"`` or ``"grpc"``.
        transfer_mode: How input data reaches the server.
        shared_memory_min_size_bytes: Smallest page of the shared memory cache, or None in ``request`` mode.
        shared_memory_max_size_bytes: Largest total size of the shared memory cache, or None in ``request`` mode.
        timeout_seconds: Longest time one request may take.
        max_items_per_call: Largest number of items in one call, or None.
        max_bytes_per_call: Largest size of the input data of one call in bytes, or None.
        headers: Headers sent with every call to the server, or None.
        triton_client: The ``tritonclient`` client object.
        model_metadata: The metadata of the model, as the server gave it.
        input_dicts: Name, datatype and shape of each input, from the metadata.
        output_dicts: Name, datatype and shape of each output, from the metadata.
        output_names: The names of the outputs, in order.
        inputs_dtype: The NumPy dtype of each input.
    """

    TransferMode = Literal[
        "request",
        "system_shared_memory",
        "cuda_shared_memory",
    ]

    def __init__(
        self,
        url: str,
        model_name: str,
        protocol: Literal["http", "grpc"] = "http",
        compression: str | None = None,
        transfer_mode: TransferMode = "request",
        shared_memory_min_size_bytes: int | None = None,
        shared_memory_max_size_bytes: int | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        headers: dict[str, str] | None = None,
        max_items_per_call: int | None = None,
        max_bytes_per_call: int | None = None,
    ) -> None:
        """Connect to the server, read the metadata of the model and, if asked, set up the shared memory cache.

        Args:
            url: URL of the Triton Inference Server.
            model_name: Name of the model to be used.
            protocol: Protocol for communication, ``"http"`` or ``"grpc"``.
            compression: Compression algorithm (None, ``"deflate"`` or ``"gzip"``). Defaults to None.
            transfer_mode: How input data is sent to Triton: in the request body (``"request"``), or through
                system or CUDA shared memory. Defaults to ``"request"``.
            shared_memory_min_size_bytes: Minimum size of a
                newly registered shared-memory buffer for either shared-memory
                transfer mode. Defaults to the configured maximum.
            shared_memory_max_size_bytes: Maximum total bytes
                retained by the shared-memory cache for either shared-memory
                transfer mode. Required for shared-memory transfer modes. The cache
                creates pages of at least the minimum size, never frees one, and a
                request must fit in one page: size the maximum for the largest request
                (inputs padded to 16 bytes). With the minimum below the maximum, a
                request larger than every existing page and than the unused capacity
                fails even when the cache is idle; the default (minimum equal to
                maximum) cannot fail that way.
            timeout_seconds: How long one request may take, from sending it to
                receiving its result (gRPC: a deadline of each request; HTTP: the wait for each result, one after
                another, so a call of many items can last longer than one timeout). A request that takes longer makes the call raise an
                InferenceServerException. Defaults to 15 seconds; there is always a limit.
            headers: Headers sent with every call to the server, including the
                registration of shared memory. A server that restricts an API group (for example the
                shared-memory API) to requests with a secret header needs it here. Defaults to None.
            max_items_per_call: Largest number of items in one call; a larger call raises a
                ``ValueError`` before anything is copied or sent. Defaults to None (no limit).
            max_bytes_per_call: Largest size of the input data of one call in bytes, checked
                the same way. Defaults to None (no limit).

        Raises:
            ValueError: If an invalid protocol or transfer mode is specified, the timeout is not positive, a limit is
                not a positive integer, or the shared memory sizes do not fit the transfer mode.
            InferenceServerException: When the server cannot be reached or does not know the model.
        """
        self.url = url
        self.model_name = model_name
        self.protocol = protocol

        self.compression_params = {}
        self.transfer_mode = transfer_mode
        self.shared_memory_min_size_bytes = shared_memory_min_size_bytes
        self.shared_memory_max_size_bytes = shared_memory_max_size_bytes
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than 0")
        self.timeout_seconds = timeout_seconds
        # gRPC calls have no deadline unless one is given; an HTTP client has its own network timeout.
        self._grpc_deadline_seconds = timeout_seconds if protocol == "grpc" else None
        check_positive_limit("max_items_per_call", max_items_per_call)
        check_positive_limit("max_bytes_per_call", max_bytes_per_call)
        self.max_items_per_call = max_items_per_call
        self.max_bytes_per_call = max_bytes_per_call
        self.headers = dict(headers) if headers else None
        # next() on a count is atomic, so threads sharing one client never get the same request id.
        self._request_ids = itertools.count()
        # tritonclient's gRPC client keeps the future of the request it is sending in an attribute of the client, so two
        # threads inside async_infer at once can attach one thread's callback to the other thread's request.
        self._send_lock = threading.Lock()
        self._shared_memory_allocator: SharedMemoryAllocator | None = None
        self._shared_memory_prefix = "triton_shm"
        self._validate_transfer_mode()
        if protocol == "http":
            self.compression_params = {
                "request_compression_algorithm": compression,
                "response_compression_algorithm": compression,
            }
            self.client = tritonhttpclient
        elif protocol == "grpc":
            self.compression_params = {"compression_algorithm": compression}
            self.client = tritongrpcclient
        else:
            raise ValueError(f"Cannot find protocol {protocol}")

        verbose = _verbose_from_environment()
        if verbose:
            warnings.warn(
                f"{VERBOSE_ENV} is set: the Triton client prints every request and response, including the data "
                "of the inputs. Use it for debugging only.",
                UserWarning,
                stacklevel=2,
            )
        client_kwargs = {"url": self.url, "verbose": verbose}
        self.triton_client = self.client.InferenceServerClient(**client_kwargs)
        self.model_metadata = self._get_model_metadata()

        self.input_dicts = self.model_metadata["inputs"]
        self.output_dicts = self.model_metadata["outputs"]
        self.output_names = [output_dict["name"] for output_dict in self.output_dicts]
        self.inputs_dtype = [
            triton_to_np_dtype(idict["datatype"]) for idict in self.input_dicts
        ]
        if self.transfer_mode != "request":
            # _validate_transfer_mode has filled in both sizes for the shared-memory modes.
            self._shared_memory_allocator = create_shared_memory_allocator(
                self.transfer_mode,
                self.triton_client,
                self._shared_memory_prefix,
                self.shared_memory_min_size_bytes,
                self.shared_memory_max_size_bytes,
                self.headers,
                self._grpc_deadline_seconds,
            )

    def _header_options(self) -> dict[str, Any]:
        """Build the ``headers`` keyword for a call to the Triton client.

        Returns:
            A dictionary with ``headers`` when headers are set, otherwise an empty one.
        """
        return {"headers": self.headers} if self.headers else {}

    def _validate_transfer_mode(self) -> None:
        """Check the transfer mode and the shared memory sizes that go with it, and fill in the default minimum.

        Called by the constructor before the client is created. The request mode takes no sizes; a shared
        memory mode needs the maximum, and the minimum defaults to it.

        Raises:
            ValueError: When the mode is unknown, sizes are given in ``request`` mode, the maximum is missing in a
                shared memory mode, the minimum is not positive, or the maximum is below the minimum.
        """
        valid_transfer_modes = {
            "request",
            "system_shared_memory",
            "cuda_shared_memory",
        }
        if self.transfer_mode not in valid_transfer_modes:
            raise ValueError(
                f"Cannot find transfer_mode {self.transfer_mode}. "
                f"Available modes: {sorted(valid_transfer_modes)}"
            )

        if self.transfer_mode == "request":
            if (
                self.shared_memory_min_size_bytes is not None
                or self.shared_memory_max_size_bytes is not None
            ):
                raise ValueError(
                    "shared-memory size limits can only be set with a shared-memory "
                    "transfer mode"
                )
            return

        if self.shared_memory_max_size_bytes is None:
            raise ValueError(
                "shared_memory_max_size_bytes is required for shared-memory transfer modes"
            )
        if self.shared_memory_min_size_bytes is None:
            self.shared_memory_min_size_bytes = self.shared_memory_max_size_bytes
        if self.shared_memory_min_size_bytes <= 0:
            raise ValueError(
                "shared_memory_min_size_bytes must be greater than 0 for shared-memory "
                "transfer modes"
            )
        if self.shared_memory_max_size_bytes < self.shared_memory_min_size_bytes:
            raise ValueError(
                "shared_memory_max_size_bytes must be greater than or equal to "
                "shared_memory_min_size_bytes"
            )

    def close(self) -> None:
        """Release the shared memory of the model once every request has given its range back.

        Waits for at most twice the request timeout (every request is over by then); a range that is still checked
        out after that is a leak in the caller, reported as a ``TimeoutError`` instead of a hang.

        Raises:
            TimeoutError: When a range is still in use after the wait.
        """
        self._close_allocator(2 * self.timeout_seconds)

    def _close_allocator(self, wait_seconds: float) -> None:
        """Close the shared memory cache, waiting at most ``wait_seconds`` for ranges that are still checked out.

        Args:
            wait_seconds: The longest wait; 0 raises at once when a range is in use.

        Raises:
            TimeoutError: When a range is still in use after the wait.
        """
        if not self._shared_memory_allocator:
            return
        self._shared_memory_allocator.close(wait_seconds)

    def __del__(self) -> None:
        """Release the shared memory when the object is deleted; a failure is only logged.

        It does not wait for a range in use: a wait here would block whichever thread runs the garbage collector.
        """
        try:
            self._close_allocator(0)
        except Exception:
            logger.debug(
                "Failed to close TritonModel shared memory pool", exc_info=True
            )

    def _get_model_metadata(self) -> dict[str, Any]:
        """Read the metadata of the model from the Triton server.

        The gRPC answer is converted to the same dictionary form that HTTP gives, so the rest of the class
        does not depend on the protocol.

        Returns:
            Dictionary with the model name, platform, versions, and the ``inputs`` and ``outputs`` (each with
            ``name``, ``datatype`` and ``shape``).
        """
        deadline = (
            {}
            if self._grpc_deadline_seconds is None
            else {"client_timeout": self._grpc_deadline_seconds}
        )
        model_metadata = self.triton_client.get_model_metadata(
            model_name=self.model_name,
            model_version="",
            **deadline,
            **self._header_options(),
        )
        if self.protocol == "http":
            return model_metadata

        model_metadata_dict = {
            key: getattr(model_metadata, key)
            for key in ["name", "platform", "versions"]
        }

        for key in ["inputs", "outputs"]:
            value_list = getattr(model_metadata, key)
            converted = []
            for value in value_list:
                value_dict = {
                    k: getattr(value, k) for k in ["name", "datatype", "shape"]
                }
                converted.append(value_dict)
            model_metadata_dict[key] = converted
        return model_metadata_dict

    def _prep_args(self, *args: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Bring the arguments of a call to one form: one list of items for each model input.

        Called first by ``__call__``. It also applies the limits of the call and moves CPU tensors to NumPy.

        Args:
            *args: Model input data: one list of items for each input, or one array or tensor for each input
                (a single item).

        Returns:
            A tuple with one list of items for each input.

        Raises:
            ValueError: If there are no inputs, an input is neither a list nor an array nor a tensor, the inputs
                have different numbers of items, the limits of the call are exceeded, or NumPy arrays and torch
                tensors are mixed.
        """
        if len(args) <= 0:
            raise ValueError("No inputs provided to the model")
        if isinstance(args[0], (np.ndarray, torch.Tensor)):
            if not all(isinstance(x, (np.ndarray, torch.Tensor)) for x in args):
                raise ValueError(
                    "Provide all inputs as lists or just a single numpy array"
                )
            args = tuple([x] for x in args)
        num = len(args[0])
        if not all(isinstance(x, (list, np.ndarray, torch.Tensor)) for x in args):
            raise ValueError("Provide all inputs as lists or just a single numpy array")
        if not all(len(x) == num for x in args):
            raise ValueError("All inputs of a call must have the same number of items")
        self._check_against_metadata(args)
        check_call_limits(
            num,
            sum(self._value_nbytes(item) for x in args for item in x),
            self.max_items_per_call,
            self.max_bytes_per_call,
        )
        # One request is built for the whole call from the kind of its first value, so NumPy arrays and torch
        # tensors in the same call would be sent wrongly or fail deep in the request builder.
        if len({isinstance(item, torch.Tensor) for x in args for item in x}) > 1:
            raise ValueError(
                "Provide the inputs of a call either all as NumPy arrays or all as torch tensors"
            )
        if (
            num > 0
            and isinstance(args[0][0], torch.Tensor)
            and args[0][0].device.type == "cpu"
        ):
            args = tuple([tensor.detach().numpy() for tensor in x] for x in args)
        return args

    def _check_against_metadata(self, args: tuple) -> None:
        """Refuse a call whose inputs do not match the model's metadata, before anything is copied or sent.

        Called by ``_prep_args``. Without this check the server pairs the inputs by name and ignores an extra one,
        and it answers a wrong shape with an error of its own that does not name the call.

        Args:
            args: One list of items for each input of the call.

        Raises:
            ValueError: When the number of inputs differs from the model's, or an item does not have the shape that
                the metadata gives for its input (-1 accepts any size).
        """
        names = [input_dict["name"] for input_dict in self.input_dicts]
        if len(args) != len(names):
            raise ValueError(
                f"the model {self.model_name!r} takes {len(names)} input(s) {names}, got {len(args)}"
            )
        for input_dict, items in zip(self.input_dicts, args):
            declared = tuple(input_dict["shape"])
            for item in items:
                if not shape_fits(declared, tuple(item.shape)):
                    raise ValueError(
                        f"input {input_dict['name']!r} must have shape {declared} (-1 is any size), "
                        f"got {tuple(item.shape)}"
                    )

    def _empty_outputs(self) -> ModelOutputType:
        """Give the result of a call with no items, without contacting the server.

        Returns:
            One empty list for each output, or the empty list itself when there is a single output.
        """
        return pack_outputs([[] for _ in self.output_names], self.output_names)

    def __call__(self, *args: ModelInputType) -> ModelOutputType:
        """Run the model on the server: one request for each item, results in the order of the items.

        Args:
            *args: One argument for each model input: a list with one array (or tensor) per item, or a single
                array or tensor, which is one item.

        Returns:
            One list of arrays (one per item) for each output; the list itself when there is one output. With
            several outputs, a ``NamedOutputs``.

        Raises:
            ValueError: When the arguments are malformed or exceed the limits (see ``_prep_args``), the values do not
                suit the transfer mode, or a value cannot be converted to the input dtype without loss.
            InferenceServerException: When the server fails a request or does not answer within the timeout.
            TimeoutError: When a gRPC request does not call back at all.
        """
        args = self._prep_args(*args)
        if len(args[0]) == 0:
            # No items: nothing to send, and the answer is known (an empty list per output).
            return self._empty_outputs()

        build_request = self._request_builder(args[0][0])
        if self.client == tritongrpcclient:
            return self._call_grpc(build_request, *args)
        return self._call_http(build_request, *args)

    def _request_builder(self, first_value: np.ndarray | torch.Tensor) -> Callable:
        """Choose the method that turns one item into a request, by the transfer mode and the kind of value.

        Args:
            first_value: The first input of the first item; its type (NumPy or torch, CPU or CUDA) must fit the mode.

        Returns:
            One of the ``_build_*_request`` methods.

        Raises:
            ValueError: When the mode cannot take that kind of value.
        """
        is_tensor = isinstance(first_value, torch.Tensor)
        if self.transfer_mode == "cuda_shared_memory":
            if not is_tensor:
                raise ValueError(
                    "transfer_mode='cuda_shared_memory' requires torch.Tensor inputs"
                )
            if first_value.device.type != "cuda":
                raise ValueError(
                    "transfer_mode='cuda_shared_memory' requires CUDA tensors"
                )
            return self._build_torch_request
        if is_tensor:
            raise ValueError(
                f"transfer_mode={self.transfer_mode!r} does not support CUDA tensors"
                ": host memory only. Keep the data on the GPU with "
                "transfer_mode='cuda_shared_memory' (and shared_memory_max_size_bytes), "
                "or move the tensors to the CPU before this call."
            )
        if self.transfer_mode == "system_shared_memory":
            return self._build_numpy_shared_memory_request
        return self._build_numpy_request

    @staticmethod
    def _as_input_dtype(
        value: np.ndarray, input_dict: dict[str, Any], input_dtype: np.dtype
    ) -> np.ndarray:
        """Give an array the dtype of its model input, converting only when no value can be lost.

        A lossy cast (float to uint8, float64 to float32, NaN to an integer) changes the data without a word, so
        it is refused: the caller converts explicitly when that is what it wants.

        Args:
            value: The array of one input of one item.
            input_dict: The input as the server declares it (``name`` and ``datatype``).
            input_dtype: The NumPy dtype of the declared datatype.

        Returns:
            The array itself when it has the dtype already, otherwise a converted copy.

        Raises:
            ValueError: When the conversion is not safe in NumPy's sense (``np.can_cast(..., "safe")``).
        """
        if value.dtype == input_dtype:
            return value
        if not np.can_cast(value.dtype, input_dtype, "safe"):
            raise ValueError(
                f"input {input_dict['name']!r} of the model is {input_dict['datatype']} ({np.dtype(input_dtype)}), "
                f"got {value.dtype}: that conversion can lose values, so convert the array first (astype)"
            )
        return value.astype(input_dtype)

    def _build_numpy_request(self, *args: np.ndarray) -> tuple:
        """Build the request of one item that carries its data in the request body (``request`` mode).

        Args:
            *args: The arrays of one item, one for each model input.

        Returns:
            A tuple of the inputs, the requested outputs, and a cleanup function (which does nothing here).

        Raises:
            ValueError: When an array cannot be converted to the input dtype without loss.
        """
        inputs = []
        for input_dict, actual_input, input_dtype in zip(
            self.input_dicts, args, self.inputs_dtype
        ):
            _input = self.client.InferInput(
                input_dict["name"], actual_input.shape, input_dict["datatype"]
            )
            _input.set_data_from_numpy(
                self._as_input_dtype(actual_input, input_dict, input_dtype)
            )
            inputs.append(_input)

        outputs = [
            self.client.InferRequestedOutput(output_dict["name"])
            for output_dict in self.output_dicts
        ]

        return tuple(inputs), tuple(outputs), lambda: None

    def _build_numpy_shared_memory_request(self, *args: np.ndarray) -> tuple:
        """Build the request of one item whose NumPy arrays are copied into system shared memory.

        Args:
            *args: The arrays of one item, one for each model input.

        Returns:
            A tuple of the inputs, the requested outputs, and a cleanup function that gives the memory back.

        Raises:
            ValueError: When an array cannot be converted to the input dtype without loss.
        """
        typed_inputs = tuple(
            np.ascontiguousarray(
                self._as_input_dtype(actual_input, input_dict, input_dtype)
            )
            for actual_input, input_dict, input_dtype in zip(
                args, self.input_dicts, self.inputs_dtype
            )
        )
        return self._build_shared_memory_request(typed_inputs, None)

    def _check_tensor_dtypes(self, tensors: tuple[torch.Tensor, ...]) -> None:
        """Refuse a tensor whose dtype is not the dtype of its model input.

        CUDA shared memory copies the bytes of a tensor as they are, so a float32 tensor sent to an int32 input
        has the right size and is reinterpreted by the server without any error. The numpy modes convert the
        values; here nothing converts, so the caller must give the right dtype.

        Args:
            tensors: One tensor per model input, in the order of the inputs.

        Raises:
            ValueError: When a tensor has another dtype than its input.
        """
        for input_dict, expected_np, tensor in zip(
            self.input_dicts, self.inputs_dtype, tensors
        ):
            expected = torch.from_numpy(np.empty(0, dtype=expected_np)).dtype
            if tensor.dtype != expected:
                raise ValueError(
                    f"input {input_dict['name']!r} of the model is {input_dict['datatype']} "
                    f"({expected}), got a tensor of {tensor.dtype}; cuda_shared_memory sends the bytes as they "
                    "are, so convert the tensor first (tensor.to(dtype))"
                )

    def _build_torch_request(self, *args: torch.Tensor) -> tuple:
        """Build the request of one item whose CUDA tensors are copied into CUDA shared memory.

        Args:
            *args: The tensors of one item, one for each model input.

        Returns:
            A tuple of the inputs, the requested outputs, and a cleanup function that gives the memory back.

        Raises:
            ValueError: When a tensor has another dtype than its input, or the tensors are on different devices.
        """
        self._check_tensor_dtypes(args)
        device_ids = {
            (
                tensor.device.index
                if tensor.device.index is not None
                else torch.cuda.current_device()
            )
            for tensor in args
        }
        if len(device_ids) != 1:
            raise ValueError("CUDA shared-memory inputs must be on the same device")
        return self._build_shared_memory_request(
            tuple(tensor.contiguous() for tensor in args), device_ids.pop()
        )

    def _build_shared_memory_request(
        self,
        values: tuple[np.ndarray | torch.Tensor, ...],
        device_id: int | None,
    ) -> tuple:
        """Reserve one range of shared memory for an item, copy the values into it and describe it to the server.

        The values are laid out one after another, each at an aligned offset (see ``aligned_layout``).

        Args:
            values: The arrays or tensors of one item, one for each model input.
            device_id: Index of the CUDA device for CUDA shared memory, None for system shared memory.

        Returns:
            A tuple of the inputs, the requested outputs, and a cleanup function that gives the range back.

        Raises:
            RuntimeError: When the model was not created with a shared memory transfer mode.
        """
        if not self._shared_memory_allocator:
            raise RuntimeError("Shared memory allocator is not enabled")

        sizes = [self._value_nbytes(value) for value in values]
        # Each input starts at an aligned offset (see aligned_layout), and so does the range as a whole.
        offsets, buffer_size = aligned_layout(sizes)
        allocation = self._shared_memory_allocator.acquire(
            buffer_size, device_id, self.timeout_seconds
        )
        handle = allocation.handle
        try:
            for value, offset in zip(values, offsets):
                self._shared_memory_allocator.write(allocation, [value], offset)

            inputs = []
            for input_dict, value, size, offset in zip(
                self.input_dicts, values, sizes, offsets
            ):
                infer_input = self.client.InferInput(
                    input_dict["name"], value.shape, input_dict["datatype"]
                )
                infer_input.set_shared_memory(
                    handle["name"], size, allocation.offset_bytes + offset
                )
                inputs.append(infer_input)
        except Exception:
            self._shared_memory_allocator.release(allocation)
            raise

        outputs = [
            self.client.InferRequestedOutput(output_dict["name"])
            for output_dict in self.output_dicts
        ]
        return (
            tuple(inputs),
            tuple(outputs),
            partial(self._shared_memory_allocator.release, allocation),
        )

    @staticmethod
    def _value_nbytes(value: np.ndarray | torch.Tensor) -> int:
        """Give the size of an array or tensor in bytes.

        Args:
            value: A NumPy array or a torch tensor.

        Returns:
            The size of its data in bytes.
        """
        if isinstance(value, np.ndarray):
            return value.nbytes
        return value.numel() * value.element_size()

    def _check_for_errors(
        self,
        inference_results: list[
            InferenceServerException | tritongrpcclient.InferResult
        ],
    ) -> None:
        """Raise the first error among the results of the requests of a call.

        Args:
            inference_results: The result of each request: a response, or the error that the request failed with.

        Raises:
            InferenceServerException: The first error found in ``inference_results``.
        """
        if len(inference_results):
            exception_indices = [
                i
                for i, inference_result in enumerate(inference_results)
                if isinstance(inference_result, InferenceServerException)
            ]
            if len(exception_indices) > 0:
                raise inference_results[exception_indices[0]]

    def _collect_outputs(self, outputs: list[list[np.ndarray]], result: Any) -> None:
        """Append the arrays of one response to the lists of the outputs, after checking them against the metadata.

        The server's answer is not trusted blindly: a wrong model behind the name, or a faulty server, would
        otherwise return arrays of another dtype or rank that go on into the pipeline looking plausible.

        Args:
            outputs: One list per output; the response adds one array to each.
            result: A gRPC ``InferResult`` or an HTTP response; both have ``as_numpy(name)``.

        Raises:
            ValueError: Naming the output, when it is missing or its dtype, rank or a fixed dimension differs from
                what the server declared in the model metadata.
        """
        for position, output_dict in enumerate(self.output_dicts):
            array = result.as_numpy(output_dict["name"])
            if array is None:
                raise ValueError(f"the response has no output {output_dict['name']!r}")
            declared_shape = list(output_dict["shape"])
            declared_dtype = triton_to_np_dtype(output_dict["datatype"])
            if declared_dtype is not np.object_ and array.dtype != declared_dtype:
                raise ValueError(
                    f"output {output_dict['name']!r} should be {output_dict['datatype']} ({np.dtype(declared_dtype)}), "
                    f"the server returned {array.dtype}"
                )
            if array.ndim != len(declared_shape) or any(
                declared >= 0 and declared != got
                for declared, got in zip(declared_shape, array.shape)
            ):
                raise ValueError(
                    f"output {output_dict['name']!r} should have shape {declared_shape} (-1 is any size), "
                    f"the server returned {list(array.shape)}"
                )
            outputs[position].append(array)

    def _get_result_grpc(
        self,
        inference_results: list[tritongrpcclient.InferResult],
    ) -> ModelOutputType:
        """Turn the gRPC responses of a call into the result of the call.

        Args:
            inference_results: The responses, in the order of the items.

        Returns:
            One list of arrays (one per item) for each output; the list itself when there is one output.

        Raises:
            ValueError: When a response does not match the model metadata (see ``_collect_outputs``).
        """
        outputs: list[list[np.ndarray]] = [[] for _ in self.output_names]
        for data in inference_results:
            self._collect_outputs(outputs, data)
        return pack_outputs(outputs, self.output_names)

    @staticmethod
    def callback(
        inference_results: dict,
        index: int,
        cleanup: Callable[[], None],
        result: tritongrpcclient.InferResult,
        error: InferenceServerException | None,
    ) -> None:
        """Store the response of one asynchronous gRPC request and give back its resources.

        The client library calls this when a request is answered or has failed.

        The server may finish the requests of one call in any order, so each response is stored under the
        position of its input, not appended.

        Args:
            inference_results: Responses by item position, filled by this callback.
            index: Position of the request's item in the call.
            cleanup: Function that gives back the resources of the request (shared memory).
            result: The response.
            error: The error when the request failed, otherwise None.
        """
        try:
            inference_results[index] = error if error else result
        finally:
            cleanup()

    def _call_grpc(
        self, build_request: Callable, *args: ModelInputType
    ) -> ModelOutputType:
        """Run the items of a call over gRPC: send all requests at once, then wait for all answers.

        Args:
            build_request: Turns one item into a request (see ``_request_builder``).
            *args: One list of items for each model input.

        Returns:
            One list of arrays (one per item) for each output; the list itself when there is one output.

        Raises:
            TimeoutError: When requests do not call back within twice the request timeout.
            InferenceServerException: When the server fails a request or a request passes its deadline.
            ValueError: When a response does not match the model metadata (see ``_collect_outputs``).
        """
        num_of_requests: int = 0
        inference_results: dict[
            int, InferenceServerException | tritongrpcclient.InferResult
        ] = {}

        for index, inputs in enumerate(zip(*args)):
            infer_inputs, infer_outputs, cleanup = build_request(*inputs)
            num_of_requests += 1

            try:
                with self._send_lock:
                    self.triton_client.async_infer(
                        model_name=self.model_name,
                        inputs=infer_inputs,
                        callback=partial(
                            self.callback, inference_results, index, cleanup
                        ),
                        outputs=infer_outputs,
                        client_timeout=self.timeout_seconds,
                        **self.compression_params,
                        **self._header_options(),
                    )
            except Exception:
                cleanup()
                raise

        # Wait until the results are available in inference_results. Every request carries a deadline of
        # timeout_seconds, after which gRPC calls back with an error; this bound only protects the caller from a
        # client that never calls back.
        wait_until = time.monotonic() + 2 * self.timeout_seconds
        while len(inference_results) < num_of_requests:
            if time.monotonic() > wait_until:
                raise TimeoutError(
                    f"{num_of_requests - len(inference_results)} of {num_of_requests} gRPC requests "
                    f"did not answer within {2 * self.timeout_seconds} s"
                )
            time.sleep(MS)
        ordered_results = [inference_results[index] for index in range(num_of_requests)]

        # Validate the available results
        self._check_for_errors(ordered_results)

        return self._get_result_grpc(ordered_results)

    def _call_http(
        self, build_request: Callable, *args: ModelInputType
    ) -> ModelOutputType:
        """Run the items of a call over HTTP, one item after another.

        tritonclient's HTTP client has one connection (``concurrency=1``), so requests sent together are served one
        after another anyway. Waiting for each result before the next item is built costs nothing, and it keeps one
        range of shared memory in use at a time: a call whose items together do not fit the cache cannot block on
        ranges that it has not given back yet.

        Args:
            build_request: Turns one item into a request (see ``_request_builder``).
            *args: One list of items for each model input.

        Returns:
            One list of arrays (one per item) for each output; the list itself when there is one output.

        Raises:
            ValueError: When a response does not match the model metadata (see ``_collect_outputs``).
            InferenceServerException: When the server fails an item or does not answer within the timeout.
        """
        outputs: list[list[np.ndarray]] = [[] for _ in self.output_names]
        for inputs in zip(*args):
            infer_inputs, infer_outputs, cleanup = build_request(*inputs)
            try:
                request = self.triton_client.async_infer(
                    self.model_name,
                    infer_inputs,
                    request_id=str(next(self._request_ids)),
                    outputs=infer_outputs,
                    **self.compression_params,
                    **self._header_options(),
                )
                self._collect_outputs(
                    outputs, request.get_result(timeout=self.timeout_seconds)
                )
            finally:
                cleanup()
        return pack_outputs(outputs, self.output_names)
