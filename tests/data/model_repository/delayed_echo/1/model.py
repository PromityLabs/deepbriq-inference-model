"""Triton Python-backend model for the result-order test (tests/matrix/test_run_triton.py).

The model waits as many milliseconds as its input says and returns the input unchanged. When the first
items of a call wait longest, the server finishes the items in reverse order, so a client that returns
results in the order they arrive, instead of the order of the inputs, is caught every time.
"""

import time
from typing import List

import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    """Echo model with a delay set by its input; Triton creates one instance per instance_group slot."""

    def execute(
        self, requests: List["pb_utils.InferenceRequest"]
    ) -> List["pb_utils.InferenceResponse"]:
        """Answer each request after waiting for its delay.

        Args:
            requests: Inference requests; one per call item, since the model has no batching.

        Returns:
            One response per request, whose output ECHO equals the input DELAY_MS.
        """
        responses = []
        for request in requests:
            delay_ms = pb_utils.get_input_tensor_by_name(request, "DELAY_MS").as_numpy()
            time.sleep(float(delay_ms[0]) / 1000.0)
            responses.append(
                pb_utils.InferenceResponse([pb_utils.Tensor("ECHO", delay_ms.copy())])
            )
        return responses
