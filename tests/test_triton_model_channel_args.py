"""Unit tests of the options TritonModel checks and passes to the Triton client when it is created.

The gRPC client is created without channel arguments, so it keeps the client library's default load
balancing. These tests replace the Triton gRPC client by a fake that records its constructor
arguments, so no server is needed.
"""

import tritonclient.grpc as tritongrpcclient

from deepbriq_inference_model.models import TritonModel


class _FakeGrpcClient:
    """Stand-in for tritonclient's gRPC InferenceServerClient: records its arguments, serves empty metadata.

    Args:
        **kwargs: Constructor arguments, kept in ``self.kwargs`` for the assertions.
    """

    def __init__(self, **kwargs):
        """Keep the constructor arguments.

        Args:
            **kwargs: Constructor arguments, kept in ``self.kwargs``.
        """
        self.kwargs = kwargs

    def get_model_metadata(self, model_name, model_version="", client_timeout=None):
        """Give the metadata of a model without inputs or outputs, enough for ``TritonModel`` to start.

        Args:
            model_name: Name of the model.
            model_version: Version (not used).
            client_timeout: Deadline of the call (not used).

        Returns:
            An object with the attributes of a gRPC metadata answer.
        """
        return type(
            "ModelMetadata",
            (),
            {
                "name": model_name,
                "platform": "python",
                "versions": ["1"],
                "inputs": [],
                "outputs": [],
            },
        )()


def test_triton_clients_are_verbose_only_when_the_environment_asks(monkeypatch):
    """Verbose client logging is a global switch (DEEPBRIQ_TRITON_VERBOSE), not an argument of every model.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    created = []
    monkeypatch.setattr(
        tritongrpcclient,
        "InferenceServerClient",
        lambda **kwargs: created.append(kwargs) or _FakeGrpcClient(**kwargs),
    )

    monkeypatch.delenv("DEEPBRIQ_TRITON_VERBOSE", raising=False)
    TritonModel("dns:///backend:8001", "demo", protocol="grpc")
    monkeypatch.setenv("DEEPBRIQ_TRITON_VERBOSE", "1")
    TritonModel("dns:///backend:8001", "demo", protocol="grpc")

    assert [kwargs["verbose"] for kwargs in created] == [False, True]
