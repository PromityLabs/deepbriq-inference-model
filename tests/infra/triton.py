"""Start, check and stop Triton server containers for the tests.

The functions call the ``docker`` command line, so the process needs access to the Docker daemon. On a
host where the user is not in the ``docker`` group, run the tests under ``sg docker -c "..."``.
"""

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

# The image of the Triton server; the tag is chosen by the pipeline (DEEPBRIQ_MODEL_TRITON_TAG).
IMAGE = "nvcr.io/nvidia/tritonserver"
HTTP_PORT = 8000
GRPC_PORT = 8001
POLL_SECONDS = 1.0
MODEL_STATES_TIMEOUT_SECONDS = 30.0
STOP_GRACE_SECONDS = 30
# Containers carry this label with the id of the run that started them, so that a run (or a person) can find
# and remove the ones a killed run left behind: docker ps --filter label=deepbriq-model-tests
CONTAINER_LABEL = "deepbriq-model-tests"
RUN_ID_ENV = "DEEPBRIQ_MODEL_RUN_ID"
# The first Triton release whose server knows the option --allow-client-shm (year, month of the release). The option is
# absent from the command line parser of release r26.03 and present in r26.04
# (https://github.com/triton-inference-server/server, src/command_line_parser.cc); an older server refuses to start
# with it. Such a server lets clients register shared memory without the option.
CLIENT_SHM_OPTION_FROM_RELEASE = (26, 4)


@dataclass(frozen=True)
class Server:
    """A running Triton container.

    Attributes:
        container_id: Docker container id; ``stop_server`` removes exactly this container.
        image: Image the container runs.
        http_url: ``host:port`` of the HTTP endpoint.
        grpc_url: ``host:port`` of the gRPC endpoint.
        shm_prefix: Prefix of the shared memory regions of the container's Python backend; ``stop_server``
            removes the leftovers that carry it.
    """

    container_id: str
    image: str
    http_url: str
    grpc_url: str
    shm_prefix: str


def _docker(*arguments: str) -> str:
    """Run a docker command and return its standard output, stripped.

    Args:
        *arguments: The arguments of the ``docker`` command line, without ``docker`` itself.

    Returns:
        The standard output without leading and trailing white space.

    Raises:
        subprocess.CalledProcessError: When docker fails; the error carries its output.
    """
    result = subprocess.run(
        ["docker", *arguments], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def client_shm_options(image: str) -> List[str]:
    """Give the server options that allow clients to register shared memory, for the release of an image.

    Called by ``start_server``.

    Args:
        image: Full image name with a tag of the form ``<year>.<month>-py3``, for example ``26.05-py3``.

    Returns:
        ``["--allow-client-shm=true"]`` for a release that knows the option, otherwise an empty list.

    Raises:
        ValueError: When the tag does not start with ``<year>.<month>``.
    """
    tag = image.rpartition(":")[2]
    year, month = tag.split("-")[0].split(".")[:2]
    release = (int(year), int(month))
    return (
        ["--allow-client-shm=true"] if release >= CLIENT_SHM_OPTION_FROM_RELEASE else []
    )


def start_server(image: str, model_repository: Path, gpus: str = "all") -> Server:
    """Start a Triton container in the background.

    The model repository is mounted read-only. Ports are published on 127.0.0.1 and chosen by
    Docker, so several servers and other services can run at once. ``--ipc=host`` lets the server
    open the client's system and CUDA shared memory regions; ``--allow-client-shm`` allows the
    client to register them. Models that fail to load do not stop the server
    (``--exit-on-error=false``); their state is reported by ``model_states``.

    Args:
        image: Full image name with tag.
        model_repository: Directory with the Triton model repository.
        gpus: Value of ``docker run --gpus``.

    Returns:
        The started server; call ``wait_ready`` before use.
    """
    shm_prefix = f"imtests{os.getpid()}x{time.time_ns()}"
    container_id = _docker(
        "run", "--detach", f"--gpus={gpus}", "--ipc=host",
        "--label", f"{CONTAINER_LABEL}={os.environ.get(RUN_ID_ENV, 'manual')}",
        "--publish", f"127.0.0.1::{HTTP_PORT}", "--publish", f"127.0.0.1::{GRPC_PORT}",
        "--volume", f"{model_repository.resolve()}:/models:ro",
        image,
        "tritonserver", "--model-repository=/models", *client_shm_options(image),
        "--exit-on-error=false", "--strict-readiness=false",
        f"--backend-config=python,shm-region-prefix-name={shm_prefix}",
    )  # fmt: skip
    return Server(
        container_id,
        image,
        _published(container_id, HTTP_PORT),
        _published(container_id, GRPC_PORT),
        shm_prefix,
    )


def _published(container_id: str, port: int) -> str:
    """Find the host address of a published container port.

    Args:
        container_id: Docker container id.
        port: Port inside the container.

    Returns:
        The address as ``127.0.0.1:<port>``.
    """
    return _docker("port", container_id, f"{port}/tcp").splitlines()[0]


def wait_ready(server: Server, timeout_seconds: float) -> None:
    """Wait until the server answers its readiness endpoint.

    Args:
        server: The server.
        timeout_seconds: Maximal waiting time.

    Raises:
        RuntimeError: When the container stops or the time runs out; the message holds the logs.
    """
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if (
            _docker("inspect", "--format", "{{.State.Running}}", server.container_id)
            != "true"
        ):
            raise RuntimeError(
                f"Triton container {server.image} stopped:\n{server_logs(server)}"
            )
        try:
            with urllib.request.urlopen(
                f"http://{server.http_url}/v2/health/ready", timeout=POLL_SECONDS
            ):
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            # A server that has opened its port but is still loading answers slowly: ask again.
            time.sleep(POLL_SECONDS)
    raise RuntimeError(
        f"Triton {server.image} not ready after {timeout_seconds} s:\n{server_logs(server)}"
    )


def model_states(server: Server) -> Dict[str, Dict[str, str]]:
    """Read the load state of every model in the repository from the server.

    Args:
        server: A ready server.

    Returns:
        Model name to a dictionary with ``state`` (e.g. READY, UNAVAILABLE) and ``reason``.
    """
    request = urllib.request.Request(
        f"http://{server.http_url}/v2/repository/index", data=b"{}", method="POST"
    )
    with urllib.request.urlopen(
        request, timeout=MODEL_STATES_TIMEOUT_SECONDS
    ) as response:
        index: List[Dict[str, str]] = json.load(response)
    return {
        entry["name"]: {
            "state": entry.get("state", ""),
            "reason": entry.get("reason", ""),
        }
        for entry in index
    }


def server_logs(server: Server) -> str:
    """Read the logs of the container.

    Args:
        server: The server.

    Returns:
        The standard output followed by the standard error of the container.
    """
    result = subprocess.run(
        ["docker", "logs", server.container_id], capture_output=True, text=True
    )
    return result.stdout + result.stderr


def stop_server(server: Server) -> None:
    """Stop the container started by ``start_server`` and remove it.

    The container gets a SIGTERM first and time to shut down: Triton then stops its Python backend, which
    removes the shared memory regions it created. With ``--ipc=host`` these are files in the host's
    ``/dev/shm``, and ``docker rm --force`` (SIGKILL) would leave them there (about 16 per run). Leftovers
    that remain after a long session are removed by their unique prefix (see ``Server.shm_prefix``).

    Args:
        server: The server; nothing else is touched.
    """
    subprocess.run(
        ["docker", "stop", "--time", str(STOP_GRACE_SECONDS), server.container_id],
        capture_output=True,
        check=False,
    )
    subprocess.run(
        ["docker", "rm", "--force", server.container_id],
        capture_output=True,
        check=False,
    )
    # The Python backend of a long session can leave regions behind even after a graceful stop. They belong to
    # root (the container made them), so a short container with the host's /dev/shm removes them. The prefix is
    # unique to this server, so these files, and only these, go.
    subprocess.run(
        [
            "docker", "run", "--rm", "--ipc=host", "--entrypoint", "sh", server.image,
            "-c", f"rm -f /dev/shm/{server.shm_prefix}*",
        ],  # fmt: skip
        capture_output=True,
        check=False,
    )
