"""Tests of the helpers in ``tests/infra``: a check that cannot fail protects nothing.

The release tag check and the Triton server options are tested here. The static check runs as its own step of the
GitHub Actions workflow (``.github/workflows/ci.yml``), which fails when ruff or bandit report a finding.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.infra.triton import IMAGE, client_shm_options

INFRA = Path(__file__).parent / "infra"


def test_the_tag_check_accepts_only_the_tag_of_the_package_version(
    tmp_path: Path,
) -> None:
    """Check that ``check_tag.sh`` passes for ``v<version>`` and fails, naming the right tag, for any other tag.

    The publish job runs this script before it uploads. A check that accepts every tag would publish files under a
    tag that names another version. The script reads the version from the source tree around it, and the tests of
    the installed wheel have no source tree, so the test builds a small tree with a known version.

    Args:
        tmp_path: Temporary directory that holds the small tree.
    """
    scripts = tmp_path / "tests" / "infra"
    scripts.mkdir(parents=True)
    for name in ("check_tag.sh", "lib.sh"):
        shutil.copy(INFRA / name, scripts / name)
    package = tmp_path / "src" / "deepbriq_inference_model"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "1.2.3"\n')
    script = str(scripts / "check_tag.sh")

    right = subprocess.run(
        [script, "v1.2.3"], capture_output=True, text=True, timeout=60
    )
    wrong = subprocess.run(
        [script, "v1.2.4"], capture_output=True, text=True, timeout=60
    )

    assert right.returncode == 0
    assert wrong.returncode == 1
    assert "tag the release v1.2.3" in wrong.stderr


@pytest.mark.parametrize(
    "tag, expected",
    [
        ("25.06-py3", []),
        ("25.12-py3", []),
        ("26.03-py3", []),
        ("26.04-py3", ["--allow-client-shm=true"]),
        ("26.05-py3", ["--allow-client-shm=true"]),
        ("26.11-py3", ["--allow-client-shm=true"]),
    ],
)
def test_the_server_option_for_client_shared_memory_follows_the_triton_release(
    tag: str, expected: list[str]
) -> None:
    """Check that ``--allow-client-shm`` is given to the releases that know it (26.04 and later) and to no other.

    A Triton release that does not know the option refuses to start with it, so the tests of that release would
    all stop at the server; a release that knows it needs the option before a client may register shared memory.

    Args:
        tag: Tag of the Triton image.
        expected: The options that the test server must get.
    """
    assert client_shm_options(f"{IMAGE}:{tag}") == expected
