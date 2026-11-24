"""Checksums of the files of a saved stage: ``save`` records them in ``config.json``, ``load`` checks them.

A checksum does not make a model file safe to run: whoever can write the file and the ``config.json`` next to it can
write a matching checksum too. It detects that a stored model changed afterwards (a damaged copy, a file swapped in a
shared model store), before the file is parsed or run.
"""

import hashlib
from pathlib import Path
from typing import Any

from .models.onnx_model import onnx_weight_files
from .types import ExportType

_BLOCK_BYTES = 1 << 20


def sha256_of(path: Path) -> str:
    """The SHA-256 checksum of a file as hexadecimal text, read in blocks so that a large model needs no memory.

    Args:
        path: The file.

    Returns:
        64 hexadecimal characters.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_checksums(model_path: Path, export_type: ExportType) -> dict[str, str]:
    """Checksums of a written stage: its model file and, for ONNX, the weight files that the model file names.

    Args:
        model_path: The model file in its final place.
        export_type: How the stage was exported.

    Returns:
        File name (relative to the directory of the model file) to checksum.
    """
    names = [model_path.name]
    if export_type == ExportType.ONNX:
        names += onnx_weight_files(str(model_path))
    return {name: sha256_of(model_path.parent / name) for name in names}


def require_checksums(directory: Path, recorded: Any) -> None:
    """Check the files of a stage against the checksums that ``config.json`` records for them.

    Args:
        directory: The resolved model directory; the files named in ``recorded`` must lie inside it.
        recorded: The ``sha256`` entry of a stage: a dictionary from file name to checksum.

    Raises:
        ValueError: When the entry is not a dictionary of names and texts, a file lies outside the directory,
            or a file has another checksum than recorded.
        FileNotFoundError: When a file named in ``recorded`` does not exist.
    """
    if not isinstance(recorded, dict) or not all(
        isinstance(name, str) and isinstance(value, str)
        for name, value in recorded.items()
    ):
        raise ValueError(
            "config.json: sha256 of a stage must map file names to checksums"
        )
    for name, expected in recorded.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(
                f"config.json: the checksummed file {name!r} is outside the model directory"
            )
        if not path.is_file():
            raise FileNotFoundError(
                f"file {name!r} that config.json holds a checksum for does not exist in {directory}"
            )
        if sha256_of(path) != expected:
            raise ValueError(
                f"file {name!r} does not match the sha256 recorded in config.json: it changed after it was saved"
            )
