"""Tests of the protections that keep a hostile or damaged input from doing harm.

The package runs models, and its inputs may come from outside. These tests build the hostile cases (a model
directory whose files lead out of it, an ONNX file that names a weight file anywhere on the host, a model file
that changed after it was saved, a configuration that is not one, a call that is too large or has the wrong shape)
and check that each is refused with an error that names the cause. Each test can fail when the protection is
missing: the hostile input is accepted today by the code without it.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from deepbriq_inference_model import (
    FLEX,
    ExportType,
    ModelConfig,
    ModelEnsemble,
    TensorConfig,
)
from deepbriq_inference_model.models import ONNXModel
from deepbriq_inference_model.models.shared_memory_allocator import (
    SharedMemoryAllocator,
)

# --- the model directory -------------------------------------------------------------------------------------


def _saved_ensemble(
    directory: Path, export_type: ExportType = ExportType.TORCH
) -> Path:
    """Save a one-stage ensemble (a linear layer of 4 inputs and 2 outputs).

    Args:
        directory: Where to save it.
        export_type: Format of the stage.

    Returns:
        The directory of the ensemble, the one that holds ``config.json``.
    """
    stage = ModelConfig(
        export_type,
        nn.Linear(4, 2),
        True,
        (TensorConfig("X", (FLEX, 4), "float32"),),
        (TensorConfig("Y", (FLEX, 2), "float32"),),
    )
    ensemble = ModelEnsemble(
        "tiny", stage, sample_input=(np.zeros((1, 4), np.float32),)
    )
    ensemble.save(str(directory))
    return directory / "tiny"


def test_a_model_file_that_is_a_link_to_another_directory_is_refused(
    tmp_path: Path,
) -> None:
    """``config.json`` names ``model.pt`` and that name is a symbolic link to a file outside the directory.

    The link stays inside the directory by name, so a check that only normalises the path accepts it, and
    loading would run a TorchScript file from anywhere on the host.

    Args:
        tmp_path: Temporary directory of the test.
    """
    saved = _saved_ensemble(tmp_path / "store")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "model.pt").write_bytes((saved / "model.pt").read_bytes())
    (saved / "model.pt").unlink()
    os.symlink(outside / "model.pt", saved / "model.pt")
    config = json.loads((saved / "config.json").read_text())
    config["model"].pop(
        "sha256"
    )  # a checksum would catch a changed file; this test is about the place
    (saved / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="outside the model directory"):
        ModelEnsemble.load(str(saved))


def test_a_link_that_stays_inside_the_directory_still_loads(tmp_path: Path) -> None:
    """A model file that is a link to another file of the same directory is accepted: only a way out is refused.

    Args:
        tmp_path: Temporary directory of the test.
    """
    saved = _saved_ensemble(tmp_path / "store")
    (saved / "real.pt").write_bytes((saved / "model.pt").read_bytes())
    (saved / "model.pt").unlink()
    os.symlink(saved / "real.pt", saved / "model.pt")

    assert ModelEnsemble.load(str(saved)).model_name == "tiny"


def _onnx_file_naming_weights(path: Path, location: str) -> None:
    """Write a small ONNX file whose only weight tensor is stored in an external file named ``location``.

    Args:
        path: Where to write the ``.onnx`` file.
        location: The text the file gives as the place of the weights (for example ``../secret.bin``).
    """
    import onnx
    from onnx import TensorProto, helper

    weights = helper.make_tensor(
        "W", TensorProto.FLOAT, [2], vals=b"\x00" * 8, raw=True
    )
    weights.data_location = TensorProto.EXTERNAL
    weights.ClearField("raw_data")
    for key, value in (("location", location), ("offset", "0"), ("length", "8")):
        entry = weights.external_data.add()
        entry.key, entry.value = key, value
    node = helper.make_node("Add", ["X", "W"], ["Y"])
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
        [weights],
    )
    # An older IR version and opset, so that every ONNX Runtime of the toolchains can load the file.
    model = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)]
    )
    onnx.save(model, str(path))


@pytest.mark.parametrize(
    "location",
    ["../secret.bin", "/etc/hostname", "sub/../../secret.bin"],
    ids=["parent-directory", "absolute-path", "dotdot-inside"],
)
def test_an_onnx_file_naming_a_weight_file_outside_its_directory_is_refused(
    tmp_path: Path, location: str
) -> None:
    """An ONNX file that points its weights at ``../x``, an absolute path or ``a/../../x`` is refused before ONNX Runtime opens it.

    Older ONNX Runtime versions read such a file, and ``save`` would copy it into the output directory
    (the same class of fault as CVE-2024-27318 in the onnx package).

    Args:
        tmp_path: Temporary directory of the test.
        location: The weight file location written into the ONNX file.
    """
    (tmp_path / "secret.bin").write_bytes(b"\x01" * 8)
    directory = tmp_path / "model"
    directory.mkdir()
    _onnx_file_naming_weights(directory / "model.onnx", location)

    with pytest.raises(
        ValueError, match="names the weight file .* outside the model directory"
    ):
        ONNXModel(str(directory / "model.onnx"))


def test_an_onnx_weight_file_that_is_a_link_out_of_the_directory_is_refused(
    tmp_path: Path,
) -> None:
    """A weight file that is a symbolic link to another directory is refused; the same file inside loads.

    Args:
        tmp_path: Temporary directory of the test.
    """
    directory = tmp_path / "model"
    directory.mkdir()
    (tmp_path / "secret.bin").write_bytes(b"\x01" * 8)
    os.symlink(tmp_path / "secret.bin", directory / "weights.bin")
    _onnx_file_naming_weights(directory / "model.onnx", "weights.bin")

    with pytest.raises(ValueError, match="outside the model directory"):
        ONNXModel(str(directory / "model.onnx"))

    os.unlink(directory / "weights.bin")
    (directory / "weights.bin").write_bytes(b"\x00" * 8)
    assert ONNXModel(str(directory / "model.onnx")).input_names == ["X"]


# --- checksums ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("export_type", [ExportType.TORCH, ExportType.ONNX])
def test_a_model_file_that_changed_after_saving_is_refused(
    tmp_path: Path, export_type: ExportType
) -> None:
    """One flipped byte in the saved model file makes ``load`` fail, naming the file, before the file is parsed.

    Args:
        tmp_path: Temporary directory of the test.
        export_type: Format of the saved stage.
    """
    saved = _saved_ensemble(tmp_path, export_type)
    # The file that config.json names, not a glob: newer torch also writes model.onnx.data, and a glob returns
    # the two files in the order of the file system.
    model_file = (
        saved / json.loads((saved / "config.json").read_text())["model"]["model"]
    )
    data = bytearray(model_file.read_bytes())
    data[len(data) // 2] ^= 0xFF
    model_file.write_bytes(bytes(data))

    with pytest.raises(
        ValueError, match=f"{model_file.name!r} does not match the sha256"
    ):
        ModelEnsemble.load(str(saved))


def test_an_unchanged_ensemble_loads_and_a_file_without_checksums_loads_too(
    tmp_path: Path,
) -> None:
    """The checksums do not get in the way of a good file, and a ``config.json`` without checksums (written by hand) loads.

    Args:
        tmp_path: Temporary directory of the test.
    """
    saved = _saved_ensemble(tmp_path)
    assert ModelEnsemble.load(str(saved)).model_name == "tiny"

    config = json.loads((saved / "config.json").read_text())
    del config["model"]["sha256"]
    (saved / "config.json").write_text(json.dumps(config))

    assert ModelEnsemble.load(str(saved)).model_name == "tiny"


@pytest.mark.parametrize(
    "recorded",
    [["model.pt"], {"model.pt": 7}, {"../x": "0" * 64}],
    ids=["list", "number", "path-out"],
)
def test_a_malformed_checksum_entry_is_refused(
    tmp_path: Path, recorded: object
) -> None:
    """The ``sha256`` entry must map names of files inside the directory to texts; anything else is an error.

    Args:
        tmp_path: Temporary directory of the test.
        recorded: The faulty ``sha256`` entry written into ``config.json``.
    """
    saved = _saved_ensemble(tmp_path)
    config = json.loads((saved / "config.json").read_text())
    config["model"]["sha256"] = recorded
    (saved / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="sha256|outside the model directory"):
        ModelEnsemble.load(str(saved))


# --- the declaration of a tensor -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, shape, dtype, message",
    [
        (7, (2,), "float32", "name must be a non-empty string"),
        ("", (2,), "float32", "name must be a non-empty string"),
        ("x", "abc", "float32", "shape of tensor 'x'"),
        ("x", (-5, 10), "float32", "shape of tensor 'x'"),
        ("x", (10**30, True), "float32", "shape of tensor 'x'"),
        ("x", (1.5,), "float32", "shape of tensor 'x'"),
        ("x", (2,), "object", "dtype of tensor 'x'"),
        ("x", (2,), "bool", "dtype of tensor 'x'"),
    ],
)
def test_a_tensor_declaration_that_cannot_be_one_is_refused(
    name: object, shape: object, dtype: object, message: str
) -> None:
    """A name that is not text, a shape that is not a list of sizes, or an unsupported dtype fails when created.

    A ``config.json`` with such a tensor used to load and fail much later with an unrelated error. ``True`` is
    an integer in Python, so it needs its own case. The check applies to the constructor, hence to ``load`` too.

    Args:
        name: Tensor name.
        shape: Tensor shape.
        dtype: Tensor dtype.
        message: Part of the expected error message, naming the faulty field.
    """
    with pytest.raises(ValueError, match=message):
        TensorConfig(name, shape, dtype)


def test_a_shape_given_as_a_list_becomes_a_tuple() -> None:
    """A shape read from JSON is a list; it is stored as a tuple, so loaded and built declarations compare equal."""
    assert TensorConfig("x", [-1, 3], "float32") == TensorConfig(
        "x", (-1, 3), "float32"
    )


# --- shared memory ---------------------------------------------------------------------------------------------


class _MemoryAllocator(SharedMemoryAllocator):
    """An allocator that hands out numbered buffers and writes nothing: only the bookkeeping of the cache is real."""

    def _create_buffer(self, size_bytes, key):
        """Return a placeholder buffer: only the bookkeeping of the cache is tested.

        Args:
            size_bytes: Size in bytes.
            key: The device key (not used).
        """
        return object()

    def _destroy_buffer(self, handle):
        """Do nothing: there is no real buffer to destroy.

        Args:
            handle: The handle of a buffer that ``_create_buffer`` returned.
        """
        pass

    def _write_buffer(self, handle, offset_bytes, values):
        """Do nothing: no data is stored.

        Args:
            handle: The handle of a buffer that ``_create_buffer`` returned.
            offset_bytes: Offset in bytes.
            values: The values (not stored).
        """
        pass


def test_acquire_gives_up_after_its_deadline_and_names_the_setting_to_raise() -> None:
    """With every range checked out, ``acquire`` raises ``TimeoutError`` after the deadline instead of waiting for ever."""
    allocator = _MemoryAllocator(32, 32)
    held = allocator.acquire(32)

    with pytest.raises(TimeoutError, match="shared_memory_max_size_bytes"):
        allocator.acquire(16, timeout_seconds=0.2)

    allocator.release(held)
    assert allocator.acquire(16, timeout_seconds=0.2).size_bytes == 16


def test_an_existing_system_region_is_not_opened_again(monkeypatch) -> None:
    """The allocator asks for a region that must not exist yet (``create_only``), so another process's region is an error.

    Args:
        monkeypatch: The pytest fixture that changes attributes and undoes the change after the test.
    """
    import deepbriq_inference_model.models.shared_memory_allocator as module

    seen = {}

    def create(name, key, size, create_only=False):
        """Record the ``create_only`` flag and fail as the system does when the region exists.

        Args:
            name: Name of the region.
            key: Key of the region.
            size: Size of the region.
            create_only: Whether the region must not exist yet.
        """
        seen["create_only"] = create_only
        raise FileExistsError(key)

    monkeypatch.setattr(
        module.system_shared_memory, "create_shared_memory_region", create
    )
    allocator = module.create_shared_memory_allocator(
        "system_shared_memory", object(), "prefix", 16, 32
    )

    with pytest.raises(FileExistsError):
        allocator.acquire(16)
    assert seen["create_only"] is True


# --- calls of a loaded ensemble ---------------------------------------------------------------------------------


@pytest.fixture
def tiny_ensemble(tmp_path: Path) -> ModelEnsemble:
    """Give a saved one-stage ensemble, loaded with limits of 3 items and 100 bytes per call.

    Args:
        tmp_path: Temporary directory of the test.

    Returns:
        The loaded ensemble.
    """
    return ModelEnsemble.load(
        str(_saved_ensemble(tmp_path)), max_items_per_call=3, max_bytes_per_call=100
    )


def test_a_call_with_too_many_items_or_bytes_is_refused(tmp_path: Path) -> None:
    """Four items (3 allowed) and seven items of 16 bytes (100 bytes allowed) are refused, naming the parameter.

    Each limit is set alone, so that the message shows which one stopped the call; the limit itself passes.

    Args:
        tmp_path: Temporary directory of the test.
    """
    saved = str(_saved_ensemble(tmp_path))
    item = np.zeros(4, np.float32)
    by_items = ModelEnsemble.load(saved, max_items_per_call=3)
    by_bytes = ModelEnsemble.load(saved, max_bytes_per_call=100)

    with pytest.raises(ValueError, match="4 items, more than max_items_per_call=3"):
        by_items([item] * 4)
    with pytest.raises(ValueError, match="112 bytes, more than max_bytes_per_call=100"):
        by_bytes(np.zeros((7, 4), np.float32))
    assert len(by_items([item] * 3)) == 3
    assert len(by_bytes([item] * 6)) == 6


@pytest.mark.parametrize(
    "value",
    [np.zeros(5, np.float32), np.zeros((4, 1), np.float32), np.zeros((), np.float32)],
    ids=["wrong-size", "wrong-rank", "scalar"],
)
def test_an_item_of_another_shape_than_declared_is_refused(
    tiny_ensemble: ModelEnsemble, value: np.ndarray
) -> None:
    """An item that is not 4 numbers long is refused, naming the input and both shapes, in the list and the array form.

    Args:
        tiny_ensemble: A saved one-stage ensemble with limits on the size of a call.
        value: The value under test.
    """
    with pytest.raises(ValueError, match="input 'X' must have shape"):
        tiny_ensemble([value])
    with pytest.raises(ValueError, match="input 'X' must have shape"):
        tiny_ensemble(value[np.newaxis] if value.ndim else value.reshape(1))


def test_a_free_dimension_accepts_any_size(tiny_ensemble: ModelEnsemble) -> None:
    """The batch axis is ``FLEX``: one, two or three items all pass; only the fixed 4 is checked.

    Args:
        tiny_ensemble: A saved one-stage ensemble with limits on the size of a call.
    """
    for count in (1, 2, 3):
        assert len(tiny_ensemble([np.zeros(4, np.float32)] * count)) == count
