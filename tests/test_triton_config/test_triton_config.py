"""Tests of the Triton model configuration (config.pbtxt) written for a model stage."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from google.protobuf import text_format
from torch import nn
from tritonclient.grpc import model_config_pb2

from deepbriq_inference_model import FLEX, ModelEnsemble, TensorConfig
from deepbriq_inference_model.model_config import ModelConfig
from deepbriq_inference_model.triton_config import (
    dtype_str_2_triton_enum,
    onnx_shapes,
    to_triton_protobuf,
    triton_dims,
)
from deepbriq_inference_model.types import ExportType


@pytest.mark.parametrize(
    "mock_model_config_main_model, output",
    [
        ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}, "pytorch.txt"),
        ({"export_type": ExportType.ONNX, "model_type": "ONNXModel"}, "onnx.txt"),
        ({"export_type": ExportType.TORCH, "model_type": "NNModule"}, "pytorch.txt"),
        ({"export_type": ExportType.ONNX, "model_type": "NNModule"}, "onnx.txt"),
    ],
    indirect=["mock_model_config_main_model"],
)
def test_to_triton_protobuf(
    mock_model_config_main_model: ModelConfig, output: nn.Module
) -> None:
    """The config written for a model stage equals the stored text file, byte for byte.

    The Triton platform follows the export type of the stage, whether its model is a file or a module that is
    still to be exported: TorchScript gives ``pytorch_libtorch``, ONNX ``onnxruntime_onnx``.

    Args:
        mock_model_config_main_model: ModelConfig of the ResNet-18 model, given as a file or as a module.
        output: Suffix of the expected file in tests/test_triton_config/data/.
    """
    filename = Path(__file__).resolve().parent / "data" / f"proto_{output}"
    with open(filename, "r") as f:
        expected_output = f.read()
    triton_protobuf = to_triton_protobuf(mock_model_config_main_model, "model")
    assert triton_protobuf == expected_output


class Doubler(nn.Module):
    """Multiplies by two: a model whose input and output shapes are the same and can be left open."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Double the values.

        Args:
            values: Any tensor.

        Returns:
            Twice the values.
        """
        return values * 2


def _repository(tmp_path: Path, name: str, from_files: bool) -> Path:
    """Write the Triton repository of the catalogue's three-stage ensemble, from modules or from saved files.

    Args:
        tmp_path: Directory for the files.
        name: Name of the ensemble.
        from_files: Whether to save the ensemble and export the loaded one (what deployments do) instead of
            the one built from modules.

    Returns:
        The repository directory.
    """
    from tests.matrix.catalogue import catalogue_ensemble

    ensemble = catalogue_ensemble(name=name)
    if from_files:
        ensemble.save(str(tmp_path / "saved"))
        ensemble = ModelEnsemble.load(str(tmp_path / "saved" / name), "cpu")
    ensemble.export_triton(str(tmp_path / "repository"))
    return tmp_path / "repository"


def test_export_triton_writes_a_model_per_stage_and_the_ensemble(
    tmp_path: Path,
) -> None:
    """The repository has a directory per stage with its model file and config, and the ensemble that chains them.

    Args:
        tmp_path: Temporary directory of the test.
    """
    repository = _repository(tmp_path, "chain", from_files=False)

    assert sorted(path.name for path in repository.iterdir()) == [
        "chain",
        "chain_ensemble",
        "chain_postprocess",
        "chain_preprocess",
    ]
    for stage in ("chain", "chain_preprocess", "chain_postprocess"):
        assert (repository / stage / "1" / "model.pt").is_file()
        assert (
            'platform: "pytorch_libtorch"'
            in (repository / stage / "config.pbtxt").read_text()
        )
    assert (repository / "chain_ensemble" / "1").is_dir()
    ensemble_config = (repository / "chain_ensemble" / "config.pbtxt").read_text()
    for stage in ("chain_preprocess", "chain", "chain_postprocess"):
        assert f'model_name: "{stage}"' in ensemble_config


def test_export_triton_gives_the_same_repository_from_modules_and_from_files(
    tmp_path: Path,
) -> None:
    """An ensemble built from modules and the same ensemble loaded from files write identical Triton configs.

    Before, only a loaded ensemble could be exported to Triton, so the repository of a freshly built one was
    unreachable without a save and load in between.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from_modules = _repository(tmp_path / "modules", "chain", from_files=False)
    from_files = _repository(tmp_path / "files", "chain", from_files=True)

    for config in from_modules.glob("*/config.pbtxt"):
        assert (
            config.read_text()
            == (from_files / config.relative_to(from_modules)).read_text()
        )


def _dims_of_first_input(repository: Path, stage: str) -> list[int]:
    """Read the dimensions that the ``config.pbtxt`` of a stage gives for its first input.

    Args:
        repository: The Triton model repository.
        stage: Name of the stage's directory in it.

    Returns:
        The dimensions, without the batch dimension.
    """
    config = model_config_pb2.ModelConfig()
    text_format.Parse((repository / stage / "config.pbtxt").read_text(), config)
    return list(config.input[0].dims)


@pytest.mark.parametrize(
    "exported_shape, declared_shape, expected_dims",
    [
        ((-1, -1), (-1, 8), [-1]),
        ((-1, 8), (-1, -1), [8]),
    ],
    ids=["file-open-declared-fixed", "file-fixed-declared-open"],
)
def test_onnx_stage_config_takes_its_shape_from_the_file(
    tmp_path: Path,
    exported_shape: tuple[int, int],
    declared_shape: tuple[int, int],
    expected_dims: list[int],
) -> None:
    """Triton gets the dimensions that the ONNX file has, whatever the saved config declares.

    Triton refuses a model whose configuration disagrees with its file. The exporter of torch can leave a
    dimension open that the stage declares fixed (the resize of the catalogue's image models), and the declared
    shape was written regardless. Here the saved declaration is edited to disagree with the file, both ways.

    Args:
        tmp_path: Directory for the files.
        exported_shape: Shape declared when the stage is exported, which decides the dynamic axes of the file.
        declared_shape: Shape declared in the saved config.json instead.
        expected_dims: The dimensions after the batch axis that the config must give.
    """
    stage = ModelConfig(
        ExportType.ONNX,
        Doubler(),
        True,
        (TensorConfig("X", exported_shape, "float32"),),
        (TensorConfig("Y", exported_shape, "float32"),),
    )
    ModelEnsemble("scale", stage, sample_input=(np.zeros((2, 8), np.float32),)).save(
        str(tmp_path)
    )
    config_path = tmp_path / "scale" / "config.json"
    config = json.loads(config_path.read_text())
    for kind in ("inputs", "outputs"):
        for tensor in config["model"][kind].values():
            tensor["shape"] = list(declared_shape)
    config_path.write_text(json.dumps(config))

    ModelEnsemble.load(str(tmp_path / "scale"), "cpu").export_triton(
        str(tmp_path / "repository")
    )

    assert _dims_of_first_input(tmp_path / "repository", "scale") == expected_dims


def test_onnx_shapes_reads_open_dimensions_as_flex(tmp_path: Path) -> None:
    """A dimension that the file names or leaves unknown is reported as FLEX, a fixed one by its size.

    Args:
        tmp_path: Temporary directory of the test.
    """
    stage = ModelConfig(
        ExportType.ONNX,
        Doubler(),
        True,
        (TensorConfig("X", (-1, -1), "float32"),),
        (TensorConfig("Y", (-1, -1), "float32"),),
    )
    saved = stage._save(
        (np.zeros((2, 8), np.float32),), str(tmp_path), "model", verify=False
    )

    assert onnx_shapes(str(tmp_path / saved["model"])) == {
        "X": (FLEX, FLEX),
        "Y": (FLEX, FLEX),
    }


def test_a_shape_with_other_rank_than_declared_is_refused() -> None:
    """A file with another number of dimensions than the stage declares cannot be written into a config."""
    tensor = TensorConfig("X", (-1, 3), "float32")

    with pytest.raises(
        ValueError,
        match="'X' has 3 dimensions in the model file, the config declares 2",
    ):
        triton_dims(tensor, True, {"X": (-1, 3, 3)})


REPOSITORY_GOLDENS = Path(__file__).resolve().parent / "data" / "repositories"


@pytest.mark.parametrize(
    "entry_name, export_type",
    [("pre_model_post", ExportType.TORCH), ("single_io", ExportType.ONNX)],
)
def test_repository_configs_equal_the_stored_files(
    tmp_path: Path, entry_name: str, export_type: ExportType
) -> None:
    """Every config.pbtxt of the exported repository equals a reviewed file, byte for byte.

    The stored files were read by hand: platforms, names of the steps, dimensions without the batch axis, the
    dynamic batching of the batched stages and no batching of the ensemble. A change of any of them must be a
    deliberate change of these files. The three-stage entry has stages with and without a batch axis; the ONNX
    entry takes its dimensions from the file.

    Args:
        tmp_path: Directory for the repository.
        entry_name: Catalogue entry.
        export_type: Format of its stages.
    """
    from tests.matrix.catalogue import catalogue_ensemble

    name = f"{entry_name}_{export_type.value.lower()}"
    catalogue_ensemble(entry_name, name, export_type).export_triton(str(tmp_path))

    stored = {
        path.stem: path.read_text()
        for path in (REPOSITORY_GOLDENS / name).glob("*.pbtxt")
    }
    written = {
        (
            config.parent.name.removeprefix(name).strip("_") or "model"
        ): config.read_text()
        for config in tmp_path.glob("*/config.pbtxt")
    }
    assert written == stored


def test_max_batch_size_is_a_parameter(tmp_path: Path) -> None:
    """The largest batch of a stage with a flexible batch axis is the one given, not a fixed 32.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from tests.matrix.catalogue import catalogue_ensemble

    catalogue_ensemble("single_io", "scores").export_triton(
        str(tmp_path), max_batch_size=7
    )

    config = model_config_pb2.ModelConfig()
    text_format.Parse((tmp_path / "scores" / "config.pbtxt").read_text(), config)
    assert config.max_batch_size == 7


@pytest.mark.parametrize(
    "dtype, enum_name",
    [
        ("bool", "TYPE_BOOL"),
        ("uint8", "TYPE_UINT8"),
        ("int32", "TYPE_INT32"),
        ("int64", "TYPE_INT64"),
        ("float16", "TYPE_FP16"),
        ("float32", "TYPE_FP32"),
        ("float64", "TYPE_FP64"),
    ],
)
def test_dtype_names_map_to_triton_types(dtype: str, enum_name: str) -> None:
    """Each dtype name of the package maps to its own Triton data type (bool is accepted here although the package does not support it as a tensor dtype).

    Args:
        dtype: Dtype name.
        enum_name: Name of the expected Triton data type constant.
    """
    assert dtype_str_2_triton_enum(dtype) == getattr(model_config_pb2, enum_name)


def test_an_unknown_dtype_name_is_refused() -> None:
    """A dtype Triton has no counterpart for is a ValueError, not a wrong type in a configuration."""
    with pytest.raises(ValueError, match="Improper value for dtype string"):
        dtype_str_2_triton_enum("complex64")


def test_a_batched_tensor_needs_a_dimension_besides_the_batch_axis() -> None:
    """Triton takes the batch axis implicitly, so a batched tensor of one dimension has nothing left to declare."""
    with pytest.raises(ValueError, match="empty dimensions"):
        triton_dims(TensorConfig("X", (FLEX,), "float32"), True)


def _linear_stage(
    export_type: ExportType, batch: bool, declared: tuple[int, int]
) -> ModelConfig:
    """Build a one-input, one-output stage whose input and output are declared with the given shape.

    Args:
        export_type: Format of the stage.
        batch: Whether the stage takes a batch.
        declared: The declared shape of both tensors.

    Returns:
        The stage.
    """
    return ModelConfig(
        export_type,
        nn.Linear(8, 8),
        batch,
        (TensorConfig("X", declared, "float32"),),
        (TensorConfig("Y", declared, "float32"),),
    )


@pytest.mark.parametrize(
    "export_type, batch, declared, file_shape, refused",
    [
        (ExportType.ONNX, True, (4, 8), {"X": (4, 8), "Y": (4, 8)}, True),
        (ExportType.ONNX, True, (FLEX, 8), {"X": (4, 8), "Y": (FLEX, 8)}, True),
        (ExportType.ONNX, True, (FLEX, 8), {"X": (FLEX, 8), "Y": (FLEX, 8)}, False),
        (ExportType.ONNX, False, (4, 8), {"X": (4, 8), "Y": (4, 8)}, False),
        (ExportType.TORCH, True, (4, 8), {}, False),
    ],
    ids=[
        "onnx-batched-fixed",
        "onnx-batched-file-fixes-an-output-the-stage-declares-open",
        "onnx-batched-open",
        "onnx-unbatched-fixed",
        "torchscript-batched-fixed",
    ],
)
def test_a_batched_onnx_stage_needs_an_open_batch_dimension(
    export_type: ExportType,
    batch: bool,
    declared: tuple[int, int],
    file_shape: dict[str, tuple[int, ...]],
    refused: bool,
) -> None:
    """The config of a batched ONNX stage whose file fixes the batch dimension is refused, naming the tensor.

    A real Triton (26.05) does not load such a model ("the first dimension must be -1") and the ensemble that
    uses it only reports an unknown model, so the repository must not be written. An unbatched stage and a
    TorchScript stage are not affected.

    Args:
        export_type: Format of the stage.
        batch: Whether the stage takes a batch.
        declared: The shape that the stage declares.
        file_shape: The shape that the ONNX file has.
        refused: Whether the export must be refused.
    """
    stage = _linear_stage(export_type, batch, declared)

    if refused:
        with pytest.raises(ValueError, match="tensor '[XY]'.*fixed first dimension 4"):
            to_triton_protobuf(stage, "stage", file_shape)
    else:
        to_triton_protobuf(stage, "stage", file_shape)


def test_export_triton_refuses_a_batched_onnx_stage_with_a_fixed_batch(
    tmp_path: Path,
) -> None:
    """``export_triton`` of a stage exported with batch size 4 stops with the error instead of writing a repository Triton cannot load.

    Args:
        tmp_path: Temporary directory of the test.
    """
    stage = _linear_stage(ExportType.ONNX, True, (4, 8))
    ensemble = ModelEnsemble(
        "fixed", stage, sample_input=(np.zeros((4, 8), np.float32),)
    )

    with pytest.raises(ValueError, match="fixed first dimension 4"):
        ensemble.export_triton(str(tmp_path))
