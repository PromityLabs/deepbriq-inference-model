"""Tests of ModelEnsemble, the chain preprocess -> model -> postprocess.

They check how inputs are wrapped into batches, and that an ensemble saved to a directory and loaded
back has the same stages, for every combination of TorchScript and ONNX stages.
"""

from pathlib import Path

import warnings

import numpy as np
import pytest
import torch
from torch import nn

from deepbriq_inference_model.model_config import ModelConfig
from deepbriq_inference_model.model_ensemble import ModelEnsemble, _batch_tensors
from deepbriq_inference_model.tensor_config import FLEX, TensorConfig
from deepbriq_inference_model.types import ExportType, ArraysType
from tests.matrix.catalogue import catalogue_ensemble


@pytest.fixture
def mock_IOType_tensors(request: int, mock_numpy_array2D: np.ndarray) -> ArraysType:
    """Parametrized IOType.

    Args:
        request (int): Number of tensors.
        mock_numpy_array2D (np.ndarray): 4x4 random numpy array.

    Returns:
        IOType: Created IOType tensors.
    """

    return tuple(mock_numpy_array2D for _ in range(request.param))


@pytest.mark.parametrize(
    "mock_IOType_tensors, batch_size, expected_batch_size",
    [
        (1, 3, 3),
        (3, 2, 2),
        (5, 5, 5),
        (7, 1, 1),
    ],
    indirect=["mock_IOType_tensors"],
)
def test_batch_tensors(
    mock_IOType_tensors: ArraysType, batch_size: int, expected_batch_size: int
) -> None:
    """Tests if all created tensors are wrapped in tuples, whether they contain np.ndarray and
    whether the resulting batch size is equal to the expected size.

    Args:
        mock_IOType_tensors (IOType): Input IO tensors
        batch_size (int): A batch size to be used.
        expected_batch_size (int): Expected BS after batching.
    """
    tensors = _batch_tensors(mock_IOType_tensors, batch_size)
    assert isinstance(tensors, tuple)
    assert all(isinstance(tensor, np.ndarray) for tensor in tensors)
    assert all(tensor.shape[0] == expected_batch_size for tensor in tensors)


@pytest.fixture(scope="module")
def saved_ensemble(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A one-stage TorchScript ensemble (the catalogue's single_io) saved once, for tests that corrupt its config.

    Args:
        tmp_path_factory: Factory of temporary directories (pytest).

    Returns:
        The ensemble directory, holding ``config.json`` and ``model.pt``.
    """
    from tests.matrix.catalogue import build_catalogue, build_modules

    entry = build_catalogue()["single_io"]
    stage = entry.model
    config = ModelConfig(
        ExportType.TORCH,
        build_modules(entry)["model"],
        stage.batch,
        stage.inputs,
        stage.outputs,
    )
    out_dir = tmp_path_factory.mktemp("saved")
    ModelEnsemble("ensemble", config, sample_input=entry.sample).save(str(out_dir))
    return out_dir / "ensemble"


def _set_model_entry(config: dict, field: str, value: object) -> None:
    """Set a field of the model stage in a parsed config.json; None removes it.

    Args:
        config: A parsed ``config.json``, changed in place.
        field: Field of the model entry to set.
        value: The new value.
    """
    if value is None:
        del config["model"][field]
    else:
        config["model"][field] = value


# Corruptions of config.json: (field of the model stage, new value or None to remove it, error type, pattern
# the message must contain). "{outside}" stands for the path of a valid model file outside the directory.
HOSTILE_CONFIGS = {
    "path_up": ("model", "../outside.pt", ValueError, "outside"),
    "path_absolute": ("model", "{outside}", ValueError, "outside"),
    "missing_file": ("model", "absent.pt", FileNotFoundError, "absent.pt"),
    "missing_field": ("inputs", None, ValueError, "inputs"),
    "wrong_type": ("batch", "yes", ValueError, "batch"),
    "unknown_format": ("type", "PICKLE", ValueError, "PICKLE"),
    "tensors_not_a_mapping": (
        "inputs",
        [],
        ValueError,
        "tensors of a stage are malformed",
    ),
    "tensor_without_dtype": (
        "inputs",
        {"VALUES": {"name": "VALUES", "shape": [-1, 8]}},
        ValueError,
        "tensors of a stage are malformed",
    ),
    "model_not_a_name": ("model", 5, ValueError, "must be a file name"),
}


@pytest.mark.parametrize("case", HOSTILE_CONFIGS)
def test_load_refuses_bad_config(
    saved_ensemble: Path, tmp_path: Path, case: str
) -> None:
    """Loading refuses a malformed or hostile config.json with a clear error, and never loads a file outside.

    A model directory may come from elsewhere (a registry, an upload). Its config names the model files,
    and loading a model file can run code, so a name that leads out of the directory must be refused
    (the model file could be any file of the host). Missing files, missing fields and wrong types must fail with an error that
    names them instead of a KeyError or a later, unrelated failure.

    Args:
        saved_ensemble: A valid saved ensemble.
        tmp_path: Directory for the corrupted copy and for the file outside it.
        case: Key of HOSTILE_CONFIGS.
    """
    import json
    import shutil

    field, value, error, message = HOSTILE_CONFIGS[case]
    directory = tmp_path / "models" / "ensemble"
    shutil.copytree(saved_ensemble, directory)
    outside = tmp_path / "models" / "outside.pt"
    shutil.copyfile(saved_ensemble / "model.pt", outside)

    config = json.loads((directory / "config.json").read_text())
    if isinstance(value, str):
        value = value.format(outside=outside)
    _set_model_entry(config, field, value)
    (directory / "config.json").write_text(json.dumps(config))

    with pytest.raises(error, match=message):
        ModelEnsemble.load(str(directory), "cpu")


def test_saved_ensemble_loads_with_all_stages_and_gives_the_module_results(
    tmp_path: Path,
) -> None:
    """A saved three-stage ensemble loads with its preprocess and postprocess and gives the module results.

    Two items of different content go through the loaded ensemble and through the plain PyTorch modules; the
    catalogue guarantees that the items give different outputs, so a loaded ensemble that dropped a stage, or
    mixed up the items, gives other values.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from tests.matrix.catalogue import build_catalogue, build_modules, module_outputs

    entry = build_catalogue()["pre_model_post"]
    catalogue_ensemble().save(str(tmp_path))

    loaded = ModelEnsemble.load(str(tmp_path / "ensemble"), "cpu")

    assert loaded.preprocess is not None and loaded.postprocess is not None
    got = loaded(*[list(values) for values in zip(*entry.items)])
    modules = build_modules(entry)
    for item_index, item in enumerate(entry.items):
        expected = module_outputs(entry, modules, item)
        for output_index, expected_output in enumerate(expected):
            np.testing.assert_allclose(
                got[output_index][item_index], expected_output, rtol=0, atol=1e-5
            )


def test_save_refuses_an_input_declaration_that_does_not_match_the_sample(
    tmp_path: Path,
) -> None:
    """Declaring 17 columns for a model input that really has 16 is refused.

    The declared input becomes the Triton configuration, so a wrong one is refused by the server only when the
    model is loaded there.

    Args:
        tmp_path: Temporary directory of the test.
    """
    wrong = (TensorConfig("IMAGE_FIXED", (-1, 3, 16, 17), "float32"),)
    with pytest.raises(ValueError, match="Mismatch in tensor dimensions"):
        catalogue_ensemble(input_shape_override=wrong).save(str(tmp_path))


def test_save_refuses_a_declaration_that_does_not_match_the_model(
    tmp_path: Path,
) -> None:
    """Declaring 6 score columns for a model that gives 5 is refused before anything is written.

    The declared tensors become the Triton configuration, so a wrong one makes a server refuse the model or
    pair outputs wrongly.

    Args:
        tmp_path: Temporary directory of the test.
    """
    wrong = (TensorConfig("SCORES", (-1, 6), "float32"),)
    with pytest.raises(ValueError, match="Mismatch in tensor dimensions"):
        catalogue_ensemble(output_shape_override=wrong).save(str(tmp_path))


def _unbatched_chain_ensemble(
    model_input_shape: tuple = (8,),
) -> "tuple[ModelEnsemble, object]":
    """The catalogue's entry whose three stages all take one item and no batch dimension, as TorchScript.

    Args:
        model_input_shape: Declared input shape of the model stage; (8,) is the correct one.

    Returns:
        The ensemble and its catalogue entry.
    """
    from tests.matrix.catalogue import build_catalogue, build_modules

    entry = build_catalogue()["unbatched_chain"]
    modules = build_modules(entry)
    configs = {}
    for role, stage in entry.stages().items():
        inputs = stage.inputs
        if role == "model":
            inputs = (TensorConfig(inputs[0].name, model_input_shape, "float32"),)
        configs[role] = ModelConfig(
            ExportType.TORCH, modules[role], stage.batch, inputs, stage.outputs
        )
    ensemble = ModelEnsemble(
        "chain",
        configs["model"],
        configs.get("preprocess"),
        configs.get("postprocess"),
        sample_input=entry.sample,
    )
    return ensemble, entry


def test_stages_without_batch_dimension_save_load_and_give_the_module_results(
    tmp_path: Path,
) -> None:
    """An ensemble whose stages all take one item is accepted, saved, loaded, and gives the module results.

    The constructor used to refuse an unbatched stage next to an unbatched model ("Model does not support
    batching"), because it expected the model to add the batch dimension.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from tests.matrix.catalogue import build_modules, module_outputs

    ensemble, entry = _unbatched_chain_ensemble()
    ensemble.save(str(tmp_path))

    loaded = ModelEnsemble.load(str(tmp_path / "chain"), "cpu")

    got = loaded(*[list(values) for values in zip(*entry.items)])
    modules = build_modules(entry)
    for item_index, item in enumerate(entry.items):
        expected = module_outputs(entry, modules, item)
        np.testing.assert_allclose(got[item_index], expected[0], rtol=0, atol=1e-5)


def test_stages_without_batch_dimension_must_exchange_equal_shapes() -> None:
    """An unbatched preprocess whose output does not match the unbatched model's input is refused."""
    with pytest.raises(ValueError, match="Shape mismatch"):
        _unbatched_chain_ensemble(model_input_shape=(9,))


def _call_arguments(entry_name: str = "pre_model_post") -> list[list[np.ndarray]]:
    """Turn the items of a catalogue entry into the arguments of an ensemble call: one list per input, one entry per item.

    Args:
        entry_name: Name of the catalogue entry.

    Returns:
        The arguments of the call.
    """
    from tests.matrix.catalogue import build_catalogue

    return [list(values) for values in zip(*build_catalogue()[entry_name].items)]


@pytest.fixture
def ensembles(tmp_path: Path) -> dict[str, ModelEnsemble]:
    """Give the same three-stage ensemble twice: built from modules ("in memory") and loaded back from its saved files.

    Tests that use this fixture check that both kinds behave alike.

    Args:
        tmp_path: Temporary directory of the test, where the ensemble is saved.

    Returns:
        The two ensembles, by the keys ``in memory`` and ``loaded``.
    """
    in_memory = catalogue_ensemble()
    in_memory.save(str(tmp_path))
    return {
        "in memory": in_memory,
        "loaded": ModelEnsemble.load(str(tmp_path / "ensemble"), "cpu"),
    }


def test_in_memory_and_loaded_ensembles_take_and_give_numpy(
    ensembles: dict[str, ModelEnsemble],
) -> None:
    """An ensemble built from modules is called like a loaded one and gives the module results as NumPy arrays.

    The two used to differ: the one built from modules ran the raw modules, which take tensors, so a call with
    NumPy arrays (the usual call) worked only after saving and loading. The items differ clearly, so a
    mixed-up item or a skipped stage changes the values.

    Args:
        ensembles: The same ensemble built from modules and loaded from files.
    """
    from tests.matrix.catalogue import build_catalogue, build_modules, module_outputs

    entry = build_catalogue()["pre_model_post"]
    modules = build_modules(entry)
    for kind, ensemble in ensembles.items():
        got = ensemble(*_call_arguments())

        for item_index, item in enumerate(entry.items):
            for output_index, expected in enumerate(
                module_outputs(entry, modules, item)
            ):
                assert isinstance(got[output_index][item_index], np.ndarray), kind
                np.testing.assert_allclose(
                    got[output_index][item_index],
                    expected,
                    rtol=0,
                    atol=1e-5,
                    err_msg=kind,
                )


def test_outputs_can_be_read_by_name_and_by_position(
    ensembles: dict[str, ModelEnsemble],
) -> None:
    """A call with several outputs gives a result that unpacks by position and reads by the declared names.

    Callers unpack by position and must keep working; reading by name must give the same arrays. The empty
    call carries the names as well. Both kinds of ensemble are checked, as they run different code to get
    here.

    Args:
        ensembles: The same ensemble built from modules and loaded from files.
    """
    for kind, ensemble in ensembles.items():
        names = [tensor.name for tensor in ensemble.postprocess.outputs]
        assert len(names) > 1, "the catalogue entry must have several outputs"

        got = ensemble(*_call_arguments())
        empty = ensemble(*[[] for _ in ensemble.preprocess.inputs])

        assert got.names == empty.names == tuple(names), kind
        for position, name in enumerate(names):
            assert got[name] is got[position], kind
            assert empty[name] == [], kind


def test_a_wrong_dtype_is_refused_by_both_kinds_of_ensemble(
    ensembles: dict[str, ModelEnsemble],
) -> None:
    """A float64 array for a declared float32 or uint8 input fails with a ValueError that names input and dtypes.

    A wrong dtype used to reach the backend, which gave a different error for each (or converted it silently).

    Args:
        ensembles: The same ensemble built from modules and loaded from files.
    """
    for kind, ensemble in ensembles.items():
        declared = (ensemble.preprocess or ensemble.model).inputs[0]
        assert declared.dtype != "float64"
        wrong = [[array.astype(np.float64) for array in _call_arguments()[0]]]

        with pytest.raises(
            ValueError,
            match=f"input '{declared.name}' must be {declared.dtype}, got float64",
        ):
            ensemble(*wrong)


def test_an_input_that_is_not_a_numpy_array_is_refused(
    ensembles: dict[str, ModelEnsemble],
) -> None:
    """A torch tensor is refused with the input named, so it cannot pass the size limits unseen.

    The limits and the dtype and shape checks only look at NumPy arrays; a tensor given to a TorchScript ensemble
    used to run without being measured or checked.

    Args:
        ensembles: The same ensemble built from modules and loaded from files.
    """
    for kind, ensemble in ensembles.items():
        declared = (ensemble.preprocess or ensemble.model).inputs[0]
        tensors = [[torch.from_numpy(array) for array in _call_arguments()[0]]]

        with pytest.raises(
            ValueError,
            match=f"input '{declared.name}' must be a NumPy array, got Tensor",
        ):
            ensemble(*tensors)


@pytest.mark.parametrize("entry_name", ["pre_model_post", "single_io"])
def test_a_call_without_items_gives_empty_outputs(entry_name: str) -> None:
    """No items give one empty list per output (the empty list itself for one output) and run no model.

    Args:
        entry_name: A catalogue entry with several outputs, and one with a single output.
    """
    ensemble = catalogue_ensemble(entry_name)
    outputs = (ensemble.postprocess or ensemble.model).outputs

    got = ensemble(*[[] for _ in (ensemble.preprocess or ensemble.model).inputs])

    assert got == ([] if len(outputs) == 1 else tuple([] for _ in outputs))


def test_a_loaded_ensemble_is_loaded_on_the_cpu_by_default(tmp_path: Path) -> None:
    """Without a device the model runs on the CPU: a server of a library does not take a GPU unasked.

    Args:
        tmp_path: Temporary directory of the test.
    """
    catalogue_ensemble().save(str(tmp_path))

    loaded = ModelEnsemble.load(str(tmp_path / "ensemble"))

    assert loaded.model.inference_model.device == "cpu"


def test_a_loaded_ensemble_can_be_saved_again(
    ensembles: dict[str, ModelEnsemble], tmp_path: Path
) -> None:
    """A loaded ensemble has no sample input and needs none: its stage files are copied.

    The copy gives exactly the results of the original (a re-export would differ in the last digits).

    Args:
        ensembles: The same ensemble built from modules and loaded from files.
        tmp_path: Temporary directory of the test.
    """
    ensembles["loaded"].save(str(tmp_path / "copy"))

    again = ModelEnsemble.load(str(tmp_path / "copy" / "ensemble"), "cpu")

    for original, copied in zip(
        ensembles["loaded"](*_call_arguments()), again(*_call_arguments())
    ):
        np.testing.assert_array_equal(original, copied)


def test_an_ensemble_of_modules_without_a_sample_cannot_be_saved(
    tmp_path: Path,
) -> None:
    """Modules are traced with a sample input; without one the save fails before a half-written ensemble is left.

    Args:
        tmp_path: Temporary directory of the test.
    """
    ensemble = catalogue_ensemble()
    ensemble.sample_input = None

    with pytest.raises(ValueError, match="needs a sample input"):
        ensemble.save(str(tmp_path))


def _identity_stage(
    batch: bool,
    inputs: tuple[tuple[int, ...], ...],
    outputs: tuple[tuple[int, ...], ...],
    name: str | None = None,
    dtype: str = "float32",
) -> ModelConfig:
    """A stage of the given shapes around an identity module: only its declaration matters for the checks.

    Args:
        batch: Whether the stage takes a batch axis.
        inputs: Shapes of its inputs.
        outputs: Shapes of its outputs.
        name: Name of every tensor of the stage; by default ``T0``, ``T1``... by position.
        dtype: Dtype of every tensor.

    Returns:
        The stage.
    """
    return ModelConfig(
        ExportType.TORCH,
        nn.Identity(),
        batch,
        tuple(
            TensorConfig(name or f"T{i}", shape, dtype)
            for i, shape in enumerate(inputs)
        ),
        tuple(
            TensorConfig(name or f"T{i}", shape, dtype)
            for i, shape in enumerate(outputs)
        ),
    )


def _batched(shape: tuple[int, ...] = (FLEX, 4)) -> ModelConfig:
    """Build a batched identity stage with one input and one output of the given shape.

    Args:
        shape: Declared shape of the tensors, the batch axis included.

    Returns:
        The stage.
    """
    return _identity_stage(True, (shape,), (shape,))


def _single(shape: tuple[int, ...] = (4,)) -> ModelConfig:
    """Build an unbatched identity stage with one input and one output of the given shape.

    Args:
        shape: Declared shape of the tensors.

    Returns:
        The stage.
    """
    return _identity_stage(False, (shape,), (shape,))


# Ways to put stages together that the constructor must refuse, each with the message that names the fault.
# A stage before the model is given through its outputs, a stage after it through its inputs.
INVALID_ENSEMBLES = {
    "batched preprocess, unbatched model": (
        lambda: ModelEnsemble("e", _single(), _batched()),
        "Preprocessing batch works only if model supports batching",
    ),
    "batched postprocess, unbatched model": (
        lambda: ModelEnsemble("e", _single(), None, _batched()),
        "Postprocess batch works only if model supports batching",
    ),
    "batch size fixed by model and preprocess": (
        lambda: ModelEnsemble("e", _batched((2, 4)), _batched((3, 4))),
        "Specified specific batch size both in model and preprocessing",
    ),
    "batch size fixed by model and postprocess": (
        lambda: ModelEnsemble("e", _batched((2, 4)), None, _batched((3, 4))),
        "Specified specific batch size both in model and postprocess",
    ),
    "unbatched stages of different shapes": (
        lambda: ModelEnsemble("e", _single((4,)), _single((5,))),
        r"Shape mismatch: \(5,\) and \(4,\)",
    ),
    "unbatched stages of different rank": (
        lambda: ModelEnsemble("e", _single((4,)), _single((4, 1))),
        "Shape mismatch",
    ),
    "unbatched stages with other tensor counts": (
        lambda: ModelEnsemble(
            "e", _single(), _identity_stage(False, ((4,),), ((4,), (4,)))
        ),
        "Number of tensors does not match",
    ),
    "unbatched stage next to a batched model, other counts": (
        lambda: ModelEnsemble(
            "e", _batched(), _identity_stage(False, ((4,),), ((4,), (4,)))
        ),
        "Number of inputs does not match, got: 2 and 1",
    ),
    "unbatched stage that adds no batch axis": (
        lambda: ModelEnsemble("e", _batched((FLEX, 4)), _single((FLEX, 4))),
        "Model does not support batching",
    ),
    "unbatched stage with a batch axis of another size": (
        lambda: ModelEnsemble("e", _batched((2, 4)), _single((3, 4))),
        "Batch dimension not suiting with model batch dimension",
    ),
    "unbatched stage with a second tensor of another rank": (
        lambda: ModelEnsemble(
            "e",
            _identity_stage(True, ((FLEX, 4), (FLEX, 4)), ((FLEX, 4),)),
            _identity_stage(False, ((4,),), ((FLEX, 4), (4,))),
        ),
        "Shape mismatch at input #1",
    ),
    "tensor names that differ": (
        lambda: ModelEnsemble(
            "e",
            _identity_stage(True, ((FLEX, 4),), ((FLEX, 4),)),
            _identity_stage(True, ((FLEX, 4),), ((FLEX, 4),), "OTHER"),
        ),
        "names and dtypes must be equal",
    ),
    "tensor dtypes that differ": (
        lambda: ModelEnsemble(
            "e",
            _identity_stage(True, ((FLEX, 4),), ((FLEX, 4),)),
            _identity_stage(True, ((FLEX, 4),), ((FLEX, 4),), None, "float64"),
        ),
        r"float64\) meets model tensor 'T0' \(float32",
    ),
    "model name that is a path": (
        lambda: ModelEnsemble("../escaped", _batched()),
        "cannot be a directory name",
    ),
    "empty model name": (
        lambda: ModelEnsemble("", _batched()),
        "cannot be a directory name",
    ),
    "unbatched stage two axes short of the model": (
        lambda: ModelEnsemble("e", _batched((FLEX, 4, 4)), _single((4,))),
        "Got 3 and 1 dimensions",
    ),
}


@pytest.mark.parametrize("case", INVALID_ENSEMBLES)
def test_constructor_refuses_stages_that_do_not_fit(case: str) -> None:
    """Stages that cannot be chained are refused when the ensemble is built, with a message that names the fault.

    Args:
        case: Key of INVALID_ENSEMBLES.
    """
    build, message = INVALID_ENSEMBLES[case]

    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize(
    "build",
    [
        lambda: ModelEnsemble("e", _batched(), _batched(), _batched()),
        lambda: ModelEnsemble("e", _batched((FLEX, 4)), _batched((2, 4))),
        lambda: ModelEnsemble("e", _batched((FLEX, 4)), None, _batched((2, 4))),
        lambda: ModelEnsemble("e", _batched((2, 4)), _single((4,)), _single((4,))),
        lambda: ModelEnsemble("e", _single((4,)), _single((FLEX,)), _single((4,))),
    ],
    ids=[
        "all batched",
        "preprocess fixes the batch",
        "postprocess fixes the batch",
        "unbatched around a batched model",
        "unbatched chain",
    ],
)
def test_constructor_accepts_stages_that_fit(build) -> None:
    """The neighbours that fit (any mix of batched and unbatched stages) build an ensemble.

    Args:
        build: A function that builds the stages of one case.
    """
    assert isinstance(build(), ModelEnsemble)


@pytest.mark.parametrize("field", ["name", "model"])
def test_load_names_a_missing_field_of_the_ensemble(
    saved_ensemble: Path, field: str
) -> None:
    """A config.json without the name or the model stage is refused with the field named, not a bare KeyError.

    Args:
        saved_ensemble: Directory of a saved ensemble.
        field: The field that is removed from ``config.json``.
    """
    import json

    config_path = saved_ensemble / "config.json"
    config = json.loads(config_path.read_text())
    del config[field]
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match=f"the ensemble has no field '{field}'"):
        ModelEnsemble.load(str(saved_ensemble), "cpu")


def test_the_call_needs_one_argument_per_input() -> None:
    """No arguments, or too few or too many, are refused with the number the ensemble takes (the empty call is
    only for a call with an empty list for every input)."""
    from tests.matrix.catalogue import catalogue_ensemble

    ensemble = catalogue_ensemble("multi_io")

    with pytest.raises(ValueError, match=r"takes 2 input\(s\), got 0"):
        ensemble()
    with pytest.raises(ValueError, match=r"takes 2 input\(s\), got 1"):
        ensemble([])
    with pytest.raises(ValueError, match=r"takes 2 input\(s\), got 3"):
        ensemble([], [], [])


def test_an_empty_list_for_one_input_only_is_a_length_error() -> None:
    """One input without items next to one with items does not describe a call with no items."""
    from tests.matrix.catalogue import build_catalogue, catalogue_ensemble

    entry = build_catalogue()["multi_io"]
    ensemble = catalogue_ensemble("multi_io")
    counts = [item[1] for item in entry.items]

    with pytest.raises(ValueError, match="same length"):
        ensemble([], counts)


def test_the_dtype_of_every_item_is_checked_not_only_the_first() -> None:
    """A list whose first item is right and a later one is float64 is refused too."""
    from tests.matrix.catalogue import build_catalogue, catalogue_ensemble

    entry = build_catalogue()["single_io"]
    ensemble = catalogue_ensemble("single_io")
    good = entry.items[0][0]

    with pytest.raises(ValueError, match="input 'VALUES' must be float32, got float64"):
        ensemble([good, good.astype(np.float64)])


@pytest.mark.parametrize("export_type", [ExportType.TORCH, ExportType.ONNX])
def test_a_loaded_ensemble_can_be_saved_into_its_own_directory(
    tmp_path: Path, export_type: ExportType
) -> None:
    """Saving a loaded ensemble where it was loaded from copies each file onto itself, which changes nothing.

    Both formats are tried, because each one writes its files by its own code.

    Args:
        tmp_path: Temporary directory of the test.
        export_type: Format of the stages.
    """
    catalogue_ensemble(export_type=export_type).save(str(tmp_path))
    loaded = ModelEnsemble.load(str(tmp_path / "ensemble"), "cpu")
    before = loaded(*_call_arguments())

    loaded.save(str(tmp_path))

    again = ModelEnsemble.load(str(tmp_path / "ensemble"), "cpu")(*_call_arguments())
    for one, other in zip(before, again):
        np.testing.assert_array_equal(np.stack(one), np.stack(other))


def test_preprocessing_and_postprocessing_stay_on_the_cpu_when_the_model_is_not(
    tmp_path: Path,
) -> None:
    """Loading with a device puts only the model there; the small stages run on the CPU (without a GPU the model's
    ONNX Runtime falls back to the CPU with a warning, the declared device still tells which was asked for).

    Args:
        tmp_path: Temporary directory of the test.
    """
    catalogue_ensemble(export_type=ExportType.ONNX).save(str(tmp_path))

    with (
        warnings.catch_warnings()
    ):  # without a GPU ONNX Runtime falls back to the CPU and the model warns
        warnings.simplefilter("ignore", RuntimeWarning)
        loaded = ModelEnsemble.load(str(tmp_path / "ensemble"), "cuda")

    assert loaded.preprocess.inference_model.device == "cpu"
    assert loaded.postprocess.inference_model.device == "cpu"
    assert loaded.model.inference_model.device == "cuda"


def test_a_loaded_or_built_ensemble_can_be_called_from_several_threads() -> None:
    """Threads calling one ensemble at the same time each get the results of their own items.

    The local chain keeps no state between calls, which this checks with 8 threads and 6 rounds of different
    items each; any shared buffer between calls would mix the results of two threads.
    """
    import threading

    from tests.matrix.catalogue import catalogue_ensemble, many_items

    ensemble = catalogue_ensemble("single_io")
    items = many_items(24)
    expected = [np.stack(ensemble([item[0] for item in items[k::8]])) for k in range(8)]
    failures = []

    def work(k: int) -> None:
        """Call the ensemble with this thread's items again and again; remember a wrong answer.

        Args:
            k: Number of the call that the thread makes.
        """
        for _ in range(6):
            got = np.stack(ensemble([item[0] for item in items[k::8]]))
            if not np.array_equal(got, expected[k]):
                failures.append(k)

    threads = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert failures == []
