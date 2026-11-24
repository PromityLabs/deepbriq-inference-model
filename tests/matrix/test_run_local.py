"""Run stage of the version matrix, local backends.

Run once per environment, on the artefacts in the artefacts directory: each saved ensemble is loaded with
``ModelEnsemble.load`` on the CPU and on CUDA and called with the input forms the package accepts.
"""

from typing import Any, List, Tuple

import numpy as np
import pytest

from deepbriq_inference_model import ModelEnsemble
from deepbriq_inference_model.models import ONNXModel
from tests.matrix.artefacts import (
    RUN_MODELS,
    Artefact,
    artefacts_root,
    assert_items_close,
    discover_artefacts,
    outputs_as_items,
    toolchain_name,
)
from tests.matrix.catalogue import (
    Item,
    build_catalogue,
    build_modules,
    module_outputs,
    many_items,
)

CATALOGUE = build_catalogue()
ARTEFACTS = [
    artefact
    for artefact in discover_artefacts(artefacts_root())
    if artefact.descriptor["model"] in RUN_MODELS
]
DEVICES = ("cpu", "cuda")
FORMS = ("list", "array")
CUDA_MODES = ("onnx", "onnx_quantized")


def local_cases() -> List[Any]:
    """List the cells of the local run stage as ``(artefact, device, form)`` triples.

    The CUDA cases carry the ``gpu``
    marker and cover only the ONNX modes without the copy, in the list form: the device is what they test.

    Returns:
        The pytest parameter sets for ``test_ensemble``.
    """
    cases = []
    for artefact in ARTEFACTS:
        for device in DEVICES:
            if device == "cuda" and artefact.descriptor["mode"] not in CUDA_MODES:
                continue
            marks = [pytest.mark.gpu] if device == "cuda" else []
            cases += [
                pytest.param(
                    artefact,
                    device,
                    form,
                    marks=marks,
                    id=f"{artefact.label}-{device}-{form}",
                )
                for form in FORMS
                if device == "cpu" or form == "list"
            ]
    return cases


def _usable(artefact: Artefact) -> Artefact:
    """Skip the test when the artefact has no exported files; the export stage reports that failure.

    Args:
        artefact: The artefact to run.

    Returns:
        The same artefact, when its export succeeded.
    """
    if artefact.descriptor["error"] is not None:
        pytest.skip(
            f"export failed in {artefact.descriptor['toolchain']}, see the export stage"
        )
    return artefact


def call_inputs(artefact: Artefact, form: str) -> Tuple[Tuple[Any, ...], List[Item]]:
    """Build the inputs of one input form and the outputs that they must give.

    Args:
        artefact: The artefact.
        form: ``list`` (one list of per-item arrays per input) or ``array`` (one array per input:
            the stacked items when the first stage is batched, else the first item alone).

    Returns:
        The call arguments and the expected outputs, one per item.
    """
    if form == "list":
        return tuple(list(values) for values in zip(*artefact.items)), artefact.expected
    entry = CATALOGUE[artefact.descriptor["model"]]
    first_stage = next(iter(entry.stages().values()))
    if first_stage.batch:
        return (
            tuple(np.stack(values) for values in zip(*artefact.items)),
            artefact.expected,
        )
    return artefact.items[0], artefact.expected[:1]


@pytest.mark.run
def test_artefacts_present() -> None:
    """Check that the export stage has run and left artefacts for this toolchain.

    Without artefacts the parametrised run-stage tests would collect nothing, and pytest would end with exit
    code 0 although nothing was checked.
    """
    assert (
        ARTEFACTS
    ), f"no artefacts in {artefacts_root()}; run tests/infra/export_onnx.sh first"
    # Without a single_io artefact the parameter sets of the call edge cases are empty and pytest skips them
    # silently (exit code 0), so fail here.
    assert (
        CALL_ARTEFACTS
    ), f"no single_io artefact in the ONNX mode in {artefacts_root()}"


@pytest.mark.run
@pytest.mark.parametrize("artefact, device, form", local_cases())
def test_ensemble(artefact: Artefact, device: str, form: str) -> None:
    """Check that a saved ensemble, loaded on the device, reproduces the module outputs.

    If this failed, a user who loads a saved model on this device would get other results than the model had
    when it was saved.

    Which device ONNX Runtime really uses is checked by ``test_onnx_runs_on_cuda``.

    Args:
        artefact: Exported artefact of any toolchain.
        device: Device given to ``ModelEnsemble.load``.
        form: Input form, see ``call_inputs``.
    """
    cell = {key: artefact.descriptor[key] for key in ("model", "mode")}
    ensemble = ModelEnsemble.load(str(_usable(artefact).ensemble_dir), device)
    arguments, expected = call_inputs(artefact, form)
    got = outputs_as_items(ensemble(*arguments), len(expected[0]))
    assert_items_close(got, expected, artefact.descriptor, device)


ONNX_ARTEFACTS = [
    artefact
    for artefact in ARTEFACTS
    if artefact.descriptor["mode"] == "onnx" and artefact.descriptor["error"] is None
]


@pytest.mark.run
@pytest.mark.gpu
def test_onnx_runs_on_cuda() -> None:
    """Check that an ONNX model loaded on CUDA really runs on the CUDA execution provider.

    ONNX Runtime falls back to the CPU without an error when it cannot load its CUDA libraries, so the
    outputs would still be right, only slow. The check depends on the runtime, not on the model, so one
    ONNX artefact is enough.
    """
    assert ONNX_ARTEFACTS, "no ONNX artefact without export error"
    ensemble = ModelEnsemble.load(str(ONNX_ARTEFACTS[0].ensemble_dir), "cuda")
    main_model = ensemble.model.model
    assert isinstance(main_model, ONNXModel)
    assert (
        "CUDAExecutionProvider" in main_model.ort_sess.get_providers()
    ), "ONNX Runtime fell back to the CPU"


# single_io in the ONNX mode, whichever torch exported it: call edge cases do not depend on the model, but the error
# of a wrong input comes from the backend.
CALL_ARTEFACTS = [
    pytest.param(artefact, id=artefact.label)
    for artefact in ARTEFACTS
    if artefact.descriptor["model"] == "single_io"
    and artefact.descriptor["mode"] == "onnx"
]
# Item counts of a call: none, one as a list, one as an array, and more than Triton's maximum batch size.
ITEM_COUNTS = {"no_items": 0, "one_item_list": 1, "one_item_array": 1, "many_items": 33}


@pytest.mark.run
@pytest.mark.parametrize("case", ITEM_COUNTS)
@pytest.mark.parametrize("artefact", CALL_ARTEFACTS)
def test_call_item_counts(artefact: Artefact, case: str) -> None:
    """Check that a loaded ensemble gives each item its own module output, for none, one or many items in a call.

    No items give empty outputs, one item works as a list and as a batch array of one, and 33 items
    (more than the 32 that the package writes as Triton's maximum batch size) come back in their order.

    Args:
        artefact: single_io exported by this toolchain.
        case: Key of ITEM_COUNTS.
    """
    entry = CATALOGUE["single_io"]
    items = many_items(ITEM_COUNTS[case])
    modules = build_modules(entry)
    expected = [module_outputs(entry, modules, item) for item in items]
    ensemble = ModelEnsemble.load(str(_usable(artefact).ensemble_dir), "cpu")
    if case == "one_item_array":
        got = outputs_as_items(ensemble(items[0][0][np.newaxis]), 1)
    else:
        got = (
            outputs_as_items(ensemble([item[0] for item in items]), 1) if items else []
        )
        if not items:
            assert ensemble([]) == [], "no items must give no outputs"
    assert_items_close(got, expected, artefact.descriptor)
