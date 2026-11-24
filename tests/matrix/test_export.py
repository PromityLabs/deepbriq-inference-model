"""Export stage of the version matrix.

Run once per toolchain: every catalogue model is exported in every export mode into the artefacts root, with the
stages on the CPU or, in the cases marked ``gpu``, on CUDA. One artefacts directory holds the files of one device,
so a run selects one: ``tests/infra/export_onnx.sh`` takes the CPU cases for the CPU environments and the CUDA
cases for the GPU environments. Each test checks that the export succeeds and that the saved ensemble, loaded back
on the device it was exported on, gives the module outputs on test items whose dynamic dimensions differ from the
trace sample. (``ModelEnsemble.load`` puts only the model stage on that device; preprocessing and postprocessing
are loaded on the CPU.)
"""

from typing import Any, List

import pytest
import torch

from deepbriq_inference_model import ModelEnsemble
from tests.matrix.artefacts import (
    EXPORT_MODES,
    artefacts_root,
    assert_items_close,
    outputs_as_items,
    read_artefact,
    toolchain_name,
    write_artefact,
)
from tests.matrix.catalogue import build_catalogue

CATALOGUE = build_catalogue()
# Where the stages are while they are exported.
EXPORT_DEVICES = ("cpu", "cuda")
# torch.jit.trace refuses these models: its check compares two traces, and they differ in the name of a submodule
# class. TorchScript gets no workaround, so these models are not exported as TorchScript.
NOT_TRACEABLE = ("text_classifier", "language_model_step")
# The old ONNX exporter, the default up to torch 2.8, cannot export torch.stft with complex output; the new one can.
# Such a cell must fail exactly this way (strict): a torch that fixes it makes the test fail, and the mark goes.
OLD_EXPORTER_STFT = pytest.mark.xfail(
    torch.__version__ < "2.9",
    reason="the old ONNX exporter of torch cannot export torch.stft with complex output",
    raises=AssertionError,
    strict=True,
)


def export_cases() -> List[Any]:
    """List the cells of the export stage as ``(model, mode, device)`` triples.

    Quantization only for the models that declare it, TorchScript only for the models that torch can trace, and the
    expected failure of ``torch.stft`` with the old exporter marked. Every cell exists for each export device; the
    CUDA cells carry the ``gpu`` marker.

    Returns:
        The triples, used as the parameters of ``test_export``.
    """
    cases = []
    for name, entry in CATALOGUE.items():
        for mode in EXPORT_MODES:
            if mode == "onnx_quantized" and not entry.quantized:
                continue
            if mode == "torchscript" and name in NOT_TRACEABLE:
                continue
            stft = name == "audio_spectrogram" and mode in ("onnx", "onnx_copy")
            for device in EXPORT_DEVICES:
                marks = [OLD_EXPORTER_STFT] if stft else []
                if device == "cuda":
                    marks.append(pytest.mark.gpu)
                cases.append(pytest.param(name, mode, device, marks=marks))
    return cases


@pytest.mark.export
@pytest.mark.parametrize("model, mode, device", export_cases())
def test_export(model: str, mode: str, device: str) -> None:
    """Check that the export writes an artefact whose ensemble reproduces the module outputs.

    If this failed, a user who saves a model with this export mode would get a file that computes something
    else than the model, or that cannot be loaded back.

    Args:
        model: Catalogue model name.
        mode: Export mode.
        device: Device the stages are on while they are exported.
    """
    entry = CATALOGUE[model]
    toolchain = toolchain_name()
    out_dir = artefacts_root() / toolchain / model / mode
    descriptor = write_artefact(entry, mode, toolchain, out_dir, device)
    assert descriptor["error"] is None, descriptor["error"]

    artefact = read_artefact(out_dir)
    ensemble = ModelEnsemble.load(str(artefact.ensemble_dir), device)
    inputs = tuple(list(values) for values in zip(*artefact.items))
    got = outputs_as_items(ensemble(*inputs), len(artefact.expected[0]))
    assert_items_close(got, artefact.expected, artefact.descriptor, device)
