"""Run a TorchScript file or a torch module, taking and returning NumPy arrays."""

from __future__ import annotations

import os
import shutil
from typing import Any, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.jit import ScriptFunction, ScriptModule

from .model import Model, ReturnType

TorchModuleType = nn.Module | ScriptModule | ScriptFunction


def to_torch(*inputs: np.ndarray, device: str = "cpu") -> tuple[Tensor, ...]:
    """Copy NumPy arrays into torch tensors on a device.

    Args:
        *inputs: NumPy arrays.
        device: Device to put the tensors on.

    Returns:
        The tensors, in the order of the arrays.
    """

    return tuple(torch.tensor(i).to(device) for i in inputs)


@torch.no_grad()
def to_numpy(*inputs: Tensor) -> tuple[np.ndarray, ...]:
    """Copy torch tensors (from any device) into NumPy arrays. The reverse of ``to_torch``.

    Args:
        *inputs: Torch tensors.

    Returns:
        The arrays, in the order of the tensors.
    """

    return tuple(i.cpu().numpy() for i in inputs)


class TorchModel(Model):
    """A backend that runs a TorchScript file or a torch module with PyTorch.

    Attributes:
        model_path: Path of the TorchScript file, or None when the model is a module held in memory.
        model: The loaded or given torch model, on ``device``.
        model_source: What the constructor was given (the path or the module).
        device: Device the model runs on.
    """

    def __init__(
        self, model_source: str | TorchModuleType, device: str = "cpu"
    ) -> None:
        """Load a TorchScript file, or take a module, and put the model on a device.

        Args:
            model_source: Path of a TorchScript file, or a torch module or scripted function.
            device: Device to use, for example ``"cpu"`` or ``"cuda:0"``.
        """
        if isinstance(model_source, str):
            self.model_path: str | None = model_source
            self.model = torch.jit.load(model_source, map_location=device)
        else:
            self.model_path = None
            self.model = model_source
        self.model_source = model_source
        self.device = device
        if not isinstance(self.model, ScriptFunction):
            self.model = self.model.to(self.device)

    def __call__(self, *args: np.ndarray) -> ReturnType:
        """Run the model on arrays without gradients.

        Args:
            *args: Input arrays, in the order of the model inputs.

        Returns:
            One array when the model has one output, otherwise a tuple of arrays.
        """
        tensors = to_torch(*args, device=self.device)
        with torch.no_grad():
            outputs = self.model(*tensors)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        np_outputs = to_numpy(*outputs)
        if len(np_outputs) == 1:
            return np_outputs[0]
        return np_outputs

    @property
    def from_file(self) -> bool:
        """Whether the model is a TorchScript file, as opposed to a module held in memory.

        Returns:
            True when the model was loaded from a path.
        """
        return self.model_path is not None

    def _sample_tensors(
        self, sample_input: tuple[np.ndarray, ...] | None
    ) -> tuple[Tensor, ...]:
        """Turn the sample input into tensors on the model's device; a module can only be traced with one.

        Args:
            sample_input: The sample arrays, or None.

        Returns:
            The sample as tensors.

        Raises:
            ValueError: When there is no sample.
        """
        if sample_input is None:
            raise ValueError("exporting a module needs a sample input")
        return to_torch(*sample_input, device=self.device)

    def export_onnx(
        self,
        path: str,
        sample_input: tuple[np.ndarray, ...] | None,
        export_params: dict[str, Any],
    ) -> None:
        """Export the module with ``torch.onnx.export``; a TorchScript file cannot be converted.

        Args:
            path: The file to write.
            sample_input: Arrays that the module is traced with.
            export_params: Keyword arguments of ``torch.onnx.export``.

        Raises:
            ValueError: When the model is a TorchScript file, or there is no sample input.
        """
        if self.from_file:
            raise ValueError("a TorchScript file cannot be exported as ONNX")
        torch.onnx.export(
            self.model, self._sample_tensors(sample_input), path, **export_params
        )

    def export_ts(self, path: str, sample_input: tuple[np.ndarray, ...] | None) -> None:
        """Write a TorchScript file: copy a file, trace a module, or save an already scripted function as it is.

        Args:
            path: The file to write.
            sample_input: Arrays that a plain module is traced with. Not needed for a file or a scripted function.

        Raises:
            ValueError: When a plain module is given and there is no sample input.
        """
        if self.from_file:
            if not (os.path.exists(path) and os.path.samefile(self.model_path, path)):
                shutil.copyfile(self.model_path, path)
        elif isinstance(self.model, (ScriptModule, ScriptFunction)):
            # Already TorchScript (a ScriptModule is also an nn.Module): tracing it again would lose its control flow.
            torch.jit.save(self.model, path)
        else:
            traced = torch.jit.trace(self.model, self._sample_tensors(sample_input))
            torch.jit.save(traced, path)

    def to(self, device: str) -> TorchModel:
        """Return the model on a device.

        Args:
            device: Device to use.

        Returns:
            This object when it is on ``device`` already, otherwise a new ``TorchModel`` on it.

        Note:
            For a module held in memory the module itself is moved (``nn.Module.to`` works in place), so the original
            object holds a module on the new device while its ``device`` still names the old one.
        """
        return self if self.device == device else TorchModel(self.model_source, device)
