"""The abstract interface of every backend model: call it with arrays, move it to another device, export it.

A backend knows how it can be written to a file: ``export_onnx`` and ``export_ts`` (TorchScript). What it cannot do
raises a ``ValueError`` here, so each subclass only states what it supports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

ReturnType = np.ndarray | tuple[np.ndarray, ...]


class Model(ABC):
    """Abstract base class of the backend models (``ONNXModel``, ``TorchModel``).

    Every backend can be called with NumPy arrays and moved to a device. The chain in ``InferenceModel`` and
    the stages of ``ModelEnsemble`` only use this interface, so they do not care which backend runs a stage.
    """

    @abstractmethod
    def __call__(self, *args: np.ndarray) -> ReturnType:
        """Run the model on arrays, one array for each model input.

        Args:
            *args: Input arrays, in the order of the model inputs.

        Returns:
            The result: one array when the model has one output, otherwise a tuple of arrays.
        """
        pass

    @abstractmethod
    def to(self, device: str) -> Model:
        """Return the model set up to run on a device.

        Args:
            device: Device to use, for example ``"cpu"`` or ``"cuda:0"``.

        Returns:
            A model that runs on ``device``. It may be the same object, when it already runs there.
        """
        pass

    @property
    @abstractmethod
    def from_file(self) -> bool:
        """Whether the model is a file that already exists (it is copied when exported, not written from code).

        Returns:
            True for a model loaded from a file, False for a module held in memory.
        """

    def export_onnx(
        self,
        path: str,
        sample_input: tuple[np.ndarray, ...] | None,
        export_params: dict[str, Any],
    ) -> None:
        """Write the model as an ONNX file.

        Args:
            path: The file to write.
            sample_input: Arrays that the model is run on to trace it; ``None`` when no sample exists.
            export_params: Keyword arguments of ``torch.onnx.export`` (names of the tensors, dynamic axes, opset).

        Raises:
            ValueError: When this kind of model cannot be written as ONNX.
        """
        raise ValueError(f"{type(self).__name__} cannot be exported as ONNX")

    def export_ts(self, path: str, sample_input: tuple[np.ndarray, ...] | None) -> None:
        """Write the model as a TorchScript file.

        Args:
            path: The file to write.
            sample_input: Arrays that the model is run on to trace it; ``None`` when no sample exists.

        Raises:
            ValueError: When this kind of model cannot be written as TorchScript.
        """
        raise ValueError(f"{type(self).__name__} cannot be exported as TorchScript")
