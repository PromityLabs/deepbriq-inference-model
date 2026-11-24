"""Tests of TorchModel, the wrapper that runs a TorchScript file: loading, inference, device."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from deepbriq_inference_model.model_config import ModelConfig
from deepbriq_inference_model.models import TorchModel
from deepbriq_inference_model.types import ExportType


def test_loading(tmp_path: Path) -> None:
    """Check that a TorchScript file (a linear layer, written by the test) loads and runs on a batch of 128 vectors.

    If this failed, the basic path of the package, opening a TorchScript file and calling it, would be broken.

    Args:
        tmp_path: Temporary directory for the file.
    """

    torch.jit.script(nn.Linear(100, 10)).save(str(tmp_path / "model.pt"))
    model = TorchModel(str(tmp_path / "model.pt"), "cpu")
    assert isinstance(model, TorchModel)
    input = np.random.rand(128, 100).astype(np.float32)
    out = model(input)
    print(out.shape)
    assert out.shape == (128, 10)


@pytest.mark.parametrize(
    "mock_model_config_main_model",
    [
        ({"export_type": ExportType.TORCH, "model_type": "TorchModel"}),
    ],
    indirect=["mock_model_config_main_model"],
)
@pytest.mark.gpu
def test_to_device(mock_model_config_main_model: ModelConfig):
    """Moving a TorchModel to the GPU and back puts its parameters there, not only its ``device`` string.

    Args:
        mock_model_config_main_model: The ResNet-18 model stage, built from a TorchScript file.
    """
    model = mock_model_config_main_model.model.to("cuda")
    assert model.device == "cuda"
    assert next(model.model.parameters()).device.type == "cuda"
    model = model.to("cpu")
    assert model.device == "cpu"
    assert next(model.model.parameters()).device.type == "cpu"


def test_several_outputs_are_a_tuple_and_one_is_unwrapped() -> None:
    """A module with two outputs gives a tuple of arrays, a module with one gives the array."""
    import torch
    from torch import nn

    class Split(nn.Module):
        """Gives the values and their negation."""

        def forward(self, values):
            """Give the values and their negation.

            Args:
                values: Any tensor.

            Returns:
                The values and the negated values.
            """
            return values, -values

    values = np.arange(3, dtype=np.float32)

    first, second = TorchModel(Split(), "cpu")(values)
    only = TorchModel(nn.Identity(), "cpu")(values)

    np.testing.assert_array_equal(first, values)
    np.testing.assert_array_equal(second, -values)
    assert isinstance(only, np.ndarray)


def test_to_the_same_device_gives_the_same_model() -> None:
    """Moving to the device a model is on returns it; a scripted function is accepted as a model."""
    import torch

    @torch.jit.script
    def double(values: torch.Tensor) -> torch.Tensor:
        """Double the values.

        Args:
            values: Any tensor.

        Returns:
            Twice the values.
        """
        return values * 2

    model = TorchModel(double, "cpu")

    assert model.to("cpu") is model
    np.testing.assert_array_equal(
        model(np.ones(2, np.float32)), np.full(2, 2, np.float32)
    )
