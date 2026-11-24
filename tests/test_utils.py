"""Unit tests of the image conversion helpers: uint8 HWC images to float32 CHW, for torch and NumPy."""

import numpy as np
import pytest
import torch

from deepbriq_inference_model.utils import hwcu8_2_chwf32_numpy, hwcu8_2_chwf32_torch


@pytest.fixture
def mock_image_black() -> np.ndarray:
    """Give a small uint8 image that is black except one pixel, whose value is known.

    The pixel at row 32, column 64 has the channel values 51, 102 and 153 (0.2, 0.4 and 0.6 after scaling), so a
    conversion that moves, drops or scales a pixel wrongly can be found.

    Returns:
        The image, shape (128, 256, 3), dtype uint8.
    """

    img = np.zeros((128, 256, 3), dtype=np.uint8)
    img[32, 64, :] = [51 * 1, 51 * 2, 51 * 3]
    return img


def test_hwcu8_2_chwf32_torch(mock_image_black: np.ndarray) -> None:
    """Check that the torch converter moves the channels first, scales to [0, 1] and gives float32.

    If this failed, a network would receive images in the wrong layout or with the wrong value range.

    Args:
        mock_image_black (np.ndarray): Input image.
    """

    img = hwcu8_2_chwf32_torch(torch.tensor(mock_image_black))

    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape == torch.Size((3, 128, 256))
    assert all(np.isclose(img[:, 32, 64], [0.2, 0.4, 0.6]))
    assert np.isclose(img.abs().sum(), 1.2)


def test_hwcu8_2_chwf32_numpy(mock_image_black: np.ndarray) -> None:
    """Check that the NumPy converter moves the channels first, scales to [0, 1] and gives float32.

    If this failed, a network would receive images in the wrong layout or with the wrong value range.

    Args:
        mock_image_black (np.ndarray): Input image.
    """

    img = hwcu8_2_chwf32_numpy(mock_image_black)

    assert isinstance(img, np.ndarray)
    assert img.dtype == np.float32
    assert img.shape == (3, 128, 256)
    assert all(np.isclose(img[:, 32, 64], [0.2, 0.4, 0.6]))
    assert np.isclose(np.sum(np.abs(img)), 1.2)


@pytest.mark.parametrize(
    "convert, wrong, error, message",
    [
        (hwcu8_2_chwf32_numpy, [[1]], ValueError, "provide np.ndarray"),
        (
            hwcu8_2_chwf32_numpy,
            np.zeros((2, 2, 3), np.float32),
            TypeError,
            "provide np.uint8",
        ),
        (
            hwcu8_2_chwf32_torch,
            np.zeros((2, 2, 3), np.uint8),
            ValueError,
            "provide torch.Tensor",
        ),
        (hwcu8_2_chwf32_torch, torch.zeros(2, 2, 3), TypeError, "provide torch.uint8"),
    ],
    ids=["numpy-not-an-array", "numpy-float", "torch-not-a-tensor", "torch-float"],
)
def test_conversions_refuse_what_is_not_a_uint8_image(
    convert, wrong, error, message
) -> None:
    """Each converter names what it accepts when given another kind of value or another dtype.

    Args:
        convert: Converter under test.
        wrong: A value it must refuse.
        error: Expected exception type.
        message: Part of the expected message.
    """
    with pytest.raises(error, match=message):
        convert(wrong)
