"""Image conversions from the layout height x width x channel, uint8, to channel x height x width, float32."""

import numpy as np
import torch


def hwcu8_2_chwf32_numpy(img: np.ndarray) -> np.ndarray:
    """Convert an image from height x width x channel, uint8, to channel x height x width, float32 in [0, 1].

    This is the usual preprocessing step that turns a decoded image into the input of a network.

    Args:
        img: Input image, shape ``[h, w, c]``, dtype ``uint8``.

    Returns:
        The converted image, shape ``[c, h, w]``, dtype ``float32``, values divided by 255.

    Raises:
        ValueError: When ``img`` is not a NumPy array.
        TypeError: When the dtype is not ``uint8``.
    """
    if not isinstance(img, np.ndarray):
        raise ValueError(f"Can't convert {type(img)}, provide np.ndarray")
    if img.dtype != np.uint8:
        raise TypeError(f"Wrong input type {img.dtype}, provide np.uint8.")
    img = np.moveaxis(img, 2, 0)
    return (img / 255.0).astype(np.float32)


def hwcu8_2_chwf32_torch(img: torch.Tensor) -> torch.Tensor:
    """Convert an image from height x width x channel, uint8, to channel x height x width, float32 in [0, 1].

    The PyTorch twin of ``hwcu8_2_chwf32_numpy``.

    Args:
        img: Input image, shape ``[h, w, c]``, dtype ``torch.uint8``.

    Returns:
        The converted image, shape ``[c, h, w]``, dtype ``torch.float32``, values divided by 255.

    Raises:
        ValueError: When ``img`` is not a torch tensor.
        TypeError: When the dtype is not ``torch.uint8``.
    """
    if not isinstance(img, torch.Tensor):
        raise ValueError(f"Can't convert {type(img)}, provide torch.Tensor")
    if img.dtype != torch.uint8:
        raise TypeError(f"Wrong input type {img.dtype}, provide torch.uint8.")
    return img.permute(2, 0, 1).contiguous().float().div(255)
