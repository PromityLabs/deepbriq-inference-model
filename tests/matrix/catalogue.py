"""Small generated models for the version matrix.

Every catalogue entry is a model ensemble of up to three stages (preprocess, model, postprocess), each a
seeded ``nn.Module`` with its tensor configs. An entry also carries two inputs: the sample used for
tracing at export, and the test items, whose dynamic dimensions differ from the sample. A model that is
exported correctly gives the module outputs on the test items; a model that froze a traced shape does not.

Inputs and outputs follow the package's convention: an *item* is one tuple of arrays, one per input,
without the batch dimension of batched stages.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from deepbriq_inference_model.model_config import ModelConfig
from deepbriq_inference_model.model_ensemble import ModelEnsemble
from deepbriq_inference_model.tensor_config import TensorConfig
from deepbriq_inference_model.types import ExportType

SEED = 0
Item = Tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Stage:
    """One stage of an ensemble.

    Attributes:
        build: Creates the module; called after seeding, so the weights are reproducible.
        batch: Whether the stage takes a batch dimension first.
        inputs: Tensor configs of the inputs.
        outputs: Tensor configs of the outputs.
        export_params: Settings of the exporter that this stage needs (``ModelConfig.export_params``), for example
            the ONNX opset that an operator needs.
    """

    build: Callable[[], nn.Module]
    batch: bool
    inputs: Tuple[TensorConfig, ...]
    outputs: Tuple[TensorConfig, ...]
    export_params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Entry:
    """One catalogue model.

    Attributes:
        name: Name of the ensemble, also used in artefact paths and Triton model names.
        model: The main stage.
        preprocess: Optional stage before the model.
        postprocess: Optional stage after the model.
        sample: Input used to trace and validate at export, as ``ModelEnsemble.save`` expects it:
            a batch for a batched first stage, a single item otherwise.
        items: Test items, with dynamic dimensions that differ from the sample. Their outputs must differ
            from each other by much more than the comparison tolerance (``tests/matrix/test_catalogue.py``),
            so that a mixed-up or wrongly computed item cannot pass.
        quantized: Whether the entry is also exported with static ONNX quantization; the sample is then
            the calibration data and must cover the range of the items.
    """

    name: str
    model: Stage
    preprocess: Optional[Stage]
    postprocess: Optional[Stage]
    sample: Item
    items: List[Item]
    quantized: bool = False

    def stages(self) -> Dict[str, Stage]:
        """List the stages that this entry has, in pipeline order.

        Returns:
            The stages by their ensemble role ("preprocess", "model", "postprocess"); absent ones are left out.
        """
        roles = {
            "preprocess": self.preprocess,
            "model": self.model,
            "postprocess": self.postprocess,
        }
        return {role: stage for role, stage in roles.items() if stage is not None}


class Affine(nn.Module):
    """Linear layer on float32 vectors."""

    def __init__(self, in_features: int, out_features: int) -> None:
        """Create the layer with seeded random weights.

        Args:
            in_features: Length of an input vector.
            out_features: Length of an output vector.
        """
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Apply the linear map to a batch of vectors.

        Args:
            values: Float32 vectors, shape (batch, in).

        Returns:
            The result, shape (batch, out).
        """
        return self.linear(values)


class TwoHeads(nn.Module):
    """Two inputs of different dtype, two outputs of different dtype."""

    def __init__(self) -> None:
        """Create the linear layer of the float input."""
        super().__init__()
        self.linear = nn.Linear(8, 4)

    def forward(
        self, values: torch.Tensor, counts: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the scores of the float vectors and ``2 * counts + 1`` of the integer counts.

        Args:
            values: Float32 vectors, shape (batch, 8).
            counts: Integer counts, any shape.

        Returns:
            The scores, shape (batch, 4), and the counts after ``2 * counts + 1``.
        """
        return self.linear(values), counts * 2 + 1


class HalfScale(nn.Module):
    """Elementwise scale and shift in float16 (CPU matrix products in float16 are missing in old torch)."""

    def __init__(self) -> None:
        """Create a random scale and shift for each of the 8 positions."""
        super().__init__()
        self.register_buffer("scale", torch.rand(8).half())
        self.register_buffer("shift", torch.rand(8).half())

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Scale and shift each of the 8 positions of a float16 batch.

        Args:
            values: Float16 values, shape (batch, 8).

        Returns:
            ``values * scale + shift``, same shape.
        """
        return values * self.scale + self.shift


class ImageToTensor(nn.Module):
    """uint8 HWC image of any size to a float32 CHW tensor of fixed size, as a real preprocess does."""

    def __init__(self, size: int) -> None:
        """Remember the output size.

        Args:
            size: Height and width of the output.
        """
        super().__init__()
        self.size = size

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Convert one uint8 image to a float32 image of the fixed size, values in [0, 1].

        Args:
            image: One uint8 image, shape (height, width, 3), any height and width.

        Returns:
            The image resized bilinearly, shape (3, size, size).
        """
        chw = image.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return functional.interpolate(
            chw, size=[self.size, self.size], mode="bilinear", align_corners=False
        )[0]


class ResizeChw(nn.Module):
    """float32 CHW tensor of any size to a fixed size."""

    def __init__(self, size: int) -> None:
        """Remember the output size.

        Args:
            size: Height and width of the output.
        """
        super().__init__()
        self.size = size

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Resize one float32 image bilinearly to the fixed size.

        Args:
            image: One image, shape (channels, height, width), any height and width.

        Returns:
            The resized image, shape (channels, size, size).
        """
        return functional.interpolate(
            image.unsqueeze(0),
            size=[self.size, self.size],
            mode="bilinear",
            align_corners=False,
        )[0]


class TinyClassifier(nn.Module):
    """Convolutions, pooling to a 2x2 grid and a linear head: (batch, 3, H, W) to (batch, classes).

    The 2x2 grid keeps where in the image a feature is, so the scores change when the image is flipped or
    transposed; a global average would hide such layout errors. The head has no bias: a random bias
    would decide the class for every image alike, and the arg-max would not depend on the input.

    Args:
        classes: Number of output scores.
        channels: Channels of every convolution output.
        hidden_convs: Number of further channels-to-channels convolutions after the first one.
    """

    def __init__(self, classes: int, channels: int = 4, hidden_convs: int = 0) -> None:
        """Create the convolutions and the head with seeded random weights.

        Args:
            classes: Number of output scores.
            channels: Channels of the convolution.
            hidden_convs: Number of further convolutions.
        """
        super().__init__()
        self.conv = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.hidden = nn.ModuleList(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
            for _ in range(hidden_convs)
        )
        self.head = nn.Linear(channels * 4, classes, bias=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute the class scores of a batch of images.

        Args:
            images: Float32 images, shape (batch, 3, height, width).

        Returns:
            The scores, shape (batch, classes).
        """
        features = functional.relu(self.conv(images))
        for conv in self.hidden:
            features = functional.relu(conv(features))
        grid = functional.adaptive_avg_pool2d(features, 2)
        return self.head(grid.flatten(1))


class TopClass(nn.Module):
    """Scores of one item to the index of the best class, shape (1,), int64, and the scores themselves.

    The scores are passed on so that the outputs of the chain carry the values, not only their arg-max.
    """

    def forward(self, scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find the best class of one item.

        Args:
            scores: The scores of one item, shape (classes,).

        Returns:
            The index of the best score, int64, shape (1,), and the scores unchanged.
        """
        return torch.argmax(scores).unsqueeze(0), scores


class IntAndDouble(nn.Module):
    """The two dtypes no other entry uses: int32 counts and float64 measures, elementwise per position."""

    def __init__(self) -> None:
        """Create a random scale and shift for each of the 4 float64 positions."""
        super().__init__()
        self.register_buffer("scale", torch.rand(4, dtype=torch.float64))
        self.register_buffer("shift", torch.rand(4, dtype=torch.float64))

    def forward(
        self, counts: torch.Tensor, measures: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute ``3 * counts + 1`` in int32, and scale and shift each of the 4 float64 measures by its position.

        Args:
            counts: Int32 counts, any shape.
            measures: Float64 measures, shape (batch, 4).

        Returns:
            The new counts and the new measures, with the shapes of the inputs.
        """
        return counts * 3 + 1, measures * self.scale + self.shift


class PositiveScores(nn.Module):
    """Scores of one item to the positions and values of its positive scores: as many rows as there are.

    Like the boxes of a detector, the number of output rows depends on the data, so items of one call
    give outputs of different lengths.
    """

    def forward(self, scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find the positive scores of one item.

        Args:
            scores: The scores of one item, one-dimensional.

        Returns:
            The positions (int64) and the values of the positive scores, both of shape (number of positive scores,).
        """
        positions = torch.nonzero(scores > 0).flatten()
        return positions, scores[positions]


class PadOrCropWaveform(nn.Module):
    """A recording of any length to exactly ``length`` samples: cut when longer, padded with silence when shorter.

    Written as "append ``length`` zeros, keep the first ``length``" so that the exported graph needs no
    comparison of lengths and is right for every input length, not only the traced one.

    Args:
        length: Number of samples of the output.
    """

    def __init__(self, length: int) -> None:
        """Remember the output length.

        Args:
            length: Number of samples of the output.
        """
        super().__init__()
        self.length = length

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Cut a recording to ``length`` samples, or pad it with silence.

        Args:
            waveform: One recording, shape (samples,), any length.

        Returns:
            The first ``length`` samples of the waveform followed by silence, shape (length,).
        """
        silence = waveform.new_zeros(self.length)
        return torch.cat([waveform, silence])[: self.length]


class WaveformClassifier(nn.Module):
    """A strided convolution over the waveform, pooled to 4 time steps, and a linear head: (batch, samples) to scores.

    The 4 steps keep roughly when a sound happens, so shifting or reversing the waveform changes the scores.
    The head has no bias, as in ``TinyClassifier``.

    Args:
        classes: Number of output scores.
    """

    def __init__(self, classes: int) -> None:
        """Create the convolution and the head with seeded random weights.

        Args:
            classes: Number of output scores.
        """
        super().__init__()
        self.conv = nn.Conv1d(1, 4, kernel_size=4, stride=4)
        self.head = nn.Linear(16, classes, bias=False)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Compute the class scores of a batch of recordings.

        Args:
            waveforms: Float32 recordings, shape (batch, samples).

        Returns:
            The scores, shape (batch, classes).
        """
        features = functional.relu(self.conv(waveforms.unsqueeze(1)))
        return self.head(functional.adaptive_avg_pool1d(features, 4).flatten(1))


class LogSpectrum(nn.Module):
    """Short-time Fourier transform of a fixed window to a log-magnitude spectrogram, (frequencies, frames).

    The exporter needs opset 17 for ``torch.stft`` (``aten::stft``), and a recent torch for its ONNX operator.

    Args:
        n_fft: Window of the transform; the spectrogram has ``n_fft // 2 + 1`` frequencies.
        hop: Step between windows.
    """

    def __init__(self, n_fft: int, hop: int) -> None:
        """Remember the transform settings and create the window.

        Args:
            n_fft: Window of the transform.
            hop: Step between windows.
        """
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute the log-magnitude spectrogram of one recording.

        Args:
            waveform: One recording, shape (samples,).

        Returns:
            ``log(1 + magnitude)`` for every frequency in every frame, shape (frequencies, frames).
        """
        spectrum = torch.stft(
            waveform, self.n_fft, self.hop, window=self.window, return_complex=True
        )
        return torch.log1p(spectrum.abs())


class SpectrumClassifier(nn.Module):
    """Average of a batch of spectrograms over time and a linear head: (batch, frequencies, frames) to scores.

    Args:
        frequencies: Number of frequencies of the input.
        classes: Number of output scores.
    """

    def __init__(self, frequencies: int, classes: int) -> None:
        """Create the head with seeded random weights.

        Args:
            frequencies: Number of frequencies of the input.
            classes: Number of output scores.
        """
        super().__init__()
        self.head = nn.Linear(frequencies, classes, bias=False)

    def forward(self, spectrograms: torch.Tensor) -> torch.Tensor:
        """Compute the class scores of a batch of spectrograms.

        Args:
            spectrograms: Float32 spectrograms, shape (batch, frequencies, frames).

        Returns:
            The scores, shape (batch, classes).
        """
        return self.head(spectrograms.mean(dim=2))


class PadTokens(nn.Module):
    """Token ids of any length to exactly ``length`` ids and a mask of the real ones (1) and the padding (0).

    The tokenizer runs outside the package; this stage is what turns sentences of different length into one
    fixed shape that a batched model can take.

    Args:
        length: Number of ids of the output.
    """

    def __init__(self, length: int) -> None:
        """Remember the output length.

        Args:
            length: Number of ids of the output.
        """
        super().__init__()
        self.length = length

    def forward(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cut or pad the token ids of one sentence to ``length``.

        Args:
            ids: Token ids of one sentence, int64, shape (tokens,), any length.

        Returns:
            The ids cut or padded with 0, and the mask (both int64, shape (length,)).
        """
        zeros = ids.new_zeros(self.length)
        return (
            torch.cat([ids, zeros])[: self.length],
            torch.cat([torch.ones_like(ids), zeros])[: self.length],
        )


class TinyTransformer(nn.Module):
    """Token embedding, learned positions, one transformer encoder layer and a head: padded ids to scores.

    Without ``causal`` the head reads the average over the real tokens (a sentence classifier). With ``causal``
    each token sees only the earlier ones and the head reads the last real token: the scores are those of the
    next token, which is one step of a language model (the generation loop stays with the caller).

    Args:
        vocabulary: Number of token ids.
        length: Number of ids of an input.
        outputs: Number of output scores.
        causal: Whether a token attends only to the earlier tokens.
    """

    def __init__(
        self, vocabulary: int, length: int, outputs: int, causal: bool = False
    ) -> None:
        """Create the embedding, the encoder layer and the head with seeded random weights.

        Args:
            vocabulary: Number of token ids.
            length: Number of ids of an input.
            outputs: The requested outputs.
            causal: Whether a token attends only to the earlier tokens.
        """
        super().__init__()
        self.causal = causal
        self.embedding = nn.Embedding(vocabulary, 16)
        self.positions = nn.Parameter(torch.randn(length, 16))
        self.layer = nn.TransformerEncoderLayer(
            16, 2, 32, dropout=0.0, batch_first=True
        )
        self.head = nn.Linear(16, outputs, bias=False)
        self.register_buffer(
            "causal_mask", torch.triu(torch.full((length, length), float("-inf")), 1)
        )

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute the scores of a batch of padded token sequences.

        Args:
            ids: Token ids, int64, shape (batch, length).
            mask: 1 for a real token, 0 for padding, int64, shape (batch, length).

        Returns:
            The scores, shape (batch, outputs).
        """
        hidden = self.embedding(ids) + self.positions
        if self.causal:
            hidden = self.layer(hidden, src_mask=self.causal_mask)
            last = mask.sum(dim=1) - 1
            return self.head(hidden[torch.arange(ids.shape[0]), last])
        hidden = self.layer(hidden, src_key_padding_mask=mask == 0)
        weights = mask.unsqueeze(2).to(hidden.dtype)
        return self.head((hidden * weights).sum(dim=1) / weights.sum(dim=1))


class SequenceClassifier(nn.Module):
    """An LSTM over a series of any length and a linear head on its last state: (batch, steps, channels) to scores."""

    def __init__(self, channels: int, classes: int) -> None:
        """Create the LSTM and the head with seeded random weights.

        Args:
            channels: Channels of the convolution.
            classes: Number of output scores.
        """
        super().__init__()
        self.lstm = nn.LSTM(channels, 8, batch_first=True)
        self.head = nn.Linear(8, classes, bias=False)

    def forward(self, series: torch.Tensor) -> torch.Tensor:
        """Compute the class scores of a batch of series.

        Args:
            series: Float32 series, shape (batch, steps, channels), any number of steps.

        Returns:
            The scores, shape (batch, classes).
        """
        _, (last_state, _) = self.lstm(series)
        return self.head(last_state[-1])


def _random(
    shape: Tuple[int, ...], dtype: np.dtype, generator: np.random.Generator
) -> np.ndarray:
    """Make a seeded random array: integers in [0, 255) for integer dtypes, uniform [0, 1) otherwise.

    Args:
        shape: Shape of the array.
        dtype: Element type of the array.
        generator: Seeded generator, which this call advances.

    Returns:
        The array.
    """
    if np.issubdtype(dtype, np.integer):
        return generator.integers(0, 255, size=shape).astype(dtype)
    return generator.random(shape).astype(dtype)


def _image(
    shape: Tuple[int, ...],
    dtype: np.dtype,
    generator: np.random.Generator,
    spatial_axes: Tuple[int, int],
) -> np.ndarray:
    """Seeded image with structure: each quadrant has its own level per channel, plus some noise.

    Pure noise looks the same everywhere, so a model that pools over the image gives nearly the same output
    for every noise image and does not notice a flipped or transposed one. Quadrant levels make the items
    differ from each other and make the layout matter.

    Args:
        shape: Shape of the image, in any axis order.
        dtype: ``uint8`` (values 0..255) or a float type (values in [0, 1)).
        generator: Seeded generator.
        spatial_axes: The two axes of ``shape`` that are height and width.

    Returns:
        The image.
    """
    coarse = generator.random(
        [2 if axis in spatial_axes else size for axis, size in enumerate(shape)]
    )
    quadrant_index = np.ix_(
        *[
            np.arange(size) * 2 // size if axis in spatial_axes else np.arange(size)
            for axis, size in enumerate(shape)
        ]
    )
    values = 0.8 * coarse[quadrant_index] + 0.2 * generator.random(shape)
    if np.issubdtype(dtype, np.integer):
        return (values * 255).astype(dtype)
    return values.astype(dtype)


def _tone(length: int, frequency: float, generator: np.random.Generator) -> np.ndarray:
    """Seeded recording: a sine of the given frequency (cycles per sample), growing in loudness, plus a little noise.

    The growth makes the start and the end of the recording differ, so reading it backwards or shifted is noticed.

    Args:
        length: Number of samples.
        frequency: Frequency of the sine in cycles per sample.
        generator: Seeded generator for the noise, which this call advances.

    Returns:
        The recording, float32, shape (length,).
    """
    steps = np.arange(length)
    envelope = np.linspace(0.2, 1.0, length)
    values = envelope * np.sin(2 * np.pi * frequency * steps)
    return (values + 0.1 * generator.random(length)).astype(np.float32)


def _tokens(length: int, generator: np.random.Generator, vocabulary: int) -> np.ndarray:
    """Make seeded token ids from 1 to ``vocabulary - 1`` (0 is the padding id).

    Args:
        length: Number of ids.
        generator: Seeded generator, which this call advances.
        vocabulary: Number of token ids, the padding id included.

    Returns:
        The ids, int64, shape (length,).
    """
    return generator.integers(1, vocabulary, size=length).astype(np.int64)


def build_catalogue() -> Dict[str, Entry]:
    """Create all catalogue entries with seeded inputs.

    Returns:
        Entries by name.
    """
    generator = np.random.default_rng(SEED)
    entries = [
        Entry(
            name="single_io",
            model=Stage(
                lambda: Affine(8, 4),
                True,
                (TensorConfig("VALUES", (-1, 8), "float32"),),
                (TensorConfig("SCORES", (-1, 4), "float32"),),
            ),
            preprocess=None,
            postprocess=None,
            # 32 rows: the sample is also the calibration data of the quantized export.
            sample=(_random((32, 8), np.float32, generator),),
            items=[(_random((8,), np.float32, generator),) for _ in range(3)],
            quantized=True,
        ),
        Entry(
            name="multi_io",
            model=Stage(
                TwoHeads,
                True,
                (
                    TensorConfig("VALUES", (-1, 8), "float32"),
                    TensorConfig("COUNTS", (-1, 3), "int64"),
                ),
                (
                    TensorConfig("SCORES", (-1, 4), "float32"),
                    TensorConfig("ODD", (-1, 3), "int64"),
                ),
            ),
            preprocess=None,
            postprocess=None,
            sample=(
                _random((2, 8), np.float32, generator),
                _random((2, 3), np.int64, generator),
            ),
            items=[
                (
                    _random((8,), np.float32, generator),
                    _random((3,), np.int64, generator),
                )
                for _ in range(3)
            ],
        ),
        Entry(
            name="uint8_image",
            model=Stage(
                lambda: TinyClassifier(5),
                True,
                (TensorConfig("IMAGE_CHW", (-1, 3, 16, 16), "float32"),),
                (TensorConfig("SCORES", (-1, 5), "float32"),),
            ),
            preprocess=Stage(
                lambda: ImageToTensor(16),
                False,
                (TensorConfig("IMAGE_HWC", (-1, -1, 3), "uint8"),),
                (TensorConfig("IMAGE_CHW", (3, 16, 16), "float32"),),
            ),
            postprocess=None,
            sample=(_image((40, 48, 3), np.uint8, generator, (0, 1)),),
            items=[
                (_image((37, 53, 3), np.uint8, generator, (0, 1)),),
                (_image((64, 30, 3), np.uint8, generator, (0, 1)),),
            ],
        ),
        Entry(
            name="float16_io",
            model=Stage(
                HalfScale,
                True,
                (TensorConfig("VALUES", (-1, 8), "float16"),),
                (TensorConfig("SCALED", (-1, 8), "float16"),),
            ),
            preprocess=None,
            postprocess=None,
            sample=(_random((2, 8), np.float16, generator),),
            items=[(_random((8,), np.float16, generator),) for _ in range(3)],
        ),
        Entry(
            name="pre_model_post",
            model=Stage(
                lambda: TinyClassifier(5),
                True,
                (TensorConfig("IMAGE_FIXED", (-1, 3, 16, 16), "float32"),),
                (TensorConfig("SCORES", (-1, 5), "float32"),),
            ),
            preprocess=Stage(
                lambda: ResizeChw(16),
                False,
                (TensorConfig("IMAGE", (3, -1, -1), "float32"),),
                (TensorConfig("IMAGE_FIXED", (3, 16, 16), "float32"),),
            ),
            postprocess=Stage(
                TopClass,
                False,
                (TensorConfig("SCORES", (5,), "float32"),),
                (
                    TensorConfig("CLASS", (1,), "int64"),
                    TensorConfig("CLASS_SCORES", (5,), "float32"),
                ),
            ),
            sample=(_image((3, 20, 24), np.float32, generator, (1, 2)),),
            items=[
                (_image((3, 33, 17), np.float32, generator, (1, 2)),),
                # A negative image, so that its class differs from the first item's (test_catalogue.py).
                (1 - _image((3, 16, 16), np.float32, generator, (1, 2)),),
            ],
        ),
        Entry(
            name="wide_conv",
            model=Stage(
                lambda: TinyClassifier(10, channels=64, hidden_convs=1),
                True,
                (TensorConfig("IMAGE", (-1, 3, 64, 64), "float32"),),
                (TensorConfig("SCORES", (-1, 10), "float32"),),
            ),
            preprocess=None,
            postprocess=None,
            sample=(_image((2, 3, 64, 64), np.float32, generator, (2, 3)),),
            items=[
                (_image((3, 64, 64), np.float32, generator, (1, 2)),) for _ in range(2)
            ],
            quantized=True,
        ),
        Entry(
            name="int32_float64",
            model=Stage(
                IntAndDouble,
                True,
                (
                    TensorConfig("COUNTS", (-1, 3), "int32"),
                    TensorConfig("MEASURES", (-1, 4), "float64"),
                ),
                (
                    TensorConfig("COUNTS_OUT", (-1, 3), "int32"),
                    TensorConfig("MEASURES_OUT", (-1, 4), "float64"),
                ),
            ),
            preprocess=None,
            postprocess=None,
            sample=(
                _random((2, 3), np.int32, generator),
                _random((2, 4), np.float64, generator),
            ),
            items=[
                (
                    _random((3,), np.int32, generator),
                    _random((4,), np.float64, generator),
                )
                for _ in range(3)
            ],
        ),
        Entry(
            name="variable_rows",
            model=Stage(
                lambda: Affine(8, 6),
                True,
                (TensorConfig("VALUES", (-1, 8), "float32"),),
                (TensorConfig("SCORES", (-1, 6), "float32"),),
            ),
            preprocess=None,
            postprocess=Stage(
                PositiveScores,
                False,
                (TensorConfig("SCORES", (6,), "float32"),),
                (
                    TensorConfig("POSITIONS", (-1,), "int64"),
                    TensorConfig("POSITIVE", (-1,), "float32"),
                ),
            ),
            sample=(_random((2, 8), np.float32, generator) - 0.5,),
            items=[(_random((8,), np.float32, generator) - 0.5,) for _ in range(3)],
        ),
        Entry(
            name="unbatched_chain",
            # Every stage takes one item and no batch dimension: the ensemble must not stack or split anything.
            model=Stage(
                lambda: Affine(8, 6),
                False,
                (TensorConfig("HIDDEN", (8,), "float32"),),
                (TensorConfig("SCORES", (6,), "float32"),),
            ),
            preprocess=Stage(
                lambda: Affine(8, 8),
                False,
                (TensorConfig("VALUES", (8,), "float32"),),
                (TensorConfig("HIDDEN", (8,), "float32"),),
            ),
            postprocess=Stage(
                lambda: Affine(6, 4),
                False,
                (TensorConfig("SCORES", (6,), "float32"),),
                (TensorConfig("OUTPUT", (4,), "float32"),),
            ),
            sample=(_random((8,), np.float32, generator) - 0.5,),
            items=[(_random((8,), np.float32, generator) - 0.5,) for _ in range(3)],
        ),
        Entry(
            name="audio_waveform",
            # Recordings of any length: the unbatched preprocess makes them one length, the model takes the batch.
            model=Stage(
                lambda: WaveformClassifier(3),
                True,
                (TensorConfig("WAVEFORM_FIXED", (-1, 2000), "float32"),),
                (TensorConfig("SCORES", (-1, 3), "float32"),),
            ),
            preprocess=Stage(
                lambda: PadOrCropWaveform(2000),
                False,
                (TensorConfig("WAVEFORM", (-1,), "float32"),),
                (TensorConfig("WAVEFORM_FIXED", (2000,), "float32"),),
            ),
            postprocess=None,
            sample=(_tone(2500, 0.05, generator),),
            items=[
                (_tone(1200, 0.03, generator),),
                (_tone(3100, 0.2, generator),),
                (_tone(2000, 0.4, generator),),
            ],
        ),
        Entry(
            name="audio_spectrogram",
            # The spectrogram is computed inside the exported graph; torch.stft needs opset 17.
            model=Stage(
                lambda: SpectrumClassifier(129, 3),
                True,
                (TensorConfig("SPECTROGRAM", (-1, 129, 16), "float32"),),
                (TensorConfig("SCORES", (-1, 3), "float32"),),
            ),
            preprocess=Stage(
                lambda: LogSpectrum(256, 128),
                False,
                (TensorConfig("WINDOW", (2000,), "float32"),),
                (TensorConfig("SPECTROGRAM", (129, 16), "float32"),),
                {"opset_version": 17},
            ),
            postprocess=None,
            sample=(_tone(2000, 0.05, generator),),
            items=[
                (_tone(2000, 0.02, generator),),
                (_tone(2000, 0.15, generator),),
                (_tone(2000, 0.3, generator),),
            ],
        ),
        Entry(
            name="text_classifier",
            # Sentences of different length: the unbatched preprocess pads them, the model is a transformer
            # encoder (nn.MultiheadAttention needs opset 13).
            model=Stage(
                lambda: TinyTransformer(50, 16, 3),
                True,
                (
                    TensorConfig("TOKENS", (-1, 16), "int64"),
                    TensorConfig("MASK", (-1, 16), "int64"),
                ),
                (TensorConfig("SCORES", (-1, 3), "float32"),),
                {"opset_version": 14},
            ),
            preprocess=Stage(
                lambda: PadTokens(16),
                False,
                (TensorConfig("IDS", (-1,), "int64"),),
                (
                    TensorConfig("TOKENS", (16,), "int64"),
                    TensorConfig("MASK", (16,), "int64"),
                ),
            ),
            postprocess=None,
            sample=(_tokens(7, generator, 50),),
            items=[
                (_tokens(5, generator, 50),),
                (_tokens(9, generator, 50),),
                (_tokens(13, generator, 50),),
            ],
        ),
        Entry(
            name="language_model_step",
            # One forward pass of a causal transformer: the scores of the next token. The generation loop is the caller's.
            model=Stage(
                lambda: TinyTransformer(50, 16, 50, causal=True),
                True,
                (
                    TensorConfig("TOKENS", (-1, 16), "int64"),
                    TensorConfig("MASK", (-1, 16), "int64"),
                ),
                (TensorConfig("NEXT_TOKEN_SCORES", (-1, 50), "float32"),),
                {"opset_version": 14},
            ),
            preprocess=Stage(
                lambda: PadTokens(16),
                False,
                (TensorConfig("IDS", (-1,), "int64"),),
                (
                    TensorConfig("TOKENS", (16,), "int64"),
                    TensorConfig("MASK", (16,), "int64"),
                ),
            ),
            postprocess=Stage(
                TopClass,
                False,
                (TensorConfig("NEXT_TOKEN_SCORES", (50,), "float32"),),
                (
                    TensorConfig("NEXT_TOKEN", (1,), "int64"),
                    TensorConfig("SCORES", (50,), "float32"),
                ),
            ),
            sample=(_tokens(7, generator, 50),),
            items=[
                (_tokens(4, generator, 50),),
                (_tokens(10, generator, 50),),
                (_tokens(16, generator, 50),),
            ],
        ),
        Entry(
            name="timeseries_lstm",
            # Series of any number of steps through an LSTM: the step axis stays open in the exported graph.
            model=Stage(
                lambda: SequenceClassifier(3, 4),
                True,
                (TensorConfig("SERIES", (-1, -1, 3), "float32"),),
                (TensorConfig("SCORES", (-1, 4), "float32"),),
            ),
            preprocess=None,
            postprocess=None,
            sample=(_random((2, 20, 3), np.float32, generator) - 0.5,),
            items=[
                (_random((13, 3), np.float32, generator) - 0.5,),
                (_random((13, 3), np.float32, generator) * 3 - 1.5,),
                (_random((13, 3), np.float32, generator) + 0.5,),
            ],
        ),
    ]
    # The quantized export calibrates on the sample, which must cover the range of the test items, so the
    # items are added to it. Appended here, not drawn, to keep the generator's sequence for the other inputs.
    wide_conv_index = next(
        index for index, entry in enumerate(entries) if entry.name == "wide_conv"
    )
    wide_conv = entries[wide_conv_index]
    entries[wide_conv_index] = replace(
        wide_conv,
        sample=(
            np.concatenate(
                [wide_conv.sample[0], np.stack([item[0] for item in wide_conv.items])]
            ),
        ),
    )
    return {entry.name: entry for entry in entries}


def build_modules(entry: Entry) -> Dict[str, nn.Module]:
    """Create the seeded modules of an entry, in evaluation mode.

    Args:
        entry: Catalogue entry.

    Returns:
        Modules by ensemble role ("preprocess", "model", "postprocess").
    """
    torch.manual_seed(SEED)
    return {role: stage.build().eval() for role, stage in entry.stages().items()}


@torch.no_grad()
def module_outputs(entry: Entry, modules: Dict[str, nn.Module], item: Item) -> Item:
    """Run one item through the modules, stage by stage.

    A batched stage receives the item with a batch dimension of one, which is removed afterwards.

    Args:
        entry: Catalogue entry.
        modules: Modules from ``build_modules``.
        item: One input item.

    Returns:
        The outputs of the last stage, one array per output.
    """
    values = tuple(torch.from_numpy(array) for array in item)
    for role, stage in entry.stages().items():
        if stage.batch:
            values = tuple(value.unsqueeze(0) for value in values)
        outputs = modules[role](*values)
        values = outputs if isinstance(outputs, tuple) else (outputs,)
        if stage.batch:
            values = tuple(value[0] for value in values)
    return tuple(value.numpy() for value in values)


# Calls with a wrong input, made from one valid single_io item: the change, and a pattern that a clear error
# message must contain (it names the input, or the number of inputs expected).
WRONG_INPUTS: Dict[str, Tuple[Callable[[Item], Item], str]] = {
    "dtype": (lambda item: (item[0].astype(np.float64),), "VALUES"),
    "shape": (lambda item: (item[0][:7],), "VALUES"),
    "count": (lambda item: (item[0], item[0]), "1 input"),
}


def many_items(count: int) -> List[Item]:
    """Seeded inputs of single_io for calls with many items, e.g. more than Triton's maximum batch size.

    Args:
        count: Number of items.

    Returns:
        The items; uniform in [-1, 1), so that their outputs differ clearly.
    """
    generator = np.random.default_rng(SEED + 1)
    return [(generator.uniform(-1, 1, 8).astype(np.float32),) for _ in range(count)]


def catalogue_ensemble(
    entry_name: str = "pre_model_post",
    name: str = "ensemble",
    export_type: ExportType = ExportType.TORCH,
    output_shape_override: Tuple[TensorConfig, ...] | None = None,
    input_shape_override: Tuple[TensorConfig, ...] | None = None,
) -> ModelEnsemble:
    """An ensemble of the modules of a catalogue entry, in memory: as a user builds one before saving it.

    Args:
        entry_name: Key of the catalogue entry; the default is the three-stage entry (unbatched preprocess, batched
            model, unbatched postprocess).
        name: Name of the ensemble.
        export_type: Format of every stage.
        output_shape_override: Declared outputs of the model stage instead of the real ones, to build a wrong
            declaration; None keeps the correct declaration.
        input_shape_override: The same for the declared inputs of the model stage.

    Returns:
        The ensemble, with the entry's sample as its sample input.
    """
    entry = build_catalogue()[entry_name]
    modules = build_modules(entry)
    configs = {}
    for role, stage in entry.stages().items():
        is_model = role == "model"
        configs[role] = ModelConfig(
            export_type,
            modules[role],
            stage.batch,
            input_shape_override if is_model and input_shape_override else stage.inputs,
            (
                output_shape_override
                if is_model and output_shape_override
                else stage.outputs
            ),
            "cpu",
            dict(stage.export_params),
        )
    return ModelEnsemble(
        name,
        configs["model"],
        configs.get("preprocess"),
        configs.get("postprocess"),
        sample_input=entry.sample,
    )
