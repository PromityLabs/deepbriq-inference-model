"""Compare what an exported stage computes with what the module it came from computes.

An export can lose something silently (a resize that the trace dropped, a shape that was frozen). Running both on the
sample input right after the export shows it at once, instead of in production.
"""

import numpy as np

# Allowed difference of a floating point output: RTOL of the value plus ATOL_FRACTION of the largest value of the
# output. The bounds are chosen before measuring, to ignore rounding (float16 has 1e-3, TF32 convolutions on a GPU
# about 5e-4 of the range) and to catch real losses, which change values by the order of the values themselves.
RTOL = 1e-3
ATOL_FRACTION = 1e-3


def first_disagreement(
    expected: tuple[np.ndarray, ...], got: tuple[np.ndarray, ...]
) -> str | None:
    """Describe the first output of ``got`` that differs from ``expected``.

    Args:
        expected: Outputs of the original module.
        got: Outputs of the exported model on the same input.

    Returns:
        A sentence naming the output and the difference, or None when all outputs agree.
    """
    if len(expected) != len(got):
        return f"{len(got)} outputs, the model gives {len(expected)}"
    for index, (want, have) in enumerate(zip(expected, got)):
        if want.shape != have.shape:
            return (
                f"output {index} has shape {have.shape}, the model gives {want.shape}"
            )
        if want.dtype != have.dtype:
            return (
                f"output {index} has dtype {have.dtype}, the model gives {want.dtype}"
            )
        if not np.issubdtype(want.dtype, np.floating):
            if not np.array_equal(want, have):
                return f"output {index} has other values than the model gives"
            continue
        want, have = want.astype(np.float64), have.astype(np.float64)
        finite = np.isfinite(want)
        # A NaN or an infinity must be where the model has it, and nowhere else: any comparison with NaN is False,
        # so without this an export that turned numbers into NaN would pass.
        if not np.array_equal(
            want[~finite], have[~finite], equal_nan=True
        ) or not np.all(np.isfinite(have[finite])):
            return f"output {index} is not finite where the model's is finite, or the other way round"
        scale = float(np.abs(want[finite]).max()) if finite.any() else 0.0
        allowed = RTOL * np.abs(want[finite]) + ATOL_FRACTION * scale
        difference = np.abs(want[finite] - have[finite])
        if np.any(difference > allowed):
            return (
                f"output {index} differs from the model by up to {float(difference.max()):.3g} "
                f"(the largest value of the output is {scale:.3g})"
            )
    return None
