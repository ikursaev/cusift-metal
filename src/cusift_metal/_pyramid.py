"""The Gaussian pyramid of an image (derived from Cusift and VLFeat; notices in
THIRD_PARTY_LICENSES)."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from cusift_metal._gpu import Run

LEVELS = 6  # Gaussian levels of an octave, s = -1 to 4
# an octave as `orient` and `describe` read it; the offset, in floats, is that of its first level
OCTAVE = np.dtype([("width", "<i4"), ("height", "<i4"), ("offset", "<u8")])
_MAX_OCTAVES = 12
_RATIO = np.float32(2 ** (1 / 3))  # of the sigmas of two levels
BASE_SIGMA = np.float32(1.6) * _RATIO
_STEP = BASE_SIGMA * np.sqrt(np.float32(1) - np.float32(1) / (_RATIO * _RATIO))
_FIRST = BASE_SIGMA * np.float32(2 ** (-1 / 3))


def octaves_of(height: int, width: int) -> NDArray[Any]:
    """The octaves of an image, the first of them twice its size. An extremum has neighbours, so
    the last one has at least 3 pixels a side."""
    sizes = [(2 * width >> i, 2 * height >> i) for i in range(_MAX_OCTAVES)]
    sizes = [size for size in sizes if min(size) >= 3]
    offsets = np.cumsum([0] + [LEVELS * w * h for w, h in sizes])
    return np.array([(*size, at) for size, at in zip(sizes, offsets, strict=False)], OCTAVE)


def size_of(octaves: NDArray[Any]) -> int:
    """The bytes `build` needs: every level, and a blur's first pass for the largest octave."""
    width, height, offset = octaves[-1].tolist()
    widest, highest, _ = octaves[0].tolist()
    size: int = 4 * (offset + LEVELS * width * height + widest * highest)
    return size


def build(run: Run, image: Any, octaves: NDArray[Any], pyramid: Any) -> None:
    """Dispatch the kernels that fill `pyramid` with every octave's levels."""
    width, height, offset = octaves[-1].tolist()
    across = pyramid, 4 * (offset + LEVELS * width * height)

    def level(octave: int, s: int) -> tuple[Any, int]:
        width, height, offset = octaves[octave].tolist()
        return pyramid, 4 * (offset + s * width * height)

    def blur(source: Any, target: Any, octave: int, sigma: np.float32) -> None:
        width, height, _ = octaves[octave].tolist()
        weights = gaussian_kernel(sigma)
        size = np.array([width, height, len(weights) // 2], np.int32)
        run("blur_h", (source, across, weights, size), (width, height))
        run("blur_v", (across, target, weights, size), (width, height))

    for i, (width, height, _) in enumerate(octaves.tolist()):
        if i == 0:
            doubled = level(0, 1)  # free until the first level is made
            size = np.array([width // 2, height // 2], np.int32)
            run("upsample", (image, doubled, size), (width, height))
            # the doubled image has a sigma of 1 already
            blur(doubled, level(0, 0), 0, np.sqrt(_FIRST * _FIRST - np.float32(1)))
        else:  # every second pixel of the level above with twice the first sigma
            widths = np.array([octaves[i - 1]["width"], width], np.int32)
            run("decimate", (level(i - 1, 3), level(i, 0), widths), (width, height))
        for s in range(LEVELS - 1):
            blur(level(i, s), level(i, s + 1), i, _STEP * np.float32(2 ** (s / 3)))


def gaussian_kernel(sigma: np.float32) -> NDArray[np.float32]:
    """VLFeat's kernel of one blur: radius ceil(4 sigma), at most 64, normalised in float32."""
    radius = min(int(np.ceil(np.float32(4) * sigma)), 64)
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(offsets * offsets) / (np.float32(2) * sigma * sigma)).astype(np.float32)
    weights: NDArray[np.float32] = kernel / np.add.accumulate(kernel)[-1]
    return weights
