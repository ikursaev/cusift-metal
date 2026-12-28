"""Cusift's SIFT extraction as Metal compute kernels, for the GPU of an Apple Silicon Mac (derived
from Cusift, COLMAP PR #4971 at 7a05c142, and VLFeat; notices in THIRD_PARTY_LICENSES)."""

from typing import Any

import numpy as np
import objc
from numpy.typing import NDArray

from cusift_metal import _pyramid
from cusift_metal._gpu import Gpu, GpuError, read

_LAYERS = 3  # levels of an octave in which extrema are looked for
# a keypoint as the kernels know it (`Kp` in kernels.metal)
_KEYPOINT = np.dtype(
    [(name, "<f4") for name in ("x", "y", "scale", "angle")]
    + [(name, "<i4") for name in ("level", "cell")]
)
# exp(-x) sampled from 0 to 25, as VLFeat's fast_expn reads it
_EXP_TABLE = np.exp(-np.arange(257) * (25.0 / 256)).astype(np.float32)


class SiftError(RuntimeError):
    """An extraction failed on the GPU; nothing of its result was returned."""


class Sift:
    """SIFT keypoints and descriptors of 8-bit grey images. Several threads can share one.

    It keeps the memory of its largest image, for each thread that ran at the same time.

    `contrast_threshold` counts as in OpenCV: the DoG peak threshold is a third of it, since an
    octave has three levels. The base sigma (1.6), the first octave (-1, the image doubled) and the
    three levels are fixed, as in Cusift."""

    def __init__(self, contrast_threshold: float = 0.04, edge_threshold: float = 10.0) -> None:
        if not (contrast_threshold >= 0 and edge_threshold > 0):  # refuses NaN too
            raise ValueError(
                f"thresholds out of range: contrast {contrast_threshold}, edge {edge_threshold}"
            )
        peak, edge = contrast_threshold / _LAYERS, (edge_threshold + 1) ** 2 / edge_threshold
        self._limits = np.array([0.8 * peak, peak, edge, _pyramid.BASE_SIGMA], np.float32)
        self._gpu = Gpu()

    def __call__(self, gray: NDArray[np.uint8]) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        """Keypoints (N, 4) as x, y, scale and orientation in radians, and descriptors (N, 128).

        Positions are COLMAP's: the centre of the top left pixel is (0.5, 0.5)."""
        if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2:
            shape = getattr(gray, "shape", ""), getattr(gray, "dtype", "")
            raise ValueError(f"expected a uint8 (H, W) array, not {type(gray).__name__} {shape}")
        try:
            with objc.autorelease_pool():
                return self._extract(gray)
        except GpuError as error:
            height, width = gray.shape
            raise SiftError(f"Metal SIFT failed on a {height}x{width} image: {error}") from error

    def _extract(self, gray: NDArray[np.uint8]) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        octaves = _pyramid.octaves_of(*gray.shape)
        if not len(octaves):
            return _points(np.zeros(0, _KEYPOINT)), np.zeros((0, 128), np.uint8)
        with self._gpu.workspace(_pyramid.size_of(octaves)) as pyramid:
            with self._gpu.commands() as run:
                _pyramid.build(run, self._gpu.upload(gray), octaves, pyramid)
            keypoints = self._extrema(pyramid, octaves, 30_000 + gray.size // 6)
            angles = self._sampled("orient", pyramid, octaves, keypoints, 5)
            which, nth = np.nonzero(np.arange(4) < angles[:, 4:])  # a row for each orientation
            keypoints = keypoints[which]
            keypoints["angle"] = angles[which, nth]
            sums = self._sampled("describe", pyramid, octaves, keypoints, 128)
        return _points(keypoints), descriptor_bytes(sums)

    def _extrema(self, pyramid: Any, octaves: NDArray[Any], capacity: int) -> NDArray[Any]:
        """The refined extrema that pass the thresholds, by octave, level and the pixel they
        were found at."""
        found, count = self._gpu.buffer(capacity * _KEYPOINT.itemsize), self._gpu.buffer(4)
        with self._gpu.commands() as run:
            for i, (width, height, offset) in enumerate(octaves.tolist()):
                size = np.array([width, height, capacity, i], np.int32)
                arguments = ((pyramid, 4 * offset), found, count, size, self._limits)
                run("extrema", arguments, (width - 2, height - 2, _LAYERS))
        total = int(read(count, np.int32, 1)[0])
        if total > capacity:  # none is ever dropped
            return self._extrema(pyramid, octaves, total)
        keypoints = read(found, _KEYPOINT, total)
        # the threads append in any order
        return keypoints[np.lexsort((keypoints["cell"], keypoints["level"]))]

    def _sampled(
        self, kernel: str, pyramid: Any, octaves: NDArray[Any], keypoints: NDArray[Any], width: int
    ) -> NDArray[np.float32]:
        """Run `orient` or `describe`, which give `width` floats a keypoint."""
        count = len(keypoints)
        if not count:
            return np.zeros((0, width), np.float32)
        result = self._gpu.buffer(4 * width * count)
        arguments = (pyramid, self._gpu.upload(keypoints), result, _EXP_TABLE, octaves)
        with self._gpu.commands() as run:
            run(kernel, arguments, (16, count) if kernel == "describe" else (count,))
        return read(result, np.float32, width * count).reshape(count, width)


def _points(keypoints: NDArray[Any]) -> NDArray[np.float32]:
    """x, y (with Cusift's + 0.5), scale and orientation, in the image's pixels."""
    pixel = np.ldexp(np.float32(0.5), keypoints["level"] >> 3)  # of an octave, in the image
    x, y, scale = (keypoints[name] * pixel for name in ("x", "y", "scale"))
    half = np.float32(0.5)
    return np.stack([x + half, y + half, scale, keypoints["angle"]], axis=1)


def descriptor_bytes(sums: NDArray[np.float32]) -> NDArray[np.uint8]:
    """N x 128 histogram sums as VLFeat stores them: L2, clamp 0.2, L2, round(512 d) up to 255."""
    norms = np.sqrt((sums * sums).sum(axis=1, keepdims=True)) + np.float32(1e-12)
    clamped = np.minimum(sums / norms, np.float32(0.2))
    clamped = clamped / np.linalg.norm(clamped, axis=1, keepdims=True).clip(1e-12)
    stored: NDArray[np.uint8] = np.minimum(np.floor(512 * clamped + 0.5), 255).astype(np.uint8)
    return stored
