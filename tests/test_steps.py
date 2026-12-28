"""The steps of the extraction: refinement, blur and descriptors."""

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from test_sift import needs_metal

from cusift_metal import Sift, _pyramid
from cusift_metal.sift import descriptor_bytes


def peak(vertex: Any, curves: Any, value: float) -> NDArray[Any]:
    """The DoG around a pixel, (3, 3, 3): the quadratic with that vertex, relative to the middle,
    those curvatures and that value."""
    offsets = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")[::-1], axis=-1) - vertex
    hessian = -np.asarray(curves) if np.ndim(curves) == 2 else -np.diag(curves)
    dog: NDArray[Any] = value + 0.5 * np.einsum("...i,ij,...j->...", offsets, hessian, offsets)
    return dog


def extrema(*peaks: NDArray[Any]) -> NDArray[Any]:
    """The keypoints of an octave 3 pixels high whose first level has these peaks side by side."""
    dog = np.concatenate(peaks, axis=2)
    levels = np.zeros((_pyramid.LEVELS, *dog.shape[1:]), np.float32)
    levels[1:4] = np.cumsum(dog, axis=0)
    levels[4:] = levels[3]
    sift, octaves = Sift(), np.array([(dog.shape[2], 3, 0)], _pyramid.OCTAVE)
    return sift._extrema(sift._gpu.upload(levels), octaves, 10)


@needs_metal
def test_keypoints_come_by_the_pixel_they_were_found_at_not_by_their_refined_position() -> None:
    low, high = (peak((0, y, 0), (0.05, 0.05, 0.05), 0.2) for y in (0.3, -0.3))

    found = extrema(low, high)

    assert np.abs(found["x"] - [1, 4]).max() < 1e-4
    assert np.abs(found["y"] - [1.3, 0.7]).max() < 1e-4


@needs_metal
def test_a_quadratic_peak_is_refined_to_its_vertex() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        vertex, cross = rng.uniform(-0.3, 0.3, 3), rng.uniform(-0.01, 0.01, (3, 3))
        curves = np.diag(rng.uniform(0.05, 0.1, 3)) + np.triu(cross, 1) + np.triu(cross, 1).T

        [keypoint] = extrema(peak(vertex, curves, 0.1))

        assert abs(keypoint["x"] - (1 + vertex[0])) < 1e-4
        assert abs(keypoint["y"] - (1 + vertex[1])) < 1e-4
        assert abs(np.log2(keypoint["scale"] / _pyramid.BASE_SIGMA) * 3 - vertex[2]) < 1e-4
        assert keypoint["level"] == 0


@needs_metal
@pytest.mark.parametrize(
    ("curves", "value", "count"),
    [
        pytest.param((0.1, 0.1, 0.1), 0.0135, 1, id="above the peak threshold"),
        pytest.param((0.1, 0.1, 0.1), 0.0131, 0, id="below the peak threshold"),
        pytest.param((0.1, 0.0101, 0.1), 0.1, 1, id="ratio of curvatures under 10"),
        pytest.param((0.1, 0.0099, 0.1), 0.1, 0, id="an edge"),
    ],
)
def test_the_thresholds(curves: tuple[float, ...], value: float, count: int) -> None:
    assert len(extrema(peak(np.zeros(3), curves, value))) == count


def test_descriptors_are_clamped_at_a_fifth_and_stored_as_capped_bytes() -> None:
    sums = np.zeros((3, 128), np.float32)
    sums[0, 0] = 7.0  # one bin: 0.2 after the clamp, 1 after the second L2, capped from 512
    sums[1, :64] = 3.0  # 64 equal bins: 1/8 each

    stored = descriptor_bytes(sums)

    assert stored.dtype == np.uint8
    assert stored[0].tolist() == [255] + [0] * 127
    assert stored[1].tolist() == [64] * 64 + [0] * 64
    assert stored[2].tolist() == [0] * 128


def test_a_gaussian_kernel_reaches_four_sigma_and_sums_to_one() -> None:
    kernel = _pyramid.gaussian_kernel(np.float32(1.3))

    assert (kernel.dtype.name, len(kernel)) == ("float32", 13)
    assert abs(float(kernel.sum()) - 1.0) < 1e-6
    assert np.allclose(kernel[7:] / kernel[6], np.exp(-(np.arange(1, 7) ** 2) / (2 * 1.3**2)))
    assert len(_pyramid.gaussian_kernel(np.float32(40))) == 2 * 64 + 1


def test_the_octaves_lie_one_after_another_and_end_at_3_pixels() -> None:
    octaves = _pyramid.octaves_of(7, 20)

    assert octaves.tolist() == [(40, 14, 0), (20, 7, 3360), (10, 3, 4200)]
    assert _pyramid.octaves_of(20_000, 20_000)["offset"][-1] > 2**32  # not cut to 32 bits
