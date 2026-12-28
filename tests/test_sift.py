"""The whole extraction: VLFeat's keypoints and descriptors, on one thread or several."""

import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import Metal
import numpy as np
import pytest
from numpy.typing import NDArray

from cusift_metal import Sift, SiftError

needs_metal = pytest.mark.skipif(
    Metal.MTLCreateSystemDefaultDevice() is None, reason="there is no Metal device"
)
# VLFeat's keypoints on synthetic images: PyPI's pycolmap on the CPU
REFERENCE = json.loads((Path(__file__).parent / "data/vlfeat_reference.json").read_text())["cases"]


def textured_image(seed: int, height: int = 300, width: int = 400) -> NDArray[np.uint8]:
    """Blurred noise plus random filled ellipses. The reference is of these images: another way to
    draw them needs new ones."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(128.0, 40.0, (height, width)).astype(np.float32)
    canvas = np.clip(cv2.GaussianBlur(noise, (0, 0), 2.0), 0, 255).astype(np.uint8)
    for _ in range(60):
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        axes = (int(rng.integers(4, 30)), int(rng.integers(4, 30)))
        angle, shade = float(rng.integers(0, 180)), int(rng.integers(0, 256))
        cv2.ellipse(canvas, centre, axes, angle, 0, 360, shade, -1)
    return canvas


def noise(height: int, width: int) -> NDArray[np.uint8]:
    return np.random.default_rng(1).integers(256, size=(height, width), dtype=np.uint8)


def as_bytes(result: tuple[NDArray[Any], NDArray[Any]]) -> list[bytes]:
    return [array.tobytes() for array in result]


def decoded(case: dict[str, str], name: str, dtype: type[np.generic]) -> NDArray[Any]:
    rows = np.frombuffer(base64.b64decode(case[name]), dtype)
    return rows.reshape(int(case["keypoints"]), -1)


def as_point(keypoints: NDArray[np.float32]) -> NDArray[np.float64]:
    """Position, log scale and angle in one space: several orientations share a position."""
    x, y, scale, angle = keypoints.astype(np.float64).T
    return np.stack([x, y, 4 * np.log2(scale), 3 * np.cos(angle), 3 * np.sin(angle)], axis=1)


def one_to_one(found: NDArray[np.float64], wanted: NDArray[np.float64]) -> NDArray[np.intp]:
    """For each found point its own nearest wanted one (VLFeat repeats some keypoints exactly)."""
    cost = ((found[:, None, :] - wanted[None, :, :]) ** 2).sum(axis=2)
    match = np.empty(len(found), np.intp)
    for i, row in enumerate(cost):
        match[i] = row.argmin()
        cost[:, match[i]] = np.inf
    return match


@needs_metal
@pytest.mark.parametrize("case", REFERENCE)
def test_it_finds_the_keypoints_and_descriptors_of_vlfeat(case: dict[str, str]) -> None:
    gray = textured_image(int(case["seed"]), int(case["height"]), int(case["width"]))
    assert hashlib.sha256(gray.tobytes()).hexdigest() == case["gray_sha256"]
    expected = decoded(case, "keypoints_float32", np.float32)

    keypoints, descriptors = Sift(float(case["contrast_threshold"]))(gray)

    assert (keypoints.dtype.name, descriptors.dtype.name) == ("float32", "uint8")
    assert (keypoints.shape, descriptors.shape) == ((len(expected), 4), (len(expected), 128))
    match = one_to_one(as_point(keypoints), as_point(expected))
    found = keypoints.astype(np.float64)
    wanted = expected[match].astype(np.float64)
    assert np.abs(found[:, :2] - wanted[:, :2]).max() < 0.05
    assert np.abs(found[:, 2] / wanted[:, 2] - 1).max() < 0.01
    turn = np.angle(np.exp(1j * (found[:, 3] - wanted[:, 3])))
    assert np.abs(turn).max() < 0.02
    reference = decoded(case, "descriptors_uint8", np.uint8)[match].astype(np.float64)
    assert np.linalg.norm(descriptors.astype(np.float64) - reference, axis=1).max() <= 4


@needs_metal
def test_threads_that_share_one_get_their_own_results() -> None:
    sift = Sift()
    images = [textured_image(seed, 150 + 40 * seed, 300) for seed in range(6)]
    wanted = [as_bytes(sift(gray)) for gray in images]

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda gray: as_bytes(sift(gray)), images * 5))

    assert got == wanted * 5


@needs_metal
def test_an_image_gives_the_same_bytes_after_a_larger_one() -> None:
    """The memory it runs in then holds the other image."""
    sift = Sift()
    gray = textured_image(5, 240, 320)
    first = as_bytes(sift(gray))

    sift(textured_image(7, 480, 640))

    assert as_bytes(sift(gray)) == first


@needs_metal
def test_more_extrema_than_there_is_room_for_are_all_found() -> None:
    sift = Sift()
    gray = textured_image(5, 240, 320)
    wanted, extrema, rooms = as_bytes(sift(gray)), sift._extrema, []

    def cramped(pyramid: Any, octaves: Any, room: int) -> Any:
        rooms.append(room)
        return extrema(pyramid, octaves, room if len(rooms) > 1 else 1)

    sift._extrema = cramped  # type: ignore[method-assign]

    assert as_bytes(sift(gray)) == wanted
    assert len(rooms) == 2


@needs_metal
@pytest.mark.parametrize(
    "gray",
    [
        pytest.param(np.zeros((0, 5), np.uint8), id="0x5"),
        pytest.param(noise(1, 1), id="1x1"),
        pytest.param(noise(2, 2), id="2x2"),
        pytest.param(noise(1, 500), id="1x500"),
        pytest.param(np.full((64, 64), 128, np.uint8), id="constant-64x64"),
    ],
)
def test_an_image_without_keypoints_gives_empty_arrays(gray: NDArray[np.uint8]) -> None:
    keypoints, descriptors = Sift()(gray)

    assert (keypoints.shape, keypoints.dtype.name) == ((0, 4), "float32")
    assert (descriptors.shape, descriptors.dtype.name) == ((0, 128), "uint8")


@needs_metal
def test_a_position_keeps_four_orientations() -> None:
    square = np.pad(np.full((12, 12), 255, np.uint8), 32)  # its four sides are equal peaks

    keypoints, _ = Sift()(square)

    assert len(keypoints) == 4  # as VLFeat
    assert len(np.unique(keypoints[:, :3], axis=0)) == 1


@needs_metal
def test_every_keypoint_of_a_thin_strip_is_inside_it() -> None:
    keypoints, _ = Sift()(noise(8, 300))

    x, y = keypoints[:, 0], keypoints[:, 1]
    assert len(keypoints) > 0
    assert 0 <= x.min() <= x.max() <= 300
    assert 0 <= y.min() <= y.max() <= 8


@needs_metal
@pytest.mark.parametrize("gray", [None, np.zeros((9, 9)), np.zeros((9, 9, 3), np.uint8)])
def test_anything_but_an_8_bit_grey_image_is_refused(gray: Any) -> None:
    with pytest.raises(ValueError, match="uint8"):
        Sift()(gray)


@pytest.mark.parametrize("thresholds", [(-1, 10), (0.04, 0), (0.04, -5), (float("nan"), 10)])
def test_thresholds_out_of_range_are_refused(thresholds: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="out of range"):
        Sift(*thresholds)


def test_without_metal_the_construction_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Metal, "MTLCreateSystemDefaultDevice", lambda: None)

    with pytest.raises(RuntimeError, match="Metal is not available"):
        Sift()


class FailingQueue:
    """Command buffers that Metal gives up on without running them."""

    def __init__(self, queue: Any) -> None:
        self.queue = queue

    def commandBuffer(self) -> Any:
        real = self.queue.commandBuffer()
        return SimpleNamespace(
            computeCommandEncoder=real.computeCommandEncoder,
            commit=lambda: None,
            waitUntilCompleted=lambda: None,
            status=lambda: Metal.MTLCommandBufferStatusError,
            error=lambda: SimpleNamespace(localizedDescription=lambda: "GPU Hang"),
        )


@needs_metal
def test_a_failed_command_buffer_is_an_error_and_the_next_image_works() -> None:
    sift = Sift()
    gray = textured_image(5, 240, 320)
    wanted, queue = as_bytes(sift(gray)), sift._gpu._queue
    sift._gpu._queue = FailingQueue(queue)

    with pytest.raises(SiftError, match="240x320 image: GPU Hang"):
        sift(gray)

    sift._gpu._queue = queue
    assert as_bytes(sift(gray)) == wanted


@needs_metal
def test_too_large_an_image_is_an_error() -> None:
    row = np.zeros(1, np.uint8)
    huge = np.lib.stride_tricks.as_strided(row, (400_000, 400_000), (0, 0))  # takes one byte

    with pytest.raises(SiftError, match="400000x400000 image: no buffer of"):
        Sift()(huge)
