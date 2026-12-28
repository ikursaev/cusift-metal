"""Compare with VLFeat's SIFT, through pycolmap on the CPU: the same keypoints and descriptors, and
the time. Without images it draws its own; with paths it reads those.

    uv run python benchmarks/compare_vlfeat.py [image ...]
"""

import sys
import time
from statistics import median

import cv2
import numpy as np
import pycolmap

from cusift_metal import Sift

CONTRAST, EDGE, REPEATS = 0.04, 10.0, 5
SIZES = ((300, 400), (1000, 1000), (2000, 3000))


def drawn(height, width, seed=0):
    """Blurred noise with filled ellipses, as many for its size as the tests' images have."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(128, 40, (height, width)).astype(np.float32)
    canvas = np.clip(cv2.GaussianBlur(noise, (0, 0), 2), 0, 255).astype(np.uint8)
    for _ in range(height * width // 2000):
        centre = (int(rng.integers(width)), int(rng.integers(height)))
        axes = (int(rng.integers(4, 30)), int(rng.integers(4, 30)))
        angle, shade = float(rng.integers(180)), int(rng.integers(256))
        cv2.ellipse(canvas, centre, axes, angle, 0, 360, shade, -1)
    return canvas


def vlfeat():
    options = pycolmap.FeatureExtractionOptions()
    options.use_gpu = False
    options.max_image_size = 100_000
    options.sift.max_num_features = 10_000_000
    options.sift.first_octave = -1
    options.sift.num_octaves = 12
    options.sift.octave_resolution = 3
    options.sift.peak_threshold = CONTRAST / 3
    options.sift.edge_threshold = EDGE
    options.sift.max_num_orientations = 4
    options.sift.normalization = pycolmap.Normalization.L2
    extractor = pycolmap.Sift(options, pycolmap.Device.cpu)

    def extract(gray):
        points, unit = extractor.extract(gray)
        return points, np.minimum(np.floor(512 * unit + 0.5), 255).astype(np.uint8)  # as COLMAP

    return extract


def timed(extract, gray):
    extract(gray)
    seconds = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = extract(gray)
        seconds.append(time.perf_counter() - start)
    return result, 1000 * median(seconds)


def agreement(ours, theirs):
    """The share of our keypoints with one of theirs within 0.1 pixel, 2% of scale and 0.05 rad,
    and the median distance of those pairs' descriptors (0 to 512 a side)."""
    (points, descriptors), (others, other_descriptors) = ours, theirs
    distances = []
    order = np.argsort(others[:, 0])
    others, other_descriptors = others[order], other_descriptors[order]
    low = np.searchsorted(others[:, 0], points[:, 0] - 0.1)
    high = np.searchsorted(others[:, 0], points[:, 0] + 0.1)
    for point, descriptor, i, j in zip(points, descriptors, low, high, strict=True):
        near = others[i:j]
        turn = np.angle(np.exp(1j * (near[:, 3] - point[3]).astype(np.float64)))
        good = (
            (np.abs(near[:, 1] - point[1]) < 0.1)
            & (np.abs(near[:, 2] / point[2] - 1) < 0.02)
            & (np.abs(turn) < 0.05)
        )
        if good.any():
            rows = other_descriptors[i:j][good].astype(np.float64)
            distances.append(np.linalg.norm(rows - descriptor, axis=1).min())
    return len(distances) / max(len(points), 1), float(np.median(distances))


def main():
    images = [(path, cv2.imread(path, cv2.IMREAD_GRAYSCALE)) for path in sys.argv[1:]]
    images = images or [(f"drawn {w}x{h}", drawn(h, w)) for h, w in SIZES]
    metal, cpu = Sift(CONTRAST, EDGE), vlfeat()
    print("| Image | Metal keypoints | VLFeat keypoints | Metal's in VLFeat | VLFeat's in Metal"
          " | Descriptor distance | Metal, ms | VLFeat CPU, ms |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for name, gray in images:
        ours, our_ms = timed(metal, gray)
        theirs, their_ms = timed(cpu, gray)
        found, distance = agreement(ours, theirs)
        back, _ = agreement(theirs, ours)
        print(
            f"| {name} | {len(ours[0]):,} | {len(theirs[0]):,} | {found:.2%} | {back:.2%}"
            f" | {distance:.1f} | {our_ms:.1f} | {their_ms:.0f} |"
        )


if __name__ == "__main__":
    main()
