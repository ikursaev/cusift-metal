# cusift-metal

SIFT on Apple GPUs, written as Metal compute kernels and called from Python. It is a port of
[Cusift](https://github.com/colmap/colmap/pull/4971), a CUDA SIFT proposed to COLMAP that matches
VLFeat, so keypoints and descriptors can be used with those of VLFeat, COLMAP and Cusift.

## Use

```sh
uv sync   # or: pip install .
```

```python
import cv2

from cusift_metal import Sift

sift = Sift(contrast_threshold=0.04, edge_threshold=10.0)
keypoints, descriptors = sift(cv2.imread("figure.png", cv2.IMREAD_GRAYSCALE))
```

The image is `uint8`, (H, W). `keypoints` is float32 (N, 4): x, y, scale and orientation in radians,
with the centre of the first pixel at 0.5, as in COLMAP. `descriptors` is uint8 (N, 128),
VLFeat's L2 normalisation times 512.

One `Sift` can serve several threads. It keeps the memory of its largest image for the next one
(about 1.2 GiB at 8 megapixels, for each thread that ran at the same time) until it is deleted.

Needs a Mac with Apple silicon. NumPy and pyobjc are the only dependencies.

### Together with COLMAP

COLMAP's defaults are other settings. These make pycolmap's CPU extractor give the same keypoints:

```python
options = pycolmap.FeatureExtractionOptions()
options.use_gpu = False
options.max_image_size = 100_000
options.sift.max_num_features = 10_000_000  # default 8192
options.sift.num_octaves = 12  # default 4
options.sift.peak_threshold = 0.04 / 3  # default 0.02 / 3, which is Sift(contrast_threshold=0.02)
options.sift.max_num_orientations = 4  # default 2
options.sift.normalization = pycolmap.Normalization.L2  # default L1_ROOT
```

Descriptors of the two normalisations can't be matched with each other.

## How it compares

With VLFeat's SIFT on the CPU, through pycolmap 4.2.1, on an M1 Pro with other programs running. A
keypoint is found in the other's when position (0.1 pixel), scale (2%) and orientation (0.05 rad)
agree; the descriptor distance is the median over those pairs, in the units of the stored bytes.

| Image | Metal keypoints | VLFeat keypoints | Metal's in VLFeat | VLFeat's in Metal | Descriptor distance | Metal, ms | VLFeat CPU, ms |
|---|---|---|---|---|---|---|---|
| drawn 400x300 | 195 | 195 | 100.00% | 100.00% | 0.0 | 12.9 | 81 |
| drawn 1000x1000 | 1,813 | 1,813 | 100.00% | 100.00% | 0.0 | 25.1 | 733 |
| drawn 3000x2000 | 10,604 | 10,607 | 99.98% | 99.95% | 0.0 | 123.6 | 5539 |

Repeat it with `uv run python benchmarks/compare_vlfeat.py [image ...]`.

On 53 scientific figures it finds 98,157 keypoints and VLFeat 98,167; 98,150 of them agree.

## Details

- The first octave is -1 (the image doubled), with 3 levels per octave and sigma 1.6.
- `contrast_threshold` is in OpenCV's units. VLFeat's and COLMAP's peak threshold is a third of it:
  0.04 here is 0.0133 there.
- There is no limit on the number of keypoints.
- Keypoints come by octave and level, then by the row and column of the pixel where the refinement
  ended, not of the refined position. An image always gives the same bytes on the same machine.
- When Metal runs out of memory or gives up on an image, the call raises `SiftError`. The next image
  works.

## Similar projects

- [SIFTMetal](https://github.com/lukevanin/SIFTMetal): SIFT in Swift and Metal.
- Forks of COLMAP named colmap-metal, which put Metal inside COLMAP.

## Licence

MIT, BSD-2-Clause and BSD-3-Clause. The kernels derive from Cusift, VLFeat, CudaSift and COLMAP;
their notices are in `THIRD_PARTY_LICENSES`.
