# Reproducing the experiments

Install the package from this directory in a Python 3.11+ environment:

```bash
python -m pip install -e .
```

The dataset links are in `README.md`. Download the original datasets separately. For ETH-80, download and extract the [original contour archive](https://datasets.d2.mpi-inf.mpg.de/eth80/eth80-contours.tgz). Keep the original files unchanged. The shape protocols contain dataset order, hashes, split indices, and augmentation parameters, but no images. The supplied hashes check that the same inputs and transformations are used. StarLightCurves archives with changed array values generate a warning.

The short commands in the README run from the repository root and use this default data layout:

| Dataset | Path |
| --- | --- |
| ETH-80 | `data/eth80-contours/` (extract the contour archive) |
| Swedish Leaf | `data/leaf-scans/` (extract all class archives) |
| SQUID | `data/SQUID/` (original GIFs) |
| StarLightCurves | `data/StarLightCurves.zip` or `data/StarLightCurves/` |
| MNIST | `data/MNIST/` (keep the four IDX gzip files compressed) |

Run any selection with `python run_all.py EXPERIMENT` (the experiment names are listed in the README). With no experiment name, it runs everything. Specify `--data-root /path/to/data` to use an alternative base directory, or the individual dataset options to specify different locations. For PP-MNIST, use `--periodic-device cuda` if a CUDA GPU is available.

Run all experiments with the original data directories:

```bash
python run_all.py \
  --eth80 /path/to/eth80-contours \
  --leaf /path/to/leaf-scans \
  --squid /path/to/SQUID \
  --starlight /path/to/StarLightCurves \
  --ppmnist /path/to/MNIST/raw
```

The full workflow is computationally expensive. The shape runs require substantial CPU time; the periodic experiments, especially the full PP-MNIST bispectrum and dense precomputed SVM kernels, need considerable disk space, memory (at least 40 GB recommended for PP-MNIST), and preferably a compute cluster with a CUDA GPU. Use `--periodic-device cuda` for the GPU implementation, `--periodic-jobs N` for feature and FFT worker threads, and `--threads N` for native library threads. Choose an output directory with enough free space (at least 50 GB for the periodic experiment alone, plus space for shape features and distances). Do not run the full workflow as a quick check.

## Shape classification

ETH-80 uses all 3,280 contour images (2,788 training, 492 test per split). Swedish Leaf uses all 1,125 original TIFF scans for the compact comparison (956 training, 169 test). Unpack the fifteen inner class archives when using the Swedish Leaf archive. For the higher-resolution Swedish Leaf comparison, each original scan is accompanied by 12 augmented raster views, for 14,625 views in all. All views and duplicate originals remain grouped in the same split and fold.

The compact sketch has 128 real coordinates: 64 radial samples and 128 boundary samples compressed to 64 lag entries. The standalone boundary descriptor uses 256 samples compressed to 128 entries. The higher-resolution combined sketch has 768 real coordinates (512 radial samples and 512 boundary samples). These are the two combined resolutions used in the paper.

Both datasets use the fixed 20 stratified 85/15 train/test splits and five training-only CV folds, with the same 110 C/gamma pairs in every comparison. The combined descriptor's two squared-distance blocks are normalized by their respective means on the fitting partition and equally weighted. For the full bispectrum, squared distances are divided by the mean of the fitting partition's pairwise squared distances (including the diagonal); the same scale is applied to validation or test distances. This scale is recomputed for each fold and the final refit. The other standalone descriptors use their raw squared distances. All selected models are refit on the full training partition before predicting test labels. Existing bispectrum features and raw distance caches can be reused; the normalized SVM results are stored separately in `models/full_bispectrum_128_mean_scaled`.

```bash
reproduce extract --dataset eth80 --data /path/to/eth80-contours --output results/eth80
reproduce classify --dataset eth80 --output results/eth80
reproduce extract --dataset eth80 --data /path/to/eth80-contours --output results/eth80 --entries 768
reproduce classify --dataset eth80 --output results/eth80 --entries 768

reproduce extract --dataset leaf --data /path/to/leaf-scans --output results/leaf
reproduce classify --dataset leaf --output results/leaf
reproduce extract --dataset leaf --data /path/to/leaf-scans --output results/leaf --entries 768
reproduce classify --dataset leaf --output results/leaf --entries 768

reproduce summary --output results
```

The compact methods are combined, boundary, radial, max-filter, full bispectrum, Zernike, and native Fourier amplitudes. For Swedish Leaf, the additional Fourier-amplitude baseline uses 128 sampled boundary points. The high-resolution comparison uses combined only. The neural-model comparison uses the published CNN, ViT, and [BézierFormer](https://doi.org/10.1007/s10851-026-01322-9) scores, rather than retraining those models. This matches the paper's comparison protocol.

To distribute extraction, use `--shards N --shard I` for each index from zero through N−1, then classify after all shards finish. Restrict methods with `--methods combined radial_sketch` or run numbers with `--runs 1`. A directory containing incomplete or limited features is not suitable for full classification. Use a separate output when changing settings.

## SQUID

Provide a directory with the original GIFs (`kk1.gif` through `kk1100.gif`). The [original SQUID project page](https://www.cs.auckland.ac.nz/courses/compsci708s1c/lectures/Glect-html/demoCSS.html) points to a legacy FTP dataset link; a current direct download of the exact GIF archive has not been verified.

```bash
reproduce cluster --data /path/to/SQUID --output results/squid-clustering
reproduce neighbors --data /path/to/SQUID --output results/squid-neighbors
reproduce discretization --data /path/to/SQUID --eth80 /path/to/eth80-contours --output results/squid-discretization
```

The clustering code reconstructs the fixed ten trial groups and calculates cluster purity across the paper's resolutions, including the native-image Zernike baseline. The retrieval code uses the queries in the published figure (kk366 and kk426), with the same 256 radial/boundary resolution. The full runs also produce `squid_clustering.pdf`, `squid_axis_flips_clustering_with_combined_exact_reduced.pdf`, `squid_ten_trial_groups.pdf`, and `squid_4nn_kk366_kk426.pdf`, using the filenames in the manuscript.

The discretization command generates three figures from the original SQUID GIFs and ETH-80 contours:

- `kk102_triple_styled.pdf`: SQUID kk102 at 36, 120, and 360 angular samples.
- `two_neighboring_wedges_only.pdf`: two adjacent sectors from the 36-sample illustration, with angles enlarged for clarity.
- `fish_car_radial_overlay_horizontal.pdf`: the reverse-complement operation for SQUID kk53 (50 angular samples) and ETH-80 `car5-090-180-contour.png` (100 angular samples).

## Periodic signals

Use the original UCR StarLightCurves train and test files (1,000 and 8,236 curves), or pass the original dataset ZIP directly. For PP-MNIST, download the four original compressed IDX image/label files (`*-ubyte.gz`) from the MNIST links, without decompressing them. The code creates the fixed permutation and reproducible cyclic shift of each image in the original 60,000/10,000 split. No additional processed dataset is needed.

```bash
reproduce periodic --dataset starlight --data /path/to/StarLightCurves --output results/starlight
reproduce periodic --dataset ppmnist --data /path/to/MNIST/raw --output results/ppmnist --device cuda
```

For both datasets, a clean training population is used to select the model by five-fold cross-validation, then refit. In these periodic-signal experiments, the 110-pair grid uses the same C values and dimensionless gamma factors; the effective gamma is the factor divided by the mean squared distance among fitting rows (recomputed for each fold and the final fit). Only test signals receive noise; the same Gaussian draw is scaled for each of the eight levels (0–7% of the median signal range across the dataset). The original max-filter and radial formulas and bispectrum coefficients are retained. In PP-MNIST, the archived full bispectrum used the normalized pixel signals without subtracting row means, including the DC terms; the other methods are shift/offset invariant or explicitly center the inputs. This preserves the actual reported experiment rather than silently changing its preprocessing.

Use the individual stages `prepare`, `distances`, `cv`, `refit`, `noise`, and `report` with `--stage` to distribute work or resume computation. Keep the same device, tiling, and output settings when resuming incomplete distances. Once distances are complete, use CPU CV jobs; optional `--fold 0` through `--fold 4` and `--gamma-index 0` through `--gamma-index 9` select individual CV jobs, and `--level 0` through `--level 7` selects test-noise levels. Each concurrent SVM job needs its own large kernel matrices. Select methods with `--methods radial_sketch max_filter full_bispectrum`. Results include the selected settings, predictions, accuracy CSV, and noise-accuracy plots (`starlight.pdf` and `ppmnist.pdf`, also saved under their original long filenames).

## Quick checks and using the representations

```bash
python -m unittest discover -s tests -v
reproduce signals --output results/signals
reproduce extract --dataset eth80 --data /path/to/eth80-contours --output results/smoke --methods combined --limit 5
```

```python
import numpy as np
from rotation_invariants import sketch, describe_outline

signal_vector = sketch(np.array([0., 0., 1., 1., 1., 2.]))
polygon = np.array([[0., 0.], [3., 0.], [2., 2.], [0., 1.]])
shape_vector = describe_outline(polygon, method="combined", entries=128)
```

`sketch` supports batches along the last axis and an optional positive temperature. `describe_outline` accepts ordered outlines. For combined sketches, custom radial and boundary sample counts can be given as `radial_samples` and `boundary_samples_count`; their output width must be `radial_samples + boundary_samples_count // 2`. For the full bispectrum, `entries` is the radial sampling resolution; the result has `entries**2` complex coefficients.

Hardware and numerical library versions may affect floating-point details and timing. See `requirements-tested.txt` for versions used in local checks.
