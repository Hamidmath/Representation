## How our representation works

**Paper:** [Rotation-Invariant Sketches for Cyclic Signals and Shape Comparison](https://arxiv.org/abs/2605.27498v2)

[Open the interactive demonstration](https://hamidmath.github.io/Representation/)

## Quick start

- Clone/download the project: [Download ZIP](https://anonymous.4open.science/api/repo/fastVecRep-D91D/zip) and extract it.
- Install requirements: `python -m pip install -e .`
- Download the publicly available datasets:
  - SQUID: [Dataset page](https://www.cs.auckland.ac.nz/courses/compsci708s1c/lectures/Glect-html/demoCSS.html).
  - ETH-80: [Download contours](https://datasets.d2.mpi-inf.mpg.de/eth80/eth80-contours.tgz).
  - Swedish Leaf: [Download archive](https://zenodo.org/records/19663514).
  - StarLightCurves: [Download archive](https://www.timeseriesclassification.com/aeon-toolkit/StarLightCurves.zip).
  - PP-MNIST: [Download MNIST](https://github.com/cvdfoundation/mnist#download).
- Put the datasets in `data/` (or use `--data-root` for another location; see `REPRODUCE.md` for folder names).
- Run all experiments: `python run_all.py`
- ETH-80 neural comparison: `python run_all.py eth80-neural`
- Swedish Leaf neural comparison: `python run_all.py leaf-neural`
- ETH-80 compact comparison: `python run_all.py eth80-compact`
- Swedish Leaf compact comparison: `python run_all.py leaf-compact`
- StarLightCurves: `python run_all.py starlight`
- PP-MNIST: `python run_all.py ppmnist`
- SQUID fish clustering: `python run_all.py squid-clustering`
- SQUID nearest neighbors: `python run_all.py squid-neighbors`
- Shape discretization and reverse-complement figures: `python run_all.py squid-discretization`
- Details: `REPRODUCE.md`.

---

**Overview:** We introduce a fast, rotation-invariant vector representation for 2D shapes and periodic signals that incorporates moment information of all orders at the chosen discretization. Under the stated conditions, the underlying discretized signal can be recovered up to the representation's inherent invariances. The resulting vectors can be used directly with standard downstream models for classification, clustering, and similarity search.

![Rotation-invariant sketch](https://anonymous.4open.science/api/repo/fastVecRep-D91D/file/figures/figure1.png)

We compare our representations at multiple resolutions with [max-filter banks](https://doi.org/10.1007/s10208-024-09656-9) (Randomized descriptor), [the full bispectrum](https://doi.org/10.1007/s10851-012-0330-6), [Zahn–Roskies Fourier amplitudes](https://doi.org/10.1109/TC.1972.5008949) in two variants, [Zernike moments](https://doi.org/10.1364/JOSA.70.000920), and published results for neural models, including [BézierFormer](https://doi.org/10.1007/s10851-026-01322-9).

**[SQUID data & Download](https://www.cs.auckland.ac.nz/courses/compsci708s1c/lectures/Glect-html/demoCSS.html):**

1. F. Mokhtarian and M. Bober. [Curvature Scale Space Representation: Theory, Applications, and MPEG-7 Standardization](https://doi.org/10.1007/978-94-017-0343-7). Springer, 2013.
2. K. Nasreddine and A. Benzinou. [Shape-Based Fish Recognition Via Shape Space](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2015/papers/1570104943.pdf). EUSIPCO, pp. 145–149, 2015.

**[ETH-80 data & Download](https://datasets.d2.mpi-inf.mpg.de/eth80/eth80-contours.tgz):** [Dataset page](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/object-recognition-and-scene-understanding/analyzing-appearance-and-contour-based-methods-for-object-categorization)

1. B. Leibe and B. Schiele. [Analyzing Appearance and Contour Based Methods for Object Categorization](https://www.vision.rwth-aachen.de/media/papers/leibe-categorization-cvpr03.pdf). CVPR, 2003.

**[Swedish Leaf data & Download](https://zenodo.org/records/19663514):** [Dataset page](https://isy.gitlab-pages.liu.se/cvl/en/datasets/swedish-leaf/)

1. O. J. O. Söderkvist. [Computer Vision Classification of Leaves from Swedish Trees](https://urn.kb.se/resolve?urn=urn:nbn:se:liu:diva-54366). Master's thesis, Linköping University, 2001.

**[StarLightCurves data & Download](https://www.timeseriesclassification.com/aeon-toolkit/StarLightCurves.zip):** [Dataset page](https://www.timeseriesclassification.com/description.php?Dataset=StarLightCurves)

1. H. A. Dau et al. [The UCR Time Series Archive](https://doi.org/10.1109/JAS.2019.1911747). IEEE/CAA Journal of Automatica Sinica, 2019.
2. U. Rebbapragada, P. Protopapas, C. E. Brodley, and C. Alcock. [Finding Anomalous Periodic Time Series: An Application to Catalogs of Periodic Variable Stars](https://doi.org/10.1007/s10994-008-5093-3). Machine Learning, 2009.

**[PP-MNIST data & Download](https://github.com/cvdfoundation/mnist#download):** MNIST (Y. LeCun, C. Cortes, and C. J. C. Burges) · [PP-MNIST generation code](https://github.com/kmzzhang/periodicnetwork)

[Training images](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) · [Training labels](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz) · [Test images](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) · [Test labels](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz)

1. K. Zhang and J. S. Bloom. [Classification of Periodic Variable Stars with Novel Cyclic-Permutation Invariant Neural Networks](https://academic.oup.com/mnras/article/505/1/515/6262357). Monthly Notices of the Royal Astronomical Society, 2021 (Appendix A).

For installation and instructions to reproduce the experiments, see `REPRODUCE.md`.
