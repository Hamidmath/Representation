We introduce a fast, rotation-invariant vector representation for 2D shapes and periodic signals that incorporates moment information of all orders at the chosen discretization. Under the stated conditions, the underlying discretized signal can be recovered up to the representation's inherent invariances. The resulting vectors can be used directly with standard downstream models for classification, clustering, and similarity search.

We compare our representations at multiple resolutions with [max-filter banks](https://doi.org/10.1007/s10208-024-09656-9) (the only randomized descriptor in our comparison), [the full bispectrum](https://doi.org/10.1007/s10851-012-0330-6), [Zahn–Roskies Fourier amplitudes](https://doi.org/10.1109/TC.1972.5008949) in two variants, [Zernike moments](https://doi.org/10.1364/JOSA.70.000920), and published [neural classifier results](https://doi.org/10.1007/s10851-026-01322-9).

**SQUID data:**

[SQUID dataset](https://www.cs.auckland.ac.nz/courses/compsci708s1c/lectures/Glect-html/demoCSS.html)

1. F. Mokhtarian and M. Bober. [Curvature Scale Space Representation: Theory, Applications, and MPEG-7 Standardization](https://doi.org/10.1007/978-94-017-0343-7). Springer, 2013.
2. K. Nasreddine and A. Benzinou. [Shape-Based Fish Recognition Via Shape Space](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2015/papers/1570104943.pdf). EUSIPCO, pp. 145–149, 2015.

**ETH-80 data:**

[ETH-80 dataset](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/object-recognition-and-scene-understanding/analyzing-appearance-and-contour-based-methods-for-object-categorization) · [Original download](https://datasets.d2.mpi-inf.mpg.de/eth80/eth80-contours.tgz)

1. B. Leibe and B. Schiele. [Analyzing Appearance and Contour Based Methods for Object Categorization](https://www.vision.rwth-aachen.de/media/papers/leibe-categorization-cvpr03.pdf). CVPR, 2003.

**Swedish Leaf data:**

[Swedish Leaf dataset](https://isy.gitlab-pages.liu.se/cvl/en/datasets/swedish-leaf/) · [Download archive](https://zenodo.org/records/19663514)

1. O. J. O. Söderkvist. [Computer Vision Classification of Leaves from Swedish Trees](https://urn.kb.se/resolve?urn=urn:nbn:se:liu:diva-54366). Master's thesis, Linköping University, 2001.

**StarLightCurves data:**

[StarLightCurves dataset](https://www.timeseriesclassification.com/description.php?Dataset=StarLightCurves) · [Download archive](https://www.timeseriesclassification.com/aeon-toolkit/StarLightCurves.zip)

1. H. A. Dau et al. [The UCR Time Series Archive](https://doi.org/10.1109/JAS.2019.1911747). IEEE/CAA Journal of Automatica Sinica, 2019.
2. U. Rebbapragada, P. Protopapas, C. E. Brodley, and C. Alcock. [Finding Anomalous Periodic Time Series: An Application to Catalogs of Periodic Variable Stars](https://doi.org/10.1007/s10994-008-5093-3). Machine Learning, 2009.

**PP-MNIST data:**

[MNIST dataset (Y. LeCun, C. Cortes, and C. J. C. Burges)](https://github.com/cvdfoundation/mnist#download) · [PP-MNIST generation code](https://github.com/kmzzhang/periodicnetwork)

[Training images](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) · [Training labels](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz) · [Test images](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) · [Test labels](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz)

1. K. Zhang and J. S. Bloom. [Classification of Periodic Variable Stars with Novel Cyclic-Permutation Invariant Neural Networks](https://academic.oup.com/mnras/article/505/1/515/6262357). Monthly Notices of the Royal Astronomical Society, 2021 (Appendix A).

**Neural classifier comparison:**

1. X. Liu, J.-M. Morel, and R. Y. He. [BézierFormer: Affine-Invariant Shape Classification via Control Point Attention](https://doi.org/10.1007/s10851-026-01322-9). Journal of Mathematical Imaging and Vision, 68(4), Article 35, 2026.

For installation and instructions to reproduce the experiments, see `REPRODUCE.md`.
