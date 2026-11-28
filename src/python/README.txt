===========
tsnecuda
===========

tsnecuda provides an optimized CUDA implementation of the T-SNE algorithm by L Van der Maaten. tsnecuda is able to compute the T-SNE of large numbers of points up to 1200 times faster than other leading libraries, and provides simple python bindings with a SKLearn style interface::

    #!/usr/bin/env python

    from tsnecuda import TSNE
    embeddedX = TSNE(n_components=2).fit_transform(X)

Installation
------------

::

    pip install tsnecuda

The wheels are for Linux (x86_64, glibc 2.28 or newer) and Windows (x86_64), and work with any Python 3. They need an NVIDIA GPU from the Turing generation (RTX 20 series, T4) or newer and an NVIDIA driver from release 580 or newer. FAISS is built in, and pip installs the CUDA libraries from NVIDIA's packages, so nothing else needs to be installed.

tsnecuda is also on conda-forge, for CUDA 12.9 and 13: ``conda install -c conda-forge tsnecuda``.

For more information, check out the repository at https://github.com/CannyLab/tsne-cuda.
