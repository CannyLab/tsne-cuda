<!--
 Copyright (c) 2021 Regents of the University of California

 This software is released under the MIT License.
 https://opensource.org/licenses/MIT
-->

# Packaging

- **pip**: `pip install tsnecuda` installs the wheels built from `pip/`, for
  Linux and Windows with CUDA 13. See [pip/README.md](pip/README.md) for how
  they are built and tested.
- **conda**: conda-forge builds the conda packages from
  [tsnecuda-feedstock](https://github.com/conda-forge/tsnecuda-feedstock).
- `conda/` is the recipe for the 3.0 packages on the `cannylab` channel, from
  before the feedstock.
- `pypi_extra_hosts/` holds the pages of the older pip index at
  https://tsnecuda.isx.ai, which lists the 4.1.0 wheels and earlier.
