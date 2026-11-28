# pip wheels

`pip install tsnecuda` installs one wheel per platform, built with CUDA 13.0:
`py3-none-manylinux_2_28_x86_64` and `py3-none-win_amd64`. The library is
loaded with ctypes rather than as a Python extension, so one wheel serves every
Python 3 version.

Each wheel links FAISS, OpenBLAS and the CUDA runtime into `libtsnecuda`
statically (CMake option `TSNECUDA_PIP_WHEEL`). cuBLAS, cuFFT and cuSPARSE come
from NVIDIA's pip packages (`nvidia-cublas`, `nvidia-cufft`, `nvidia-cusparse`),
which install them under `site-packages/nvidia/cu13`. On Linux the library's
RPATH points there; on Windows, and on Linux when the NVIDIA packages are in a
different site-packages, `tsnecuda/TSNE.py` finds them before loading the
library.

tsne-cuda's own kernels have SASS for sm_75, sm_80, sm_86, sm_89, sm_90,
sm_100 and sm_120, and PTX for compute_120. A static FAISS brings all of its
GPU code into the wheel, so to stay under PyPI's 100 MB file limit it has SASS
for one GPU per architecture family (sm_75, sm_80, sm_90, sm_100, sm_120; sm_80
code also runs on sm_86 and sm_89 GPUs) plus compute_120 PTX. Both are built
with `nvcc --compress-mode=size`.

## Linux

`Dockerfile` builds an image based on manylinux_2_28 with CUDA 13.0 from NVIDIA's
RHEL 8 repository, a static OpenBLAS and a static GPU FAISS. `build_linux.sh`
builds the wheel in a container from that image, and `auditwheel` bundles
libgomp and tags the wheel manylinux_2_28. From the repository root:

```bash
docker build -t tsnecuda-pip packaging/pip
mkdir -p wheelhouse
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD":/src:ro -v "$PWD/wheelhouse":/out tsnecuda-pip \
    /src/packaging/pip/build_linux.sh
```

Compiling FAISS takes most of the image build. Set `--build-arg JOBS=N` to fit
the machine's memory; each nvcc job can use several GB.

## Windows

`.github/workflows/wheels.yml` builds the Windows wheel on GitHub Actions in a
conda environment with the CUDA 13.0 compiler and libraries and OpenBLAS.
`build_faiss_windows.bat` builds the static FAISS, applying conda-forge's
patches for MSVC from `faiss-patches/` (taken from
[faiss-split-feedstock](https://github.com/conda-forge/faiss-split-feedstock),
BSD-3-Clause). The workflow caches the result. `build_windows.bat` builds the
wheel, and `delvewheel` bundles OpenBLAS and the OpenMP runtime. The workflow
then installs the wheel into a python.org Python and loads the library; the
runners have no GPU.

## Testing

On a machine with an NVIDIA GPU, install the wheel into a clean virtual
environment, without conda, and run the tests:

```bash
python -m venv /tmp/venv
/tmp/venv/bin/pip install wheelhouse/tsnecuda-*.whl pytest scikit-learn
/tmp/venv/bin/python -c "import tsnecuda; tsnecuda.test()"
/tmp/venv/bin/python -m pytest -v --pyargs tsnecuda.test
```
