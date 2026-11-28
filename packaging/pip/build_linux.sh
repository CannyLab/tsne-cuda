#!/bin/bash
# Copyright (c) 2026 Regents of the University of California
# Released under the MIT License. https://opensource.org/licenses/MIT
#
# Build the Linux pip wheel. Runs in a container from packaging/pip/Dockerfile,
# with the source tree at /src (read-only is fine) and the output directory at
# /out:
#
#   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
#       -v "$PWD":/src:ro -v "$PWD/wheelhouse":/out tsnecuda-pip \
#       /src/packaging/pip/build_linux.sh
set -euxo pipefail

BUILD=/tmp/build
cmake -S /src -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DTSNECUDA_PIP_WHEEL=ON \
    -DCMAKE_PREFIX_PATH="/opt/faiss;/opt/openblas" \
    -DBLA_VENDOR=OpenBLAS \
    -DBLA_STATIC=ON
cmake --build "$BUILD" -j"$(nproc)"

# auditwheel copies the libraries the wheel needs from the build image into it
# (libgomp) and tags it manylinux. The CUDA libraries come from NVIDIA's pip
# packages, and libcuda from the driver, so they stay out.
cd "$BUILD/python"
TSNECUDA_PIP_WHEEL=1 python3.12 -m pip wheel . --no-deps --no-build-isolation -w /tmp/dist
auditwheel repair /tmp/dist/tsnecuda-*.whl -w /out \
    --plat manylinux_2_28_x86_64 \
    --exclude libcuda.so.1 \
    --exclude libcublas.so.13 \
    --exclude libcublasLt.so.13 \
    --exclude libcufft.so.12 \
    --exclude libcusparse.so.12
auditwheel show /out/tsnecuda-*.whl
ls -l /out
