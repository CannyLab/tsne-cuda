# Copyright (c) 2026 Regents of the University of California
# Released under the MIT License. https://opensource.org/licenses/MIT
#
# Image that builds the Linux pip wheel: manylinux_2_28 with the CUDA 13.0
# compiler and libraries, plus OpenBLAS and GPU FAISS built as static
# libraries, which the wheel links into libtsnecuda.so. The wheel itself is
# built by build_linux.sh, run in a container from this image:
#
#   docker build -t tsnecuda-pip packaging/pip
#   docker run --rm -v "$PWD":/src -v "$PWD/wheelhouse":/out tsnecuda-pip \
#       /src/packaging/pip/build_linux.sh
ARG MANYLINUX=quay.io/pypa/manylinux_2_28_x86_64:2026.11.07-1
FROM ${MANYLINUX}

ARG OPENBLAS_VERSION=0.3.34
ARG FAISS_VERSION=1.14.3
# The same targets as tsne-cuda's own kernels for CUDA 13: SASS for Turing to
# Blackwell, and sm_120 PTX that newer GPUs compile on first use.
ARG CUDA_ARCHS="75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual"
# nvcc uses several GB per job when compiling FAISS for eight targets.
ARG JOBS=20

# CUDA 13.0 from NVIDIA's RHEL 8 repository: only the compiler and the
# libraries tsne-cuda and FAISS use (FAISS needs cuRAND's headers only).
RUN dnf config-manager --add-repo \
        https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo && \
    dnf install -y cuda-nvcc-13-0 cuda-cudart-devel-13-0 cuda-cccl-13-0 \
        cuda-profiler-api-13-0 libcublas-devel-13-0 libcufft-devel-13-0 \
        libcurand-devel-13-0 libcusparse-devel-13-0 && \
    dnf clean all
ENV PATH=/usr/local/cuda-13.0/bin:/opt/python/cp312-cp312/bin:${PATH} \
    CUDA_HOME=/usr/local/cuda-13.0

RUN python3.12 -m pip install --no-cache-dir cmake==3.31.6 ninja==1.11.1.4

# OpenBLAS for FAISS's CPU code. DYNAMIC_ARCH picks kernels for the CPU at run
# time, NOFORTRAN builds LAPACK from its C translation so nothing needs
# libgfortran, and USE_OPENMP shares FAISS's OpenMP threads.
RUN curl -fsSL "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VERSION}/OpenBLAS-${OPENBLAS_VERSION}.tar.gz" \
        | tar -xz -C /tmp && \
    OPTS="DYNAMIC_ARCH=1 TARGET=PRESCOTT USE_OPENMP=1 NUM_THREADS=256 NOFORTRAN=1 NO_SHARED=1" && \
    make -C "/tmp/OpenBLAS-${OPENBLAS_VERSION}" -j"${JOBS}" $OPTS libs netlib && \
    make -C "/tmp/OpenBLAS-${OPENBLAS_VERSION}" $OPTS PREFIX=/opt/openblas install && \
    rm -rf "/tmp/OpenBLAS-${OPENBLAS_VERSION}"

# GPU FAISS as a static library with the static CUDA runtime.
RUN git clone --depth 1 --branch "v${FAISS_VERSION}" \
        https://github.com/facebookresearch/faiss.git /tmp/faiss && \
    cmake -S /tmp/faiss -B /tmp/faiss/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/faiss \
        -DCMAKE_PREFIX_PATH=/opt/openblas \
        -DBUILD_SHARED_LIBS=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DBUILD_TESTING=OFF \
        -DFAISS_ENABLE_GPU=ON \
        -DFAISS_ENABLE_CUVS=OFF \
        -DFAISS_ENABLE_PYTHON=OFF \
        -DFAISS_ENABLE_C_API=OFF \
        -DFAISS_ENABLE_EXTRAS=OFF \
        -DFAISS_OPT_LEVEL=generic \
        -DBLA_VENDOR=OpenBLAS \
        -DBLA_STATIC=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DCMAKE_CUDA_RUNTIME_LIBRARY=Static && \
    cmake --build /tmp/faiss/build --target faiss -j"${JOBS}" && \
    cmake --install /tmp/faiss/build && \
    rm -rf /tmp/faiss
