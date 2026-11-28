# Copyright (c) 2026 Regents of the University of California
# Released under the MIT License. https://opensource.org/licenses/MIT
#
# Image that builds the Linux pip wheel: manylinux_2_28 with the CUDA 13.0
# compiler and libraries, plus OpenBLAS and GPU FAISS built as static
# libraries, which the wheel links into libtsnecuda.so. The wheel itself is
# built by build_linux.sh, run in a container from this image; see README.md.
ARG MANYLINUX=quay.io/pypa/manylinux_2_28_x86_64:2026.11.07-1
FROM ${MANYLINUX}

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

# setuptools lets build_linux.sh package the wheel without network access.
RUN python3.12 -m pip install --no-cache-dir cmake==3.31.6 ninja==1.11.1.4 \
        setuptools==84.2.1

# nvcc uses several GB per job when compiling FAISS.
ARG JOBS=20

# OpenBLAS for FAISS's CPU code. DYNAMIC_ARCH picks kernels for the CPU at run
# time, NOFORTRAN builds LAPACK from its C translation so nothing needs
# libgfortran, and USE_OPENMP shares FAISS's OpenMP threads.
ARG OPENBLAS_VERSION=0.3.34
RUN curl -fsSL "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VERSION}/OpenBLAS-${OPENBLAS_VERSION}.tar.gz" \
        | tar -xz -C /tmp && \
    OPTS="DYNAMIC_ARCH=1 TARGET=PRESCOTT USE_OPENMP=1 NUM_THREADS=256 NOFORTRAN=1 NO_SHARED=1" && \
    make -C "/tmp/OpenBLAS-${OPENBLAS_VERSION}" -j"${JOBS}" $OPTS libs netlib && \
    make -C "/tmp/OpenBLAS-${OPENBLAS_VERSION}" $OPTS PREFIX=/opt/openblas install && \
    rm -rf "/tmp/OpenBLAS-${OPENBLAS_VERSION}"

# GPU FAISS as a static library with the static CUDA runtime. A static FAISS
# brings all of its GPU code into the wheel, so to stay under PyPI's 100 MB
# file limit it gets SASS for one GPU per architecture family: sm_80 code
# also runs on sm_86 and sm_89 GPUs, and sm_100 and sm_120 code on the other
# Blackwell GPUs. sm_120 PTX covers newer GPUs, and the fatbins use nvcc's
# smallest compression. tsne-cuda's own kernels have SASS for every target.
ARG FAISS_VERSION=1.14.3
ARG FAISS_CUDA_ARCHS="75-real;80-real;90-real;100-real;120-real;120-virtual"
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
        -DCMAKE_CUDA_ARCHITECTURES="${FAISS_CUDA_ARCHS}" \
        -DCMAKE_CUDA_FLAGS="--compress-mode=size" \
        -DCMAKE_CUDA_RUNTIME_LIBRARY=Static && \
    cmake --build /tmp/faiss/build --target faiss -j"${JOBS}" && \
    cmake --install /tmp/faiss/build && \
    rm -rf /tmp/faiss
