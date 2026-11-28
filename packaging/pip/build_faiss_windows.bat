@echo on
:: Copyright (c) 2026 Regents of the University of California
:: Released under the MIT License. https://opensource.org/licenses/MIT
::
:: Build GPU FAISS as a static library for the Windows pip wheel, into
:: %FAISS_PREFIX%. Run from the repository root, in a conda environment with
:: the CUDA 13.0 compiler and libraries and OpenBLAS, where MSVC's cl.exe is on
:: PATH (see .github/workflows/wheels.yml). faiss-patches\ holds conda-forge's
:: fixes for building FAISS with MSVC.
setlocal
if not defined FAISS_VERSION set "FAISS_VERSION=1.14.3"
if not defined FAISS_PREFIX set "FAISS_PREFIX=%CD%\faiss-install"
:: The same targets as the Linux wheel's FAISS; see Dockerfile.
set "CUDA_ARCHS=75-real;80-real;90-real;100-real;120-real;120-virtual"

git -c core.autocrlf=false clone --depth 1 --branch "v%FAISS_VERSION%" https://github.com/facebookresearch/faiss.git faiss-src
if errorlevel 1 exit /b 1
for %%p in ("%~dp0faiss-patches\*.patch") do (
    git -C faiss-src apply "%%~fp"
    if errorlevel 1 exit /b 1
)

:: C++20 and the conforming preprocessor, as tsne-cuda uses on Windows: FAISS's
:: headers need C++20 under MSVC, and CUDA 13's CCCL needs /Zc:preprocessor.
:: --compress-mode=size keeps the wheel under PyPI's file size limit.
cmake -S faiss-src -B faiss-src\build -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_INSTALL_PREFIX="%FAISS_PREFIX%" ^
    -DCMAKE_PREFIX_PATH="%CONDA_PREFIX%\Library" ^
    -DBUILD_SHARED_LIBS=OFF ^
    -DBUILD_TESTING=OFF ^
    -DFAISS_ENABLE_GPU=ON ^
    -DFAISS_ENABLE_CUVS=OFF ^
    -DFAISS_ENABLE_PYTHON=OFF ^
    -DFAISS_ENABLE_C_API=OFF ^
    -DFAISS_ENABLE_EXTRAS=OFF ^
    -DFAISS_ENABLE_MKL=OFF ^
    -DFAISS_OPT_LEVEL=generic ^
    -DCMAKE_CUDA_ARCHITECTURES="%CUDA_ARCHS%" ^
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Static ^
    -DCMAKE_CUDA_STANDARD=20 ^
    -DCMAKE_CUDA_FLAGS="-w --compress-mode=size -Xcompiler /Zc:preprocessor -Xcompiler /bigobj"
if errorlevel 1 exit /b 1
cmake --build faiss-src\build --target faiss
if errorlevel 1 exit /b 1
cmake --install faiss-src\build
if errorlevel 1 exit /b 1
