@echo on
:: Copyright (c) 2026 Regents of the University of California
:: Released under the MIT License. https://opensource.org/licenses/MIT
::
:: Build the Windows pip wheel into wheelhouse\, linking the static FAISS from
:: build_faiss_windows.bat (in %FAISS_PREFIX%). Run from the repository root in
:: the same environment as that script.
setlocal
if not defined FAISS_PREFIX set "FAISS_PREFIX=%CD%\faiss-install"

cmake -S . -B build-wheel -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DTSNECUDA_PIP_WHEEL=ON ^
    -DCMAKE_PREFIX_PATH="%FAISS_PREFIX%;%CONDA_PREFIX%\Library"
if errorlevel 1 exit /b 1
cmake --build build-wheel
if errorlevel 1 exit /b 1

pushd build-wheel\python
set "TSNECUDA_PIP_WHEEL=1"
python -m pip wheel . --no-deps --no-build-isolation -w dist
if errorlevel 1 exit /b 1
popd

:: delvewheel copies the DLLs the wheel needs (OpenBLAS, the C++ and OpenMP
:: runtimes) into it. --analyze-existing makes it look at libtsnecuda.dll,
:: which is not a Python extension. The CUDA libraries come from NVIDIA's pip
:: packages, so they stay out.
for %%w in (build-wheel\python\dist\tsnecuda-*.whl) do (
    delvewheel show --analyze-existing --add-path "%CONDA_PREFIX%\Library\bin" ^
        --no-dll "cublas64_13.dll;cublasLt64_13.dll;cufft64_12.dll;cusparse64_12.dll;nvJitLink_130_0.dll" ^
        "%%w"
    delvewheel repair --analyze-existing --add-path "%CONDA_PREFIX%\Library\bin" ^
        --no-dll "cublas64_13.dll;cublasLt64_13.dll;cufft64_12.dll;cusparse64_12.dll;nvJitLink_130_0.dll" ^
        -w wheelhouse "%%w"
    if errorlevel 1 exit /b 1
)
dir wheelhouse
