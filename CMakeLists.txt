cmake_minimum_required (VERSION 3.20)
project(tsnecuda)
set (CMAKE_PROJECT_VERSION 4)
set (CMAKE_PROJECT_VERSION_MAJOR 4)
set (CMAKE_PROJECT_VERSION_MINOR 2)
set (CMAKE_PROJECT_VERSION_PATCH 0)
set (CMAKE_PROJECT_VERSION_PATH 0)
set (CMAKE_SKIP_RULE_DEPENDENCY TRUE)
set (CMAKE_EXPORT_COMPILE_COMMANDS 1)
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake/Modules)

# Options
#-------------------------------------------------------------------------------
option(BUILD_PYTHON "Build python if ON" ON)
option(USE_HIP "Build for AMD GPUs with HIP (ROCm) instead of CUDA" OFF)
option(BUILD_TESTS "Build the GPU unit tests (uses GoogleTest)" OFF)
option(TSNECUDA_PIP_WHEEL "Link for the pip wheel: static FAISS, BLAS and CUDA runtime, CUDA 13 libraries from NVIDIA's pip packages" OFF)
#-------------------------------------------------------------------------------

if(USE_HIP)
    enable_language(HIP)
else()
    # enable_language(CUDA) fills CMAKE_CUDA_ARCHITECTURES with nvcc's default
    # (sm_52 on CUDA 12) when nobody set it, which would hide the per-toolkit
    # list below. Note whether the user or packager chose architectures, and if
    # not, store OFF so this configure and later ones use the list.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
        set(TSNECUDA_DEFAULT_CUDA_ARCHS ON)
    endif()
    enable_language(CUDA)
    if(TSNECUDA_DEFAULT_CUDA_ARCHS)
        set(CMAKE_CUDA_ARCHITECTURES OFF CACHE STRING
            "CUDA architectures (OFF: tsnecuda's list for the detected toolkit)" FORCE)
    endif()
endif()

# Build Number Generation
#-------------------------------------------------------------------------------
SET(BUILD_NUMBER 0)
SET(VERSION_STRING "${CMAKE_PROJECT_VERSION_MAJOR}.${CMAKE_PROJECT_VERSION_MINOR}.${CMAKE_PROJECT_VERSION_PATCH}")
ADD_DEFINITIONS(-DBUILD_NUMBER=${BUILD_NUMBER})
ADD_DEFINITIONS(-DVERSION_STRING=${VERSION_STRING})
# src/exe/main.cu cannot inserting a three-part number (e.g. 3.0.0) in one go without throwing up
ADD_DEFINITIONS(-DVERSION_MAJOR=${CMAKE_PROJECT_VERSION_MAJOR})
ADD_DEFINITIONS(-DVERSION_MINOR=${CMAKE_PROJECT_VERSION_MINOR})
ADD_DEFINITIONS(-DVERSION_PATCH=${CMAKE_PROJECT_VERSION_PATCH})
#-------------------------------------------------------------------------------


# CXX Configuration
#-------------------------------------------------------------------------------
set(OPT_FLAGS
    -std=c++17
    -Wno-sign-compare
    -O3
    -Wall
    -Wextra
    -DFINTEGER=int
)
# Windows has no -fPIC, and the sources do not use OpenMP.
if(NOT WIN32)
    list(APPEND OPT_FLAGS -fopenmp -fPIC)
endif()
# x86-only tuning flags; omitted on aarch64 (e.g. Grace/GB200) and other ISAs.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i[3-6]86)$")
    list(APPEND OPT_FLAGS -m64 -mpopcnt -msse4)
endif()
# These are GNU-driver flags; clang-cl (MSVC) rejects them, and the library
# sources are HIP, which does not use CMAKE_CXX_FLAGS.
if(NOT MSVC)
    string(REPLACE ";" " " CXX_FLAGS_STR "${CMAKE_CXX_FLAGS} ${OPT_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CXX_FLAGS_STR}")
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)

#-------------------------------------------------------------------------------

# CUDA Configuration
#-------------------------------------------------------------------------------
if(USE_HIP)
    if(NOT DEFINED CMAKE_HIP_STANDARD)
        set(CMAKE_HIP_STANDARD 17)
        set(CMAKE_HIP_STANDARD_REQUIRED ON)
    endif()
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    find_package(hipfft REQUIRED)
    find_package(hipsparse REQUIRED)
    find_package(rocthrust REQUIRED)
else()
find_package(CUDAToolkit REQUIRED)
if(NOT DEFINED CMAKE_CUDA_STANDARD)
    # Recent FAISS headers (faiss/impl/Panorama.h) use C++20 lambda template
    # parameters. nvcc accepts them in C++17 mode as a GNU extension, but not
    # when it emulates MSVC, so Windows builds need C++20.
    if(WIN32)
        set(CMAKE_CUDA_STANDARD 20)
    else()
        set(CMAKE_CUDA_STANDARD 17)
    endif()
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# Architecture selection
# -----------------------------------------------------------------------------
# The kernels use no architecture-specific intrinsics (no warp shuffle/vote,
# no cooperative groups, no tensor-core / wgmma), so a plain `sm_XX` cubin per
# target produces optimal SASS, and a single trailing PTX entry provides JIT
# forward-compatibility for GPUs newer than the toolkit. The `sm_XXa`
# accelerated variants are therefore intentionally omitted.
#
# If a packager or user supplies CMAKE_CUDA_ARCHITECTURES (conda-forge passes it
# through CMAKE_ARGS), honor it and let CMake emit the -gencode flags; we only
# add the non-arch optimization flags. Otherwise pick an optimal ladder for the
# detected toolkit, covering current datacenter GPUs:
#   A100 = sm_80, H100/H200 = sm_90, B200 = sm_100, GB202/RTX50 = sm_120.
if(DEFINED CMAKE_CUDA_ARCHITECTURES
   AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL ""
   AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "OFF")
    message(STATUS "tsnecuda: honoring CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
    set(CUDA_ARCH "")
else()
    # Disable CMake's own arch handling so it does not add conflicting -gencode.
    set(CMAKE_CUDA_ARCHITECTURES OFF)
    if(CUDAToolkit_VERSION_MAJOR EQUAL "13")
        # CUDA 13 removed Maxwell/Pascal/Volta; minimum supported arch is Turing.
        set(CUDA_ARCH
            -gencode=arch=compute_75,code=sm_75
            -gencode=arch=compute_80,code=sm_80
            -gencode=arch=compute_86,code=sm_86
            -gencode=arch=compute_89,code=sm_89
            -gencode=arch=compute_90,code=sm_90
            -gencode=arch=compute_100,code=sm_100
            -gencode=arch=compute_120,code=sm_120
            -gencode=arch=compute_120,code=compute_120
        )
    elseif(CUDAToolkit_VERSION_MAJOR EQUAL "12")
        set(CUDA_ARCH
            -gencode=arch=compute_70,code=sm_70
            -gencode=arch=compute_75,code=sm_75
            -gencode=arch=compute_80,code=sm_80
            -gencode=arch=compute_86,code=sm_86
            -gencode=arch=compute_89,code=sm_89
            -gencode=arch=compute_90,code=sm_90
        )
        # Blackwell (sm_100 / sm_120) requires CUDA >= 12.8. On Windows, CUDA
        # 12's CCCL headers don't compile for it in C++20 (inline asm passes a
        # 32-bit long to a 64-bit operand), so Blackwell runs the sm_90 PTX there.
        if(CUDAToolkit_VERSION_MINOR GREATER_EQUAL "8" AND NOT WIN32)
            list(APPEND CUDA_ARCH
                -gencode=arch=compute_100,code=sm_100
                -gencode=arch=compute_120,code=sm_120
                -gencode=arch=compute_120,code=compute_120
            )
        else()
            list(APPEND CUDA_ARCH -gencode=arch=compute_90,code=compute_90)
        endif()
    elseif(CUDAToolkit_VERSION_MAJOR EQUAL "11")
        set(CUDA_ARCH
            -gencode=arch=compute_52,code=sm_52
            -gencode=arch=compute_60,code=sm_60
            -gencode=arch=compute_61,code=sm_61
            -gencode=arch=compute_70,code=sm_70
            -gencode=arch=compute_75,code=sm_75
            -gencode=arch=compute_80,code=sm_80
        )
        # sm_86 available on CUDA >= 11.1; sm_90 only on 11.8+.
        if(CUDAToolkit_VERSION_MINOR GREATER_EQUAL "1")
            list(APPEND CUDA_ARCH -gencode=arch=compute_86,code=sm_86)
        endif()
        list(APPEND CUDA_ARCH -gencode=arch=compute_80,code=compute_80)
    else()
        # Unknown/older toolkit: safe modern default with PTX fallback.
        set(CUDA_ARCH
            -gencode=arch=compute_70,code=sm_70
            -gencode=arch=compute_75,code=sm_75
            -gencode=arch=compute_80,code=sm_80
            -gencode=arch=compute_80,code=compute_80
        )
    endif()
endif()


if(WIN32)
    # On Windows nvcc's host compiler is MSVC (cl.exe), which takes none of the
    # GNU options below, and no shell strips the quotes around them. /bigobj
    # lifts MSVC's section limit, which Thrust-heavy objects can exceed.
    # CCCL (CUDA 13) refuses to build with MSVC's traditional preprocessor.
    set(CUDA_OPTS
        -O3
        -Xptxas -dlcm=cg
        -Xcompiler /bigobj
        -Xcompiler /Zc:preprocessor
    )
else()
    set(CUDA_OPTS
        -O3
        -Xptxas '-dlcm=cg'
        -Xcompiler '-O3'
        -Xcompiler '-fPIC'
        -Xcompiler '-fopenmp'
        -Xlinker 'muldefs'
    )
    # x86-only host tuning flags for nvcc's host compiler; omitted on other ISAs.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i[3-6]86)$")
        list(APPEND CUDA_OPTS -Xcompiler '-msse4' -Xcompiler '-m64' -Xcompiler '-mpopcnt')
    endif()
endif()
if(TSNECUDA_PIP_WHEEL)
    # The wheel has to fit PyPI's file size limit.
    list(APPEND CUDA_OPTS --compress-mode=size)
endif()
string (REPLACE ";" " " NVCC_FLAGS_STR "${CUDA_ARCH} ${CUDA_OPTS}")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${NVCC_FLAGS_STR}")
# list(APPEND CUDA_NVCC_FLAGS "--compiler-options -fPIC")
endif()
#-------------------------------------------------------------------------------

# OpenMP configuration
#-------------------------------------------------------------------------------
if(NOT WIN32)
    find_package(OpenMP REQUIRED)
endif()
#-------------------------------------------------------------------------------

# Interactive-visualization (ZMQ) support is intentionally disabled: the ZMQ
# publisher path in fit_tsne is compiled out via -DNO_ZMQ, dropping the zeromq /
# cppzmq build and runtime dependency for a leaner, more portable package.
#-------------------------------------------------------------------------------
ADD_DEFINITIONS(-DNO_ZMQ)
#-------------------------------------------------------------------------------

# FAISS Configuration
#-------------------------------------------------------------------------------
find_package(FAISS REQUIRED)
if(NOT ${GPU_FAISS_FOUND})
    message("-- GPU FAISS not installed. Please install FAISS for GPU.")
endif()
include_directories(${FAISS_INCLUDE_DIR})

# Project Setup
#-------------------------------------------------------------------------------
include_directories(
    src/
    src/include
    ${CUDA_INCLUDE_DIRS}
    third_party/
)
link_directories(
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
)

set(SOURCES
    # Utils
    src/util/data_utils.cu
    src/util/debug_utils.cu
    src/util/cuda_utils.cu
    src/util/thrust_utils.cu
    src/util/distance_utils.cu
    src/util/math_utils.cu
    src/util/matrix_broadcast_utils.cu
    src/util/random_utils.cu
    src/util/reduce_utils.cu

    # Kernels
    src/kernels/apply_forces.cu
    src/kernels/attr_forces.cu
    src/kernels/rep_forces.cu
    src/kernels/perplexity_search.cu
    src/kernels/nbodyfft.cu
    src/kernels/kl_divergence.cu

    # Method files
    src/ext/pymodule_ext.cu
    src/fit_tsne.cu
)
set(PYTHON_SOURCES
        src/python/CHANGES.txt
        src/python/LICENSE.txt
        src/python/MANIFEST.in
        src/python/MANIFEST
        src/python/README.txt
        src/python/setup.py
        src/python/tsnecuda/__init__.py
        src/python/tsnecuda/TSNE.py
        src/python/tsnecuda/test/__init__.py
        src/python/tsnecuda/test/test_tsne.py
        src/python/docs/FAQ.txt
    )

if(USE_HIP)
    set_source_files_properties(${SOURCES} PROPERTIES LANGUAGE HIP)
endif()

add_library(tsnecuda SHARED ${SOURCES})
# set_property(TARGET tsnecuda PROPERTY POSITION_INDEPENDENT_CODE TRUE)
if(WIN32)
    # The Python wrapper loads the library as libtsnecuda on every platform.
    set_target_properties(tsnecuda PROPERTIES PREFIX "lib")
endif()
if(USE_HIP)
    # hip_compat/ provides the CUDA headers the sources include, mapped to HIP.
    target_include_directories(tsnecuda BEFORE PRIVATE ${PROJECT_SOURCE_DIR}/hip_compat)
    # clang rejects the 'register' storage class in C++17; nvcc ignores it.
    target_compile_options(tsnecuda PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-Wno-register>)
    target_link_libraries(tsnecuda PRIVATE
        hip::host
        roc::hipblas
        hip::hipfft
        roc::hipsparse
        roc::rocthrust
        ${FAISS_LIBRARIES}
    )
    if(NOT WIN32)
        target_link_libraries(tsnecuda PRIVATE
            OpenMP::OpenMP_CXX
            pthread
            -Wl,--allow-multiple-definition
        )
    endif()
elseif(TSNECUDA_PIP_WHEEL)
    # The pip wheel carries everything except cuBLAS, cuFFT and cuSPARSE, which
    # come from NVIDIA's pip packages. CUDA code links the static CUDA runtime
    # by default (CMAKE_CUDA_RUNTIME_LIBRARY), and FAISS is a static library,
    # so its BLAS and LAPACK are linked here too.
    if(NOT CUDAToolkit_VERSION_MAJOR EQUAL "13")
        message(FATAL_ERROR "TSNECUDA_PIP_WHEEL needs CUDA 13, found ${CUDAToolkit_VERSION}")
    endif()
    if(NOT WIN32)
        # FindBLAS checks a static BLAS by linking a C program with it and
        # OpenMP, but a static OpenBLAS also needs libm.
        set(CMAKE_REQUIRED_LINK_OPTIONS -lm)
    endif()
    find_package(LAPACK REQUIRED)
    unset(CMAKE_REQUIRED_LINK_OPTIONS)
    target_link_libraries(tsnecuda PRIVATE
        ${FAISS_LIBRARIES}
        ${LAPACK_LIBRARIES}
        ${BLAS_LIBRARIES}
        CUDA::cublas
        CUDA::cufft
        CUDA::cusparse
    )
    if(NOT WIN32)
        target_link_libraries(tsnecuda PRIVATE
            OpenMP::OpenMP_CXX
            pthread
            -Wl,--allow-multiple-definition
            # Export only the Python entry point, so the FAISS, OpenBLAS and
            # CUDA runtime code inside can't clash with other copies loaded
            # in the same process.
            -Wl,--exclude-libs,ALL
            -Wl,--version-script=${PROJECT_SOURCE_DIR}/packaging/pip/libtsnecuda.version
        )
        set_property(TARGET tsnecuda APPEND PROPERTY
            LINK_DEPENDS ${PROJECT_SOURCE_DIR}/packaging/pip/libtsnecuda.version)
        # NVIDIA's pip packages install the CUDA 13 libraries in
        # site-packages/nvidia/cu13/lib, next to the tsnecuda package.
        set_target_properties(tsnecuda PROPERTIES
            BUILD_WITH_INSTALL_RPATH ON
            INSTALL_RPATH "$ORIGIN/../nvidia/cu13/lib"
        )
    endif()
else()
    target_link_libraries(tsnecuda PRIVATE
        CUDA::cudart
        CUDA::cublas
        # CUDA::cublasLt
        CUDA::cufft
        CUDA::cufftw
        CUDA::cusparse
    )
    if(NOT WIN32)
        target_link_libraries(tsnecuda PRIVATE
            OpenMP::OpenMP_CXX
            pthread
            -Wl,--allow-multiple-definition
        )
    endif()
    target_link_libraries(tsnecuda PRIVATE ${FAISS_LIBRARIES})
endif()

# No CPU BLAS/LAPACK is linked: the library's only GEMM is GPU cuBLAS
# (cublasSgemm), and FAISS carries its own BLAS transitively. Dropping the
# find_package(BLAS/LAPACK/MKL) removes a vestigial dependency and, on the
# conda-forge side, the libblas/liblapack pin (incl. the *netlib pin) entirely.
#-------------------------------------------------------------------------------

#-------------------------------------------------------------------------------
# The standalone C++ CLI (src/exe/main.cu, which pulls in the cxxopts submodule)
# is intentionally not built: the Python module is the supported entry point.
#-------------------------------------------------------------------------------

#-------------------------------------------------------------------------------
# GPU unit tests
#-------------------------------------------------------------------------------
if(BUILD_TESTS)
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        FetchContent_Declare(googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()
    enable_testing()

    # The tests call library internals, so compile them in rather than linking
    # the shared library, which exports only the Python entry point on Windows.
    set(TEST_SOURCES
        src/test/test.cu
        src/util/cuda_utils.cu
        src/util/reduce_utils.cu
    )
    add_executable(tsnecuda_test ${TEST_SOURCES})
    if(USE_HIP)
        set_source_files_properties(src/test/test.cu PROPERTIES LANGUAGE HIP)
        target_include_directories(tsnecuda_test BEFORE PRIVATE ${PROJECT_SOURCE_DIR}/hip_compat)
        target_compile_options(tsnecuda_test PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-Wno-register>)
        target_link_libraries(tsnecuda_test PRIVATE
            hip::host roc::hipblas hip::hipfft roc::hipsparse roc::rocthrust)
    else()
        target_link_libraries(tsnecuda_test PRIVATE
            CUDA::cudart CUDA::cublas CUDA::cufft CUDA::cusparse)
    endif()
    target_link_libraries(tsnecuda_test PRIVATE GTest::gtest_main)
    add_test(NAME tsnecuda_test COMMAND tsnecuda_test)
endif()

#-------------------------------------------------------------------------------
# Python library copy and build
#-------------------------------------------------------------------------------
if(BUILD_PYTHON)
    # The package loads the library with ctypes, so the build needs neither
    # a Python interpreter nor its headers.
    add_custom_target(python_source_files ALL SOURCES ${PYTHON_SOURCES})
    add_dependencies(python_source_files tsnecuda)
    add_custom_command(TARGET python_source_files POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_directory
                        ${CMAKE_SOURCE_DIR}/src/python $<TARGET_FILE_DIR:tsnecuda>/python
                    )
    add_custom_command(TARGET python_source_files POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:tsnecuda> $<TARGET_FILE_DIR:tsnecuda>/python/tsnecuda)
    add_custom_target(write_version_string_to_python ALL SOURCES ${PYTHON_SOURCES})

    # Write the version string
    add_dependencies(write_version_string_to_python python_source_files)
    add_custom_command(TARGET write_version_string_to_python POST_BUILD
        COMMAND ${CMAKE_COMMAND} -DVERSION_MAJOR=${CMAKE_PROJECT_VERSION_MAJOR} -DVERSION_MINOR=${CMAKE_PROJECT_VERSION_MINOR} -DVERSION_PATCH=${CMAKE_PROJECT_VERSION_PATCH} -DBUILD_NUMBER=${BUILD_NUMBER} -P
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/write_python_version_string.cmake)
else()
    message("-- Not building python libraries. To build python libraries use -DBUILD_PYTHON=ON")
endif()
