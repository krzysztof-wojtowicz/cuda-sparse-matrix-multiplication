cmake_minimum_required(VERSION 3.22)

# ---------------------------------------------------------------------------
# GPU architectures, set before project() (otherwise nvcc's default sm_52 is used):
#   61-real  SASS for the GTX 1060 (Pascal)
#   75       SASS + PTX for the Tesla T4 (Turing); the PTX runs on newer GPUs too
# CUDA 13+ dropped sm_61, so 61 is added only if nvcc lists it.
# Override with e.g. -DCMAKE_CUDA_ARCHITECTURES=75.
# ---------------------------------------------------------------------------
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Same nvcc that project() will pick: -DCMAKE_CUDA_COMPILER, $CUDACXX, PATH
    if(CMAKE_CUDA_COMPILER)
        set(SPARSE_MM_NVCC "${CMAKE_CUDA_COMPILER}")
    elseif(DEFINED ENV{CUDACXX})
        set(SPARSE_MM_NVCC "$ENV{CUDACXX}")
    else()
        find_program(SPARSE_MM_NVCC nvcc PATHS /usr/local/cuda/bin)
    endif()

    set(SPARSE_MM_GPU_CODES "")
    if(SPARSE_MM_NVCC)
        execute_process(COMMAND "${SPARSE_MM_NVCC}" --list-gpu-code
                        OUTPUT_VARIABLE SPARSE_MM_GPU_CODES ERROR_QUIET)
    endif()

    # nvcc not found: keep 61 and let project() report the problem
    if(SPARSE_MM_GPU_CODES STREQUAL "" OR SPARSE_MM_GPU_CODES MATCHES "sm_61")
        set(CMAKE_CUDA_ARCHITECTURES "61-real;75")
    else()
        message(STATUS "nvcc does not support sm_61 (CUDA 13+?): building for sm_75 only")
        set(CMAKE_CUDA_ARCHITECTURES "75")
    endif()
endif()

project(SparseMM LANGUAGES CXX CUDA)

# nvcc 12.8+ warns that architectures below sm_75 are deprecated. Pascal is
# still supported by CUDA 12.x and is our development GPU, so the warning is off.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>)

# ---------------------------------------------------------------------------
# Language standards
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Locates the CUDA Toolkit and provides imported targets such as CUDA::cusparse
find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# Core library: all code except main().
# Headers are listed only so that IDEs show them.
# ---------------------------------------------------------------------------
add_library(sparse_mm_core STATIC
        include/ide_support.cuh
        include/cuda_utils.cuh
        include/device_formats.cuh
        include/formats.h
        include/conversions.h
        src/conversions.cpp
        include/generators.h
        src/generators.cpp
        include/cpu_reference.h
        src/cpu_reference.cpp
        include/spmv_kernels.cuh
        src/spmv_kernels.cu
        include/scan.cuh
        src/scan.cu
        include/spgemm_kernels.cuh
        src/spgemm_kernels.cu
        include/cusparse_wrappers.cuh
        src/cusparse_wrappers.cu
        include/benchmark.cuh
        src/benchmark.cu
        include/file_io.h
        src/file_io.cpp
)

# PUBLIC: sparse_mm (linking sparse_mm_core) gets the include path and CUDA libraries too
target_include_directories(sparse_mm_core PUBLIC
        ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(sparse_mm_core PUBLIC
        CUDA::cudart
        CUDA::cusparse
)

# ---------------------------------------------------------------------------
# Main executable
# ---------------------------------------------------------------------------
add_executable(sparse_mm
        src/main.cu
)

target_link_libraries(sparse_mm PRIVATE
        sparse_mm_core
)

