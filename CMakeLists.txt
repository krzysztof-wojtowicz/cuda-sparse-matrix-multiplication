cmake_minimum_required(VERSION 3.22)

# ---------------------------------------------------------------------------
# Target GPU architecture
# Must be set BEFORE project(): project(... CUDA) fills in nvcc's default
# (sm_52) when the variable is undefined, so a check placed after it would
# never fire. A value from the command line always wins, e.g.
#   -DCMAKE_CUDA_ARCHITECTURES=75   (Tesla T4, Turing)
#   -DCMAKE_CUDA_ARCHITECTURES=61   (GTX 1060, Pascal)
# 'native' (auto-detect the installed GPU) exists only since CMake 3.24.
# ---------------------------------------------------------------------------
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
    else()
        message(FATAL_ERROR
                "CMake < 3.24 cannot auto-detect the GPU. "
                "Pass -DCMAKE_CUDA_ARCHITECTURES=<cc>, e.g. 75 for Tesla T4.")
    endif()
endif()

project(SparseMM LANGUAGES CXX CUDA)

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
# Core library: all project code except main(). Compiled once and linked into
# both the application and the tests, so every source file is listed only here.
# Headers are listed too, only so that IDEs show them as part of the project.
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
)

# PUBLIC: anything linking sparse_mm_core also gets the include path and CUDA libraries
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

# ---------------------------------------------------------------------------
# Tests: ./build/sparse_mm_tests [filter]  or  ctest --test-dir build
# Test files are compiled into the executable directly (not into a library):
# the linker would drop them from a static library, because nothing references
# them - they register themselves through static objects (see test_framework.h).
# ---------------------------------------------------------------------------
add_executable(sparse_mm_tests
        tests/test_framework.h
        tests/test_helpers.h
        tests/test_main.cpp
        tests/test_formats.cpp
        tests/test_generators.cpp
        tests/test_cpu_reference.cpp
        tests/test_spmv_gpu.cu
        tests/test_scan.cu
        tests/test_spgemm_gpu.cu
        tests/test_cusparse.cu
)

target_link_libraries(sparse_mm_tests PRIVATE
        sparse_mm_core
)

# One ctest entry per suite (the argument is the runner's name filter),
# so ctest output shows which module is broken
enable_testing()
add_test(NAME formats       COMMAND sparse_mm_tests formats/)
add_test(NAME generators    COMMAND sparse_mm_tests generators/)
add_test(NAME spmv_cpu      COMMAND sparse_mm_tests spmv/)
add_test(NAME spgemm_cpu    COMMAND sparse_mm_tests spgemm/)
add_test(NAME spmv_gpu      COMMAND sparse_mm_tests spmv_gpu/)
add_test(NAME scan          COMMAND sparse_mm_tests scan/)
add_test(NAME spgemm_gpu    COMMAND sparse_mm_tests spgemm_gpu/)
add_test(NAME cusparse      COMMAND sparse_mm_tests cusparse/)
