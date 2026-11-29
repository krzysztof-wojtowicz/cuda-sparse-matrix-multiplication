cmake_minimum_required(VERSION 3.24)
project(SparseMM LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# Language standards
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Target GPU architecture
# ---------------------------------------------------------------------------
set(CMAKE_CUDA_ARCHITECTURES native)

# Locates the CUDA Toolkit and provides imported targets such as CUDA::cusparse
find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# Main executable
# ---------------------------------------------------------------------------
add_executable(sparse_mm
        src/main.cu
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
)

target_include_directories(sparse_mm PRIVATE
        ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(sparse_mm PRIVATE
        CUDA::cudart
        CUDA::cusparse
)

# ---------------------------------------------------------------------------
# Tests (host-only, no GPU needed): ./build/sparse_mm_tests  or  ctest --test-dir build
# Sources are listed directly (compiled twice) to keep the main target untouched.
# ---------------------------------------------------------------------------
add_executable(sparse_mm_tests
        tests/test_formats.cpp
        src/conversions.cpp
        src/generators.cpp
)

target_include_directories(sparse_mm_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/include
)

enable_testing()
add_test(NAME formats COMMAND sparse_mm_tests)
