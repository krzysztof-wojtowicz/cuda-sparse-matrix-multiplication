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
        include/formats.h
        include/conversions.h
        src/conversions.cpp
        include/generators.h
        src/generators.cpp
)

target_include_directories(sparse_mm PRIVATE
        ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(sparse_mm PRIVATE
        CUDA::cudart
        CUDA::cusparse
)