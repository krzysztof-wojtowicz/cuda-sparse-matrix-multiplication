#pragma once

// Workaround for a false error in CLion: its clangd does not detect the CUDA 12
// installation and expects the legacy cudaConfigureCall() (removed in CUDA 12)
// for every <<<...>>> launch. The declaration below is seen only by CLion
// (__JETBRAINS_IDE__ is never defined by nvcc), so it does not affect the build.

#ifdef __JETBRAINS_IDE__

#include <cuda_runtime.h>

// Declaration only: never defined or called.
extern "C" cudaError_t cudaConfigureCall(dim3 gridDim,
                                         dim3 blockDim,
                                         size_t sharedMem = 0,
                                         cudaStream_t stream = nullptr);

#endif // __JETBRAINS_IDE__