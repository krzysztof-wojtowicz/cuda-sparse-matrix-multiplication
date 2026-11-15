#pragma once

/*
 * ide_support.cuh
 *
 * Workaround for a false-positive error reported by CLion's code analyzer.
 *
 * Problem:
 *   CLion analyzes CUDA sources with its bundled clangd, independently of nvcc.
 *   In this setup (CLion Remote Development + CUDA 12.x) clangd fails to detect
 *   the CUDA installation properly and falls back to the legacy kernel launch
 *   API. As a result, every kernel launch using the <<<...>>> syntax is marked
 *   with: "Use of undeclared identifier cudaConfigureCall".
 *   The function cudaConfigureCall() was removed from the CUDA runtime API
 *   in CUDA 12, so the analyzer cannot find its declaration.
 *
 * Solution:
 *   Provide a declaration of cudaConfigureCall() visible ONLY to the IDE.
 *   The __JETBRAINS_IDE__ macro is defined exclusively by CLion's code
 *   analyzer and never by nvcc, so this block has no effect on the actual
 *   compilation or on the generated program.
 *
 * Usage:
 *   #include "ide_support.cuh" at the top of every .cu file that launches kernels.
 */

#ifdef __JETBRAINS_IDE__

#include <cuda_runtime.h>

// Legacy launch configuration function expected by clang's CUDA front-end
// when it cannot determine the CUDA SDK version. Declaration only, never
// defined or called by the real program.
extern "C" cudaError_t cudaConfigureCall(dim3 gridDim,
                                         dim3 blockDim,
                                         size_t sharedMem = 0,
                                         cudaStream_t stream = nullptr);

#endif // __JETBRAINS_IDE__