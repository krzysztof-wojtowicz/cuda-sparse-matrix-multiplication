#pragma once

/*
 * spmv_kernels.cuh
 *
 * GPU SpMV, y = A * x: one host launcher per format / kernel variant.
 * Kernels stay private to spmv_kernels.cu, next to their launch configuration.
 *
 * Contract of every launcher (same as the CPU versions in cpu_reference.h):
 *   - A, x, y are already on the GPU; no host <-> device copies here.
 *   - x.size() == A.cols and y.size() == A.rows, else std::invalid_argument.
 *     y is not allocated here, so allocation never enters the measured time.
 *   - y is fully overwritten; scatter variants (COO, CSC) zero it themselves.
 *   - rows == 0 and nnz == 0 are valid (never launch a 0-block grid).
 *   - The launch is asynchronous; time it with GpuTimer around the call.
 */

#include "cuda_utils.cuh"
#include "device_formats.cuh"

/// CSR scalar: thread per row, one write of y[i], no atomics.
/// Uncoalesced loads, warp waits for its longest row.
void spmvCsrScalarGpu(const DeviceCsrMatrix &a, const DeviceBuffer<float> &x,
                      DeviceBuffer<float> &y);

/// CSR vector: warp per row, coalesced loads, warp shuffle reduction.
/// Good for long rows; wastes lanes on rows much shorter than a warp.
void spmvCsrVectorGpu(const DeviceCsrMatrix &a, const DeviceBuffer<float> &x,
                      DeviceBuffer<float> &y);

/// COO: thread per non-zero, atomicAdd into y[rowIdx[k]].
/// Balanced regardless of row lengths; cost is atomic contention on long rows.
void spmvCooGpu(const DeviceCooMatrix &a, const DeviceBuffer<float> &x,
                DeviceBuffer<float> &y);

/// CSC: thread per column j, atomicAdd of vals[k] * x[j] into y[rowIdx[k]].
void spmvCscGpu(const DeviceCscMatrix &a, const DeviceBuffer<float> &x,
                DeviceBuffer<float> &y);
