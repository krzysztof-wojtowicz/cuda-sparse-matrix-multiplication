#pragma once

// GPU SpMV, y = A * x: one launcher per kernel variant. Every launcher:
//   - takes A, x, y already on the GPU (no copies, no allocation),
//   - throws std::invalid_argument unless x.size() == A.cols, y.size() == A.rows,
//   - fully overwrites y (COO / CSC zero it themselves),
//   - handles rows == 0 and nnz == 0,
//   - is asynchronous: time it with GpuTimer.

#include "cuda_utils.cuh"
#include "device_formats.cuh"

/// CSR scalar: thread per row, no atomics.
/// Uncoalesced loads; a warp waits for its longest row.
void spmvCsrScalarGpu(const DeviceCsrMatrix &a, const DeviceBuffer<float> &x,
                      DeviceBuffer<float> &y);

/// CSR vector: warp per row, coalesced loads, shuffle reduction.
/// Good for long rows; wastes lanes on short ones.
void spmvCsrVectorGpu(const DeviceCsrMatrix &a, const DeviceBuffer<float> &x,
                      DeviceBuffer<float> &y);

/// COO: thread per non-zero, atomicAdd into y.
/// Balanced work; atomic contention on long rows.
void spmvCooGpu(const DeviceCooMatrix &a, const DeviceBuffer<float> &x,
                DeviceBuffer<float> &y);

/// CSC: thread per column, atomicAdd into y.
/// Weaknesses of CSR scalar plus atomic contention on shared rows.
void spmvCscGpu(const DeviceCscMatrix &a, const DeviceBuffer<float> &x,
                DeviceBuffer<float> &y);
