#pragma once

// GPU SpGEMM, C = A * B, one launcher per format.
//   - A and B are on the GPU; C is allocated inside and returned in the same
//     format, indices sorted in each row/column.
//   - a.cols != b.rows -> std::invalid_argument.
//   - Entries summing to exactly 0 are kept (as on the CPU and in cuSPARSE).
//   - timings (optional): stage times are added to its fields. Timing adds
//     synchronization, so pass nullptr when only the total matters.

#include "cuda_utils.cuh"
#include "device_formats.cuh"

/// Per-stage times of one SpGEMM call in ms.
struct SpgemmTimings {
    float conversionMs = 0.0f;  // COO <-> CSR (COO only)
    float upperBoundMs = 0.0f;  // products per row of C
    float scanMs = 0.0f;        // both scans (table offsets, C.rowPtr)
    float allocMs = 0.0f;       // hash tables and C.colIdx / C.vals
    float accumulateMs = 0.0f;  // hash table accumulation
    float sortMs = 0.0f;        // tables -> C, sorted
};

/// CSR: row-wise Gustavson, hash table per row of C.
DeviceCsrMatrix spgemmCsrGpu(const DeviceCsrMatrix &a, const DeviceCsrMatrix &b,
                             SpgemmTimings *timings = nullptr);

/// CSC: the CSR algorithm on C^T = B^T * A^T.
DeviceCscMatrix spgemmCscGpu(const DeviceCscMatrix &a, const DeviceCscMatrix &b,
                             SpgemmTimings *timings = nullptr);

/// COO: convert to CSR, the CSR algorithm, convert back.
DeviceCooMatrix spgemmCooGpu(const DeviceCooMatrix &a, const DeviceCooMatrix &b,
                             SpgemmTimings *timings = nullptr);
