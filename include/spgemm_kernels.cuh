#pragma once

// GPU SpGEMM, C = A * B: one launcher per format. Every launcher:
//   - takes A, B on the GPU, allocates and returns C in the same format, sorted,
//   - throws std::invalid_argument if a.cols != b.rows,
//   - keeps entries summing to exactly 0 (like the CPU version and cuSPARSE),
//   - adds stage times to *timings if given (adds syncs: pass nullptr for total time).

#include "cuda_utils.cuh"
#include "device_formats.cuh"

/// Stage times in ms, accumulated (+=).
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

/// COO: via CSR (convert, multiply, convert back).
DeviceCooMatrix spgemmCooGpu(const DeviceCooMatrix &a, const DeviceCooMatrix &b,
                             SpgemmTimings *timings = nullptr);
