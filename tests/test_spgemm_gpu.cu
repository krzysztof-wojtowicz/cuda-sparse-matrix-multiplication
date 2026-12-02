// Tests for GPU SpGEMM (spgemm_kernels.cuh): every format vs the CPU reference.
// The structure of C must match EXACTLY (including order within a row/column);
// only values may differ by summation order.

#include "conversions.h"
#include "cpu_reference.h"
#include "device_formats.cuh"
#include "generators.h"
#include "spgemm_kernels.cuh"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

/// Upload -> GPU SpGEMM -> download, in all three formats, each compared with the CPU result.
void checkVsCpu(const CooMatrix &a, const CooMatrix &b) {
    const CooMatrix expected = spgemmCoo(a, b);
    checkMatrix(d2h(spgemmCsrGpu(h2d(coo2csr(a)), h2d(coo2csr(b)))), expected, kGpuTol);
    checkMatrix(d2h(spgemmCscGpu(h2d(coo2csc(a)), h2d(coo2csc(b)))), expected, kGpuTol);
    checkMatrix(d2h(spgemmCooGpu(h2d(a), h2d(b))), expected, kGpuTol);
}

} // namespace

// Small matrices: A*A (accumulation), E*A (non-square, empty row, unsorted products),
// nnz(A) = 0 (empty device arrays, no 0-block grid may be launched).
TEST(spgemm_gpu, small_matrices) {
    checkVsCpu(example4x4(), example4x4());
    checkVsCpu(edgeCaseExample(), example4x4());
    checkVsCpu(CooMatrix(3, 4), example4x4());
}

// Generated matrices; non-square random A, B catch rows/cols mix-ups.
TEST(spgemm_gpu, generated_matrices) {
    checkVsCpu(generateRandomCoo(1501, 1003, 0.01, 1), generateRandomCoo(1003, 1207, 0.01, 2));
    checkVsCpu(generateBandedCoo(5003, 40, 0.5, 3), generateBandedCoo(5003, 25, 0.5, 4));
}
