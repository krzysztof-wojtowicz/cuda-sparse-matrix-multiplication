// Correctness tests for GPU SpMV (spmv_kernels.cuh): every variant vs the CPU reference.
//
// The CPU versions are already tested against hand-computed results (test_cpu_reference.cpp), so here they serve as the expected values.

#include <cstdint>
#include <vector>

#include "conversions.h"
#include "cpu_reference.h"
#include "device_formats.cuh"
#include "formats.h"
#include "generators.h"
#include "spmv_kernels.cuh"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

// GPU vs CPU float results differ only by summation order (atomics, warp
// reduction), relative error stays far below this; an indexing bug gives O(1).
constexpr float kGpuTol = 1e-4f;

// Value written into y before every run: the launcher must overwrite it completely,
// so a missing zeroing (COO/CSC) or an unwritten row (CSR) shows up as a failure.
constexpr float kStaleValue = 99.0f;

/// Uploads x, fills y on the device with kStaleValue, runs `launch(dA, dX, dY)`
/// and returns y copied back to the host.
template <typename DeviceMatrix, typename Launcher>
std::vector<float> runOnGpu(const DeviceMatrix &dA, const std::vector<float> &x,
                            Launcher launch) {
    DeviceBuffer<float> dX;
    dX.copyFromHost(x);
    DeviceBuffer<float> dY;
    dY.copyFromHost(std::vector<float>(dA.rows, kStaleValue));

    launch(dA, dX, dY);
    CUDA_CHECK(cudaDeviceSynchronize());  // surfaces errors raised during kernel execution

    std::vector<float> y;
    dY.copyToHost(y);
    return y;
}

/// Runs every GPU variant on the same matrix (given as COO, converted here)
/// and checks each result against expected.
void checkAllGpuVariants(const CooMatrix &coo, const std::vector<float> &x,
                         const std::vector<float> &expected, const float tol) {
    const DeviceCooMatrix dCoo = h2d(coo);
    const DeviceCsrMatrix dCsr = h2d(coo2csr(coo));
    const DeviceCscMatrix dCsc = h2d(coo2csc(coo));

    CHECK_VEC_NEAR(runOnGpu(dCsr, x, spmvCsrScalarGpu), expected, tol);
    CHECK_VEC_NEAR(runOnGpu(dCsr, x, spmvCsrVectorGpu), expected, tol);
    CHECK_VEC_NEAR(runOnGpu(dCoo, x, spmvCooGpu), expected, tol);
    CHECK_VEC_NEAR(runOnGpu(dCsc, x, spmvCscGpu), expected, tol);
}

/// Expected result for generated matrices: the (already verified) CPU CSR version.
std::vector<float> cpuExpected(const CooMatrix &coo, const std::vector<float> &x) {
    std::vector<float> y;
    spmvCsr(coo2csr(coo), x, y);
    return y;
}

} // namespace

// Same example as the CPU tests, x = (1, 2, 3, 4) -> y = (9, 16, 9, 20).
// Small integers are exact in float in any summation order -> tolerance 0.
TEST(spmv_gpu, example_4x4) {
    checkAllGpuVariants(make4x4Example(), {1, 2, 3, 4}, {9, 16, 9, 20}, 0.0f);
}

// Empty row must give exactly 0 (also catches missing zeroing in COO/CSC,
// since y starts as kStaleValue); empty column must not break CSC.
TEST(spmv_gpu, empty_row_and_column) {
    checkAllGpuVariants(makeCoo(3, 3, {0, 2}, {2, 0}, {4, 7}), {1, 2, 3}, {12, 0, 7}, 0.0f);
}

// Non-square 2x3: catches rows/cols mix-ups in grid size and bounds checks.
TEST(spmv_gpu, non_square) {
    checkAllGpuVariants(makeCoo(2, 3, {0, 0, 1}, {1, 2, 0}, {1, 2, 3}), {1, 2, 3}, {8, 3}, 0.0f);
}

// nnz = 0: device arrays are empty (null pointers). Launchers must not launch
// a 0-block grid and must still zero y.
TEST(spmv_gpu, empty_matrix) {
    checkAllGpuVariants(CooMatrix(5, 3), {1, 2, 3}, std::vector<float>(5, 0.0f), 0.0f);
}

// Wrong x / y sizes must throw std::invalid_argument (same contract as the CPU versions).
TEST(spmv_gpu, dimension_mismatch_throws) {
    const CooMatrix coo = makeCoo(2, 3, {0, 0, 1}, {1, 2, 0}, {1, 2, 3});
    const DeviceCooMatrix dCoo = h2d(coo);
    const DeviceCsrMatrix dCsr = h2d(coo2csr(coo));
    const DeviceCscMatrix dCsc = h2d(coo2csc(coo));

    DeviceBuffer<float> goodX(3), wrongX(2), goodY(2), wrongY(3);

    CHECK_THROWS(spmvCsrScalarGpu(dCsr, wrongX, goodY));
    CHECK_THROWS(spmvCsrScalarGpu(dCsr, goodX, wrongY));
    CHECK_THROWS(spmvCsrVectorGpu(dCsr, wrongX, goodY));
    CHECK_THROWS(spmvCsrVectorGpu(dCsr, goodX, wrongY));
    CHECK_THROWS(spmvCooGpu(dCoo, wrongX, goodY));
    CHECK_THROWS(spmvCooGpu(dCoo, goodX, wrongY));
    CHECK_THROWS(spmvCscGpu(dCsc, wrongX, goodY));
    CHECK_THROWS(spmvCscGpu(dCsc, goodX, wrongY));
}

// One row much longer than a warp (1000 nnz) next to short ones: CSR vector must
// loop over the row in chunks of 32 and reduce correctly; COO gets heavy atomic
// contention on y[0]. Rows count is not a multiple of the block size.
TEST(spmv_gpu, long_row) {
    const int rows = 37, cols = 1000;
    CooMatrix coo(rows, cols);
    for (int j = 0; j < cols; ++j) {  // row 0: fully dense
        coo.rowIdx.push_back(0);
        coo.colIdx.push_back(j);
        coo.vals.push_back(1.0f);
    }
    for (int i = 1; i < rows; ++i) {  // other rows: one entry on the diagonal
        coo.rowIdx.push_back(i);
        coo.colIdx.push_back(i);
        coo.vals.push_back(2.0f);
    }
    const std::vector<float> x = generateDenseVector(cols, 7);
    checkAllGpuVariants(coo, x, cpuExpected(coo, x), kGpuTol);
}

// Generated matrices of both kinds; sizes chosen so that the grid has many blocks
// and the last block is partial.
TEST(spmv_gpu, random_matrix_vs_cpu) {
    const uint64_t seed = 123;
    const CooMatrix coo = generateRandomCoo(3001, 2003, 0.01, seed);
    const std::vector<float> x = generateDenseVector(coo.cols, seed + 1);
    checkAllGpuVariants(coo, x, cpuExpected(coo, x), kGpuTol);
}

TEST(spmv_gpu, banded_matrix_vs_cpu) {
    const uint64_t seed = 456;
    const CooMatrix coo = generateBandedCoo(5003, 40, 0.5, seed);
    const std::vector<float> x = generateDenseVector(coo.cols, seed + 1);
    checkAllGpuVariants(coo, x, cpuExpected(coo, x), kGpuTol);
}
