// Correctness tests for the cuSPARSE wrappers (cusparse_wrappers.cuh).
//
// cuSPARSE itself is trusted; these tests check OUR side: descriptors built with
// the right dimensions / arrays, the CSC transpose trick, the COO conversions,
// the edge cases handled without the library, and that the wrapped results
// match the CPU reference (so the benchmark compares the same computation).

#include <cstdint>
#include <vector>

#include "conversions.h"
#include "cpu_reference.h"
#include "cusparse_wrappers.cuh"
#include "device_formats.cuh"
#include "formats.h"
#include "generators.h"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

// Same tolerance as the other GPU tests: only the summation order differs.
constexpr float kGpuTol = 1e-4f;

// Written into y before every SpMV: must be fully overwritten (beta = 0).
constexpr float kStaleValue = 99.0f;

/// One handle for the whole suite, like in a benchmark (creating it is slow).
CusparseHandle &handle() {
    static CusparseHandle h;
    return h;
}

/// Uploads x, fills y with kStaleValue, runs cuSPARSE SpMV and returns y.
template <typename DeviceMatrix>
std::vector<float> spmvOnGpu(const DeviceMatrix &dA, const std::vector<float> &x) {
    DeviceBuffer<float> dX;
    dX.copyFromHost(x);
    DeviceBuffer<float> dY;
    dY.copyFromHost(std::vector<float>(dA.rows, kStaleValue));

    CusparseSpmv op(handle(), dA, dX, dY);
    op.run();
    op.run();  // a second run must give the same y (no accumulation into y)
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> y;
    dY.copyToHost(y);
    return y;
}

/// cuSPARSE SpMV in all three formats vs expected.
void checkSpmvAllFormats(const CooMatrix &coo, const std::vector<float> &x,
                         const std::vector<float> &expected, const float tol) {
    CHECK_VEC_NEAR(spmvOnGpu(h2d(coo2csr(coo)), x), expected, tol);
    CHECK_VEC_NEAR(spmvOnGpu(h2d(coo), x), expected, tol);
    CHECK_VEC_NEAR(spmvOnGpu(h2d(coo2csc(coo)), x), expected, tol);
}

std::vector<float> spmvExpected(const CooMatrix &coo, const std::vector<float> &x) {
    std::vector<float> y;
    spmvCsr(coo2csr(coo), x, y);
    return y;
}

/// cuSPARSE SpGEMM in all three formats vs expected: dimensions, format
/// invariant (sorted indices), exact structure, values within tol.
void checkSpgemmAllFormats(const CooMatrix &a, const CooMatrix &b, const CooMatrix &expected,
                           const float tol) {
    {
        const DeviceCsrMatrix dA = h2d(coo2csr(a)), dB = h2d(coo2csr(b));
        const DeviceCsrMatrix dC = spgemmCsrCusparse(handle(), dA, dB);
        CUDA_CHECK(cudaDeviceSynchronize());
        const CsrMatrix c = d2h(dC);
        const CsrMatrix exp = coo2csr(expected);
        CHECK(c.rows == exp.rows && c.cols == exp.cols);
        CHECK(isValid(c));
        CHECK(c.rowPtr == exp.rowPtr);
        CHECK(c.colIdx == exp.colIdx);
        CHECK_VEC_NEAR(c.vals, exp.vals, tol);
    }
    {
        const DeviceCscMatrix dA = h2d(coo2csc(a)), dB = h2d(coo2csc(b));
        const DeviceCscMatrix dC = spgemmCscCusparse(handle(), dA, dB);
        CUDA_CHECK(cudaDeviceSynchronize());
        const CscMatrix c = d2h(dC);
        const CscMatrix exp = coo2csc(expected);
        CHECK(c.rows == exp.rows && c.cols == exp.cols);
        CHECK(isValid(c));
        CHECK(c.colPtr == exp.colPtr);
        CHECK(c.rowIdx == exp.rowIdx);
        CHECK_VEC_NEAR(c.vals, exp.vals, tol);
    }
    {
        const DeviceCooMatrix dA = h2d(a), dB = h2d(b);
        const DeviceCooMatrix dC = spgemmCooCusparse(handle(), dA, dB);
        CUDA_CHECK(cudaDeviceSynchronize());
        const CooMatrix c = d2h(dC);
        CHECK(c.rows == expected.rows && c.cols == expected.cols);
        CHECK(isValid(c));
        CHECK(c.rowIdx == expected.rowIdx);
        CHECK(c.colIdx == expected.colIdx);
        CHECK_VEC_NEAR(c.vals, expected.vals, tol);
    }
}

CooMatrix identity(const int n) {
    CooMatrix m(n, n);
    for (int i = 0; i < n; ++i) {
        m.rowIdx.push_back(i);
        m.colIdx.push_back(i);
        m.vals.push_back(1.0f);
    }
    return m;
}

} // namespace

// ---------------------------------------------------------------------------
// SpMV
// ---------------------------------------------------------------------------

// 4x4 example * [1 2 3 4] = [5+4, 16, 9, 12+8] (exact in float -> tolerance 0)
TEST(cusparse, spmv_example_4x4) {
    checkSpmvAllFormats(make4x4Example(), {1, 2, 3, 4}, {9, 16, 9, 20}, 0.0f);
}

// 3x5 with an empty row and empty columns: catches swapped rows/cols in descriptors.
TEST(cusparse, spmv_non_square) {
    const CooMatrix a = makeCoo(3, 5, {0, 0, 2}, {1, 4, 0}, {2, 3, 4});
    checkSpmvAllFormats(a, {1, 2, 3, 4, 5}, {19, 0, 4}, 0.0f);
}

// nnz = 0 (trivial path, library not called): y must still be zeroed.
TEST(cusparse, spmv_empty_matrix) {
    checkSpmvAllFormats(CooMatrix(4, 3), {1, 2, 3}, {0, 0, 0, 0}, 0.0f);
    checkSpmvAllFormats(CooMatrix(0, 3), {1, 2, 3}, {}, 0.0f);
}

TEST(cusparse, spmv_dimension_mismatch_throws) {
    const CooMatrix a = make4x4Example();
    const DeviceCsrMatrix csr = h2d(coo2csr(a));
    const DeviceCooMatrix coo = h2d(a);
    const DeviceCscMatrix csc = h2d(coo2csc(a));
    DeviceBuffer<float> x3(3), x4(4), y4(4), y5(5);

    CHECK_THROWS(CusparseSpmv(handle(), csr, x3, y4));
    CHECK_THROWS(CusparseSpmv(handle(), coo, x4, y5));
    CHECK_THROWS(CusparseSpmv(handle(), csc, x3, y5));
}

TEST(cusparse, spmv_random_matrix_vs_cpu) {
    const CooMatrix a = generateRandomCoo(2003, 1501, 0.01, 31);
    const std::vector<float> x = generateDenseVector(a.cols, 32);
    checkSpmvAllFormats(a, x, spmvExpected(a, x), kGpuTol);
}

TEST(cusparse, spmv_banded_matrix_vs_cpu) {
    const CooMatrix a = generateBandedCoo(5003, 40, 0.5, 33);
    const std::vector<float> x = generateDenseVector(a.cols, 34);
    checkSpmvAllFormats(a, x, spmvExpected(a, x), kGpuTol);
}

// ---------------------------------------------------------------------------
// SpGEMM (same cases as test_spgemm_gpu.cu, expected values derived there)
// ---------------------------------------------------------------------------

TEST(cusparse, spgemm_example_4x4_squared) {
    const CooMatrix a = make4x4Example();
    const CooMatrix expected = makeCoo(4, 4,
                                       {0, 0, 0, 1, 2, 3, 3},
                                       {0, 1, 3, 1, 2, 1, 3},
                                       {25, 6, 7, 64, 9, 60, 4});
    checkSpgemmAllFormats(a, a, expected, 0.0f);
}

TEST(cusparse, spgemm_non_square_with_empty_row) {
    const CooMatrix a = makeCoo(3, 3, {0, 0, 2}, {0, 2, 1}, {1, 2, 3});
    const CooMatrix b = makeCoo(3, 4, {0, 0, 1, 2, 2}, {1, 3, 0, 1, 2}, {4, 5, 6, 7, 8});
    const CooMatrix expected = makeCoo(3, 4, {0, 0, 0, 2}, {1, 2, 3, 0}, {18, 16, 5, 18});
    checkSpgemmAllFormats(a, b, expected, 0.0f);
}

// Empty inputs (trivial path) and non-empty inputs with an empty product:
// A's only column hits an empty row of B -> nnz(C) = 0 from the library.
TEST(cusparse, spgemm_empty_results) {
    const CooMatrix b = makeCoo(3, 2, {0, 2}, {1, 0}, {1, 2});
    checkSpgemmAllFormats(CooMatrix(4, 3), b, CooMatrix(4, 2), 0.0f);
    checkSpgemmAllFormats(make4x4Example(), CooMatrix(4, 5), CooMatrix(4, 5), 0.0f);
    checkSpgemmAllFormats(makeCoo(2, 3, {1}, {1}, {5}), b, CooMatrix(2, 2), 0.0f);
}

TEST(cusparse, spgemm_zero_dimensions) {
    checkSpgemmAllFormats(CooMatrix(0, 3), makeCoo(3, 2, {0}, {1}, {1}), CooMatrix(0, 2), 0.0f);
    checkSpgemmAllFormats(makeCoo(2, 3, {0}, {1}, {1}), CooMatrix(3, 0), CooMatrix(2, 0), 0.0f);
}

// cuSPARSE keeps structural zeros - the CPU reference relies on that.
TEST(cusparse, spgemm_exact_cancellation_is_kept) {
    const CooMatrix a = makeCoo(1, 2, {0, 0}, {0, 1}, {1, 1});
    const CooMatrix b = makeCoo(2, 1, {0, 1}, {0, 0}, {1, -1});
    checkSpgemmAllFormats(a, b, makeCoo(1, 1, {0}, {0}, {0}), 0.0f);
}

TEST(cusparse, spgemm_identity) {
    const CooMatrix a = generateRandomCoo(60, 40, 0.1, 11);
    checkSpgemmAllFormats(a, identity(40), a, 0.0f);
    checkSpgemmAllFormats(identity(60), a, a, 0.0f);
}

TEST(cusparse, spgemm_dimension_mismatch_throws) {
    const CooMatrix a(3, 4);
    const CooMatrix b(5, 2);

    const DeviceCsrMatrix csrA = h2d(coo2csr(a)), csrB = h2d(coo2csr(b));
    const DeviceCscMatrix cscA = h2d(coo2csc(a)), cscB = h2d(coo2csc(b));
    const DeviceCooMatrix cooA = h2d(a), cooB = h2d(b);

    CHECK_THROWS(spgemmCsrCusparse(handle(), csrA, csrB));
    CHECK_THROWS(spgemmCscCusparse(handle(), cscA, cscB));
    CHECK_THROWS(spgemmCooCusparse(handle(), cooA, cooB));
}

TEST(cusparse, spgemm_random_matrix_vs_cpu) {
    const CooMatrix a = generateRandomCoo(1501, 1003, 0.01, 123);
    const CooMatrix b = generateRandomCoo(1003, 1207, 0.01, 124);
    checkSpgemmAllFormats(a, b, spgemmCoo(a, b), kGpuTol);
}

TEST(cusparse, spgemm_banded_matrix_vs_cpu) {
    const CooMatrix a = generateBandedCoo(5003, 40, 0.5, 456);
    const CooMatrix b = generateBandedCoo(5003, 25, 0.5, 457);
    checkSpgemmAllFormats(a, b, spgemmCoo(a, b), kGpuTol);
}

// Timings are filled (every stage > 0 for a non-trivial product) and ADDED:
// a second call with the same struct must not reset them.
TEST(cusparse, spgemm_timings_accumulate) {
    const CooMatrix a = generateRandomCoo(500, 500, 0.02, 7);
    const DeviceCooMatrix dA = h2d(a);

    CusparseSpgemmTimings t;
    (void)spgemmCooCusparse(handle(), dA, dA, &t);
    CHECK(t.conversionMs > 0.0f && t.descriptorMs > 0.0f && t.workEstimationMs > 0.0f &&
          t.computeMs > 0.0f && t.copyMs > 0.0f);

    const float firstCompute = t.computeMs;
    (void)spgemmCooCusparse(handle(), dA, dA, &t);
    CHECK(t.computeMs > firstCompute);
}
