// Correctness tests for GPU SpGEMM (spgemm_kernels.cuh): every format vs the CPU reference.
//
// The CPU versions are already tested against hand-computed results
// (test_cpu_reference.cpp), so here spgemmCsr serves as the expected value.
// The structure of C (pointers + indices) must match EXACTLY - including the
// order within a row/column; only values may differ by summation order.

#include <cstdint>
#include <vector>

#include "conversions.h"
#include "cpu_reference.h"
#include "device_formats.cuh"
#include "formats.h"
#include "generators.h"
#include "spgemm_kernels.cuh"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

// GPU vs CPU float results differ only by summation order; generated values are
// positive (no cancellation), so the relative error stays far below this.
constexpr float kGpuTol = 1e-4f;

/// Runs all three GPU variants on the same inputs (given as COO, converted on the
/// host, uploaded here) and checks each downloaded result against expected:
/// dimensions, format invariant, exact structure, values within tol.
void checkSpgemmGpuAllFormats(const CooMatrix &a, const CooMatrix &b, const CooMatrix &expected,
                              const float tol) {
    {
        const DeviceCsrMatrix dA = h2d(coo2csr(a)), dB = h2d(coo2csr(b));
        const DeviceCsrMatrix dC = spgemmCsrGpu(dA, dB);
        CUDA_CHECK(cudaDeviceSynchronize());  // surfaces errors raised during kernel execution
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
        const DeviceCscMatrix dC = spgemmCscGpu(dA, dB);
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
        const DeviceCooMatrix dC = spgemmCooGpu(dA, dB);
        CUDA_CHECK(cudaDeviceSynchronize());
        const CooMatrix c = d2h(dC);
        CHECK(c.rows == expected.rows && c.cols == expected.cols);
        CHECK(isValid(c));
        CHECK(c.rowIdx == expected.rowIdx);
        CHECK(c.colIdx == expected.colIdx);
        CHECK_VEC_NEAR(c.vals, expected.vals, tol);
    }
}

/// Expected result for generated matrices: the (already verified) CPU COO version.
CooMatrix cpuExpected(const CooMatrix &a, const CooMatrix &b) { return spgemmCoo(a, b); }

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

// Same hand-computed examples as the CPU tests (see test_cpu_reference.cpp for
// the derivation). Small integers are exact in float in any order -> tolerance 0.
TEST(spgemm_gpu, example_4x4_squared) {
    const CooMatrix a = make4x4Example();
    const CooMatrix expected = makeCoo(4, 4,
                                       {0, 0, 0, 1, 2, 3, 3},
                                       {0, 1, 3, 1, 2, 1, 3},
                                       {25, 6, 7, 64, 9, 60, 4});
    checkSpgemmGpuAllFormats(a, a, expected, 0.0f);
}

// Non-square 3x3 * 3x4 with an empty row in A. Row 0 of C is produced in column
// order 1, 3, 2 - checks that the GPU output is sorted within the row.
TEST(spgemm_gpu, non_square_with_empty_row) {
    const CooMatrix a = makeCoo(3, 3, {0, 0, 2}, {0, 2, 1}, {1, 2, 3});
    const CooMatrix b = makeCoo(3, 4, {0, 0, 1, 2, 2}, {1, 3, 0, 1, 2}, {4, 5, 6, 7, 8});
    const CooMatrix expected = makeCoo(3, 4, {0, 0, 0, 2}, {1, 2, 3, 0}, {18, 16, 5, 18});
    checkSpgemmGpuAllFormats(a, b, expected, 0.0f);
}

// nnz(A) = 0, nnz(B) = 0, both: device arrays are empty (null pointers),
// no 0-block grid may be launched, C still has full rowPtr / colPtr.
TEST(spgemm_gpu, empty_matrices) {
    const CooMatrix b = makeCoo(3, 2, {0, 2}, {1, 0}, {1, 2});
    checkSpgemmGpuAllFormats(CooMatrix(4, 3), b, CooMatrix(4, 2), 0.0f);
    checkSpgemmGpuAllFormats(make4x4Example(), CooMatrix(4, 5), CooMatrix(4, 5), 0.0f);
    checkSpgemmGpuAllFormats(CooMatrix(2, 6), CooMatrix(6, 3), CooMatrix(2, 3), 0.0f);
}

// Zero-sized dimensions: 0 rows in C, 0 columns in C.
TEST(spgemm_gpu, zero_dimensions) {
    checkSpgemmGpuAllFormats(CooMatrix(0, 3), makeCoo(3, 2, {0}, {1}, {1}), CooMatrix(0, 2), 0.0f);
    checkSpgemmGpuAllFormats(makeCoo(2, 3, {0}, {1}, {1}), CooMatrix(3, 0), CooMatrix(2, 0), 0.0f);
}

// Products that cancel exactly must still be stored (structural nnz).
TEST(spgemm_gpu, exact_cancellation_is_kept) {
    const CooMatrix a = makeCoo(1, 2, {0, 0}, {0, 1}, {1, 1});
    const CooMatrix b = makeCoo(2, 1, {0, 1}, {0, 0}, {1, -1});
    checkSpgemmGpuAllFormats(a, b, makeCoo(1, 1, {0}, {0}, {0}), 0.0f);
}

// A * I = A and I * A = A exactly (one product per entry, no rounding).
TEST(spgemm_gpu, identity) {
    const CooMatrix a = generateRandomCoo(60, 40, 0.1, 11);
    checkSpgemmGpuAllFormats(a, identity(40), a, 0.0f);
    checkSpgemmGpuAllFormats(identity(60), a, a, 0.0f);
}

TEST(spgemm_gpu, dimension_mismatch_throws) {
    const CooMatrix a(3, 4);
    const CooMatrix b(5, 2);  // needs a.cols = 4 rows

    const DeviceCsrMatrix csrA = h2d(coo2csr(a)), csrB = h2d(coo2csr(b));
    const DeviceCscMatrix cscA = h2d(coo2csc(a)), cscB = h2d(coo2csc(b));
    const DeviceCooMatrix cooA = h2d(a), cooB = h2d(b);

    CHECK_THROWS(spgemmCsrGpu(csrA, csrB));
    CHECK_THROWS(spgemmCscGpu(cscA, cscB));
    CHECK_THROWS(spgemmCooGpu(cooA, cooB));
}

// One dense row in A times a dense-ish B: row 0 of C has thousands of products
// and ~n distinct columns - larger than any reasonable shared-memory per-row
// accumulator, so the "long row" path / fallback must work. Other rows are short.
TEST(spgemm_gpu, long_row) {
    const int n = 3000;
    CooMatrix a(n, n);
    for (int j = 0; j < n; ++j) {  // row 0: fully dense
        a.rowIdx.push_back(0);
        a.colIdx.push_back(j);
        a.vals.push_back(0.5f);
    }
    for (int i = 1; i < n; ++i) {  // other rows: diagonal only
        a.rowIdx.push_back(i);
        a.colIdx.push_back(i);
        a.vals.push_back(2.0f);
    }
    const CooMatrix b = generateRandomCoo(n, n, 0.01, 21);
    checkSpgemmGpuAllFormats(a, b, cpuExpected(a, b), kGpuTol);
}

// Generated matrices of both kinds; sizes are not multiples of the block size,
// and A, B are non-square so rows/cols mix-ups show up.
TEST(spgemm_gpu, random_matrix_vs_cpu) {
    const uint64_t seed = 123;
    const CooMatrix a = generateRandomCoo(1501, 1003, 0.01, seed);
    const CooMatrix b = generateRandomCoo(1003, 1207, 0.01, seed + 1);
    checkSpgemmGpuAllFormats(a, b, cpuExpected(a, b), kGpuTol);
}

TEST(spgemm_gpu, banded_matrix_vs_cpu) {
    const uint64_t seed = 456;
    const CooMatrix a = generateBandedCoo(5003, 40, 0.5, seed);
    const CooMatrix b = generateBandedCoo(5003, 25, 0.5, seed + 1);
    checkSpgemmGpuAllFormats(a, b, cpuExpected(a, b), kGpuTol);
}
