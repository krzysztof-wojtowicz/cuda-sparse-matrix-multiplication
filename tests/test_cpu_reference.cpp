// Correctness tests for CPU reference SpMV and SpGEMM (COO, CSR, CSC)

#include <cstdint>
#include <vector>

#include "conversions.h"
#include "cpu_reference.h"
#include "formats.h"
#include "generators.h"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

// Tolerance for float results vs the double oracle: float has ~7 significant digits,
// summation error grows slowly with row length, 1e-5 leaves a wide margin for the
// matrix sizes used here while still catching any real indexing mistake.
constexpr float kSpmvTol = 1e-5f;

/// Runs all three SpMV variants on the same matrix (given as COO, converted here)
/// and checks each result against expected.
void checkAllFormats(const CooMatrix &coo, const std::vector<float> &x,
                     const std::vector<float> &expected, const float tol) {
    std::vector<float> y;

    spmvCoo(coo, x, y);
    CHECK_VEC_NEAR(y, expected, tol);

    spmvCsr(coo2csr(coo), x, y);
    CHECK_VEC_NEAR(y, expected, tol);

    spmvCsc(coo2csc(coo), x, y);
    CHECK_VEC_NEAR(y, expected, tol);
}

/// Independent oracle: straightforward loop over COO entries, accumulated in double,
/// so its own rounding error is negligible compared to the float results under test.
std::vector<float> spmvOracle(const CooMatrix &a, const std::vector<float> &x) {
    std::vector<double> acc(a.rows, 0.0);
    for (int k = 0; k < a.nnz(); ++k)
        acc[a.rowIdx[k]] += static_cast<double>(a.vals[k]) * x[a.colIdx[k]];
    return {acc.begin(), acc.end()};
}

} // namespace

// Hand-computed, x = (1, 2, 3, 4):
//   row0: 5*1 + 1*4 = 9,  row1: 8*2 = 16,  row2: 3*3 = 9,  row3: 6*2 + 2*4 = 20
// Small integers are exact in float, so any difference means a real bug.
TEST(spmv, example_4x4) {
    checkAllFormats(make4x4Example(), {1, 2, 3, 4}, {9, 16, 9, 20}, 0.0f);
}

// Empty row must give exactly 0, empty column must not break the column loop (CSC):
//     | 0 0 4 |            x = (1, 2, 3)
// A = | 0 0 0 |  -> y = (12, 0, 7)
//     | 7 0 0 |
TEST(spmv, empty_row_and_column) {
    checkAllFormats(makeCoo(3, 3, {0, 2}, {2, 0}, {4, 7}), {1, 2, 3}, {12, 0, 7}, 0.0f);
}

// Non-square 2x3: y must have rows (2) elements, x has cols (3) - catches rows/cols mix-ups
//     | 0 1 2 |    x = (1, 2, 3)
// A = | 3 0 0 | -> y = (1*2 + 2*3, 3*1) = (8, 3)
TEST(spmv, non_square) {
    checkAllFormats(makeCoo(2, 3, {0, 0, 1}, {1, 2, 0}, {1, 2, 3}), {1, 2, 3}, {8, 3}, 0.0f);
}

// Matrix with no non-zeros: every variant must return a zero vector of size rows
TEST(spmv, empty_matrix) {
    checkAllFormats(CooMatrix(5, 3), {1, 2, 3}, std::vector<float>(5, 0.0f), 0.0f);
}

// y passed in with stale contents and a wrong size (as in a benchmark loop reusing
// the buffer): the result must not depend on it. Catches a missing zeroing in the
// scatter variants (COO/CSC) and a missing resize in CSR.
TEST(spmv, output_buffer_is_overwritten) {
    const CooMatrix coo = make4x4Example();
    const std::vector<float> x = {1, 2, 3, 4};
    const std::vector<float> expected = {9, 16, 9, 20};
    const std::vector<float> garbage(7, 99.0f);

    std::vector<float> y = garbage;
    spmvCoo(coo, x, y);
    CHECK_VEC_NEAR(y, expected, 0.0f);

    y = garbage;
    spmvCsr(coo2csr(coo), x, y);
    CHECK_VEC_NEAR(y, expected, 0.0f);

    y = garbage;
    spmvCsc(coo2csc(coo), x, y);
    CHECK_VEC_NEAR(y, expected, 0.0f);
}

TEST(spmv, dimension_mismatch_throws) {
    const CooMatrix coo = makeCoo(2, 3, {0, 0, 1}, {1, 2, 0}, {1, 2, 3});
    const std::vector<float> wrongX = {1, 2};  // needs cols = 3 elements
    std::vector<float> y;

    CHECK_THROWS(spmvCoo(coo, wrongX, y));
    CHECK_THROWS(spmvCsr(coo2csr(coo), wrongX, y));
    CHECK_THROWS(spmvCsc(coo2csc(coo), wrongX, y));
}

// Generated matrices of both kinds vs the double-precision oracle
TEST(spmv, random_matrix_vs_oracle) {
    const uint64_t seed = 123;
    const CooMatrix coo = generateRandomCoo(700, 500, 0.05, seed);
    const std::vector<float> x = generateDenseVector(coo.cols, seed + 1);
    checkAllFormats(coo, x, spmvOracle(coo, x), kSpmvTol);
}

TEST(spmv, banded_matrix_vs_oracle) {
    const uint64_t seed = 456;
    const CooMatrix coo = generateBandedCoo(2000, 15, 0.5, seed);
    const std::vector<float> x = generateDenseVector(coo.cols, seed + 1);
    checkAllFormats(coo, x, spmvOracle(coo, x), kSpmvTol);
}

// ===========================================================================
// SpGEMM
// ===========================================================================

namespace {

/// Runs all three SpGEMM variants on the same inputs (given as COO) and checks
/// each result against expected: dimensions, exact structure, values within tol.
void checkSpgemmAllFormats(const CooMatrix &a, const CooMatrix &b, const CooMatrix &expected,
                           const float tol) {
    const CooMatrix coo = spgemmCoo(a, b);
    CHECK(isValid(coo));
    CHECK(coo.rows == expected.rows && coo.cols == expected.cols);
    CHECK(coo.rowIdx == expected.rowIdx);
    CHECK(coo.colIdx == expected.colIdx);
    CHECK_VEC_NEAR(coo.vals, expected.vals, tol);

    const CsrMatrix csr = spgemmCsr(coo2csr(a), coo2csr(b));
    const CsrMatrix expectedCsr = coo2csr(expected);
    CHECK(isValid(csr));
    CHECK(csr.rows == expected.rows && csr.cols == expected.cols);
    CHECK(csr.rowPtr == expectedCsr.rowPtr);
    CHECK(csr.colIdx == expectedCsr.colIdx);
    CHECK_VEC_NEAR(csr.vals, expectedCsr.vals, tol);

    const CscMatrix csc = spgemmCsc(coo2csc(a), coo2csc(b));
    const CscMatrix expectedCsc = coo2csc(expected);
    CHECK(isValid(csc));
    CHECK(csc.rows == expected.rows && csc.cols == expected.cols);
    CHECK(csc.colPtr == expectedCsc.colPtr);
    CHECK(csc.rowIdx == expectedCsc.rowIdx);
    CHECK_VEC_NEAR(csc.vals, expectedCsc.vals, tol);
}

} // namespace

// A = make4x4Example(), C = A * A:
//   row0: 5*row0 + 1*row3 = (25, 0, 0, 5) + (0, 6, 0, 2) = (25, 6, 0, 7)
//   row1: 8*row1 = (0, 64, 0, 0)
//   row2: 3*row2 = (0, 0, 9, 0)
//   row3: 6*row1 + 2*row3 = (0, 48, 0, 0) + (0, 12, 0, 4) = (0, 60, 0, 4)
// C(0,3) and C(3,1) get two contributions each - checks accumulation.
TEST(spgemm, example_4x4_squared) {
    const CooMatrix a = make4x4Example();
    const CooMatrix expected = makeCoo(4, 4,
                                       {0, 0, 0, 1, 2, 3, 3},
                                       {0, 1, 3, 1, 2, 1, 3},
                                       {25, 6, 7, 64, 9, 60, 4});
    checkSpgemmAllFormats(a, a, expected, 0.0f);
}

// Non-square 3x3 * 3x4 with an empty row in A (-> empty row in C):
//     | 1 0 2 |       | 0 4 0 5 |       | 0 18 16 5 |
// A = | 0 0 0 |   B = | 6 0 0 0 |   C = | 0  0  0 0 |
//     | 0 3 0 |       | 0 7 8 0 |       | 18 0  0 0 |
// Row 0 touches columns in order 1, 3, 2 - checks that the output is sorted.
TEST(spgemm, non_square_with_empty_row) {
    const CooMatrix a = makeCoo(3, 3, {0, 0, 2}, {0, 2, 1}, {1, 2, 3});
    const CooMatrix b = makeCoo(3, 4, {0, 0, 1, 2, 2}, {1, 3, 0, 1, 2}, {4, 5, 6, 7, 8});
    const CooMatrix expected = makeCoo(3, 4, {0, 0, 0, 2}, {1, 2, 3, 0}, {18, 16, 5, 18});
    checkSpgemmAllFormats(a, b, expected, 0.0f);
}

// No non-zeros in A, in B, or in both: C is empty but has the right dimensions
// (CSR rowPtr / CSC colPtr full of zeros).
TEST(spgemm, empty_matrices) {
    const CooMatrix b = makeCoo(3, 2, {0, 2}, {1, 0}, {1, 2});
    checkSpgemmAllFormats(CooMatrix(4, 3), b, CooMatrix(4, 2), 0.0f);
    checkSpgemmAllFormats(make4x4Example(), CooMatrix(4, 5), CooMatrix(4, 5), 0.0f);
    checkSpgemmAllFormats(CooMatrix(2, 6), CooMatrix(6, 3), CooMatrix(2, 3), 0.0f);
}

// Products that cancel exactly must still be stored (structural nnz):
// (1 1) * (1, -1)^T = 0, kept as one entry with value 0.
TEST(spgemm, exact_cancellation_is_kept) {
    const CooMatrix a = makeCoo(1, 2, {0, 0}, {0, 1}, {1, 1});
    const CooMatrix b = makeCoo(2, 1, {0, 1}, {0, 0}, {1, -1});
    checkSpgemmAllFormats(a, b, makeCoo(1, 1, {0}, {0}, {0}), 0.0f);
}

// A * I = A and I * A = A exactly (one product per entry, no rounding).
TEST(spgemm, identity) {
    const CooMatrix a = generateRandomCoo(60, 40, 0.1, 11);
    const auto identity = [](const int n) {
        CooMatrix m(n, n);
        for (int i = 0; i < n; ++i) {
            m.rowIdx.push_back(i);
            m.colIdx.push_back(i);
            m.vals.push_back(1.0f);
        }
        return m;
    };
    checkSpgemmAllFormats(a, identity(40), a, 0.0f);
    checkSpgemmAllFormats(identity(60), a, a, 0.0f);
}

TEST(spgemm, dimension_mismatch_throws) {
    const CooMatrix a(3, 4);
    const CooMatrix b(5, 2); // needs a.cols = 4 rows

    CHECK_THROWS(spgemmCoo(a, b));
    CHECK_THROWS(spgemmCsr(coo2csr(a), coo2csr(b)));
    CHECK_THROWS(spgemmCsc(coo2csc(a), coo2csc(b)));
}
