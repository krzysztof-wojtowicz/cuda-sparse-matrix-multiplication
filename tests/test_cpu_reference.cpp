// Correctness tests for CPU reference SpMV (COO, CSR, CSC)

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
