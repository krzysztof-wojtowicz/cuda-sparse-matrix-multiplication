// Tests for the CPU reference SpMV and SpGEMM (COO, CSR, CSC) vs hand-computed results.
// All other implementations are later compared against these functions.

#include <vector>

#include "conversions.h"
#include "cpu_reference.h"
#include "generators.h"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

/// Runs SpMV in all three formats and compares each result with `expected`.
void checkSpmv(const CooMatrix &a, const std::vector<float> &x,
               const std::vector<float> &expected, const float tol) {
    std::vector<float> yCoo, yCsr, yCsc;
    spmvCoo(a, x, yCoo);
    spmvCsr(coo2csr(a), x, yCsr);
    spmvCsc(coo2csc(a), x, yCsc);
    CHECK(near(yCoo, expected, tol));
    CHECK(near(yCsr, expected, tol));
    CHECK(near(yCsc, expected, tol));
}

/// Runs SpGEMM in all three formats and compares each result with `expected`.
void checkSpgemm(const CooMatrix &a, const CooMatrix &b, const CooMatrix &expected) {
    checkMatrix(spgemmCoo(a, b), expected, 0.0f);
    checkMatrix(spgemmCsr(coo2csr(a), coo2csr(b)), expected, 0.0f);
    checkMatrix(spgemmCsc(coo2csc(a), coo2csc(b)), expected, 0.0f);
}

} // namespace

// ---------------------------------------------------------------------------
// SpMV (small integers are exact in float -> tolerance 0)
// ---------------------------------------------------------------------------

// x = (1, 2, 3, 4): row0 5*1 + 1*4 = 9, row1 8*2 = 16, row2 3*3 = 9, row3 6*2 + 2*4 = 20
TEST(spmv, example_4x4) {
    checkSpmv(example4x4(), {1, 2, 3, 4}, {9, 16, 9, 20}, 0.0f);
}

// E * (1, 2, 3, 4) = (4*3, 0, 7*1 + 1*4) = (12, 0, 11): empty row must give exactly 0.
// Matrix with no non-zeros: y must be a zero vector of size rows.
TEST(spmv, edge_cases) {
    checkSpmv(edgeCaseExample(), {1, 2, 3, 4}, {12, 0, 11}, 0.0f);
    checkSpmv(CooMatrix(5, 3), {1, 2, 3}, {0, 0, 0, 0, 0}, 0.0f);
}

// Generated matrices vs an independent oracle: plain loop over COO entries,
// accumulated in double, so its own rounding error is negligible.
TEST(spmv, generated_vs_oracle) {
    for (const CooMatrix &a : {generateRandomCoo(700, 500, 0.05, 1),
                               generateBandedCoo(2000, 15, 0.5, 2)}) {
        const std::vector<float> x = generateDenseVector(a.cols, 3);
        std::vector<double> acc(a.rows, 0.0);
        for (int k = 0; k < a.nnz(); ++k)
            acc[a.rowIdx[k]] += static_cast<double>(a.vals[k]) * x[a.colIdx[k]];
        checkSpmv(a, x, std::vector<float>(acc.begin(), acc.end()), 1e-5f);
    }
}

// ---------------------------------------------------------------------------
// SpGEMM
// ---------------------------------------------------------------------------

// C = A * A:
//   row0: 5*row0 + 1*row3 = (25, 0, 0, 5) + (0, 6, 0, 2) = (25, 6, 0, 7)
//   row1: 8*row1 = (0, 64, 0, 0)
//   row2: 3*row2 = (0, 0, 9, 0)
//   row3: 6*row1 + 2*row3 = (0, 48, 0, 0) + (0, 12, 0, 4) = (0, 60, 0, 4)
// C(0,3) and C(3,1) get two contributions each - checks accumulation.
TEST(spgemm, example_4x4_squared) {
    const CooMatrix expected = makeCoo(4, 4,
                                       {0, 0, 0, 1, 2, 3, 3},
                                       {0, 1, 3, 1, 2, 1, 3},
                                       {25, 6, 7, 64, 9, 60, 4});
    checkSpgemm(example4x4(), example4x4(), expected);
}

// C = E * A (3x4 * 4x4 = 3x4):
//   row0: 4*row2(A) = (0, 0, 12, 0)
//   row1: empty
//   row2: 7*row0(A) + 1*row3(A) = (35, 0, 0, 7) + (0, 6, 0, 2) = (35, 6, 0, 9)
// Row 2 produces columns in order 0, 3, 1 - checks that the output is sorted.
// A matrix with no non-zeros gives an empty C with the right dimensions.
TEST(spgemm, edge_cases) {
    const CooMatrix expected = makeCoo(3, 4, {0, 2, 2, 2}, {2, 0, 1, 3}, {12, 35, 6, 9});
    checkSpgemm(edgeCaseExample(), example4x4(), expected);
    checkSpgemm(CooMatrix(3, 4), example4x4(), CooMatrix(3, 4));
}

// A * I = A and I * A = A exactly (one product per entry, no rounding).
TEST(spgemm, identity) {
    const CooMatrix a = generateRandomCoo(60, 40, 0.1, 11);
    checkSpgemm(a, identity(40), a);
    checkSpgemm(identity(60), a, a);
}
