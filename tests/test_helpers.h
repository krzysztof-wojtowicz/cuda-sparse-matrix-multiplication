#pragma once

// Shared test data and checks.
//
// Verification chain (each layer trusts only the one below it):
//   1. CPU reference  - checked against hand-computed results (test_cpu_reference.cpp)
//   2. GPU kernels    - checked against the CPU reference (test_spmv_gpu.cu, test_spgemm_gpu.cu)
//   3. cuSPARSE       - checked against the CPU reference (test_cusparse.cu)

#include <utility>
#include <vector>

#include "conversions.h"
#include "formats.h"
#include "test_framework.h"

/// GPU vs CPU results differ only by summation order (atomics, warp reduction),
/// so the relative error stays far below this tolerance.
constexpr float kGpuTol = 1e-4f;

/// Builds a COO matrix from explicit arrays (test data written by hand)
inline CooMatrix makeCoo(const int rows, const int cols, std::vector<int> r, std::vector<int> c,
                         std::vector<float> v) {
    CooMatrix m(rows, cols);
    m.rowIdx = std::move(r);
    m.colIdx = std::move(c);
    m.vals = std::move(v);
    return m;
}

///     | 5 0 0 1 |
/// A = | 0 8 0 0 |
///     | 0 0 3 0 |
///     | 0 6 0 2 |
inline CooMatrix example4x4() {
    return makeCoo(4, 4, {0, 0, 1, 2, 3, 3}, {0, 3, 1, 2, 1, 3}, {5, 1, 8, 3, 6, 2});
}

/// Edge cases in one small matrix: non-square (3x4), empty row 1, empty column 1.
///     | 0 0 4 0 |
/// E = | 0 0 0 0 |
///     | 7 0 0 1 |
inline CooMatrix edgeCaseExample() {
    return makeCoo(3, 4, {0, 2, 2}, {2, 0, 3}, {4, 7, 1});
}

/// n x n identity matrix
inline CooMatrix identity(const int n) {
    CooMatrix m(n, n);
    for (int i = 0; i < n; ++i) {
        m.rowIdx.push_back(i);
        m.colIdx.push_back(i);
        m.vals.push_back(1.0f);
    }
    return m;
}

// checkMatrix: result (in any format) must equal `expected` (given as COO):
// valid format, same dimensions, EXACTLY the same structure, values within tol.

inline void checkMatrix(const CooMatrix &c, const CooMatrix &expected, const float tol) {
    CHECK(isValid(c));
    CHECK(c.rows == expected.rows && c.cols == expected.cols);
    CHECK(c.rowIdx == expected.rowIdx && c.colIdx == expected.colIdx);
    CHECK(near(c.vals, expected.vals, tol));
}

inline void checkMatrix(const CsrMatrix &c, const CooMatrix &expectedCoo, const float tol) {
    const CsrMatrix expected = coo2csr(expectedCoo);
    CHECK(isValid(c));
    CHECK(c.rows == expected.rows && c.cols == expected.cols);
    CHECK(c.rowPtr == expected.rowPtr && c.colIdx == expected.colIdx);
    CHECK(near(c.vals, expected.vals, tol));
}

inline void checkMatrix(const CscMatrix &c, const CooMatrix &expectedCoo, const float tol) {
    const CscMatrix expected = coo2csc(expectedCoo);
    CHECK(isValid(c));
    CHECK(c.rows == expected.rows && c.cols == expected.cols);
    CHECK(c.colPtr == expected.colPtr && c.rowIdx == expected.rowIdx);
    CHECK(near(c.vals, expected.vals, tol));
}
