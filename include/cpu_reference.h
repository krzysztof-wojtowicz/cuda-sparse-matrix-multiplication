#pragma once

#include <vector>

#include "formats.h"

/// Sequential CPU implementations: correctness baseline for the GPU code
/// and CPU timing baseline. Inputs must be valid (see isValid in conversions.h).
/// Throw std::invalid_argument on dimension mismatch.

// ---------------------------------------------------------------------------
// SpMV: y = A * x
//   y is an output parameter, so benchmarks can reuse the buffer
//   (no allocation in the timed loop). It is resized to A.rows and overwritten.
// ---------------------------------------------------------------------------

/// COO: y[rowIdx[k]] += vals[k] * x[colIdx[k]] (zeroes y first).
void spmvCoo(const CooMatrix &a, const std::vector<float> &x, std::vector<float> &y);

/// CSR: y[i] = dot(row i, x); each y[i] written once.
void spmvCsr(const CsrMatrix &a, const std::vector<float> &x, std::vector<float> &y);

/// CSC: for each column j, y[rowIdx[k]] += vals[k] * x[j] (zeroes y first).
void spmvCsc(const CscMatrix &a, const std::vector<float> &x, std::vector<float> &y);

// ---------------------------------------------------------------------------
// SpGEMM: C = A * B   (m x k) * (k x n) -> (m x n), same format as inputs
//   Returned by value: nnz(C) is unknown in advance. C is valid (isValid);
//   entries summing to exactly 0.0f are kept, like in cuSPARSE.
//   Throws std::invalid_argument if a.cols != b.rows or nnz(C) > INT_MAX.
// ---------------------------------------------------------------------------

/// CSR: Gustavson, row by row: C(i,:) = sum_k A(i,k) * B(k,:).
CsrMatrix spgemmCsr(const CsrMatrix &a, const CsrMatrix &b);

/// CSC: column by column: C(:,j) = sum_k A(:,k) * B(k,j).
CscMatrix spgemmCsc(const CscMatrix &a, const CscMatrix &b);

/// COO: row by row like CSR; rows of B found by binary search in b.rowIdx.
CooMatrix spgemmCoo(const CooMatrix &a, const CooMatrix &b);
