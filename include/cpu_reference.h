#pragma once

#include <vector>

#include "formats.h"

/// Sequential CPU reference implementations of SpMV, one per storage format.
/// Purpose:
///   1. correctness baseline - every GPU result is compared against these,
///   2. CPU timing baseline - "sequential vs parallel" comparison required by the course.
/// All functions assume valid inputs (see isValid in conversions.h) and throw
/// std::invalid_argument on dimension mismatch.

// ---------------------------------------------------------------------------
// SpMV: y = A * x
//   A is rows x cols, x has cols elements, y gets rows elements.
//   y is an output parameter (not a return value), so a benchmark loop can reuse
//   the same buffer and the measured time does not include allocation.
//   Every function resizes y to A.rows and fully overwrites it.
// ---------------------------------------------------------------------------

/// COO: one pass over nnz entries, y[rowIdx[k]] += vals[k] * x[colIdx[k]].
/// The function zeroes y itself first (scatter-style accumulation, like the GPU atomic version).
void spmvCoo(const CooMatrix &a, const std::vector<float> &x, std::vector<float> &y);

/// CSR: for each row i, y[i] = dot(row i, x) over rowPtr[i] .. rowPtr[i+1].
/// Gather-style: each y[i] is written exactly once, no zeroing needed.
void spmvCsr(const CsrMatrix &a, const std::vector<float> &x, std::vector<float> &y);

/// CSC: for each column j, scatter vals[k] * x[j] into y[rowIdx[k]].
/// The function zeroes y itself first (scatter-style, like the GPU atomic version).
void spmvCsc(const CscMatrix &a, const std::vector<float> &x, std::vector<float> &y);