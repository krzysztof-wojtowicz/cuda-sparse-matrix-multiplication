#pragma once

// Format conversions and validation (CPU).

#include "formats.h"

/// COO -> CSR, O(nnz + rows). The input must be a valid (sorted) COO.
CsrMatrix coo2csr(const CooMatrix& coo);
/// COO -> CSC by counting sort on columns, O(nnz + cols). The input must be a valid COO.
CscMatrix coo2csc(const CooMatrix& coo);

/// true if the format invariant holds: consistent array sizes, indices in range,
/// sorted without duplicates (COO by (row, col), CSR / CSC within each row / column),
/// pointer array non-decreasing from 0 to nnz.
bool isValid(const CooMatrix& m);
bool isValid(const CsrMatrix& m);
bool isValid(const CscMatrix& m);