#pragma once

#include "formats.h"

/// Conversion from COO to CSR format, happening on CPU
CsrMatrix coo2csr(const CooMatrix& coo);
/// Conversion from COO to CSC format, happening on CPU
CscMatrix coo2csc(const CooMatrix& coo);

/// Checks if a given matrix has a valid format (sorted, etc.)
bool isValid(const CooMatrix& m);
bool isValid(const CsrMatrix& m);
bool isValid(const CscMatrix& m);