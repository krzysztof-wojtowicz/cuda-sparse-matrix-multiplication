#pragma once

#include "formats.h"

/// Conversion from COO to CSR format
CsrMatrix coo2Csr(const CooMatrix& coo);
/// Conversion from COO to CSC format
CscMatrix coo2Csc(const CooMatrix& coo);

/// Checks if a given matrix has a valid format (sorted, etc.)
bool isValid(const CooMatrix& m);
bool isValid(const CsrMatrix& m);
bool isValid(const CscMatrix& m);