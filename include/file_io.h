#pragma once

// Reading and writing matrices / vectors as text files.
//
// Matrix (COO):                     Vector:
//   rows, cols, nnz                   size
//   row, col, value    (nnz lines)    value    (size lines, zeros stored explicitly)
//
// Indices are 0-based, entries sorted by (row, col). Both LF and CRLF line
// endings are accepted. Values are written with 4 decimal places.
// Errors (missing file, malformed data, write error) throw std::runtime_error
// with the file name and line.

#include <string>
#include <vector>

#include "formats.h"

/// Reads a COO matrix; the result satisfies the COO invariant (isValid).
CooMatrix readCooFile(const std::string &path);

/// Writes a COO matrix (same format as readCooFile).
void writeCooFile(const std::string &path, const CooMatrix &m);

/// Reads a dense vector.
std::vector<float> readVectorFile(const std::string &path);

/// Writes a dense vector (same format as readVectorFile).
void writeVectorFile(const std::string &path, const std::vector<float> &v);
