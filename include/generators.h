#pragma once

#include <cstdint>
#include <vector>

#include "formats.h"

/// Random data generators (CPU). Sparse matrices are built directly in COO, row by row:
/// output is already sorted (COO invariant) and the dense form is never created.
/// Every generator takes a seed - same parameters + seed => identical output.

/// Random rows x cols matrix with density d in [0, 1]. Nnz per row ~ B(cols, d),
/// so expected nnz = d * rows * cols. Columns in a row are drawn without repetition.
/// Throws std::invalid_argument on bad parameters or nnz overflowing int.
CooMatrix generateRandomCoo(int rows, int cols, double density, uint64_t seed);

/// Banded n x n matrix: a_ij may be non-zero only if |i - j| <= bandWidth, each band
/// position is filled with probability fill in [0, 1]. Expected nnz ~ n * (2k + 1) * p.
/// Throws std::invalid_argument on bad parameters or nnz overflowing int.
CooMatrix generateBandedCoo(int n, int bandWidth, double fill, uint64_t seed);

/// Dense random vector x of the given size (input for SpMV).
/// Throws std::invalid_argument if size <= 0.
std::vector<float> generateDenseVector(int size, uint64_t seed);
