#pragma once

// Random data generators (CPU), deterministic for a given seed.
// Matrices are built directly in sorted COO (no dense form).
// Throw std::invalid_argument on bad parameters or nnz > INT_MAX.

#include <cstdint>
#include <vector>

#include "formats.h"

/// rows x cols, each entry non-zero with probability density.
/// Expected nnz = density * rows * cols.
CooMatrix generateRandomCoo(int rows, int cols, double density, uint64_t seed);

/// n x n, a_ij may be non-zero only if |i - j| <= bandWidth; each band
/// position filled with probability fill. Expected nnz ~ n * (2 * bandWidth + 1) * fill.
CooMatrix generateBandedCoo(int n, int bandWidth, double fill, uint64_t seed);

/// Dense random vector (SpMV input).
std::vector<float> generateDenseVector(int size, uint64_t seed);
