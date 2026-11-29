#pragma once

// Shared test fixtures.

#include <utility>
#include <vector>

#include "formats.h"

/// Builds a COO matrix from explicit arrays (test data is written out by hand)
inline CooMatrix makeCoo(const int rows, const int cols, std::vector<int> r, std::vector<int> c,
                         std::vector<float> v) {
    CooMatrix m(rows, cols);
    m.rowIdx = std::move(r);
    m.colIdx = std::move(c);
    m.vals = std::move(v);
    return m;
}

/// 4x4 example used across test files:
///     | 5 0 0 1 |
/// A = | 0 8 0 0 |
///     | 0 0 3 0 |
///     | 0 6 0 2 |
inline CooMatrix make4x4Example() {
    return makeCoo(4, 4,
                   {0, 0, 1, 2, 3, 3},
                   {0, 3, 1, 2, 1, 3},
                   {5, 1, 8, 3, 6, 2});
}
