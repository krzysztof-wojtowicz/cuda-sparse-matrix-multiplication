// Tests for random data generators: valid structure, nnz close to expected, seeding

#include <cmath>
#include <cstdlib>

#include "conversions.h"
#include "generators.h"
#include "test_framework.h"

TEST(generators, random_coo) {
    const int rows = 2000, cols = 3000;
    const double d = 0.01;
    const CooMatrix m = generateRandomCoo(rows, cols, d, 42);
    CHECK(isValid(m));
    CHECK(m.rows == rows && m.cols == cols);

    // nnz ~ Binomial(rows*cols, d): sigma <= sqrt(E), 5 sigma is never exceeded in practice
    const double expected = d * rows * cols;
    CHECK(std::fabs(m.nnz() - expected) < 5.0 * std::sqrt(expected));

    // same seed -> identical matrix
    CHECK(m.colIdx == generateRandomCoo(rows, cols, d, 42).colIdx);
}

TEST(generators, banded_coo) {
    const int n = 5000, k = 10;
    const double fill = 0.3;
    const CooMatrix m = generateBandedCoo(n, k, fill, 7);
    CHECK(isValid(m));

    // every entry inside the band |i - j| <= k
    bool inBand = true;
    for (int i = 0; i < m.nnz(); ++i) inBand &= std::abs(m.rowIdx[i] - m.colIdx[i]) <= k;
    CHECK(inBand);

    // band has n(2k+1) - k(k+1) positions (two cut-off corner triangles)
    const double expected = fill * (n * (2.0 * k + 1) - k * (k + 1));
    CHECK(std::fabs(m.nnz() - expected) < 5.0 * std::sqrt(expected));
}
