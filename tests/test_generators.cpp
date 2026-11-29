// Correctness tests for random data generators (structure, nnz statistics, seeding)

#include <cmath>
#include <cstdlib>
#include <vector>

#include "conversions.h"
#include "formats.h"
#include "generators.h"
#include "test_framework.h"

TEST(generators, random_coo) {
    // edge densities: d = 0 -> empty, d = 1 -> every position filled
    CHECK(generateRandomCoo(10, 20, 0.0, 1).nnz() == 0);
    const CooMatrix full = generateRandomCoo(10, 20, 1.0, 1);
    CHECK(isValid(full));
    CHECK(full.nnz() == 10 * 20);

    const int rows = 2000, cols = 3000;
    const double d = 0.01;
    const CooMatrix m = generateRandomCoo(rows, cols, d, 42);
    CHECK(isValid(m));
    CHECK(m.rows == rows && m.cols == cols);

    // nnz ~ B(rows*cols, d): sigma <= sqrt(E), so 5 sigma is never exceeded in practice
    const double expected = d * rows * cols;
    CHECK(std::fabs(m.nnz() - expected) < 5.0 * std::sqrt(expected));

    // same seed -> identical matrix, different seed -> different matrix
    const CooMatrix same = generateRandomCoo(rows, cols, d, 42);
    CHECK(m.rowIdx == same.rowIdx && m.colIdx == same.colIdx && m.vals == same.vals);
    CHECK(m.colIdx != generateRandomCoo(rows, cols, d, 43).colIdx);

    // generated matrix survives both conversions
    CHECK(isValid(coo2csr(m)));
    CHECK(isValid(coo2csc(m)));

    CHECK_THROWS(generateRandomCoo(0, 10, 0.5, 1));
    CHECK_THROWS(generateRandomCoo(10, 10, 1.5, 1));
    CHECK_THROWS(generateRandomCoo(10, 10, std::nan(""), 1));
}

TEST(generators, banded_coo) {
    // k = 0, fill = 1 -> exactly the full diagonal
    const CooMatrix diag = generateBandedCoo(50, 0, 1.0, 1);
    CHECK(isValid(diag));
    CHECK(diag.nnz() == 50);
    for (int i = 0; i < diag.nnz(); ++i) CHECK(diag.rowIdx[i] == diag.colIdx[i]);

    // k >= n - 1, fill = 1 -> band covers the whole matrix
    CHECK(generateBandedCoo(7, 100, 1.0, 1).nnz() == 7 * 7);

    // fill = 1: exact count n(2k+1) - k(k+1) (two cut-off triangles in the corners)
    const int n = 100, k = 3;
    CHECK(generateBandedCoo(n, k, 1.0, 1).nnz() == n * (2 * k + 1) - k * (k + 1));

    // partial fill: every entry inside the band, nnz close to the expected value
    const CooMatrix m = generateBandedCoo(5000, 10, 0.3, 7);
    CHECK(isValid(m));
    bool inBand = true;
    for (int i = 0; i < m.nnz(); ++i) inBand &= std::abs(m.rowIdx[i] - m.colIdx[i]) <= 10;
    CHECK(inBand);
    const double expected = 0.3 * (5000.0 * 21 - 10 * 11);
    CHECK(std::fabs(m.nnz() - expected) < 5.0 * std::sqrt(expected));

    CHECK(isValid(coo2csr(m)));
    CHECK(isValid(coo2csc(m)));

    CHECK_THROWS(generateBandedCoo(0, 1, 0.5, 1));
    CHECK_THROWS(generateBandedCoo(10, -1, 0.5, 1));
    CHECK_THROWS(generateBandedCoo(10, 1, -0.1, 1));
}

TEST(generators, dense_vector) {
    const std::vector<float> x = generateDenseVector(1000, 5);
    CHECK(x.size() == 1000);
    CHECK(x == generateDenseVector(1000, 5));
    bool inRange = true;
    for (const float v : x) inRange &= (v >= 0.1f && v < 1.0f);
    CHECK(inRange);
    CHECK_THROWS(generateDenseVector(0, 1));
}
