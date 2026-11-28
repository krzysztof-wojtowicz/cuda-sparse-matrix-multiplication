// Correctness tests for host formats, conversions and generators (pure C++, no GPU)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "conversions.h"
#include "formats.h"
#include "generators.h"

namespace {

int gFailures = 0;

// Records a failure with its location but keeps running, so one run reports all problems
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++gFailures;                                                         \
        }                                                                        \
    } while (0)

// Passes if the call throws std::invalid_argument (generators' parameter validation)
#define CHECK_THROWS(expr)                                                       \
    do {                                                                         \
        bool thrown = false;                                                     \
        try { (void)(expr); } catch (const std::invalid_argument &) { thrown = true; } \
        if (!thrown) {                                                           \
            std::printf("  FAIL %s:%d: no throw: %s\n", __FILE__, __LINE__, #expr); \
            ++gFailures;                                                         \
        }                                                                        \
    } while (0)

/// Builds a COO matrix from explicit arrays (test data is written out by hand)
CooMatrix makeCoo(int rows, int cols, std::vector<int> r, std::vector<int> c, std::vector<float> v) {
    CooMatrix m(rows, cols);
    m.rowIdx = std::move(r);
    m.colIdx = std::move(c);
    m.vals = std::move(v);
    return m;
}

// ---------------------------------------------------------------------------
// Hand-checked examples
// ---------------------------------------------------------------------------

// 4x4 example, expected CSR/CSC arrays computed by hand:
//     | 5 0 0 1 |
// A = | 0 8 0 0 |
//     | 0 0 3 0 |
//     | 0 6 0 2 |
void test4x4() {
    const CooMatrix coo = makeCoo(4, 4,
                                  {0, 0, 1, 2, 3, 3},
                                  {0, 3, 1, 2, 1, 3},
                                  {5, 1, 8, 3, 6, 2});
    CHECK(isValid(coo));

    const CsrMatrix csr = coo2Csr(coo);
    CHECK(isValid(csr));
    CHECK(csr.rows == 4 && csr.cols == 4);
    CHECK((csr.rowPtr == std::vector<int>{0, 2, 3, 4, 6}));
    CHECK((csr.colIdx == std::vector<int>{0, 3, 1, 2, 1, 3}));
    CHECK((csr.vals == std::vector<float>{5, 1, 8, 3, 6, 2}));

    // CSC groups by column: col0 {(0,5)}, col1 {(1,8),(3,6)}, col2 {(2,3)}, col3 {(0,1),(3,2)}
    const CscMatrix csc = coo2Csc(coo);
    CHECK(isValid(csc));
    CHECK(csc.rows == 4 && csc.cols == 4);
    CHECK((csc.colPtr == std::vector<int>{0, 1, 3, 4, 6}));
    CHECK((csc.rowIdx == std::vector<int>{0, 1, 3, 2, 0, 3}));
    CHECK((csc.vals == std::vector<float>{5, 8, 6, 3, 1, 2}));
}

// Empty row and empty column - pointer arrays must repeat the offset (zero-length segment):
//     | 0 0 4 |
// A = | 0 0 0 |   <- row 1 empty
//     | 7 0 0 |
//         ^ column 1 empty
void testEmptyRowAndColumn() {
    const CooMatrix coo = makeCoo(3, 3, {0, 2}, {2, 0}, {4, 7});

    const CsrMatrix csr = coo2Csr(coo);
    CHECK(isValid(csr));
    CHECK((csr.rowPtr == std::vector<int>{0, 1, 1, 2}));
    CHECK((csr.colIdx == std::vector<int>{2, 0}));
    CHECK((csr.vals == std::vector<float>{4, 7}));

    const CscMatrix csc = coo2Csc(coo);
    CHECK(isValid(csc));
    CHECK((csc.colPtr == std::vector<int>{0, 1, 1, 2}));
    CHECK((csc.rowIdx == std::vector<int>{2, 0}));
    CHECK((csc.vals == std::vector<float>{7, 4}));
}

// Non-square 2x3 matrix - catches rows/cols mix-ups in pointer array sizes
//     | 0 1 2 |
// A = | 3 0 0 |
void testNonSquare() {
    const CooMatrix coo = makeCoo(2, 3, {0, 0, 1}, {1, 2, 0}, {1, 2, 3});

    const CsrMatrix csr = coo2Csr(coo);
    CHECK(isValid(csr));
    CHECK((csr.rowPtr == std::vector<int>{0, 2, 3}));

    const CscMatrix csc = coo2Csc(coo);
    CHECK(isValid(csc));
    CHECK((csc.colPtr == std::vector<int>{0, 1, 2, 3}));
    CHECK((csc.rowIdx == std::vector<int>{1, 0, 0}));
    CHECK((csc.vals == std::vector<float>{3, 1, 2}));
}

// isValid must reject broken matrices, otherwise the other tests prove nothing
void testIsValidRejects() {
    CHECK(!isValid(makeCoo(2, 2, {1, 0}, {0, 0}, {1, 2})));      // rows not sorted
    CHECK(!isValid(makeCoo(2, 2, {0, 0}, {1, 0}, {1, 2})));      // cols not sorted in a row
    CHECK(!isValid(makeCoo(2, 2, {0, 0}, {1, 1}, {1, 2})));      // duplicate entry
    CHECK(!isValid(makeCoo(2, 2, {0, 2}, {0, 0}, {1, 2})));      // row out of range
    CHECK(!isValid(makeCoo(2, 2, {0}, {0, 1}, {1})));            // SoA arrays of different size

    CsrMatrix csr(2, 2);
    csr.rowPtr = {0, 2, 1};                                      // decreasing rowPtr
    csr.colIdx = {0, 1};
    csr.vals = {1, 2};
    CHECK(!isValid(csr));
}

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------

void testRandomGenerator() {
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
    CHECK(isValid(coo2Csr(m)));
    CHECK(isValid(coo2Csc(m)));

    CHECK_THROWS(generateRandomCoo(0, 10, 0.5, 1));
    CHECK_THROWS(generateRandomCoo(10, 10, 1.5, 1));
    CHECK_THROWS(generateRandomCoo(10, 10, std::nan(""), 1));
}

void testBandedGenerator() {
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

    CHECK(isValid(coo2Csr(m)));
    CHECK(isValid(coo2Csc(m)));

    CHECK_THROWS(generateBandedCoo(0, 1, 0.5, 1));
    CHECK_THROWS(generateBandedCoo(10, -1, 0.5, 1));
    CHECK_THROWS(generateBandedCoo(10, 1, -0.1, 1));
}

void testDenseVector() {
    const std::vector<float> x = generateDenseVector(1000, 5);
    CHECK(x.size() == 1000);
    CHECK(x == generateDenseVector(1000, 5));
    bool inRange = true;
    for (const float v : x) inRange &= (v >= 0.1f && v < 1.0f);
    CHECK(inRange);
    CHECK_THROWS(generateDenseVector(0, 1));
}

} // namespace

int main() {
    const std::vector<std::pair<const char *, std::function<void()>>> tests = {
        {"4x4 example", test4x4},
        {"empty row and column", testEmptyRowAndColumn},
        {"non-square", testNonSquare},
        {"isValid rejects broken input", testIsValidRejects},
        {"random generator", testRandomGenerator},
        {"banded generator", testBandedGenerator},
        {"dense vector", testDenseVector},
    };

    for (const auto &[name, fn] : tests) {
        const int before = gFailures;
        fn();
        std::printf("[%s] %s\n", gFailures == before ? " OK " : "FAIL", name);
    }

    std::printf("%s (%d failed checks)\n", gFailures == 0 ? "ALL PASSED" : "FAILURES", gFailures);
    return gFailures == 0 ? 0 : 1;
}
