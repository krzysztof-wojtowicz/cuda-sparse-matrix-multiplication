#include "generators.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

// Value range for all generated data. Positive on purpose: with mixed signs sums can
// cancel to ~0 and the relative-error check (GPU vs CPU) would report false failures.
constexpr float kGenMinValue = 0.1f;
constexpr float kGenMaxValue = 1.0f;

// Largest nnz that fits the int index type used by all formats
constexpr int64_t kMaxNnz = INT_MAX;

// How many standard deviations above the expected nnz we reserve (see reserveExpected)
constexpr double kReserveSigmas = 4.0;

// mt19937_64: fast, good quality, deterministic for a seed on every platform
using Rng = std::mt19937_64;

/// Appends one COO entry; throws if nnz would overflow int (nnz is random, so it is checked here)
void appendEntry(CooMatrix &m, const int row, const int col, const float val) {
    if (static_cast<int64_t>(m.vals.size()) >= kMaxNnz) {
        throw std::invalid_argument("generator: nnz exceeds INT_MAX, use smaller matrix or density");
    }
    m.rowIdx.push_back(row);
    m.colIdx.push_back(col);
    m.vals.push_back(val);
}

/// Reserves COO arrays for the expected nnz, so push_back almost never reallocates.
/// nnz is a sum of independent Bernoulli trials => std dev <= sqrt(E). Reserving
/// E + 4 * sqrt(E) makes exceeding it very unlikely while wasting little memory.
void reserveExpected(CooMatrix &m, const double expectedNnz) {
    const double withMargin = expectedNnz + kReserveSigmas * std::sqrt(expectedNnz);
    const auto n = static_cast<size_t>(std::min(withMargin, static_cast<double>(kMaxNnz)));
    m.rowIdx.reserve(n);
    m.colIdx.reserve(n);
    m.vals.reserve(n);
}

} // namespace

CooMatrix generateRandomCoo(const int rows, const int cols, const double density, const uint64_t seed) {
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("generateRandomCoo: rows and cols must be > 0");
    if (!(density >= 0.0 && density <= 1.0)) // negated form also rejects NaN
        throw std::invalid_argument("generateRandomCoo: density must be in [0, 1]");

    // rows * cols overflows int, so compute in double
    const double expectedNnz = density * static_cast<double>(rows) * static_cast<double>(cols);
    if (expectedNnz > static_cast<double>(kMaxNnz))
        throw std::invalid_argument("generateRandomCoo: expected nnz exceeds INT_MAX");

    Rng rng(seed);
    std::binomial_distribution<int> rowCountDist(cols, density);
    std::uniform_real_distribution<float> valDist(kGenMinValue, kGenMaxValue);

    CooMatrix m(rows, cols);
    reserveExpected(m, expectedNnz);

    // stamp[c] == r + 1 <=> column c already chosen in row r; avoids clearing per row
    std::vector<int> stamp(cols, 0);
    std::vector<int> rowCols; // columns of the current row, reused between rows

    for (int r = 0; r < rows; ++r) {
        const int k = rowCountDist(rng); // nnz in this row
        const int mark = r + 1;

        // Floyd's algorithm: k distinct columns from [0, cols) in exactly k draws.
        // If t is taken, take j instead (j is always free - earlier draws were < j).
        rowCols.clear();
        for (int j = cols - k; j < cols; ++j) {
            const int t = std::uniform_int_distribution<int>(0, j)(rng);
            const int chosen = (stamp[t] == mark) ? j : t;
            stamp[chosen] = mark;
            rowCols.push_back(chosen);
        }

        // Floyd's output is unordered - sort to keep the COO invariant
        std::sort(rowCols.begin(), rowCols.end());

        for (const int c : rowCols) {
            appendEntry(m, r, c, valDist(rng));
        }
    }

    return m;
}

CooMatrix generateBandedCoo(const int n, const int bandWidth, const double fill, const uint64_t seed) {
    if (n <= 0) throw std::invalid_argument("generateBandedCoo: n must be > 0");
    if (bandWidth < 0) throw std::invalid_argument("generateBandedCoo: bandWidth must be >= 0");
    if (!(fill >= 0.0 && fill <= 1.0)) // negated form also rejects NaN
        throw std::invalid_argument("generateBandedCoo: fill must be in [0, 1]");

    // band wider than n - 1 covers the whole matrix anyway
    const int k = std::min(bandWidth, n - 1);

    // upper estimate (ignores the cut-off corners), computed in double
    const double expectedNnz = static_cast<double>(n) * (2.0 * k + 1.0) * fill;
    if (expectedNnz > static_cast<double>(kMaxNnz))
        throw std::invalid_argument("generateBandedCoo: expected nnz exceeds INT_MAX");

    Rng rng(seed);
    std::bernoulli_distribution inBand(fill);
    std::uniform_real_distribution<float> valDist(kGenMinValue, kGenMaxValue);

    CooMatrix m(n, n);
    reserveExpected(m, expectedNnz);

    // Row by row, left to right => sorted output; cost O(n * (2k + 1)), not O(n^2)
    for (int i = 0; i < n; ++i) {
        // |i - j| <= k  <=>  i-k <= j <= i+k, clipped to [0, n-1]; i + k in int64 to avoid overflow
        const int colBegin = std::max(0, i - k);
        const int colEnd = static_cast<int>(std::min<int64_t>(n - 1, static_cast<int64_t>(i) + k));
        for (int j = colBegin; j <= colEnd; ++j) {
            if (inBand(rng)) {
                appendEntry(m, i, j, valDist(rng));
            }
        }
    }

    return m;
}

std::vector<float> generateDenseVector(const int size, const uint64_t seed) {
    if (size <= 0) throw std::invalid_argument("generateDenseVector: size must be > 0");

    Rng rng(seed);
    std::uniform_real_distribution<float> valDist(kGenMinValue, kGenMaxValue);

    std::vector<float> x(size);
    for (float &v : x) v = valDist(rng);
    return x;
}
