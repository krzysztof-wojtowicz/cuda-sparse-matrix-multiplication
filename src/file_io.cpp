// Text file I/O with plain fscanf / fprintf. See file_io.h for the formats.

#include "file_io.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

/// Closes the file when it goes out of scope, so a throw cannot leak it.
struct FileCloser {
    void operator()(std::FILE *f) const { std::fclose(f); }
};
using FilePtr = std::unique_ptr<std::FILE, FileCloser>;

FilePtr openFile(const std::string &path, const char *mode) {
    FilePtr f(std::fopen(path.c_str(), mode));
    if (!f) throw std::runtime_error(path + ": cannot open file");
    return f;
}

[[noreturn]] void fail(const std::string &path, const std::string &message) {
    throw std::runtime_error(path + ": " + message);
}

/// Error message for entry k (0-based); the header is line 1, so entry k is line k + 2.
std::string entry(const int64_t k) {
    return "entry " + std::to_string(k + 1) + " (line " + std::to_string(k + 2) + ")";
}

/// After the last expected value only whitespace may follow; anything else means
/// the count in the header does not match the data.
void expectEnd(std::FILE *f, const std::string &path) {
    char c = 0;
    // " %c" skips whitespace (incl. '\r' of CRLF files) and reads one character
    if (std::fscanf(f, " %c", &c) != EOF)
        fail(path, "more data than declared in the header");
}

/// Values below half of the last printed digit are written as 0 (no "-0.0000").
constexpr float kPrintZero = 0.5e-4f;

float printable(const float v) { return std::fabs(v) < kPrintZero ? 0.0f : v; }

/// fprintf / fclose report errors (e.g. disk full) only through return values.
void finishWrite(FilePtr f, const std::string &path) {
    const bool writeError = std::ferror(f.get()) != 0;
    if (std::fclose(f.release()) != 0 || writeError) fail(path, "write error");
}

} // namespace

CooMatrix readCooFile(const std::string &path) {
    const FilePtr f = openFile(path, "r");

    // Header "rows, cols, nnz"; a space in the format matches any whitespace, also none.
    int rows = 0, cols = 0, nnz = 0;
    if (std::fscanf(f.get(), " %d , %d , %d", &rows, &cols, &nnz) != 3)
        fail(path, "bad header, expected 'rows, cols, nnz'");
    if (rows < 0 || cols < 0 || nnz < 0)
        fail(path, "negative size in the header");
    if (static_cast<int64_t>(nnz) > static_cast<int64_t>(rows) * cols)
        fail(path, "nnz larger than rows * cols");

    CooMatrix m(rows, cols);
    m.rowIdx.resize(nnz);
    m.colIdx.resize(nnz);
    m.vals.resize(nnz);

    for (int k = 0; k < nnz; ++k) {
        int r = 0, c = 0;
        float v = 0.0f;
        if (std::fscanf(f.get(), " %d , %d , %f", &r, &c, &v) != 3)
            fail(path, entry(k) + ": expected 'row, col, value' (fewer entries than nnz?)");
        if (r < 0 || r >= rows || c < 0 || c >= cols)
            fail(path, entry(k) + ": index out of range");

        // COO invariant (sorted, no duplicates), checked here to report the line
        if (k > 0) {
            const int pr = m.rowIdx[k - 1], pc = m.colIdx[k - 1];
            if (r < pr || (r == pr && c <= pc))
                fail(path, entry(k) + ": entries not sorted by (row, col) or duplicated");
        }
        m.rowIdx[k] = r;
        m.colIdx[k] = c;
        m.vals[k] = v;
    }
    expectEnd(f.get(), path);
    return m;
}

void writeCooFile(const std::string &path, const CooMatrix &m) {
    FilePtr f = openFile(path, "w");
    std::fprintf(f.get(), "%d, %d, %d\n", m.rows, m.cols, m.nnz());
    for (int k = 0; k < m.nnz(); ++k)
        std::fprintf(f.get(), "%d, %d, %.4f\n", m.rowIdx[k], m.colIdx[k],
                     static_cast<double>(printable(m.vals[k])));
    finishWrite(std::move(f), path);
}

std::vector<float> readVectorFile(const std::string &path) {
    const FilePtr f = openFile(path, "r");

    int size = 0;
    if (std::fscanf(f.get(), " %d", &size) != 1 || size < 0)
        fail(path, "bad header, expected the number of elements");

    std::vector<float> v(size);
    for (int i = 0; i < size; ++i)
        if (std::fscanf(f.get(), " %f", &v[i]) != 1)
            fail(path, "element " + std::to_string(i + 1) + " (line " + std::to_string(i + 2) +
                           "): expected a number (fewer elements than declared?)");
    expectEnd(f.get(), path);
    return v;
}

void writeVectorFile(const std::string &path, const std::vector<float> &v) {
    if (v.size() > static_cast<size_t>(INT_MAX)) fail(path, "vector too long");
    FilePtr f = openFile(path, "w");
    std::fprintf(f.get(), "%d\n", static_cast<int>(v.size()));
    for (const float x : v) std::fprintf(f.get(), "%.4f\n", static_cast<double>(printable(x)));
    finishWrite(std::move(f), path);
}
