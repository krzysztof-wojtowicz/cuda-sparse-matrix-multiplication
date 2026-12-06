// Tests for file_io: formats, round trips, rejection of malformed input.

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "conversions.h"
#include "file_io.h"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

/// Path of a scratch file in the system temp directory (not in the source tree).
std::string tempPath(const std::string &name) {
    return (std::filesystem::temp_directory_path() / ("sparse_mm_test_" + name)).string();
}

/// Writes `text` byte for byte (binary mode keeps "\r\n" as is) and returns the path.
std::string writeText(const std::string &name, const std::string &text) {
    const std::string path = tempPath(name);
    std::ofstream(path, std::ios::binary) << text;
    return path;
}

std::string readText(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// true if reading `text` as a matrix throws std::runtime_error.
bool cooRejected(const std::string &text) {
    const std::string path = writeText("bad.csv", text);
    bool thrown = false;
    try {
        (void)readCooFile(path);
    } catch (const std::runtime_error &) {
        thrown = true;
    }
    std::remove(path.c_str());
    return thrown;
}

bool vectorRejected(const std::string &text) {
    const std::string path = writeText("bad_vec.csv", text);
    bool thrown = false;
    try {
        (void)readVectorFile(path);
    } catch (const std::runtime_error &) {
        thrown = true;
    }
    std::remove(path.c_str());
    return thrown;
}

} // namespace

// Same layout as the files in data/: ", " separators and CRLF line endings.
TEST(file_io, read_coo_crlf) {
    const std::string path =
        writeText("crlf.csv", "2, 3, 3\r\n0, 0, 1.5000\r\n0, 2, -0.39\r\n1, 1, 2\r\n");
    const CooMatrix m = readCooFile(path);
    std::remove(path.c_str());

    CHECK(m.rows == 2 && m.cols == 3);
    CHECK((m.rowIdx == std::vector<int>{0, 0, 1}));
    CHECK((m.colIdx == std::vector<int>{0, 2, 1}));
    CHECK((m.vals == std::vector<float>{1.5f, -0.39f, 2.0f}));
    CHECK(isValid(m));
}

// Exact output text: header, ", " separators, 4 decimals, LF, no "-0.0000".
TEST(file_io, write_coo_format) {
    const CooMatrix m = makeCoo(2, 3, {0, 1, 1}, {1, 0, 2}, {1.5f, -0.25f, -0.00001f});
    const std::string path = tempPath("out.csv");
    writeCooFile(path, m);
    const std::string text = readText(path);
    std::remove(path.c_str());

    CHECK(text == "2, 3, 3\n0, 1, 1.5000\n1, 0, -0.2500\n1, 2, 0.0000\n");
}

// Values with at most 4 decimals survive write + read exactly (as floats).
TEST(file_io, coo_round_trip) {
    const CooMatrix m = example4x4();
    const std::string path = tempPath("round.csv");
    writeCooFile(path, m);
    const CooMatrix back = readCooFile(path);
    std::remove(path.c_str());

    CHECK(back.rows == m.rows && back.cols == m.cols);
    CHECK(back.rowIdx == m.rowIdx && back.colIdx == m.colIdx && back.vals == m.vals);
}

// Empty matrix (nnz = 0) is valid.
TEST(file_io, coo_empty) {
    const std::string path = writeText("empty.csv", "3, 4, 0\n");
    const CooMatrix m = readCooFile(path);
    std::remove(path.c_str());
    CHECK(m.rows == 3 && m.cols == 4 && m.nnz() == 0);
}

TEST(file_io, coo_rejects_bad_input) {
    CHECK(cooRejected(""));                                  // no header
    CHECK(cooRejected("2, 2\n"));                            // incomplete header
    CHECK(cooRejected("-1, 2, 0\n"));                        // negative size
    CHECK(cooRejected("2, 2, 5\n"));                         // nnz > rows * cols
    CHECK(cooRejected("2, 2, 2\n0, 0, 1\n"));                // fewer entries than nnz
    CHECK(cooRejected("2, 2, 1\n0, 0, 1\n1, 1, 1\n"));       // more entries than nnz
    CHECK(cooRejected("2, 2, 1\n2, 0, 1\n"));                // row out of range
    CHECK(cooRejected("2, 2, 1\n0, -1, 1\n"));               // column out of range
    CHECK(cooRejected("2, 2, 2\n1, 0, 1\n0, 0, 1\n"));       // not sorted by row
    CHECK(cooRejected("2, 2, 2\n0, 1, 1\n0, 0, 1\n"));       // not sorted by column
    CHECK(cooRejected("2, 2, 2\n0, 1, 1\n0, 1, 2\n"));       // duplicate
    CHECK(cooRejected("2, 2, 1\n0, 0, abc\n"));              // not a number
    CHECK(cooRejected("2, 2, 1\n0; 0; 1\n"));                // wrong separator

    bool thrown = false;
    try {
        (void)readCooFile(tempPath("does_not_exist.csv"));
    } catch (const std::runtime_error &) {
        thrown = true;
    }
    CHECK(thrown);
}

TEST(file_io, vector_read_and_write) {
    const std::string in = writeText("vec.csv", "4\r\n0.5\r\n0\r\n-1.25\r\n0.0000\r\n");
    const std::vector<float> v = readVectorFile(in);
    std::remove(in.c_str());
    CHECK((v == std::vector<float>{0.5f, 0.0f, -1.25f, 0.0f}));

    const std::string out = tempPath("vec_out.csv");
    writeVectorFile(out, v);
    const std::string text = readText(out);
    std::remove(out.c_str());
    CHECK(text == "4\n0.5000\n0.0000\n-1.2500\n0.0000\n");  // zeros written explicitly
}

TEST(file_io, vector_rejects_bad_input) {
    CHECK(vectorRejected(""));
    CHECK(vectorRejected("-1\n"));
    CHECK(vectorRejected("3\n1\n2\n"));       // fewer elements
    CHECK(vectorRejected("1\n1\n2\n"));       // more elements
    CHECK(vectorRejected("2\n1\nx\n"));       // not a number
}

// The example files in data/ (path set by CMake): sizes from their headers,
// MC2 has only column 2 non-zero, MR2 only row 2.
TEST(file_io, example_files) {
    const std::string dir = SPARSE_MM_DATA_DIR;

    const CooMatrix mc2 = readCooFile(dir + "/MC2.csv");
    CHECK(mc2.rows == 1024 && mc2.cols == 1024 && mc2.nnz() == 1024);
    bool onlyColumn2 = true;
    for (const int c : mc2.colIdx) onlyColumn2 = onlyColumn2 && c == 2;
    CHECK(onlyColumn2);

    const CooMatrix mr2 = readCooFile(dir + "/MR2.csv");
    CHECK(mr2.rows == 1024 && mr2.cols == 1024 && mr2.nnz() == 1024);
    bool onlyRow2 = true;
    for (const int r : mr2.rowIdx) onlyRow2 = onlyRow2 && r == 2;
    CHECK(onlyRow2);

    const CooMatrix rnd1 = readCooFile(dir + "/RND1.csv");
    CHECK(rnd1.rows == 1023 && rnd1.cols == 999 && rnd1.nnz() == 10546);
    const CooMatrix rnd2 = readCooFile(dir + "/RND2.csv");
    CHECK(rnd2.rows == 999 && rnd2.cols == 1023 && rnd2.nnz() == 10669);

    // example vectors fit the matrices they are meant for
    CHECK(readVectorFile(dir + "/VEC1024.csv").size() == 1024);
    CHECK(readVectorFile(dir + "/VEC999.csv").size() == 999);
    CHECK(readVectorFile(dir + "/VEC1023.csv").size() == 1023);
}
