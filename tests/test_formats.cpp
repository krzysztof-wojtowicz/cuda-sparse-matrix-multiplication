// Correctness tests for host formats: conversions COO -> CSR / CSC and isValid

#include <vector>

#include "conversions.h"
#include "formats.h"
#include "test_framework.h"
#include "test_helpers.h"

// 4x4 example (see make4x4Example), expected CSR/CSC arrays computed by hand
TEST(formats, example_4x4) {
    const CooMatrix coo = make4x4Example();
    CHECK(isValid(coo));

    const CsrMatrix csr = coo2csr(coo);
    CHECK(isValid(csr));
    CHECK(csr.rows == 4 && csr.cols == 4);
    CHECK((csr.rowPtr == std::vector<int>{0, 2, 3, 4, 6}));
    CHECK((csr.colIdx == std::vector<int>{0, 3, 1, 2, 1, 3}));
    CHECK((csr.vals == std::vector<float>{5, 1, 8, 3, 6, 2}));

    // CSC groups by column: col0 {(0,5)}, col1 {(1,8),(3,6)}, col2 {(2,3)}, col3 {(0,1),(3,2)}
    const CscMatrix csc = coo2csc(coo);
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
TEST(formats, empty_row_and_column) {
    const CooMatrix coo = makeCoo(3, 3, {0, 2}, {2, 0}, {4, 7});

    const CsrMatrix csr = coo2csr(coo);
    CHECK(isValid(csr));
    CHECK((csr.rowPtr == std::vector<int>{0, 1, 1, 2}));
    CHECK((csr.colIdx == std::vector<int>{2, 0}));
    CHECK((csr.vals == std::vector<float>{4, 7}));

    const CscMatrix csc = coo2csc(coo);
    CHECK(isValid(csc));
    CHECK((csc.colPtr == std::vector<int>{0, 1, 1, 2}));
    CHECK((csc.rowIdx == std::vector<int>{2, 0}));
    CHECK((csc.vals == std::vector<float>{7, 4}));
}

// Non-square 2x3 matrix - catches rows/cols mix-ups in pointer array sizes
//     | 0 1 2 |
// A = | 3 0 0 |
TEST(formats, non_square) {
    const CooMatrix coo = makeCoo(2, 3, {0, 0, 1}, {1, 2, 0}, {1, 2, 3});

    const CsrMatrix csr = coo2csr(coo);
    CHECK(isValid(csr));
    CHECK((csr.rowPtr == std::vector<int>{0, 2, 3}));

    const CscMatrix csc = coo2csc(coo);
    CHECK(isValid(csc));
    CHECK((csc.colPtr == std::vector<int>{0, 1, 2, 3}));
    CHECK((csc.rowIdx == std::vector<int>{1, 0, 0}));
    CHECK((csc.vals == std::vector<float>{3, 1, 2}));
}

// isValid must reject broken matrices, otherwise the other tests prove nothing
TEST(formats, is_valid_rejects_broken_input) {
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
