// Tests for format conversions COO -> CSR / CSC (expected arrays computed by hand)

#include <vector>

#include "conversions.h"
#include "test_framework.h"
#include "test_helpers.h"

TEST(formats, example_4x4) {
    const CooMatrix coo = example4x4();

    const CsrMatrix csr = coo2csr(coo);
    CHECK(isValid(csr));
    CHECK((csr.rowPtr == std::vector<int>{0, 2, 3, 4, 6}));
    CHECK((csr.colIdx == std::vector<int>{0, 3, 1, 2, 1, 3}));
    CHECK((csr.vals == std::vector<float>{5, 1, 8, 3, 6, 2}));

    // CSC groups by column: col0 {5}, col1 {8, 6}, col2 {3}, col3 {1, 2}
    const CscMatrix csc = coo2csc(coo);
    CHECK(isValid(csc));
    CHECK((csc.colPtr == std::vector<int>{0, 1, 3, 4, 6}));
    CHECK((csc.rowIdx == std::vector<int>{0, 1, 3, 2, 0, 3}));
    CHECK((csc.vals == std::vector<float>{5, 8, 6, 3, 1, 2}));
}

// Empty row / column = repeated offset in the pointer array (zero-length segment);
// non-square shape catches rows/cols mix-ups in the pointer array sizes.
TEST(formats, edge_cases) {
    const CooMatrix coo = edgeCaseExample();

    const CsrMatrix csr = coo2csr(coo);
    CHECK(isValid(csr));
    CHECK((csr.rowPtr == std::vector<int>{0, 1, 1, 3}));  // row 1 empty
    CHECK((csr.colIdx == std::vector<int>{2, 0, 3}));
    CHECK((csr.vals == std::vector<float>{4, 7, 1}));

    const CscMatrix csc = coo2csc(coo);
    CHECK(isValid(csc));
    CHECK((csc.colPtr == std::vector<int>{0, 1, 1, 2, 3}));  // column 1 empty
    CHECK((csc.rowIdx == std::vector<int>{2, 0, 2}));
    CHECK((csc.vals == std::vector<float>{7, 4, 1}));
}
