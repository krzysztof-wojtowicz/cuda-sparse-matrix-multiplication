// Tests for the GPU exclusive scan (scan.cuh) vs a sequential CPU scan.

#include <vector>

#include "cuda_utils.cuh"
#include "scan.cuh"
#include "test_framework.h"

namespace {

/// Scans `in` on the GPU and compares the result and the total with a CPU scan.
void checkScan(const std::vector<int> &in) {
    std::vector<int> expected(in.size());
    int sum = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        expected[i] = sum;
        sum += in[i];
    }

    DeviceBuffer<int> d;
    d.copyFromHost(in);
    CHECK(exclusiveScanGpu(d) == sum);

    std::vector<int> out;
    d.copyToHost(out);
    CHECK(out == expected);
}

} // namespace

// Blelloch's example: (3 1 7 0 4 1 6 3) -> (0 3 4 11 11 15 16 22), total 25
TEST(scan, blelloch_example) {
    checkScan({3, 1, 7, 0, 4, 1, 6, 3});
}

// n = 0 must not launch anything
TEST(scan, empty) {
    checkScan({});
}

// 513: second tile with one element; 300000 > 512^2: the recursion goes two levels deep
TEST(scan, multiple_tiles) {
    for (const int n : {513, 300000}) {
        std::vector<int> in(n);
        for (int i = 0; i < n; ++i) in[i] = i % 7;
        checkScan(in);
    }
}
