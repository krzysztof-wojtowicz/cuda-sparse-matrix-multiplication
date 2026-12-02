// Tests for the cuSPARSE wrappers (cusparse_wrappers.cuh) vs the CPU reference.
// cuSPARSE itself is trusted - this checks OUR side: descriptors built with the right
// dimensions and arrays, the CSC transpose trick and the COO conversions.

#include <vector>

#include "conversions.h"
#include "cpu_reference.h"
#include "cusparse_wrappers.cuh"
#include "device_formats.cuh"
#include "generators.h"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

/// One handle for the whole suite, like in the benchmark (creating it is slow).
CusparseHandle &handle() {
    static CusparseHandle h;
    return h;
}

/// cuSPARSE SpMV on one format; y starts filled with 99 and must be fully overwritten.
template <typename DeviceMatrix>
std::vector<float> runSpmv(const DeviceMatrix &dA, const DeviceBuffer<float> &dX) {
    DeviceBuffer<float> dY;
    dY.copyFromHost(std::vector<float>(dA.rows, 99.0f));
    CusparseSpmv op(handle(), dA, dX, dY);
    op.run();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> y;
    dY.copyToHost(y);
    return y;
}

void checkSpmvVsCpu(const CooMatrix &a) {
    const std::vector<float> x = generateDenseVector(a.cols, 1);
    std::vector<float> expected;
    spmvCsr(coo2csr(a), x, expected);

    DeviceBuffer<float> dX;
    dX.copyFromHost(x);
    CHECK(near(runSpmv(h2d(coo2csr(a)), dX), expected, kGpuTol));
    CHECK(near(runSpmv(h2d(coo2csc(a)), dX), expected, kGpuTol));
    CHECK(near(runSpmv(h2d(a), dX), expected, kGpuTol));
}

void checkSpgemmVsCpu(const CooMatrix &a, const CooMatrix &b) {
    const CooMatrix expected = spgemmCoo(a, b);
    checkMatrix(d2h(spgemmCsrCusparse(handle(), h2d(coo2csr(a)), h2d(coo2csr(b)))), expected,
                kGpuTol);
    checkMatrix(d2h(spgemmCscCusparse(handle(), h2d(coo2csc(a)), h2d(coo2csc(b)))), expected,
                kGpuTol);
    checkMatrix(d2h(spgemmCooCusparse(handle(), h2d(a), h2d(b))), expected, kGpuTol);
}

} // namespace

// Same small matrices as the GPU tests; nnz = 0 goes through our trivial path
// (the library is not called), which must still zero y / give an empty C.
TEST(cusparse, spmv_small_matrices) {
    checkSpmvVsCpu(example4x4());
    checkSpmvVsCpu(edgeCaseExample());
    checkSpmvVsCpu(CooMatrix(5, 3));
}

TEST(cusparse, spmv_generated_matrices) {
    checkSpmvVsCpu(generateRandomCoo(2003, 1501, 0.01, 1));
    checkSpmvVsCpu(generateBandedCoo(5003, 40, 0.5, 2));
}

TEST(cusparse, spgemm_small_matrices) {
    checkSpgemmVsCpu(example4x4(), example4x4());
    checkSpgemmVsCpu(edgeCaseExample(), example4x4());
    checkSpgemmVsCpu(CooMatrix(3, 4), example4x4());
}

TEST(cusparse, spgemm_generated_matrices) {
    checkSpgemmVsCpu(generateRandomCoo(1501, 1003, 0.01, 1), generateRandomCoo(1003, 1207, 0.01, 2));
    checkSpgemmVsCpu(generateBandedCoo(5003, 40, 0.5, 3), generateBandedCoo(5003, 25, 0.5, 4));
}
