// Tests for GPU SpMV (spmv_kernels.cuh): every kernel vs the CPU reference.

#include <vector>

#include "conversions.h"
#include "cpu_reference.h"
#include "device_formats.cuh"
#include "generators.h"
#include "spmv_kernels.cuh"
#include "test_framework.h"
#include "test_helpers.h"

namespace {

/// Runs one GPU SpMV launcher and returns y on the host. y starts filled with 99:
/// the kernel must overwrite every element, so a missing zeroing before atomicAdd
/// (COO, CSC) or an unwritten row (CSR) shows up as a failure.
template <typename DeviceMatrix, typename Launcher>
std::vector<float> runSpmv(Launcher launch, const DeviceMatrix &dA, const DeviceBuffer<float> &dX) {
    DeviceBuffer<float> dY;
    dY.copyFromHost(std::vector<float>(dA.rows, 99.0f));
    launch(dA, dX, dY);
    CUDA_CHECK(cudaDeviceSynchronize());  // surfaces errors raised during kernel execution

    std::vector<float> y;
    dY.copyToHost(y);
    return y;
}

/// Every GPU variant must give the same y as the CPU reference.
void checkVsCpu(const CooMatrix &a) {
    const std::vector<float> x = generateDenseVector(a.cols, 1);
    std::vector<float> expected;
    spmvCsr(coo2csr(a), x, expected);

    const DeviceCooMatrix dCoo = h2d(a);
    const DeviceCsrMatrix dCsr = h2d(coo2csr(a));
    const DeviceCscMatrix dCsc = h2d(coo2csc(a));
    DeviceBuffer<float> dX;
    dX.copyFromHost(x);

    CHECK(near(runSpmv(spmvCsrScalarGpu, dCsr, dX), expected, kGpuTol));
    CHECK(near(runSpmv(spmvCsrVectorGpu, dCsr, dX), expected, kGpuTol));
    CHECK(near(runSpmv(spmvCooGpu, dCoo, dX), expected, kGpuTol));
    CHECK(near(runSpmv(spmvCscGpu, dCsc, dX), expected, kGpuTol));
}

} // namespace

// Small matrices: example, empty row/column + non-square, nnz = 0 (empty device
// arrays - the launcher must not start a 0-block grid but must still zero y).
TEST(spmv_gpu, small_matrices) {
    checkVsCpu(example4x4());
    checkVsCpu(edgeCaseExample());
    checkVsCpu(CooMatrix(5, 3));
}

// Generated matrices: many blocks, last block partial (sizes not multiples of the
// block size); banded rows have ~40 nnz > 32, so CSR vector loops over the row.
TEST(spmv_gpu, generated_matrices) {
    checkVsCpu(generateRandomCoo(3001, 2003, 0.01, 1));
    checkVsCpu(generateBandedCoo(5003, 40, 0.5, 2));
}
