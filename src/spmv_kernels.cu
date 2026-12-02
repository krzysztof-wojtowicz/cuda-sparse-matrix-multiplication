// GPU SpMV kernels and their host launchers (checks, grid size, launch).

#include "ide_support.cuh"
#include "spmv_kernels.cuh"

#include <stdexcept>

namespace {

// Multiple of the warp size (only full warps); full occupancy at <= 32 registers/thread.
constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;
// All 32 lanes take part in the shuffle.
constexpr unsigned kFullWarpMask = 0xffffffffu;

// Throws std::invalid_argument unless x has `cols` and y has `rows` elements.
void dimCheck(const int rows, const int cols, const size_t xSize, const size_t ySize) {
    if (xSize != static_cast<size_t>(cols))
        throw std::invalid_argument("x.size() has to be the same as a.cols.");
    if (ySize != static_cast<size_t>(rows))
        throw std::invalid_argument("y.size() has to be the same as a.rows.");
}

// ---------------------------------------------------------------------------
// CSR scalar - thread per row
// ---------------------------------------------------------------------------
// y[row] = dot(row, x). Sum in a register, one write (no atomics, no zeroing).
// Weaknesses: neighbouring threads read different rows (uncoalesced loads),
// a warp waits for its longest row.
__global__ void spmvCsrScalarKernel(const CsrView a, const float *x, float *y) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= a.rows) return;  // last block is partial

    const int start = a.rowPtr[row];
    const int end = a.rowPtr[row + 1];

    float sum = 0.0f;
    for (int k = start; k < end; ++k) {
        sum += a.vals[k] * x[a.colIdx[k]];
    }

    y[row] = sum;
}

// ---------------------------------------------------------------------------
// CSR vector - warp per row
// ---------------------------------------------------------------------------
// Lane i takes elements start+i, start+i+32, ...: coalesced reads, long rows
// split over 32 lanes. Shuffle reduction; lane 0 writes y[row].
// Weakness: rows much shorter than 32 leave lanes idle.
// blockDim.x must be a multiple of kWarpSize.
__global__ void spmvCsrVectorKernel(const CsrView a, const float *x, float *y) {
    const int lane = static_cast<int>(threadIdx.x % kWarpSize);
    const int row = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize);
    // whole warp exits together (required by the full-mask shuffle)
    if (row >= a.rows) return;

    const int start = a.rowPtr[row];
    const int end = a.rowPtr[row + 1];

    float sum = 0.0f;
    for (int k = start + lane; k < end; k += kWarpSize) {
        sum += a.vals[k] * x[a.colIdx[k]];
    }

    // tree reduction (16, 8, 4, 2, 1): lane 0 ends with the full sum;
    // no lane-dependent branch, so all lanes participate
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(kFullWarpMask, sum, offset);
    }

    if (lane == 0)
        y[row] = sum;
}

// ---------------------------------------------------------------------------
// COO - thread per non-zero, atomicAdd
// ---------------------------------------------------------------------------
// y[rowIdx[k]] += vals[k] * x[colIdx[k]]. Equal work per thread, whatever the row lengths.
// Cost: sorted COO puts a row in neighbouring lanes, so their atomics on the
// same y[row] serialize. y must be zeroed first.
__global__ void spmvCooKernel(const CooView a, const float *x, float *y) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= a.nnz) return;  // last block is partial

    const float product = a.vals[idx] * x[a.colIdx[idx]];

    atomicAdd(&y[a.rowIdx[idx]], product);
}

// ---------------------------------------------------------------------------
// CSC - thread per column, atomicAdd
// ---------------------------------------------------------------------------
// y[rowIdx[k]] += vals[k] * x[col]; x[col] read once (coalesced across the warp).
// Weaknesses as in CSR scalar (uncoalesced loads, longest column). Columns add
// into shared rows, hence atomicAdd; y must be zeroed first.
__global__ void spmvCscKernel(const CscView a, const float *x, float *y) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= a.cols) return;  // last block is partial

    const int start = a.colPtr[col];
    const int end = a.colPtr[col + 1];
    const float xCol = x[col];

    for (int k = start; k < end; ++k) {
        atomicAdd(&y[a.rowIdx[k]], a.vals[k] * xCol);
    }
}

} // namespace

void spmvCsrScalarGpu(const DeviceCsrMatrix &a, const DeviceBuffer<float> &x, DeviceBuffer<float> &y) {
    dimCheck(a.rows, a.cols, x.size(), y.size());
    if (a.rows == 0) return;  // a 0-block grid is an invalid launch

    // One thread per row: ceil(rows / kBlockSize) blocks
    const int blockCount = (a.rows + kBlockSize - 1) / kBlockSize;
    spmvCsrScalarKernel<<<blockCount, kBlockSize>>>(a.view(), x.data(), y.data());
    CUDA_CHECK_LAST();
}

void spmvCsrVectorGpu(const DeviceCsrMatrix &a, const DeviceBuffer<float> &x,
                      DeviceBuffer<float> &y) {
    dimCheck(a.rows, a.cols, x.size(), y.size());
    if (a.rows == 0) return;  // a 0-block grid is an invalid launch

    // One warp per row: ceil(rows / kWarpsPerBlock) blocks (no rows * 32 overflow)
    const int blockCount = (a.rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    spmvCsrVectorKernel<<<blockCount, kBlockSize>>>(a.view(), x.data(), y.data());
    CUDA_CHECK_LAST();
}

void spmvCooGpu(const DeviceCooMatrix &a, const DeviceBuffer<float> &x, DeviceBuffer<float> &y) {
    dimCheck(a.rows, a.cols, x.size(), y.size());
    if (a.rows == 0) return;  // a 0-block grid is an invalid launch

    y.setZero();  // the kernel accumulates into y with atomicAdd
    if (a.nnz() == 0) return;  // y = 0 is already the result

    // One thread per non-zero: ceil(nnz / kBlockSize) blocks
    const int blockCount = (a.nnz() + kBlockSize - 1) / kBlockSize;
    spmvCooKernel<<<blockCount, kBlockSize>>>(a.view(), x.data(), y.data());
    CUDA_CHECK_LAST();
}

void spmvCscGpu(const DeviceCscMatrix &a, const DeviceBuffer<float> &x, DeviceBuffer<float> &y) {
    dimCheck(a.rows, a.cols, x.size(), y.size());
    if (a.rows == 0) return;  // a 0-block grid is an invalid launch

    y.setZero();  // the kernel accumulates into y with atomicAdd
    if (a.nnz() == 0) return;  // y = 0 is already the result (also covers cols == 0)

    // One thread per column: ceil(cols / kBlockSize) blocks
    const int blockCount = (a.cols + kBlockSize - 1) / kBlockSize;
    spmvCscKernel<<<blockCount, kBlockSize>>>(a.view(), x.data(), y.data());
    CUDA_CHECK_LAST();
}
