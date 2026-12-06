// Blelloch exclusive scan. The array is split into tiles of 512 elements:
//   1. each block scans its tile and saves the tile sum in blockSums,
//   2. blockSums is scanned recursively -> offset of each tile,
//   3. each tile adds its offset.

#include "ide_support.cuh"
#include "scan.cuh"

namespace {

// 2 elements per thread -> tile of 512.
constexpr int kBlockSize = 256;
constexpr int kTileSize = 2 * kBlockSize;

// One padding slot after every 32 elements avoids bank conflicts
// (threads access elements 2^d apart, which would hit the same bank).
constexpr int kLogNumBanks = 5;

__device__ int padded(const int i) { return i + (i >> kLogNumBanks); }

// Exclusive scan of one tile in shared memory; tile sum -> blockSums[blockIdx.x].
// Block per tile, thread t handles elements t and t + kBlockSize; elements past n count as 0.
__global__ void blockScanKernel(int *data, int *blockSums, const int n) {
    __shared__ int x[kTileSize + (kTileSize >> kLogNumBanks)];

    const int t = static_cast<int>(threadIdx.x);
    const int i0 = static_cast<int>(blockIdx.x) * kTileSize + t;
    const int i1 = i0 + kBlockSize;

    x[padded(t)] = i0 < n ? data[i0] : 0;
    x[padded(t + kBlockSize)] = i1 < n ? data[i1] : 0;

    // Up-sweep (step = 2^d): afterwards the root x[kTileSize - 1] holds the tile sum.
    for (int step = 1; step < kTileSize; step *= 2) {
        __syncthreads();
        const int k = t * 2 * step;
        if (k < kTileSize)
            x[padded(k + 2 * step - 1)] += x[padded(k + step - 1)];
    }

    // Save the tile sum, clear the root.
    if (t == 0) {
        blockSums[blockIdx.x] = x[padded(kTileSize - 1)];
        x[padded(kTileSize - 1)] = 0;
    }

    // Down-sweep: left child = parent, right child = parent + old left child.
    for (int step = kTileSize / 2; step >= 1; step /= 2) {
        __syncthreads();
        const int k = t * 2 * step;
        if (k < kTileSize) {
            const int left = padded(k + step - 1);
            const int right = padded(k + 2 * step - 1);
            const int tmp = x[left];
            x[left] = x[right];
            x[right] += tmp;
        }
    }
    __syncthreads();

    if (i0 < n) data[i0] = x[padded(t)];
    if (i1 < n) data[i1] = x[padded(t + kBlockSize)];
}

// Adds the offset of tile blockIdx.x to its elements (same mapping as blockScanKernel).
__global__ void addBlockOffsetsKernel(int *data, const int *blockSums, const int n) {
    const int i0 = static_cast<int>(blockIdx.x) * kTileSize + static_cast<int>(threadIdx.x);
    const int i1 = i0 + kBlockSize;
    const int offset = blockSums[blockIdx.x];

    if (i0 < n) data[i0] += offset;
    if (i1 < n) data[i1] += offset;
}

} // namespace

int exclusiveScanGpu(DeviceBuffer<int> &data) {
    const int n = static_cast<int>(data.size());
    if (n == 0) return 0;  // a 0-block grid is an invalid launch

    const int blockCount = (n + kTileSize - 1) / kTileSize;
    DeviceBuffer<int> blockSums(blockCount);

    blockScanKernel<<<blockCount, kBlockSize>>>(data.data(), blockSums.data(), n);
    CUDA_CHECK_LAST();

    if (blockCount == 1) {
        // One tile: its sum is the total
        int total = 0;
        CUDA_CHECK(cudaMemcpy(&total, blockSums.data(), sizeof(int), cudaMemcpyDeviceToHost));
        return total;
    }

    const int total = exclusiveScanGpu(blockSums);  // tile sums -> tile offsets
    addBlockOffsetsKernel<<<blockCount, kBlockSize>>>(data.data(), blockSums.data(), n);
    CUDA_CHECK_LAST();
    return total;
}
