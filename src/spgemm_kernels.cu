// GPU SpGEMM, C = A * B. Row-wise Gustavson with a hash table per row of C.
//
// CSR pipeline:
//   1. upper bound  ub[i] = number of products in row i (>= nnz of row i of C)
//   2. scan(ub)     -> hash table offset of each row
//   3. accumulate   products added to the row's table; rowNnz[i] = distinct columns
//   4. scan(rowNnz) -> C.rowPtr, nnz(C)
//   5. sort         table entries -> C, sorted by column
// CSC and COO reuse this pipeline.

#include "ide_support.cuh"
#include "spgemm_kernels.cuh"
#include "scan.cuh"

#include <stdexcept>
#include <utility>

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;
constexpr unsigned kFullWarpMask = 0xffffffffu;

// Empty hash table slot. Set with cudaMemset(0xFF): four 0xFF bytes = int -1.
constexpr int kEmptyKey = -1;

void dimCheck(const int aCols, const int bRows) {
    if (aCols != bRows)
        throw std::invalid_argument("SpGEMM: a.cols has to be the same as b.rows.");
}

// Grid sizes: one thread per item / one warp per item.
int threadGrid(const int items) { return (items + kBlockSize - 1) / kBlockSize; }
int warpGrid(const int items) { return (items + kWarpsPerBlock - 1) / kWarpsPerBlock; }

// Runs stage() and adds its time to *ms (if ms is not null).
template <typename Stage>
void timed(float *ms, Stage stage) {
    if (ms == nullptr) {
        stage();
        return;
    }
    const GpuTimer timer;
    timer.start();
    stage();
    *ms += timer.stop();
}

// ---------------------------------------------------------------------------
// 1. Upper bound - thread per row
// ---------------------------------------------------------------------------
// Number of products in row i of C. Sums lengths of distinct rows of B, so
// ub[i] <= nnz(B) - no int overflow.
__global__ void upperBoundKernel(const CsrView a, const CsrView b, int *ub) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= a.rows) return;

    int sum = 0;
    for (int p = a.rowPtr[row]; p < a.rowPtr[row + 1]; ++p) {
        const int k = a.colIdx[p];
        sum += b.rowPtr[k + 1] - b.rowPtr[k];
    }
    ub[row] = sum;
}

// ---------------------------------------------------------------------------
// 3. Accumulate - warp per row
// ---------------------------------------------------------------------------

// Adds v to column col in the table (linear probing from col % size). A free
// slot always exists: size >= number of distinct columns in the row.
// Atomics: several lanes may claim the same slot or add to the same column.
// Returns true if this call inserted col (each column counted once).
__device__ bool hashInsert(int *keys, float *vals, const int size, const int col, const float v) {
    int slot = col % size;
    while (true) {
        const int old = atomicCAS(&keys[slot], kEmptyKey, col);
        if (old == kEmptyKey || old == col) {
            atomicAdd(&vals[slot], v);
            return old == kEmptyKey;
        }
        slot = slot + 1 == size ? 0 : slot + 1;
    }
}

// C(row,:) = sum of A(row,k) * B(k,:), accumulated in the row's hash table.
// Warp per row; lanes split each row B(k,:) (coalesced reads).
// rowNnz[row] = number of distinct columns.
__global__ void accumulateKernel(const CsrView a, const CsrView b, const int *off,
                                 int *keys, float *vals, int *rowNnz) {
    const int lane = static_cast<int>(threadIdx.x % kWarpSize);
    const int row = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize);
    if (row >= a.rows) return;  // whole warp exits together (needed by the shuffle)

    // size == 0 only if the row has no products (hashInsert is not called)
    const int base = off[row];
    const int size = off[row + 1] - base;

    int myCount = 0;
    for (int p = a.rowPtr[row]; p < a.rowPtr[row + 1]; ++p) {
        const int k = a.colIdx[p];
        const float aVal = a.vals[p];
        for (int q = b.rowPtr[k] + lane; q < b.rowPtr[k + 1]; q += kWarpSize) {
            if (hashInsert(keys + base, vals + base, size, b.colIdx[q], aVal * b.vals[q]))
                ++myCount;
        }
    }

    for (int offset = kWarpSize / 2; offset > 0; offset /= 2)
        myCount += __shfl_down_sync(kFullWarpMask, myCount, offset);
    if (lane == 0)
        rowNnz[row] = myCount;
}

// ---------------------------------------------------------------------------
// 5. Sort - warp per row
// ---------------------------------------------------------------------------
// Writes the row's table entries to C, sorted by column. Warp per row.
//   a) compaction: occupied slots moved to the front of the table, 32 at a time.
//      Target position = number of occupied lanes before this one (ballot + popc).
//   b) rank sort: position = number of entries with a smaller column.
//      O(len^2) per row, fine for typical row lengths of C.
__global__ void sortKernel(const int *off, int *keys, float *vals, const int rows,
                           const int *cRowPtr, int *cColIdx, float *cVals) {
    const int lane = static_cast<int>(threadIdx.x % kWarpSize);
    const int row = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize);
    if (row >= rows) return;  // whole warp exits together

    int *rowKeys = keys + off[row];
    float *rowVals = vals + off[row];
    const int size = off[row + 1] - off[row];
    const unsigned lanesBefore = (1u << lane) - 1;

    // a) compaction. Writes never go past slots already read; __syncwarp makes
    // the chunk's reads happen before its writes.
    int written = 0;
    for (int chunk = 0; chunk < size; chunk += kWarpSize) {  // same trip count for all lanes
        const int s = chunk + lane;
        const int key = s < size ? rowKeys[s] : kEmptyKey;
        const float val = s < size ? rowVals[s] : 0.0f;
        const bool occupied = key != kEmptyKey;

        const unsigned mask = __ballot_sync(kFullWarpMask, occupied);
        __syncwarp();
        if (occupied) {
            const int pos = written + __popc(mask & lanesBefore);
            rowKeys[pos] = key;
            rowVals[pos] = val;
        }
        written += __popc(mask);
    }
    __syncwarp();  // compacted entries visible to all lanes

    // b) rank sort into C (written == length of row in C)
    const int cStart = cRowPtr[row];
    for (int e = lane; e < written; e += kWarpSize) {
        const int col = rowKeys[e];
        int rank = 0;
        for (int j = 0; j < written; ++j)
            rank += rowKeys[j] < col;
        cColIdx[cStart + rank] = col;
        cVals[cStart + rank] = rowVals[e];
    }
}

// ---------------------------------------------------------------------------
// COO <-> CSR on the GPU
// ---------------------------------------------------------------------------

// rowPtr[i] = number of entries with rowIdx < i (binary search in sorted rowIdx).
// Thread per i = 0 .. rows, no atomics.
__global__ void cooRowPtrKernel(const int *rowIdx, const int nnz, const int rows, int *rowPtr) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i > rows) return;

    int lo = 0, hi = nnz;  // first position with rowIdx >= i
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (rowIdx[mid] < i) lo = mid + 1;
        else hi = mid;
    }
    rowPtr[i] = lo;
}

// rowIdx[p] = row for every entry of the row. Warp per row (coalesced writes).
__global__ void csrRowIdxKernel(const int *rowPtr, const int rows, int *rowIdx) {
    const int lane = static_cast<int>(threadIdx.x % kWarpSize);
    const int row = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize);
    if (row >= rows) return;

    for (int p = rowPtr[row] + lane; p < rowPtr[row + 1]; p += kWarpSize)
        rowIdx[p] = row;
}

// ---------------------------------------------------------------------------
// CSR pipeline on views (used by all three formats)
// ---------------------------------------------------------------------------
DeviceCsrMatrix spgemmCsr(const CsrView a, const CsrView b, SpgemmTimings *timings) {
    // Pointer to one field of timings, or nullptr when not timing
    const auto stage = [timings](float SpgemmTimings::*field) {
        return timings != nullptr ? &(timings->*field) : nullptr;
    };
    const int rows = a.rows;  // `rows == 0` checks avoid launching 0 blocks

    // 1. upper bounds (off[rows] = 0, so the scan returns the total)
    DeviceBuffer<int> off(rows + 1);
    timed(stage(&SpgemmTimings::upperBoundMs), [&] {
        off.setZero();
        if (rows == 0) return;
        upperBoundKernel<<<threadGrid(rows), kBlockSize>>>(a, b, off.data());
        CUDA_CHECK_LAST();
    });

    // 2. upper bounds -> table offsets
    int tableSize = 0;
    timed(stage(&SpgemmTimings::scanMs), [&] { tableSize = exclusiveScanGpu(off); });

    // 3. accumulate into the hash tables
    DeviceBuffer<int> keys, rowNnz;
    DeviceBuffer<float> vals;
    timed(stage(&SpgemmTimings::allocMs), [&] {
        keys.allocate(tableSize);
        vals.allocate(tableSize);
        rowNnz.allocate(rows + 1);
    });
    timed(stage(&SpgemmTimings::accumulateMs), [&] {
        if (tableSize > 0) CUDA_CHECK(cudaMemset(keys.data(), 0xFF, keys.bytes()));
        vals.setZero();
        rowNnz.setZero();  // rowNnz[rows] = 0 for the scan
        if (rows == 0) return;
        accumulateKernel<<<warpGrid(rows), kBlockSize>>>(a, b, off.data(), keys.data(),
                                                         vals.data(), rowNnz.data());
        CUDA_CHECK_LAST();
    });

    // 4. rowNnz -> C.rowPtr (in place)
    int nnz = 0;
    timed(stage(&SpgemmTimings::scanMs), [&] { nnz = exclusiveScanGpu(rowNnz); });

    DeviceCsrMatrix c(rows, b.cols);
    c.rowPtr = std::move(rowNnz);
    timed(stage(&SpgemmTimings::allocMs), [&] {
        c.colIdx.allocate(nnz);
        c.vals.allocate(nnz);
    });

    // 5. tables -> C, sorted by column
    timed(stage(&SpgemmTimings::sortMs), [&] {
        if (rows == 0) return;
        sortKernel<<<warpGrid(rows), kBlockSize>>>(off.data(), keys.data(), vals.data(), rows,
                                                   c.rowPtr.data(), c.colIdx.data(), c.vals.data());
        CUDA_CHECK_LAST();
    });
    return c;
}

} // namespace

DeviceCsrMatrix spgemmCsrGpu(const DeviceCsrMatrix &a, const DeviceCsrMatrix &b,
                             SpgemmTimings *timings) {
    dimCheck(a.cols, b.rows);
    return spgemmCsr(a.view(), b.view(), timings);
}

// C^T = B^T * A^T: the CSC arrays of M are the CSR arrays of M^T, so the CSR
// result for (B^T, A^T) is exactly C in CSC. No copies.
DeviceCscMatrix spgemmCscGpu(const DeviceCscMatrix &a, const DeviceCscMatrix &b,
                             SpgemmTimings *timings) {
    dimCheck(a.cols, b.rows);

    const auto transposeAsCsr = [](const DeviceCscMatrix &m) {
        CsrView v(m.cols, m.rows, m.nnz());
        v.rowPtr = m.colPtr.data();
        v.colIdx = m.rowIdx.data();
        v.vals = m.vals.data();
        return v;
    };
    DeviceCsrMatrix cT = spgemmCsr(transposeAsCsr(b), transposeAsCsr(a), timings);

    DeviceCscMatrix c(a.rows, b.cols);
    c.colPtr = std::move(cT.rowPtr);
    c.rowIdx = std::move(cT.colIdx);
    c.vals = std::move(cT.vals);
    return c;
}

// COO -> CSR (only rowPtr is built; sorted COO colIdx/vals are already in CSR
// order), CSR pipeline, CSR -> COO (rowIdx expanded from rowPtr).
DeviceCooMatrix spgemmCooGpu(const DeviceCooMatrix &a, const DeviceCooMatrix &b,
                             SpgemmTimings *timings) {
    dimCheck(a.cols, b.rows);
    float *conversionMs = timings != nullptr ? &timings->conversionMs : nullptr;

    const auto asCsr = [](const DeviceCooMatrix &m, DeviceBuffer<int> &rowPtr) {
        rowPtr.allocate(m.rows + 1);
        cooRowPtrKernel<<<threadGrid(m.rows + 1), kBlockSize>>>(m.rowIdx.data(), m.nnz(),
                                                                m.rows, rowPtr.data());
        CUDA_CHECK_LAST();
        CsrView v(m.rows, m.cols, m.nnz());
        v.rowPtr = rowPtr.data();
        v.colIdx = m.colIdx.data();
        v.vals = m.vals.data();
        return v;
    };

    DeviceBuffer<int> aRowPtr, bRowPtr;
    CsrView aCsr(0, 0, 0), bCsr(0, 0, 0);
    timed(conversionMs, [&] {
        aCsr = asCsr(a, aRowPtr);
        bCsr = asCsr(b, bRowPtr);
    });

    DeviceCsrMatrix cCsr = spgemmCsr(aCsr, bCsr, timings);

    DeviceCooMatrix c(cCsr.rows, cCsr.cols);
    timed(conversionMs, [&] {
        c.rowIdx.allocate(cCsr.nnz());
        if (c.rows == 0) return;
        csrRowIdxKernel<<<warpGrid(c.rows), kBlockSize>>>(cCsr.rowPtr.data(), c.rows,
                                                          c.rowIdx.data());
        CUDA_CHECK_LAST();
    });
    c.colIdx = std::move(cCsr.colIdx);
    c.vals = std::move(cCsr.vals);
    return c;
}
