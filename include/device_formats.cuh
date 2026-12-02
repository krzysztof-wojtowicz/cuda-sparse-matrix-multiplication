#pragma once

// GPU-side versions of the formats from formats.h (SoA, same field names):
//   CooView / CsrView / CscView     - non-owning views passed to kernels
//   DeviceCoo/Csr/CscMatrix         - matrices owning GPU memory
//   h2d / d2h                       - host <-> device copies

#include "cuda_utils.cuh"
#include "formats.h"

// ---------------------------------------------------------------------------
// Views (non-owning)
//   Kernel arguments are passed by value and DeviceBuffer cannot be copied,
//   so kernels get plain structs of device pointers. A view frees nothing:
//   its matrix must outlive every kernel that uses it.
// ---------------------------------------------------------------------------

/// View of a DeviceCooMatrix.
struct CooView {
    int rows, cols, nnz;

    const int *rowIdx = nullptr, *colIdx = nullptr;
    const float *vals = nullptr;

    CooView(const int rows, const int cols, const int nnz) : rows(rows), cols(cols), nnz(nnz) {}
};

/// View of a DeviceCsrMatrix.
struct CsrView {
    int rows, cols, nnz;

    const int *rowPtr = nullptr, *colIdx = nullptr;
    const float *vals = nullptr;

    CsrView(const int rows, const int cols, const int nnz) : rows(rows), cols(cols), nnz(nnz) {}
};

/// View of a DeviceCscMatrix.
struct CscView {
    int rows, cols, nnz;

    const int *colPtr = nullptr, *rowIdx = nullptr;
    const float *vals = nullptr;

    CscView(const int rows, const int cols, const int nnz) : rows(rows), cols(cols), nnz(nnz) {}
};

// ---------------------------------------------------------------------------
// Device matrices (owning)
//   Arrays are DeviceBuffers: freed automatically, move-only.
// ---------------------------------------------------------------------------

/// COO matrix in GPU memory (see CooMatrix).
struct DeviceCooMatrix {
    int rows = 0, cols = 0;
    DeviceBuffer<int> rowIdx, colIdx;
    DeviceBuffer<float> vals;

    [[nodiscard]] int nnz() const { return static_cast<int>(vals.size()); }
    [[nodiscard]] size_t bytes() const {
        return rowIdx.size() * sizeof(int) + colIdx.size() * sizeof(int) + vals.size() * sizeof(float);
    }
    [[nodiscard]] CooView view() const {
        CooView res(rows, cols, nnz());
        res.rowIdx = rowIdx.data();
        res.colIdx = colIdx.data();
        res.vals = vals.data();
        return res;
    }

    DeviceCooMatrix(const int rows, const int cols) : rows(rows), cols(cols) {}
};

/// CSR matrix in GPU memory (see CsrMatrix); rowPtr has rows + 1 elements.
struct DeviceCsrMatrix {
    int rows = 0, cols = 0;
    DeviceBuffer<int> rowPtr, colIdx;
    DeviceBuffer<float> vals;

    [[nodiscard]] int nnz() const { return static_cast<int>(vals.size()); }
    [[nodiscard]] size_t bytes() const {
        return rowPtr.size() * sizeof(int) + colIdx.size() * sizeof(int) + vals.size() * sizeof(float);
    }
    [[nodiscard]] CsrView view() const {
        CsrView res(rows, cols, nnz());
        res.rowPtr = rowPtr.data();
        res.colIdx = colIdx.data();
        res.vals = vals.data();
        return res;
    }

    DeviceCsrMatrix(const int rows, const int cols) : rows(rows), cols(cols) {}
};

/// CSC matrix in GPU memory (see CscMatrix); colPtr has cols + 1 elements.
struct DeviceCscMatrix {
    int rows = 0, cols = 0;
    DeviceBuffer<int> colPtr, rowIdx;
    DeviceBuffer<float> vals;

    [[nodiscard]] int nnz() const { return static_cast<int>(vals.size()); }
    [[nodiscard]] size_t bytes() const {
        return colPtr.size() * sizeof(int) + rowIdx.size() * sizeof(int) + vals.size() * sizeof(float);
    }
    [[nodiscard]] CscView view() const {
        CscView res(rows, cols, nnz());
        res.colPtr = colPtr.data();
        res.rowIdx = rowIdx.data();
        res.vals = vals.data();
        return res;
    }

    DeviceCscMatrix(const int rows, const int cols) : rows(rows), cols(cols) {}
};

// ---------------------------------------------------------------------------
// Host <-> device copies (synchronous; the caller does the timing)
// ---------------------------------------------------------------------------

/// COO host -> device.
inline DeviceCooMatrix h2d(const CooMatrix& h) {
    DeviceCooMatrix d(h.rows, h.cols);
    d.rowIdx.copyFromHost(h.rowIdx);
    d.colIdx.copyFromHost(h.colIdx);
    d.vals.copyFromHost(h.vals);

    return d;
}

/// COO device -> host.
inline CooMatrix d2h(const DeviceCooMatrix& d) {
    CooMatrix h(d.rows, d.cols);
    d.rowIdx.copyToHost(h.rowIdx);
    d.colIdx.copyToHost(h.colIdx);
    d.vals.copyToHost(h.vals);

    return h;
}

/// CSR host -> device.
inline DeviceCsrMatrix h2d(const CsrMatrix& h) {
    DeviceCsrMatrix d(h.rows, h.cols);
    d.rowPtr.copyFromHost(h.rowPtr);
    d.colIdx.copyFromHost(h.colIdx);
    d.vals.copyFromHost(h.vals);

    return d;
}

/// CSR device -> host.
inline CsrMatrix d2h(const DeviceCsrMatrix& d) {
    CsrMatrix h(d.rows, d.cols);
    d.rowPtr.copyToHost(h.rowPtr);
    d.colIdx.copyToHost(h.colIdx);
    d.vals.copyToHost(h.vals);

    return h;
}

/// CSC host -> device.
inline DeviceCscMatrix h2d(const CscMatrix& h) {
    DeviceCscMatrix d(h.rows, h.cols);
    d.colPtr.copyFromHost(h.colPtr);
    d.rowIdx.copyFromHost(h.rowIdx);
    d.vals.copyFromHost(h.vals);

    return d;
}

/// CSC device -> host.
inline CscMatrix d2h(const DeviceCscMatrix& d) {
    CscMatrix h(d.rows, d.cols);
    d.colPtr.copyToHost(h.colPtr);
    d.rowIdx.copyToHost(h.rowIdx);
    d.vals.copyToHost(h.vals);

    return h;
}
