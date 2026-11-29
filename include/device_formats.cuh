#pragma once

/*
 * device_formats.cuh
 *
 * GPU-side versions of the formats from formats.h (SoA, same field names):
 *   1. CooView / CsrView / CscView - non-owning views passed to kernels
 *   2. DeviceCooMatrix / DeviceCsrMatrix / DeviceCscMatrix - own GPU memory
 *   3. upload / download - host <-> device copies
 */

#include "cuda_utils.cuh"
#include "formats.h"

// ===========================================================================
// 1. Views (non-owning)
// ===========================================================================
// Kernel arguments are copied by value to the GPU. DeviceBuffer cannot be
// copied, so kernels get these plain structs of raw device pointers instead.
// A view frees nothing: its matrix must outlive every kernel using the view.

/// Non-owning view of a DeviceCooMatrix.
struct CooView {
    int rows, cols, nnz;

    const int *rowIdx = nullptr, *colIdx = nullptr;
    const float *vals = nullptr;

    CooView(const int rows, const int cols, const int nnz) : rows(rows), cols(cols), nnz(nnz) {}
};

/// Non-owning view of a DeviceCsrMatrix.
struct CsrView {
    int rows, cols, nnz;

    const int *rowPtr = nullptr, *colIdx = nullptr;
    const float *vals = nullptr;

    CsrView(const int rows, const int cols, const int nnz) : rows(rows), cols(cols), nnz(nnz) {}
};

/// Non-owning view of a DeviceCscMatrix.
struct CscView {
    int rows, cols, nnz;

    const int *colPtr = nullptr, *rowIdx = nullptr;
    const float *vals = nullptr;

    CscView(const int rows, const int cols, const int nnz) : rows(rows), cols(cols), nnz(nnz) {}
};

// ===========================================================================
// 2. Device matrices (owning)
// ===========================================================================
// Every array is a DeviceBuffer (RAII): no destructor needed, copying is
// disabled, moving works (matrices can be returned from functions).

/// COO matrix in GPU memory. See CooMatrix in formats.h.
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

/// CSR matrix in GPU memory. See CsrMatrix in formats.h.
/// rowPtr holds rows + 1 elements.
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

/// CSC matrix in GPU memory. See CscMatrix in formats.h.
/// colPtr holds cols + 1 elements.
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

// ===========================================================================
// 3. Host <-> device transfers
// ===========================================================================
// h2d: copies every array of a host matrix to a new device matrix.
// d2h: copies a device matrix back to the host (e.g. SpGEMM output).
// Timing is done by the caller (GpuTimer around the call).

// COO host -> device
inline DeviceCooMatrix h2d(const CooMatrix& h) {
    DeviceCooMatrix d(h.rows, h.cols);
    d.rowIdx.copyFromHost(h.rowIdx);
    d.colIdx.copyFromHost(h.colIdx);
    d.vals.copyFromHost(h.vals);

    return d;
}

// COO device -> host
inline CooMatrix d2h(const DeviceCooMatrix& d) {
    CooMatrix h(d.rows, d.cols);
    d.rowIdx.copyToHost(h.rowIdx);
    d.colIdx.copyToHost(h.colIdx);
    d.vals.copyToHost(h.vals);

    return h;
}

// CSR host -> device
inline DeviceCsrMatrix h2d(const CsrMatrix& h) {
    DeviceCsrMatrix d(h.rows, h.cols);
    d.rowPtr.copyFromHost(h.rowPtr);
    d.colIdx.copyFromHost(h.colIdx);
    d.vals.copyFromHost(h.vals);

    return d;
}

// CSR device -> host
inline CsrMatrix d2h(const DeviceCsrMatrix& d) {
    CsrMatrix h(d.rows, d.cols);
    d.rowPtr.copyToHost(h.rowPtr);
    d.colIdx.copyToHost(h.colIdx);
    d.vals.copyToHost(h.vals);

    return h;
}

// CSC host -> device
inline DeviceCscMatrix h2d(const CscMatrix& h) {
    DeviceCscMatrix d(h.rows, h.cols);
    d.colPtr.copyFromHost(h.colPtr);
    d.rowIdx.copyFromHost(h.rowIdx);
    d.vals.copyFromHost(h.vals);

    return d;
}

// CSC device -> host
inline CscMatrix d2h(const DeviceCscMatrix& d) {
    CscMatrix h(d.rows, d.cols);
    d.colPtr.copyToHost(h.colPtr);
    d.rowIdx.copyToHost(h.rowIdx);
    d.vals.copyToHost(h.vals);

    return h;
}