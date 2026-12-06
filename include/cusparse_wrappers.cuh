#pragma once

// cuSPARSE reference on the same device matrices as our kernels
// (descriptors only point at our arrays, nothing is copied).
//   CusparseHandle    - RAII cuSPARSE context
//   CusparseSpmv      - y = A * x for CSR / COO / CSC (setup once, run() many times)
//   spgemm*Cusparse   - C = A * B (the library has CSR only; CSC and COO map onto it)
// Dimension mismatch throws std::invalid_argument; work goes to the default stream.

#include <cstddef>

#include "cuda_utils.cuh"
#include "device_formats.cuh"

// ---------------------------------------------------------------------------
// Library context
// ---------------------------------------------------------------------------

/// Owns a cusparseHandle_t. Creation is slow: make one and reuse it.
class CusparseHandle {
public:
    CusparseHandle() { CUSPARSE_CHECK(cusparseCreate(&handle_)); }
    ~CusparseHandle() { cusparseDestroy(handle_); }  // no check: destructor

    CusparseHandle(const CusparseHandle &) = delete;
    CusparseHandle &operator=(const CusparseHandle &) = delete;

    [[nodiscard]] cusparseHandle_t get() const { return handle_; }

    /// Library version, e.g. 12510.
    [[nodiscard]] int version() const {
        int v = 0;
        CUSPARSE_CHECK(cusparseGetVersion(handle_, &v));
        return v;
    }

private:
    cusparseHandle_t handle_ = nullptr;
};

// ---------------------------------------------------------------------------
// SpMV: y = A * x
// ---------------------------------------------------------------------------

/// Constructor = setup (descriptors + workspace), run() = compute only,
/// so the two can be timed separately.
/// A, x and y must outlive this object (only pointers are stored).
class CusparseSpmv {
public:
    CusparseSpmv(const CusparseHandle &handle, const DeviceCsrMatrix &a,
                 const DeviceBuffer<float> &x, DeviceBuffer<float> &y);
    CusparseSpmv(const CusparseHandle &handle, const DeviceCooMatrix &a,
                 const DeviceBuffer<float> &x, DeviceBuffer<float> &y);
    CusparseSpmv(const CusparseHandle &handle, const DeviceCscMatrix &a,
                 const DeviceBuffer<float> &x, DeviceBuffer<float> &y);
    ~CusparseSpmv();

    CusparseSpmv(const CusparseSpmv &) = delete;
    CusparseSpmv &operator=(const CusparseSpmv &) = delete;

    /// y = A * x, asynchronous; y is fully overwritten.
    void run();

    [[nodiscard]] size_t workspaceBytes() const { return workspace_.bytes(); }

private:
    // Creates vector descriptors and workspace (mat_ is already set).
    void finishSetup(const DeviceBuffer<float> &x, DeviceBuffer<float> &y);
    // Frees the descriptors that exist; safe to call more than once.
    void destroyDescriptors();

    cusparseHandle_t handle_;
    cusparseConstSpMatDescr_t mat_ = nullptr;
    cusparseConstDnVecDescr_t x_ = nullptr;
    cusparseDnVecDescr_t y_ = nullptr;
    DeviceBuffer<unsigned char> workspace_;

    // nnz == 0: run() only zeroes y (the library may reject null arrays).
    bool trivial_ = false;
    DeviceBuffer<float> *yBuffer_;  // used only when trivial_
};

// ---------------------------------------------------------------------------
// SpGEMM: C = A * B
//   Throws std::invalid_argument if a.cols != b.rows or nnz(C) > INT_MAX.
// ---------------------------------------------------------------------------

/// Stage times in ms, accumulated (+=). Each stage includes its allocations.
struct CusparseSpgemmTimings {
    float conversionMs = 0.0f;      // COO <-> CSR (COO only)
    float descriptorMs = 0.0f;      // matrix + SpGEMM descriptors
    float workEstimationMs = 0.0f;  // cusparseSpGEMM_workEstimation + buffer1
    float computeMs = 0.0f;         // cusparseSpGEMM_compute + buffer2
    float copyMs = 0.0f;            // allocating C + cusparseSpGEMM_copy
};

/// CSR; result sorted within rows.
DeviceCsrMatrix spgemmCsrCusparse(const CusparseHandle &handle, const DeviceCsrMatrix &a,
                                  const DeviceCsrMatrix &b,
                                  CusparseSpgemmTimings *timings = nullptr);

/// CSC: CSR routine on C^T = B^T * A^T (CSC arrays of M are the CSR arrays of M^T).
DeviceCscMatrix spgemmCscCusparse(const CusparseHandle &handle, const DeviceCscMatrix &a,
                                  const DeviceCscMatrix &b,
                                  CusparseSpgemmTimings *timings = nullptr);

/// COO: rowIdx -> rowPtr, CSR routine, rowPtr -> rowIdx
/// (cusparseXcoo2csr / Xcsr2coo); colIdx and vals are used as they are.
DeviceCooMatrix spgemmCooCusparse(const CusparseHandle &handle, const DeviceCooMatrix &a,
                                  const DeviceCooMatrix &b,
                                  CusparseSpgemmTimings *timings = nullptr);
