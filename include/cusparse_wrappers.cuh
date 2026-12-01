#pragma once

/*
 * cusparse_wrappers.cuh
 *
 * cuSPARSE (generic API) reference implementations, run on the same device
 * matrices as our kernels. Descriptors only store our pointers - no copies.
 *
 *   - CusparseHandle : RAII owner of the cuSPARSE context
 *   - CusparseSpmv   : y = A * x for CSR / COO / CSC (setup once, run() many times)
 *   - spgemm*Cusparse: C = A * B (the library supports only CSR; CSC and COO are
 *                      mapped onto it)
 *
 * Like our launchers: inputs are on the GPU, a dimension mismatch throws
 * std::invalid_argument, work goes to the default stream.
 */

#include <cstddef>

#include "cuda_utils.cuh"
#include "device_formats.cuh"

// ---------------------------------------------------------------------------
// Library context
// ---------------------------------------------------------------------------

/// Owns a cusparseHandle_t. Creating it is slow, so create one per benchmark
/// and reuse it (not part of any measured time).
class CusparseHandle {
public:
    CusparseHandle() { CUSPARSE_CHECK(cusparseCreate(&handle_)); }
    ~CusparseHandle() { cusparseDestroy(handle_); }  // no check: destructor

    CusparseHandle(const CusparseHandle &) = delete;
    CusparseHandle &operator=(const CusparseHandle &) = delete;

    [[nodiscard]] cusparseHandle_t get() const { return handle_; }

    /// Library version, e.g. 12510 (differs between martin and gpunode3).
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

/// Prepared cuSPARSE SpMV. The constructor does the setup (descriptors +
/// workspace), run() only computes - so both can be timed separately
/// (setup with CpuTimer, run() with GpuTimer).
///
/// A, x and y must outlive this object (only their pointers are stored).
/// y is fully overwritten.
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

    /// y = A * x (asynchronous).
    void run();

    /// Workspace size requested by cuSPARSE.
    [[nodiscard]] size_t workspaceBytes() const { return workspace_.bytes(); }

private:
    // Creates the vector descriptors and the workspace (mat_ is already set).
    void finishSetup(const DeviceBuffer<float> &x, DeviceBuffer<float> &y);

    cusparseHandle_t handle_;
    cusparseConstSpMatDescr_t mat_ = nullptr;
    cusparseConstDnVecDescr_t x_ = nullptr;
    cusparseDnVecDescr_t y_ = nullptr;
    DeviceBuffer<unsigned char> workspace_;

    // nnz == 0: run() just zeroes y (the library could reject null arrays).
    bool trivial_ = false;
    DeviceBuffer<float> *yBuffer_;  // used only in the trivial case
};

// ---------------------------------------------------------------------------
// SpGEMM: C = A * B
// ---------------------------------------------------------------------------

/// Per-stage times in ms (added up, like SpgemmTimings). Each library phase
/// includes the allocation of the memory it needs.
struct CusparseSpgemmTimings {
    float conversionMs = 0.0f;      // COO <-> CSR (COO only)
    float descriptorMs = 0.0f;      // matrix + SpGEMM descriptors
    float workEstimationMs = 0.0f;  // cusparseSpGEMM_workEstimation (+ buffer1)
    float computeMs = 0.0f;         // cusparseSpGEMM_compute (+ buffer2)
    float copyMs = 0.0f;            // allocation of C + cusparseSpGEMM_copy
};

/// CSR SpGEMM, result sorted within rows.
/// Throws std::invalid_argument if a.cols != b.rows or nnz(C) > INT_MAX.
DeviceCsrMatrix spgemmCsrCusparse(const CusparseHandle &handle, const DeviceCsrMatrix &a,
                                  const DeviceCsrMatrix &b,
                                  CusparseSpgemmTimings *timings = nullptr);

/// CSC: computes C^T = B^T * A^T with the CSR routine (CSC arrays of M are the
/// CSR arrays of M^T), no conversion.
DeviceCscMatrix spgemmCscCusparse(const CusparseHandle &handle, const DeviceCscMatrix &a,
                                  const DeviceCscMatrix &b,
                                  CusparseSpgemmTimings *timings = nullptr);

/// COO: rowIdx -> rowPtr (cusparseXcoo2csr), CSR routine, then rowPtr -> rowIdx
/// (cusparseXcsr2coo). colIdx / vals are reused as they are.
DeviceCooMatrix spgemmCooCusparse(const CusparseHandle &handle, const DeviceCooMatrix &a,
                                  const DeviceCooMatrix &b,
                                  CusparseSpgemmTimings *timings = nullptr);
