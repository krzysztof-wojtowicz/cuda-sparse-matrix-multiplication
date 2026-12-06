// cuSPARSE reference implementations (generic API). See cusparse_wrappers.cuh.
// All matrices: 32-bit indices, base 0, float values.

#include "ide_support.cuh"
#include "cusparse_wrappers.cuh"

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace {

// Settings shared by every descriptor and call.
constexpr cusparseIndexType_t kIndexType = CUSPARSE_INDEX_32I;
constexpr cusparseIndexBase_t kIndexBase = CUSPARSE_INDEX_BASE_ZERO;
constexpr cudaDataType kValueType = CUDA_R_32F;  // also the compute type
constexpr cusparseOperation_t kNoTranspose = CUSPARSE_OPERATION_NON_TRANSPOSE;

// y = alpha * A * x + beta * y; scalars on the host (default pointer mode).
constexpr float kAlpha = 1.0f;
constexpr float kBeta = 0.0f;

void dimCheck(const bool ok, const char *what) {
    if (!ok) throw std::invalid_argument(what);
}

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

// Read-only CSR descriptor of a view.
cusparseConstSpMatDescr_t makeCsrDescr(const CsrView m) {
    cusparseConstSpMatDescr_t d = nullptr;
    CUSPARSE_CHECK(cusparseCreateConstCsr(&d, m.rows, m.cols, m.nnz, m.rowPtr, m.colIdx,
                                          m.vals, kIndexType, kIndexType, kIndexBase,
                                          kValueType));
    return d;
}

// Owns the descriptors of one SpGEMM call; frees them on any exit (also on throw).
struct SpgemmObjects {
    cusparseConstSpMatDescr_t a = nullptr, b = nullptr;
    cusparseSpMatDescr_t c = nullptr;
    cusparseSpGEMMDescr_t op = nullptr;

    SpgemmObjects() = default;
    SpgemmObjects(const SpgemmObjects &) = delete;
    SpgemmObjects &operator=(const SpgemmObjects &) = delete;

    ~SpgemmObjects() {  // no checks: destructor
        if (op != nullptr) cusparseSpGEMM_destroyDescr(op);
        if (c != nullptr) cusparseDestroySpMat(c);
        if (b != nullptr) cusparseDestroySpMat(b);
        if (a != nullptr) cusparseDestroySpMat(a);
    }
};

// ---------------------------------------------------------------------------
// CSR SpGEMM on views (used by all three formats).
// nnz(C) is unknown up front, so the library works in phases:
//   1. workEstimation: query buffer1 size, allocate, call again
//   2. compute:        query buffer2 size, allocate, call again
//   3. read nnz(C), allocate C, copy the result into it
// ---------------------------------------------------------------------------
DeviceCsrMatrix spgemmCsr(const cusparseHandle_t handle, const CsrView a, const CsrView b,
                          CusparseSpgemmTimings *timings) {
    // Pointer to one field of timings, or nullptr when not timing
    const auto stage = [timings](float CusparseSpgemmTimings::*field) {
        return timings != nullptr ? &(timings->*field) : nullptr;
    };

    DeviceCsrMatrix c(a.rows, b.cols);

    // No products: empty C, library not called (it may reject null arrays).
    if (a.nnz == 0 || b.nnz == 0) {
        c.rowPtr.allocate(a.rows + 1);
        c.rowPtr.setZero();
        return c;
    }

    SpgemmObjects obj;
    timed(stage(&CusparseSpgemmTimings::descriptorMs), [&] {
        obj.a = makeCsrDescr(a);
        obj.b = makeCsrDescr(b);
        // C gets its arrays once nnz(C) is known
        CUSPARSE_CHECK(cusparseCreateCsr(&obj.c, a.rows, b.cols, 0, nullptr, nullptr, nullptr,
                                         kIndexType, kIndexType, kIndexBase, kValueType));
        CUSPARSE_CHECK(cusparseSpGEMM_createDescr(&obj.op));
    });

    // 1. work estimation
    DeviceBuffer<unsigned char> buffer1;
    timed(stage(&CusparseSpgemmTimings::workEstimationMs), [&] {
        size_t bytes = 0;
        CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, kNoTranspose, kNoTranspose, &kAlpha,
                                                     obj.a, obj.b, &kBeta, obj.c, kValueType,
                                                     CUSPARSE_SPGEMM_DEFAULT, obj.op, &bytes,
                                                     nullptr));
        buffer1.allocate(bytes);
        CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, kNoTranspose, kNoTranspose, &kAlpha,
                                                     obj.a, obj.b, &kBeta, obj.c, kValueType,
                                                     CUSPARSE_SPGEMM_DEFAULT, obj.op, &bytes,
                                                     buffer1.data()));
    });

    // 2. compute (result goes to cuSPARSE's internal storage)
    DeviceBuffer<unsigned char> buffer2;
    timed(stage(&CusparseSpgemmTimings::computeMs), [&] {
        size_t bytes = 0;
        CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, kNoTranspose, kNoTranspose, &kAlpha, obj.a,
                                              obj.b, &kBeta, obj.c, kValueType,
                                              CUSPARSE_SPGEMM_DEFAULT, obj.op, &bytes, nullptr));
        buffer2.allocate(bytes);
        CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, kNoTranspose, kNoTranspose, &kAlpha, obj.a,
                                              obj.b, &kBeta, obj.c, kValueType,
                                              CUSPARSE_SPGEMM_DEFAULT, obj.op, &bytes,
                                              buffer2.data()));
    });

    // 3. nnz(C) -> allocate C -> copy
    int64_t cRows = 0, cCols = 0, cNnz = 0;
    CUSPARSE_CHECK(cusparseSpMatGetSize(obj.c, &cRows, &cCols, &cNnz));
    if (cNnz > INT_MAX)  // our formats use int indices
        throw std::invalid_argument("cuSPARSE SpGEMM: nnz(C) exceeds INT_MAX.");

    timed(stage(&CusparseSpgemmTimings::copyMs), [&] {
        c.rowPtr.allocate(a.rows + 1);
        c.colIdx.allocate(static_cast<size_t>(cNnz));
        c.vals.allocate(static_cast<size_t>(cNnz));
        CUSPARSE_CHECK(cusparseCsrSetPointers(obj.c, c.rowPtr.data(), c.colIdx.data(),
                                              c.vals.data()));
        CUSPARSE_CHECK(cusparseSpGEMM_copy(handle, kNoTranspose, kNoTranspose, &kAlpha, obj.a,
                                           obj.b, &kBeta, obj.c, kValueType,
                                           CUSPARSE_SPGEMM_DEFAULT, obj.op));
    });
    // Freeing buffer1/buffer2 here is safe: cudaFree waits for pending GPU work.
    return c;
}

} // namespace

// ---------------------------------------------------------------------------
// SpMV
// ---------------------------------------------------------------------------

CusparseSpmv::CusparseSpmv(const CusparseHandle &handle, const DeviceCsrMatrix &a,
                           const DeviceBuffer<float> &x, DeviceBuffer<float> &y)
    : handle_(handle.get()), yBuffer_(&y) {
    // Check before creating anything: a throwing constructor skips the destructor.
    dimCheck(x.size() == static_cast<size_t>(a.cols) && y.size() == static_cast<size_t>(a.rows),
             "cuSPARSE SpMV (CSR): x.size() must be A.cols and y.size() must be A.rows.");
    trivial_ = a.nnz() == 0;
    if (trivial_) return;

    mat_ = makeCsrDescr(a.view());
    finishSetup(x, y);
}

CusparseSpmv::CusparseSpmv(const CusparseHandle &handle, const DeviceCooMatrix &a,
                           const DeviceBuffer<float> &x, DeviceBuffer<float> &y)
    : handle_(handle.get()), yBuffer_(&y) {
    dimCheck(x.size() == static_cast<size_t>(a.cols) && y.size() == static_cast<size_t>(a.rows),
             "cuSPARSE SpMV (COO): x.size() must be A.cols and y.size() must be A.rows.");
    trivial_ = a.nnz() == 0;
    if (trivial_) return;

    // Our COO is sorted by (row, col), as cuSPARSE expects.
    CUSPARSE_CHECK(cusparseCreateConstCoo(&mat_, a.rows, a.cols, a.nnz(), a.rowIdx.data(),
                                          a.colIdx.data(), a.vals.data(), kIndexType,
                                          kIndexBase, kValueType));
    finishSetup(x, y);
}

CusparseSpmv::CusparseSpmv(const CusparseHandle &handle, const DeviceCscMatrix &a,
                           const DeviceBuffer<float> &x, DeviceBuffer<float> &y)
    : handle_(handle.get()), yBuffer_(&y) {
    dimCheck(x.size() == static_cast<size_t>(a.cols) && y.size() == static_cast<size_t>(a.rows),
             "cuSPARSE SpMV (CSC): x.size() must be A.cols and y.size() must be A.rows.");
    trivial_ = a.nnz() == 0;
    if (trivial_) return;

    CUSPARSE_CHECK(cusparseCreateConstCsc(&mat_, a.rows, a.cols, a.nnz(), a.colPtr.data(),
                                          a.rowIdx.data(), a.vals.data(), kIndexType,
                                          kIndexType, kIndexBase, kValueType));
    finishSetup(x, y);
}

void CusparseSpmv::finishSetup(const DeviceBuffer<float> &x, DeviceBuffer<float> &y) {
    // Called from a constructor, whose throw skips the destructor: free here.
    try {
        CUSPARSE_CHECK(cusparseCreateConstDnVec(&x_, static_cast<int64_t>(x.size()), x.data(),
                                                kValueType));
        CUSPARSE_CHECK(cusparseCreateDnVec(&y_, static_cast<int64_t>(y.size()), y.data(),
                                           kValueType));

        // ALG_DEFAULT: the library picks the algorithm; the workspace may be 0 bytes.
        size_t bytes = 0;
        CUSPARSE_CHECK(cusparseSpMV_bufferSize(handle_, kNoTranspose, &kAlpha, mat_, x_, &kBeta,
                                               y_, kValueType, CUSPARSE_SPMV_ALG_DEFAULT,
                                               &bytes));
        workspace_.allocate(bytes);
    } catch (...) {
        destroyDescriptors();
        throw;
    }
}

void CusparseSpmv::destroyDescriptors() {  // no checks: also used by the destructor
    if (y_ != nullptr) cusparseDestroyDnVec(y_);
    if (x_ != nullptr) cusparseDestroyDnVec(x_);
    if (mat_ != nullptr) cusparseDestroySpMat(mat_);
    y_ = nullptr;
    x_ = nullptr;
    mat_ = nullptr;
}

CusparseSpmv::~CusparseSpmv() { destroyDescriptors(); }

void CusparseSpmv::run() {
    if (trivial_) {
        yBuffer_->setZero();  // empty A: y = 0
        return;
    }
    CUSPARSE_CHECK(cusparseSpMV(handle_, kNoTranspose, &kAlpha, mat_, x_, &kBeta, y_, kValueType,
                                CUSPARSE_SPMV_ALG_DEFAULT, workspace_.data()));
}

// ---------------------------------------------------------------------------
// SpGEMM
// ---------------------------------------------------------------------------

DeviceCsrMatrix spgemmCsrCusparse(const CusparseHandle &handle, const DeviceCsrMatrix &a,
                                  const DeviceCsrMatrix &b, CusparseSpgemmTimings *timings) {
    dimCheck(a.cols == b.rows, "cuSPARSE SpGEMM: a.cols has to be the same as b.rows.");
    return spgemmCsr(handle.get(), a.view(), b.view(), timings);
}

// C^T = B^T * A^T: CSC arrays of M are the CSR arrays of M^T, so the CSR
// result for (B^T, A^T) is C in CSC.
DeviceCscMatrix spgemmCscCusparse(const CusparseHandle &handle, const DeviceCscMatrix &a,
                                  const DeviceCscMatrix &b, CusparseSpgemmTimings *timings) {
    dimCheck(a.cols == b.rows, "cuSPARSE SpGEMM: a.cols has to be the same as b.rows.");

    const auto transposeAsCsr = [](const DeviceCscMatrix &m) {
        CsrView v(m.cols, m.rows, m.nnz());
        v.rowPtr = m.colPtr.data();
        v.colIdx = m.rowIdx.data();
        v.vals = m.vals.data();
        return v;
    };
    DeviceCsrMatrix cT = spgemmCsr(handle.get(), transposeAsCsr(b), transposeAsCsr(a), timings);

    DeviceCscMatrix c(a.rows, b.cols);
    c.colPtr = std::move(cT.rowPtr);
    c.rowIdx = std::move(cT.colIdx);
    c.vals = std::move(cT.vals);
    return c;
}

// COO -> CSR (rowPtr only), CSR routine, CSR -> COO; conversions are cuSPARSE too.
DeviceCooMatrix spgemmCooCusparse(const CusparseHandle &handle, const DeviceCooMatrix &a,
                                  const DeviceCooMatrix &b, CusparseSpgemmTimings *timings) {
    dimCheck(a.cols == b.rows, "cuSPARSE SpGEMM: a.cols has to be the same as b.rows.");
    float *conversionMs = timings != nullptr ? &timings->conversionMs : nullptr;

    // No products: empty C (Xcoo2csr would get null arrays).
    if (a.nnz() == 0 || b.nnz() == 0) return DeviceCooMatrix(a.rows, b.cols);

    // Sorted COO: colIdx / vals are already in CSR order.
    const auto asCsr = [&handle](const DeviceCooMatrix &m, DeviceBuffer<int> &rowPtr) {
        rowPtr.allocate(m.rows + 1);
        CUSPARSE_CHECK(cusparseXcoo2csr(handle.get(), m.rowIdx.data(), m.nnz(), m.rows,
                                        rowPtr.data(), kIndexBase));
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

    DeviceCsrMatrix cCsr = spgemmCsr(handle.get(), aCsr, bCsr, timings);

    DeviceCooMatrix c(cCsr.rows, cCsr.cols);
    timed(conversionMs, [&] {
        c.rowIdx.allocate(cCsr.nnz());
        // nnz(C) may be 0 even for non-empty A and B
        if (cCsr.nnz() == 0) return;
        CUSPARSE_CHECK(cusparseXcsr2coo(handle.get(), cCsr.rowPtr.data(), cCsr.nnz(), c.rows,
                                        c.rowIdx.data(), kIndexBase));
    });
    c.colIdx = std::move(cCsr.colIdx);
    c.vals = std::move(cCsr.vals);
    return c;
}
