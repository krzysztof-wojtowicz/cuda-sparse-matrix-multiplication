// Tests for the error handling in cuda_utils.cuh: failed CUDA / cuSPARSE calls
// throw CudaError, and the context survives a non-sticky error.

#include <cstddef>

#include "cuda_utils.cuh"
#include "test_framework.h"

namespace {

/// true if f() throws CudaError.
template <typename F>
bool throwsCudaError(F f) {
    try {
        f();
    } catch (const CudaError &) {
        return true;
    }
    return false;
}

} // namespace

// An allocation far beyond any GPU's memory fails (non-sticky error).
TEST(cuda_utils, failed_allocation_throws_and_context_survives) {
    constexpr size_t kHugeCount = size_t{1} << 40;  // 4 TiB of floats
    CHECK(throwsCudaError([] { DeviceBuffer<float> huge(kHugeCount); }));
    cudaGetLastError();  // clear the (non-sticky) error

    DeviceBuffer<float> small(16);
    small.setZero();
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
}

TEST(cuda_utils, cuda_check_throws) {
    // cudaMemcpy with a null destination and non-zero size is rejected.
    CHECK(throwsCudaError([] {
        int host = 0;
        CUDA_CHECK(cudaMemcpy(nullptr, &host, sizeof(int), cudaMemcpyHostToDevice));
    }));
    cudaGetLastError();
}

TEST(cuda_utils, cusparse_check_throws) {
    // A null handle pointer is rejected (CUSPARSE_STATUS_INVALID_VALUE).
    CHECK(throwsCudaError([] { CUSPARSE_CHECK(cusparseCreate(nullptr)); }));
}
