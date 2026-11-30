#pragma once

/*
 * cuda_utils.cuh
 *
 * Common CUDA infrastructure used across the project:
 *   - CUDA_CHECK / CUDA_CHECK_LAST / CUSPARSE_CHECK : error checking macros
 *   - GpuTimer      : measures GPU time with CUDA events (kernels, memcpy)
 *   - CpuTimer      : measures host time with std::chrono
 *   - DeviceBuffer  : RAII wrapper for a device array (no manual cudaFree)
 *   - printDeviceInfo : prints GPU parameters (used in the report)
 */

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>

#include <cuda_runtime.h>
#include <cusparse.h>

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------

// Wraps any CUDA runtime call. On failure prints the error with file/line
// and terminates the program.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",              \
                         cudaGetErrorName(err_), __FILE__, __LINE__,          \
                         cudaGetErrorString(err_));                           \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// Kernel launches (<<<...>>>) do not return an error code. Call this right
// after a launch to catch configuration errors (e.g. too many threads per
// block). Errors that occur during kernel execution are reported later,
// at the next synchronizing call (cudaDeviceSynchronize, cudaMemcpy, ...).
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

// Same as CUDA_CHECK, for cuSPARSE library calls.
#define CUSPARSE_CHECK(call)                                                  \
    do {                                                                      \
        cusparseStatus_t st_ = (call);                                        \
        if (st_ != CUSPARSE_STATUS_SUCCESS) {                                 \
            std::fprintf(stderr, "cuSPARSE error %d at %s:%d: %s\n",          \
                         static_cast<int>(st_), __FILE__, __LINE__,           \
                         cusparseGetErrorString(st_));                        \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Timers
// ---------------------------------------------------------------------------

// Measures elapsed GPU time between start() and stop() using CUDA events.
// Events are recorded in the GPU command stream, so the measurement covers
// exactly the work enqueued between them (kernels, async copies), unlike
// host clocks which would only measure the (asynchronous) launch overhead.
class GpuTimer {
public:
    explicit GpuTimer(cudaStream_t stream = nullptr) : stream_(stream) {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~GpuTimer() {
        // No CUDA_CHECK here: destructors must not terminate the program.
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start() const { CUDA_CHECK(cudaEventRecord(start_, stream_)); }

    // Records the stop event, waits for it and returns elapsed time in ms.
    [[nodiscard]] float stop() const {
        CUDA_CHECK(cudaEventRecord(stop_, stream_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaStream_t stream_;
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

// Measures elapsed host (CPU) time in milliseconds.
class CpuTimer {
public:
    void start() { begin_ = Clock::now(); }

    [[nodiscard]] double stop() const {
        const auto end = Clock::now();
        return std::chrono::duration<double, std::milli>(end - begin_).count();
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point begin_{};
};

// ---------------------------------------------------------------------------
// DeviceBuffer<T> - owning RAII wrapper for a device array
// ---------------------------------------------------------------------------

// Allocates memory in the constructor (or allocate()) and frees it in the
// destructor, so device memory cannot leak even on early returns.
// Copying is disabled (it would lead to a double cudaFree); moving is allowed,
// so buffers can be returned from functions and stored in structs.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(const size_t count) { allocate(count); }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    // (Re)allocates the buffer for `count` elements. Previous content is lost.
    void allocate(const size_t count) {
        release();
        if (count > 0) {
            CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
        }
        size_ = count;
    }

    void release() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);  // no CUDA_CHECK: called from the destructor
            ptr_ = nullptr;
        }
        size_ = 0;
    }

    // Host -> device. Reallocates if the sizes differ.
    void copyFromHost(const std::vector<T>& host) {
        if (host.size() != size_) {
            allocate(host.size());
        }
        if (size_ > 0) {
            CUDA_CHECK(cudaMemcpy(ptr_, host.data(), bytes(), cudaMemcpyHostToDevice));
        }
    }

    // Device -> host. Resizes the destination vector to the buffer size.
    void copyToHost(std::vector<T>& host) const {
        host.resize(size_);
        if (size_ > 0) {
            CUDA_CHECK(cudaMemcpy(host.data(), ptr_, bytes(), cudaMemcpyDeviceToHost));
        }
    }

    // Sets all bytes to zero (valid as 0 for int and 0.0f for float).
    void setZero() const {
        if (size_ > 0) {
            CUDA_CHECK(cudaMemset(ptr_, 0, bytes()));
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    [[nodiscard]] size_t size() const { return size_; }
    [[nodiscard]] size_t bytes() const { return size_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    size_t size_ = 0;
};

// ---------------------------------------------------------------------------
// Device information
// ---------------------------------------------------------------------------

// Prints the parameters of the current GPU. Theoretical memory bandwidth is
// used later to evaluate how close SpMV (a memory-bound operation) gets to
// the hardware limit.
inline void printDeviceInfo() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    int memClockKHz = 0;
    int busWidthBits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&busWidthBits, cudaDevAttrGlobalMemoryBusWidth, device));

    // DDR memory transfers data twice per clock cycle -> factor 2.
    const double bandwidthGBs = 2.0 * memClockKHz * 1e3 * (busWidthBits / 8.0) / 1e9;

    std::printf("GPU: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("  SMs: %d, max threads/block: %d, warp size: %d\n",
                prop.multiProcessorCount, prop.maxThreadsPerBlock, prop.warpSize);
    std::printf("  Global memory: %.2f GB, shared memory/block: %zu KB\n",
                prop.totalGlobalMem / 1e9, prop.sharedMemPerBlock / 1024);
    std::printf("  Theoretical memory bandwidth: %.1f GB/s\n", bandwidthGBs);

    // Two different versions, often confused:
    //  - runtime: the CUDA Toolkit this program was built and linked with
    //    (libcudart, matches `nvcc --version`),
    //  - driver: the highest CUDA version the installed driver supports
    //    (the "CUDA Version" shown by nvidia-smi).
    // The driver is backward compatible, so it must be >= runtime.
    // Both are encoded as 1000 * major + 10 * minor (e.g. 12060 -> 12.6).
    int runtimeVersion = 0;
    int driverVersion = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));
    CUDA_CHECK(cudaDriverGetVersion(&driverVersion));
    std::printf("  CUDA runtime: %d.%d, driver supports up to: %d.%d\n",
                runtimeVersion / 1000, (runtimeVersion % 1000) / 10,
                driverVersion / 1000, (driverVersion % 1000) / 10);
}