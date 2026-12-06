#pragma once

// General-purpose CUDA helpers:
//   CudaError, CUDA_CHECK, CUDA_CHECK_LAST,
//   CUSPARSE_CHECK                              - error checking (throw)
//   GpuTimer, CpuTimer                          - timing in ms
//   DeviceBuffer<T>                             - RAII device array
//   printDeviceInfo                             - basic GPU parameters

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cusparse.h>

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------

// A failed CUDA / cuSPARSE call throws CudaError (not exit(), which would skip
// destructors): the stack unwinds, RAII objects free their resources, and main()
// prints the message. Destructors never use these macros (they must not throw).
class CudaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace detail {
// Throws "<api> error <name> at <file>:<line>: <description>".
[[noreturn]] inline void throwGpuError(const char *api, const char *name, const char *description,
                                       const char *file, const int line) {
    throw CudaError(std::string(api) + " error " + name + " at " + file + ":" +
                    std::to_string(line) + ": " + description);
}
} // namespace detail

// Wraps a CUDA runtime call.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        const cudaError_t err_ = (call);                                      \
        if (err_ != cudaSuccess) {                                            \
            detail::throwGpuError("CUDA", cudaGetErrorName(err_),             \
                                  cudaGetErrorString(err_), __FILE__,         \
                                  __LINE__);                                  \
        }                                                                     \
    } while (0)

// Call right after a kernel launch: <<<...>>> returns no error code.
// Catches launch errors only; runtime errors show up at the next sync.
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

// Same as CUDA_CHECK, for cuSPARSE calls.
#define CUSPARSE_CHECK(call)                                                  \
    do {                                                                      \
        const cusparseStatus_t st_ = (call);                                  \
        if (st_ != CUSPARSE_STATUS_SUCCESS) {                                 \
            detail::throwGpuError("cuSPARSE", cusparseGetErrorName(st_),      \
                                  cusparseGetErrorString(st_), __FILE__,      \
                                  __LINE__);                                  \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Timers
// ---------------------------------------------------------------------------

// GPU time between start() and stop(), measured with CUDA events: they time the
// GPU work itself, not only the asynchronous launch a host clock would see.
class GpuTimer {
public:
    explicit GpuTimer(cudaStream_t stream = nullptr) : stream_(stream) {
        CUDA_CHECK(cudaEventCreate(&start_));
        // A throwing constructor skips the destructor: free the first event here.
        const cudaError_t err = cudaEventCreate(&stop_);
        if (err != cudaSuccess) {
            cudaEventDestroy(start_);
            CUDA_CHECK(err);
        }
    }

    ~GpuTimer() {
        // No CUDA_CHECK: a destructor must not throw.
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start() const { CUDA_CHECK(cudaEventRecord(start_, stream_)); }

    // Waits for the GPU and returns elapsed time in ms.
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

// Host (CPU) time between start() and stop(), in ms.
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

// Move-only: a copy would cause a double cudaFree.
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

    // (Re)allocates for `count` elements; old content is lost.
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

    // Host -> device; reallocates if sizes differ.
    void copyFromHost(const std::vector<T>& host) {
        if (host.size() != size_) {
            allocate(host.size());
        }
        if (size_ > 0) {
            CUDA_CHECK(cudaMemcpy(ptr_, host.data(), bytes(), cudaMemcpyHostToDevice));
        }
    }

    // Device -> host; resizes `host` to the buffer size.
    void copyToHost(std::vector<T>& host) const {
        host.resize(size_);
        if (size_ > 0) {
            CUDA_CHECK(cudaMemcpy(host.data(), ptr_, bytes(), cudaMemcpyDeviceToHost));
        }
    }

    // Zeroes all bytes (gives 0 for integer and floating-point types).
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

// Prints basic parameters of the current GPU, including theoretical
// memory bandwidth (the upper bound for memory-bound kernels).
inline void printDeviceInfo() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    int memClockKHz = 0;
    int busWidthBits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&busWidthBits, cudaDevAttrGlobalMemoryBusWidth, device));

    // Factor 2: DDR memory transfers twice per clock cycle.
    const double bandwidthGBs = 2.0 * memClockKHz * 1e3 * (busWidthBits / 8.0) / 1e9;

    std::printf("GPU: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("  SMs: %d, max threads/block: %d, warp size: %d\n",
                prop.multiProcessorCount, prop.maxThreadsPerBlock, prop.warpSize);
    std::printf("  Global memory: %.2f GB, shared memory/block: %zu KB\n",
                static_cast<double>(prop.totalGlobalMem) / 1e9, prop.sharedMemPerBlock / 1024);
    std::printf("  Theoretical memory bandwidth: %.1f GB/s\n", bandwidthGBs);

    // runtime = toolkit the program was built with (`nvcc --version`),
    // driver  = max CUDA version the driver supports (`nvidia-smi`).
    // Driver must be >= runtime. Encoding: 1000*major + 10*minor.
    int runtimeVersion = 0;
    int driverVersion = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVersion));
    CUDA_CHECK(cudaDriverGetVersion(&driverVersion));
    std::printf("  CUDA runtime: %d.%d, driver supports up to: %d.%d\n",
                runtimeVersion / 1000, (runtimeVersion % 1000) / 10,
                driverVersion / 1000, (driverVersion % 1000) / 10);
}