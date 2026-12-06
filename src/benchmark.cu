// Benchmark driver: CPU vs our GPU kernels vs cuSPARSE. See benchmark.cuh.

#include "benchmark.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "conversions.h"
#include "cpu_reference.h"
#include "device_formats.cuh"
#include "file_io.h"
#include "generators.h"
#include "spgemm_kernels.cuh"
#include "spmv_kernels.cuh"

namespace {

// Max relative error vs the reference (same as in the tests).
constexpr double kRelTol = 1e-4;

// Elements below 1% of the largest |reference| are compared absolutely (see maxRelError).
constexpr double kAbsFloor = 1e-2;

// Use at most 90% of free memory; the rest covers what is not counted
// (cuSPARSE buffers, rowPtr/colPtr, fragmentation).
constexpr double kMemoryHeadroom = 0.9;

// GPU bytes per SpGEMM product (nnz(C) <= products):
// our hash table 8 + our C 8 + cuSPARSE C kept for the check 12 (COO).
constexpr double kSpgemmBytesPerProduct = 28.0;

// Host bytes per non-zero of A (or B) in all formats: COO 12 + CSR 8 + CSC 8.
constexpr double kHostBytesPerNnz = 28.0;

// Host bytes per non-zero of C: CPU, cuSPARSE and our copy, up to 12 B each (COO).
constexpr double kHostBytesPerNnzC = 36.0;

// Empty table cell, printed as "-".
constexpr double kNotApplicable = -1.0;

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

/// Mean and standard deviation in ms.
struct Stat {
    double mean = kNotApplicable;
    double stddev = 0.0;
};

Stat summarize(const std::vector<double> &samples) {
    Stat s;
    if (samples.empty()) return s;
    const auto n = static_cast<double>(samples.size());

    double sum = 0.0;
    for (const double v : samples) sum += v;
    s.mean = sum / n;

    double sq = 0.0;
    for (const double v : samples) sq += (v - s.mean) * (v - s.mean);
    s.stddev = samples.size() > 1 ? std::sqrt(sq / (n - 1.0)) : 0.0;
    return s;
}

/// Times `reps` calls of f() with Timer (GpuTimer / CpuTimer).
/// warmUp: one untimed call first (pays one-time init costs).
/// A value returned by f is destroyed after timer.stop(): its cudaFree is not timed.
template <typename Timer, typename F>
Stat measure(const int reps, const bool warmUp, F &&f) {
    if (warmUp) {
        f();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    Timer timer;
    std::vector<double> samples;
    samples.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        timer.start();
        if constexpr (std::is_void_v<std::invoke_result_t<F &>>) {
            f();
            samples.push_back(timer.stop());
        } else {
            [[maybe_unused]] const auto result = f();
            samples.push_back(timer.stop());
        }
    }
    return summarize(samples);
}

// ---------------------------------------------------------------------------
// Copies into already allocated buffers, so only the copy is timed
// (h2d() / d2h() do the first, allocating copy).
// ---------------------------------------------------------------------------

void uploadInto(DeviceCooMatrix &d, const CooMatrix &h) {
    d.rowIdx.copyFromHost(h.rowIdx);
    d.colIdx.copyFromHost(h.colIdx);
    d.vals.copyFromHost(h.vals);
}

void uploadInto(DeviceCsrMatrix &d, const CsrMatrix &h) {
    d.rowPtr.copyFromHost(h.rowPtr);
    d.colIdx.copyFromHost(h.colIdx);
    d.vals.copyFromHost(h.vals);
}

void uploadInto(DeviceCscMatrix &d, const CscMatrix &h) {
    d.colPtr.copyFromHost(h.colPtr);
    d.rowIdx.copyFromHost(h.rowIdx);
    d.vals.copyFromHost(h.vals);
}

void downloadInto(const DeviceCooMatrix &d, CooMatrix &h) {
    d.rowIdx.copyToHost(h.rowIdx);
    d.colIdx.copyToHost(h.colIdx);
    d.vals.copyToHost(h.vals);
}

void downloadInto(const DeviceCsrMatrix &d, CsrMatrix &h) {
    d.rowPtr.copyToHost(h.rowPtr);
    d.colIdx.copyToHost(h.colIdx);
    d.vals.copyToHost(h.vals);
}

void downloadInto(const DeviceCscMatrix &d, CscMatrix &h) {
    d.colPtr.copyToHost(h.colPtr);
    d.rowIdx.copyToHost(h.rowIdx);
    d.vals.copyToHost(h.vals);
}

// ---------------------------------------------------------------------------
// Correctness
// ---------------------------------------------------------------------------

/// Max error of `a` vs the reference `b` (infinity on size mismatch or NaN):
///   |a_i - b_i| / max(|a_i|, |b_i|, floor),   floor = kAbsFloor * max_j |b_j|.
/// The floor makes the check absolute for elements much smaller than the largest:
/// a signed sum that cancels to ~0 keeps a rounding error of ~eps * sum|terms|,
/// so its relative error could be huge.
double maxRelError(const std::vector<float> &a, const std::vector<float> &b) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    if (a.size() != b.size()) return kInf;

    double maxAbs = 0.0;
    for (const float v : b) maxAbs = std::max(maxAbs, static_cast<double>(std::fabs(v)));
    const double floor = kAbsFloor * maxAbs;

    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) continue;
        const double ai = a[i], bi = b[i];
        const double diff = std::fabs(ai - bi);
        const double scale = std::max({std::fabs(ai), std::fabs(bi), floor});
        const double err = diff / scale;
        if (std::isnan(err)) return kInf;
        worst = std::max(worst, err);
    }
    return worst;
}

/// SpGEMM error: infinity if the structure differs, else maxRelError of the values.
double sparseError(const CooMatrix &c, const CooMatrix &ref) {
    if (c.rows != ref.rows || c.cols != ref.cols || c.rowIdx != ref.rowIdx ||
        c.colIdx != ref.colIdx)
        return std::numeric_limits<double>::infinity();
    return maxRelError(c.vals, ref.vals);
}

double sparseError(const CsrMatrix &c, const CsrMatrix &ref) {
    if (c.rows != ref.rows || c.cols != ref.cols || c.rowPtr != ref.rowPtr ||
        c.colIdx != ref.colIdx)
        return std::numeric_limits<double>::infinity();
    return maxRelError(c.vals, ref.vals);
}

double sparseError(const CscMatrix &c, const CscMatrix &ref) {
    if (c.rows != ref.rows || c.cols != ref.cols || c.colPtr != ref.colPtr ||
        c.rowIdx != ref.rowIdx)
        return std::numeric_limits<double>::infinity();
    return maxRelError(c.vals, ref.vals);
}

// ---------------------------------------------------------------------------
// Result table
// ---------------------------------------------------------------------------

enum class Format { Coo, Csr, Csc };
enum class Impl { Cpu, Gpu, Cusparse };

const char *formatName(const Format f) {
    switch (f) {
        case Format::Coo: return "COO";
        case Format::Csr: return "CSR";
        default: return "CSC";
    }
}

/// One table line: one implementation in one format.
struct Row {
    std::string name;
    Format format;
    Impl impl;
    double h2dMs = kNotApplicable;
    double setupMs = kNotApplicable;  // cuSPARSE SpMV only
    Stat compute;
    double d2hMs = kNotApplicable;
    double flops = 0.0;
    double bytes = 0.0;               // minimal memory traffic; 0 = no GB/s
    double relErr = std::numeric_limits<double>::quiet_NaN();  // NaN = not checked
    bool isReference = false;

    Row(std::string name, const Format format, const Impl impl, const double flops,
        const double bytes)
        : name(std::move(name)), format(format), impl(impl), flops(flops), bytes(bytes) {}

    [[nodiscard]] bool failed() const {
        return !isReference && !std::isnan(relErr) && !(relErr <= kRelTol);
    }

    /// H2D + setup + compute + D2H.
    [[nodiscard]] double endToEndMs() const {
        double t = compute.mean;
        for (const double stage : {h2dMs, setupMs, d2hMs})
            if (stage > 0.0) t += stage;
        return t;
    }
};

/// v formatted with fmt; "-" for kNotApplicable / NaN.
std::string cell(const double v, const char *fmt = "%.3f") {
    if (!(v >= 0.0)) return "-";
    char buf[48];
    std::snprintf(buf, sizeof buf, fmt, v);
    return buf;
}

std::string errorCell(const Row &r) {
    if (r.isReference) return "ref";
    if (std::isnan(r.relErr)) return "-";
    if (std::isinf(r.relErr)) return "structure";
    return cell(r.relErr, "%.1e");
}

std::string checkCell(const Row &r) {
    if (r.isReference) return "ref";
    if (std::isnan(r.relErr)) return "-";
    return r.failed() ? "FAIL" : "OK";
}

/// Prints rows grouped by format; returns the number of failed checks.
/// speedup = CPU / compute time, e2e = CPU / endToEndMs() (CPU of the same format).
int printTable(std::vector<Row> rows) {
    std::stable_sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) {
        if (a.format != b.format) return a.format < b.format;
        return a.impl < b.impl;
    });

    std::printf("  %-16s %9s %9s %20s %9s %9s %8s %8s %8s %9s %6s\n", "implementation",
                "H2D ms", "setup ms", "compute ms", "D2H ms", "GFLOP/s", "GB/s", "speedup",
                "e2e", "rel err", "check");

    int failures = 0;
    for (const Row &r : rows) {
        // CPU row of the same format (none with --no-cpu)
        const auto cpu = std::find_if(rows.begin(), rows.end(), [&](const Row &c) {
            return c.impl == Impl::Cpu && c.format == r.format;
        });
        const bool hasBaseline = r.impl != Impl::Cpu && cpu != rows.end();

        const double ms = r.compute.mean;
        const std::string compute = cell(ms) + " +- " + cell(r.compute.stddev);
        const double gflops = ms > 0.0 ? r.flops / (ms * 1e6) : kNotApplicable;
        const double gbs = (ms > 0.0 && r.bytes > 0.0) ? r.bytes / (ms * 1e6) : kNotApplicable;
        const double speedup = hasBaseline ? cpu->compute.mean / ms : kNotApplicable;
        const double speedupE2e =
            hasBaseline ? cpu->compute.mean / r.endToEndMs() : kNotApplicable;

        std::printf("  %-16s %9s %9s %20s %9s %9s %8s %8s %8s %9s %6s\n", r.name.c_str(),
                    cell(r.h2dMs).c_str(), cell(r.setupMs).c_str(), compute.c_str(),
                    cell(r.d2hMs).c_str(), cell(gflops, "%.2f").c_str(),
                    cell(gbs, "%.1f").c_str(), cell(speedup, "%.1fx").c_str(),
                    cell(speedupE2e, "%.1fx").c_str(), errorCell(r).c_str(),
                    checkCell(r).c_str());
        if (r.failed()) ++failures;
    }
    return failures;
}

// ---------------------------------------------------------------------------
// Configuration helpers
// ---------------------------------------------------------------------------

void printHeader(const char *op, const BenchConfig &cfg) {
    if (cfg.kind == MatrixKind::Random)
        std::printf("\n==== %s | random %d x %d, density %g ====\n", op, cfg.rows, cfg.cols,
                    cfg.density);
    else
        std::printf("\n==== %s | banded n = %d, band k = %d, fill %g ====\n", op, cfg.rows,
                    cfg.band, cfg.fill);
}

void printMatrixInfo(const char *name, const CooMatrix &m) {
    const double elements = static_cast<double>(m.rows) * m.cols;
    std::printf("  %s: %d x %d (%.3g elements), nnz %d (%.3g%% non-zero)\n", name, m.rows,
                m.cols, elements, m.nnz(), elements > 0 ? 100.0 * m.nnz() / elements : 0.0);
}

CooMatrix generateA(const BenchConfig &cfg) {
    if (cfg.kind == MatrixKind::Random)
        return generateRandomCoo(cfg.rows, cfg.cols, cfg.density, cfg.seed);
    return generateBandedCoo(cfg.rows, cfg.band, cfg.fill, cfg.seed);
}

/// SpGEMM: same parameters as A, another seed; random B is cols x cols.
CooMatrix generateB(const BenchConfig &cfg) {
    if (cfg.kind == MatrixKind::Random)
        return generateRandomCoo(cfg.cols, cfg.cols, cfg.density, cfg.seed + 1);
    return generateBandedCoo(cfg.rows, cfg.band, cfg.fill, cfg.seed + 1);
}

/// false (prints SKIPPED) if `bytes` do not fit into free GPU memory.
bool fitsInGpuMemory(const double bytes) {
    size_t freeBytes = 0, totalBytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
    if (bytes <= kMemoryHeadroom * static_cast<double>(freeBytes)) return true;
    std::printf("  SKIPPED: needs ~%.2f GB of GPU memory, %.2f GB free\n", bytes / 1e9,
                static_cast<double>(freeBytes) / 1e9);
    return false;
}

/// Expected nnz of A (known before generating it).
double expectedNnz(const BenchConfig &cfg) {
    if (cfg.kind == MatrixKind::Random)
        return static_cast<double>(cfg.rows) * cfg.cols * cfg.density;
    const int k = std::min(cfg.band, cfg.rows - 1);  // clamped like in the generator
    return static_cast<double>(cfg.rows) * (2.0 * k + 1.0) * cfg.fill;
}

/// Expected nnz of one row of B.
double expectedRowNnzB(const BenchConfig &cfg) {
    if (cfg.kind == MatrixKind::Random) return cfg.cols * cfg.density;
    return (2.0 * std::min(cfg.band, cfg.rows - 1) + 1.0) * cfg.fill;
}

/// Upper bound of nnz(C): min(products, whole matrix / band of half-width 2k).
double nnzCBound(const BenchConfig &cfg) {
    const double products = expectedNnz(cfg) * expectedRowNnzB(cfg);
    const double structural =
        cfg.kind == MatrixKind::Random
            ? static_cast<double>(cfg.rows) * cfg.cols
            : static_cast<double>(cfg.rows) * (4.0 * std::min(cfg.band, cfg.rows - 1) + 1.0);
    return std::min(products, structural);
}

/// false (prints SKIPPED) if `bytes` do not fit into available host RAM
/// (/proc/meminfo). Checked before generating, to avoid the OOM killer.
bool fitsInHostMemory(const double bytes) {
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    double kb = 0.0;
    while (meminfo >> key >> kb) {
        if (key == "MemAvailable:") {
            const double available = kb * 1024.0;
            if (bytes <= kMemoryHeadroom * available) return true;
            std::printf("  SKIPPED: needs ~%.2f GB of host memory, %.2f GB available\n",
                        bytes / 1e9, available / 1e9);
            return false;
        }
        meminfo.ignore(std::numeric_limits<std::streamsize>::max(), '\n');  // skip "kB"
    }
    return true;
}

/// Number of products a_ik * b_kj: sum of len(row k of B) over non-zeros a_ik.
/// FLOPs = 2 * products; also the size of our hash tables.
int64_t countProducts(const CsrMatrix &a, const CsrMatrix &b) {
    int64_t total = 0;
    for (const int k : a.colIdx) total += b.rowPtr[k + 1] - b.rowPtr[k];
    return total;
}

// ---------------------------------------------------------------------------
// SpGEMM, one format
// ---------------------------------------------------------------------------

/// CPU, cuSPARSE and our SpGEMM in one format. cuSPARSE runs first,
/// so it can be the reference with --no-cpu.
template <typename HostMatrix, typename CpuFn, typename GpuFn, typename CusparseFn>
void benchmarkSpgemmFormat(const Format format, const HostMatrix &a, const HostMatrix &b,
                           CpuFn cpuFn, GpuFn gpuFn, CusparseFn cusparseFn,
                           const BenchConfig &cfg, const CusparseHandle &handle,
                           const double flops, std::vector<Row> &rows,
                           std::vector<std::string> &stages, int &nnzC,
                           HostMatrix *result = nullptr) {
    const std::string fmt = formatName(format);
    char line[256];

    // 1. CPU (reference)
    HostMatrix cpuC(0, 0);
    if (cfg.runCpu) {
        Row cpu("CPU " + fmt, format, Impl::Cpu, flops, 0.0);
        cpu.compute = measure<CpuTimer>(cfg.cpuReps, false, [&] { cpuC = cpuFn(a, b); });
        cpu.isReference = true;
        rows.push_back(cpu);
    }

    // 2. Upload
    auto dA = h2d(a);
    auto dB = h2d(b);
    const double h2dMs = measure<GpuTimer>(cfg.reps, false, [&] {
                             uploadInto(dA, a);
                             uploadInto(dB, b);
                         }).mean;

    // 3. cuSPARSE: total time, then one extra run with stage times (they add syncs)
    Row lib("cuSPARSE " + fmt, format, Impl::Cusparse, flops, 0.0);
    lib.h2dMs = h2dMs;
    lib.compute = measure<GpuTimer>(cfg.reps, true,
                                    [&] { return cusparseFn(handle, dA, dB, nullptr); });
    CusparseSpgemmTimings libStages;
    const auto dLibC = cusparseFn(handle, dA, dB, &libStages);
    HostMatrix libC = d2h(dLibC);  // allocating copy
    lib.d2hMs = measure<GpuTimer>(cfg.reps, false, [&] { downloadInto(dLibC, libC); }).mean;
    if (cfg.runCpu) lib.relErr = sparseError(libC, cpuC);
    else lib.isReference = true;
    nnzC = libC.nnz();
    rows.push_back(lib);

    // 4. Ours, the same way
    Row ours("GPU " + fmt, format, Impl::Gpu, flops, 0.0);
    ours.h2dMs = h2dMs;
    ours.compute = measure<GpuTimer>(cfg.reps, true, [&] { return gpuFn(dA, dB, nullptr); });
    SpgemmTimings ourStages;
    const auto dOurC = gpuFn(dA, dB, &ourStages);
    HostMatrix ourC = d2h(dOurC);
    ours.d2hMs = measure<GpuTimer>(cfg.reps, false, [&] { downloadInto(dOurC, ourC); }).mean;
    ours.relErr = sparseError(ourC, cfg.runCpu ? cpuC : libC);
    rows.push_back(ours);
    if (result) *result = ourC;

    std::snprintf(line, sizeof line,
                  "    GPU %s       conversion %.3f | upper bound %.3f | scan %.3f | alloc %.3f"
                  " | accumulate %.3f | sort %.3f ms",
                  fmt.c_str(), ourStages.conversionMs, ourStages.upperBoundMs, ourStages.scanMs,
                  ourStages.allocMs, ourStages.accumulateMs, ourStages.sortMs);
    stages.emplace_back(line);
    std::snprintf(line, sizeof line,
                  "    cuSPARSE %s  conversion %.3f | descriptors %.3f | work estimation %.3f"
                  " | compute %.3f | copy %.3f ms",
                  fmt.c_str(), libStages.conversionMs, libStages.descriptorMs,
                  libStages.workEstimationMs, libStages.computeMs, libStages.copyMs);
    stages.emplace_back(line);
}

// ---------------------------------------------------------------------------
// Pipelines shared by generated matrices and matrices read from files
// ---------------------------------------------------------------------------

/// Skipped = the data does not fit into memory or the number of SpGEMM products
/// exceeds INT_MAX; nothing was computed.
enum class Outcome { Ok, Failed, Skipped };

/// SpMV y = A * x on given host data: conversions, CPU, cuSPARSE and our kernels
/// in all formats, table. inputStage / inputMs: how the caller obtained A and x
/// ("generate A + x" or "read A + x") and how long it took.
/// yOut (optional): receives y of our GPU CSR vector kernel (written to a file).
Outcome runSpmv(const CooMatrix &coo, const std::vector<float> &x, const char *inputStage,
                const double inputMs, const BenchConfig &cfg, const CusparseHandle &handle,
                std::vector<float> *yOut = nullptr) {
    // 1. Host conversions
    CpuTimer timer;
    timer.start();
    const CsrMatrix csr = coo2csr(coo);
    const double toCsrMs = timer.stop();
    timer.start();
    const CscMatrix csc = coo2csc(coo);
    const double toCscMs = timer.stop();

    printMatrixInfo("A", coo);
    std::printf("  host: %s %.1f ms | coo2csr %.1f ms | coo2csc %.1f ms\n", inputStage,
                inputMs, toCsrMs, toCscMs);

    // GPU holds all three formats + x + y at once
    const double vectorBytes = sizeof(float) * (static_cast<double>(coo.cols) + coo.rows);
    if (!fitsInGpuMemory(static_cast<double>(coo.bytes() + csr.bytes() + csc.bytes()) +
                         vectorBytes))
        return Outcome::Skipped;

    // 2 FLOPs per non-zero; traffic = A + x + y once (lower bound)
    const double flops = 2.0 * coo.nnz();
    const double cooBytes = static_cast<double>(coo.bytes()) + vectorBytes;
    const double csrBytes = static_cast<double>(csr.bytes()) + vectorBytes;
    const double cscBytes = static_cast<double>(csc.bytes()) + vectorBytes;

    std::vector<Row> rows;

    // 2. CPU, CSR is the reference
    std::vector<float> yCpuCoo, yCpuCsr, yCpuCsc;
    if (cfg.runCpu) {
        Row cpuCsr("CPU CSR", Format::Csr, Impl::Cpu, flops, csrBytes);
        cpuCsr.compute =
            measure<CpuTimer>(cfg.cpuReps, false, [&] { spmvCsr(csr, x, yCpuCsr); });
        cpuCsr.isReference = true;

        Row cpuCoo("CPU COO", Format::Coo, Impl::Cpu, flops, cooBytes);
        cpuCoo.compute =
            measure<CpuTimer>(cfg.cpuReps, false, [&] { spmvCoo(coo, x, yCpuCoo); });
        cpuCoo.relErr = maxRelError(yCpuCoo, yCpuCsr);

        Row cpuCsc("CPU CSC", Format::Csc, Impl::Cpu, flops, cscBytes);
        cpuCsc.compute =
            measure<CpuTimer>(cfg.cpuReps, false, [&] { spmvCsc(csc, x, yCpuCsc); });
        cpuCsc.relErr = maxRelError(yCpuCsc, yCpuCsr);

        rows.insert(rows.end(), {cpuCoo, cpuCsr, cpuCsc});
    }

    // 3. Upload
    DeviceCooMatrix dCoo = h2d(coo);
    DeviceCsrMatrix dCsr = h2d(csr);
    DeviceCscMatrix dCsc = h2d(csc);
    DeviceBuffer<float> dX;
    dX.copyFromHost(x);
    DeviceBuffer<float> dY(coo.rows);

    const double h2dX = measure<GpuTimer>(cfg.reps, false, [&] { dX.copyFromHost(x); }).mean;
    const double h2dCoo =
        measure<GpuTimer>(cfg.reps, false, [&] { uploadInto(dCoo, coo); }).mean + h2dX;
    const double h2dCsr =
        measure<GpuTimer>(cfg.reps, false, [&] { uploadInto(dCsr, csr); }).mean + h2dX;
    const double h2dCsc =
        measure<GpuTimer>(cfg.reps, false, [&] { uploadInto(dCsc, csc); }).mean + h2dX;

    // D2H of y is the same for every implementation: timed once
    std::vector<float> y(coo.rows);
    const double d2hY = measure<GpuTimer>(cfg.reps, true, [&] { dY.copyToHost(y); }).mean;

    // empty with --no-cpu: cuSPARSE CSR becomes the reference
    std::vector<float> reference = yCpuCsr;

    // y = NaN before each implementation: unwritten elements fail the check
    const auto poisonY = [&] { CUDA_CHECK(cudaMemset(dY.data(), 0xFF, dY.bytes())); };

    const auto checkY = [&](Row &r) {
        dY.copyToHost(y);
        if (reference.empty()) {
            reference = y;
            r.isReference = true;
        } else {
            r.relErr = maxRelError(y, reference);
        }
    };

    // 4. cuSPARSE: setup (host calls -> CpuTimer) and compute timed separately
    const auto runCusparse = [&](const char *name, const Format format, const double h2dMs,
                                 const double bytes, const auto &dA) {
        Row r(name, format, Impl::Cusparse, flops, bytes);
        r.h2dMs = h2dMs;
        r.d2hMs = d2hY;
        // non-movable object returned by value: OK with C++17 copy elision
        r.setupMs =
            measure<CpuTimer>(cfg.reps, true, [&] { return CusparseSpmv(handle, dA, dX, dY); })
                .mean;
        CusparseSpmv spmv(handle, dA, dX, dY);
        poisonY();
        r.compute = measure<GpuTimer>(cfg.reps, true, [&] { spmv.run(); });
        checkY(r);
        rows.push_back(r);
    };
    runCusparse("cuSPARSE CSR", Format::Csr, h2dCsr, csrBytes, dCsr);
    runCusparse("cuSPARSE COO", Format::Coo, h2dCoo, cooBytes, dCoo);
    runCusparse("cuSPARSE CSC", Format::Csc, h2dCsc, cscBytes, dCsc);

    // 5. Our kernels
    const auto runOurs = [&](const char *name, const Format format, const double h2dMs,
                             const double bytes, const auto &launch) {
        Row r(name, format, Impl::Gpu, flops, bytes);
        r.h2dMs = h2dMs;
        r.d2hMs = d2hY;
        poisonY();
        r.compute = measure<GpuTimer>(cfg.reps, true, launch);
        checkY(r);
        rows.push_back(r);
    };
    runOurs("GPU CSR scalar", Format::Csr, h2dCsr, csrBytes,
            [&] { spmvCsrScalarGpu(dCsr, dX, dY); });
    runOurs("GPU CSR vector", Format::Csr, h2dCsr, csrBytes,
            [&] { spmvCsrVectorGpu(dCsr, dX, dY); });
    runOurs("GPU COO", Format::Coo, h2dCoo, cooBytes, [&] { spmvCooGpu(dCoo, dX, dY); });
    runOurs("GPU CSC", Format::Csc, h2dCsc, cscBytes, [&] { spmvCscGpu(dCsc, dX, dY); });

    // Result for the output file: all variants passed, CSR vector is the general one
    if (yOut) {
        spmvCsrVectorGpu(dCsr, dX, dY);
        dY.copyToHost(*yOut);
    }
    return printTable(rows) == 0 ? Outcome::Ok : Outcome::Failed;
}

/// SpGEMM C = A * B on given host data, like runSpmv.
/// cOut (optional): receives C of our GPU COO pipeline (written to a file).
Outcome runSpgemm(const CooMatrix &aCoo, const CooMatrix &bCoo, const char *inputStage,
                  const double inputMs, const BenchConfig &cfg, const CusparseHandle &handle,
                  CooMatrix *cOut = nullptr) {
    // 1. Host conversions
    CpuTimer timer;
    timer.start();
    const CsrMatrix aCsr = coo2csr(aCoo);
    const CsrMatrix bCsr = coo2csr(bCoo);
    const double toCsrMs = timer.stop();
    timer.start();
    const CscMatrix aCsc = coo2csc(aCoo);
    const CscMatrix bCsc = coo2csc(bCoo);
    const double toCscMs = timer.stop();

    printMatrixInfo("A", aCoo);
    printMatrixInfo("B", bCoo);
    std::printf("  host: %s %.1f ms | coo2csr %.1f ms | coo2csc %.1f ms\n", inputStage,
                inputMs, toCsrMs, toCscMs);

    const int64_t products = countProducts(aCsr, bCsr);
    std::printf("  products a_ik * b_kj: %lld\n", static_cast<long long>(products));

    // hash table offsets are int
    if (products > INT_MAX) {
        std::printf("  SKIPPED: products exceed INT_MAX (int hash table offsets)\n");
        return Outcome::Skipped;
    }
    // one format at a time on the GPU: largest inputs (COO) + per-product memory
    if (!fitsInGpuMemory(static_cast<double>(aCoo.bytes() + bCoo.bytes()) +
                         kSpgemmBytesPerProduct * static_cast<double>(products)))
        return Outcome::Skipped;

    const double flops = 2.0 * static_cast<double>(products);
    std::vector<Row> rows;
    std::vector<std::string> stages;
    int nnzC = 0;

    // our COO result is the one returned for the output file (same format as the file)
    benchmarkSpgemmFormat(Format::Coo, aCoo, bCoo, spgemmCoo, spgemmCooGpu, spgemmCooCusparse,
                          cfg, handle, flops, rows, stages, nnzC, cOut);
    benchmarkSpgemmFormat(Format::Csr, aCsr, bCsr, spgemmCsr, spgemmCsrGpu, spgemmCsrCusparse,
                          cfg, handle, flops, rows, stages, nnzC);
    benchmarkSpgemmFormat(Format::Csc, aCsc, bCsc, spgemmCsc, spgemmCscGpu, spgemmCscCusparse,
                          cfg, handle, flops, rows, stages, nnzC);

    std::printf("  nnz(C): %d\n", nnzC);
    const int failures = printTable(rows);
    std::printf("  stages (one extra run with per-stage synchronization):\n");
    for (const std::string &s : stages) std::printf("%s\n", s.c_str());
    return failures == 0 ? Outcome::Ok : Outcome::Failed;
}

/// "  wrote <path> (<what>, <ms> ms)", timed by the caller.
void printWritten(const std::string &path, const char *what, const double ms) {
    std::printf("  wrote %s (%s, %.1f ms)\n", path.c_str(), what, ms);
}

} // namespace

// ---------------------------------------------------------------------------
// Generated matrices
// ---------------------------------------------------------------------------

bool benchmarkSpmv(const BenchConfig &cfg, const CusparseHandle &handle) {
    printHeader("SpMV", cfg);
    // A in three formats
    if (!fitsInHostMemory(kHostBytesPerNnz * expectedNnz(cfg))) return true;

    CpuTimer timer;
    timer.start();
    const CooMatrix coo = generateA(cfg);
    const std::vector<float> x = generateDenseVector(coo.cols, cfg.seed + 1);
    const double generateMs = timer.stop();

    // Skipped (too large) is not a failed check
    return runSpmv(coo, x, "generate A + x", generateMs, cfg, handle) != Outcome::Failed;
}

bool benchmarkSpgemm(const BenchConfig &cfg, const CusparseHandle &handle) {
    printHeader("SpGEMM", cfg);
    // A and B in three formats + results of one format
    if (!fitsInHostMemory(2.0 * kHostBytesPerNnz * expectedNnz(cfg) +
                          kHostBytesPerNnzC * nnzCBound(cfg)))
        return true;

    CpuTimer timer;
    timer.start();
    const CooMatrix aCoo = generateA(cfg);
    const CooMatrix bCoo = generateB(cfg);
    const double generateMs = timer.stop();

    return runSpgemm(aCoo, bCoo, "generate A + B", generateMs, cfg, handle) != Outcome::Failed;
}

// ---------------------------------------------------------------------------
// Matrices read from files
// ---------------------------------------------------------------------------

bool benchmarkSpmvFiles(const FileJob &job, const BenchConfig &cfg,
                        const CusparseHandle &handle) {
    std::printf("\n==== SpMV | A = %s, x = %s ====\n", job.a.c_str(),
                job.x.empty() ? "(generated)" : job.x.c_str());

    CpuTimer timer;
    timer.start();
    const CooMatrix coo = readCooFile(job.a);
    // no --x: random x, as for generated matrices
    const std::vector<float> x =
        job.x.empty() ? generateDenseVector(coo.cols, cfg.seed + 1) : readVectorFile(job.x);
    const double readMs = timer.stop();

    if (x.size() != static_cast<size_t>(coo.cols))
        throw std::runtime_error("dimension mismatch: A is " + std::to_string(coo.rows) + " x " +
                                 std::to_string(coo.cols) + ", x has " +
                                 std::to_string(x.size()) + " elements");

    std::vector<float> y;
    const Outcome outcome = runSpmv(coo, x, "read A + x", readMs, cfg, handle,
                                    job.out.empty() ? nullptr : &y);
    if (outcome == Outcome::Skipped) return false;  // no result: an error in file mode
    if (outcome == Outcome::Failed) {
        // never write a result that disagrees with the reference
        if (!job.out.empty()) std::printf("  NOT written: %s (failed checks)\n", job.out.c_str());
        return false;
    }
    if (!job.out.empty()) {
        timer.start();
        writeVectorFile(job.out, y);
        printWritten(job.out, "y = A * x from GPU CSR vector", timer.stop());
    }
    return true;
}

bool benchmarkSpgemmFiles(const FileJob &job, const BenchConfig &cfg,
                          const CusparseHandle &handle) {
    std::printf("\n==== SpGEMM | A = %s, B = %s ====\n", job.a.c_str(), job.b.c_str());

    CpuTimer timer;
    timer.start();
    const CooMatrix aCoo = readCooFile(job.a);
    const CooMatrix bCoo = readCooFile(job.b);
    const double readMs = timer.stop();

    if (aCoo.cols != bCoo.rows)
        throw std::runtime_error("dimension mismatch: A is " + std::to_string(aCoo.rows) +
                                 " x " + std::to_string(aCoo.cols) + ", B is " +
                                 std::to_string(bCoo.rows) + " x " + std::to_string(bCoo.cols));

    CooMatrix c(0, 0);
    const Outcome outcome = runSpgemm(aCoo, bCoo, "read A + B", readMs, cfg, handle,
                                      job.out.empty() ? nullptr : &c);
    if (outcome == Outcome::Skipped) return false;
    if (outcome == Outcome::Failed) {
        if (!job.out.empty()) std::printf("  NOT written: %s (failed checks)\n", job.out.c_str());
        return false;
    }
    if (!job.out.empty()) {
        timer.start();
        writeCooFile(job.out, c);
        printWritten(job.out, "C = A * B from GPU COO", timer.stop());
    }
    return true;
}
