#pragma once

// Benchmark of one configuration: CPU vs our GPU kernels vs cuSPARSE for
// COO / CSR / CSC. Prints per-stage times and checks every result.
// Matrices are generated (BenchConfig) or read from files (FileJob).

#include <cstdint>
#include <string>

#include "cusparse_wrappers.cuh"

/// See generators.h.
enum class MatrixKind { Random, Banded };

/// One benchmarked configuration.
struct BenchConfig {
    MatrixKind kind = MatrixKind::Random;
    int rows = 0, cols = 0;  // banded: rows == cols == n
    double density = 0.0;    // random only
    int band = 0;            // banded only: half-width k
    double fill = 1.0;       // banded only: probability of a non-zero in the band

    int reps = 20;           // GPU repetitions (+1 warm-up)
    int cpuReps = 3;         // CPU repetitions
    bool runCpu = true;      // false: cuSPARSE is the reference
    uint64_t seed = 42;      // A: seed, x / B: seed + 1
};

/// y = A * x. Returns false if a check failed (skipped for memory is not a failure).
bool benchmarkSpmv(const BenchConfig &cfg, const CusparseHandle &handle);

/// C = A * B, B generated like A. Returns false if any check failed.
bool benchmarkSpgemm(const BenchConfig &cfg, const CusparseHandle &handle);

/// File mode: input / output paths (formats in file_io.h).
struct FileJob {
    std::string a;    // matrix A
    std::string b;    // SpGEMM: matrix B
    std::string x;    // SpMV: vector x; empty = generated from the seed
    std::string out;  // result file; empty = do not write
};

/// y = A * x from files; writes y to job.out only if every check passed.
/// Returns false if a check failed or the data did not fit into memory.
/// Throws std::runtime_error on I/O errors or a dimension mismatch.
bool benchmarkSpmvFiles(const FileJob &job, const BenchConfig &cfg,
                        const CusparseHandle &handle);

/// C = A * B read from files; like benchmarkSpmvFiles.
bool benchmarkSpgemmFiles(const FileJob &job, const BenchConfig &cfg,
                          const CusparseHandle &handle);
