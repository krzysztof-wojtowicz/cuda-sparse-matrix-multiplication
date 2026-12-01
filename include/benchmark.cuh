#pragma once

// Benchmark of one matrix configuration: CPU vs our GPU kernels vs cuSPARSE,
// for COO / CSR / CSC. Prints a table with per-stage times (generation,
// conversion, H2D, setup, compute, D2H) and a correctness check of every result.

#include <cstdint>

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

/// y = A * x. Returns false if any check failed.
bool benchmarkSpmv(const BenchConfig &cfg, const CusparseHandle &handle);

/// C = A * B, B generated like A. Returns false if any check failed.
bool benchmarkSpgemm(const BenchConfig &cfg, const CusparseHandle &handle);
