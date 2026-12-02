# Sparse Matrix Multiplication (CUDA)

Parallel sparse matrix × vector (**SpMV**) and sparse matrix × matrix (**SpGEMM**)
for the **COO**, **CSR** and **CSC** formats. Every operation has a sequential CPU
version, our own GPU kernels and a **cuSPARSE** reference; the benchmark compares
correctness and time per stage as a function of density (random matrices) or
band width (banded matrices).

## Build

Requires CUDA Toolkit 12.x and CMake ≥ 3.22.

CMake ≥ 3.24 (GPU architecture is auto-detected):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

Older CMake: pass the architecture explicitly (61 = GTX 1060, 75 = Tesla T4):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j 4
```

## Benchmarks

```
./build/sparse_mm <spmv|spgemm> [options]
```

| Option | Meaning | Default |
|---|---|---|
| `--matrix random\|banded` | matrix structure | `random` |
| `--n LIST` | square size n × n | `10000` |
| `--rows LIST`, `--cols LIST` | random only: non-square sizes | `--n` |
| `--density LIST` | random: fraction of non-zeros | `1e-3` |
| `--band LIST` | banded: half-width k (a_ij ≠ 0 only if \|i−j\| ≤ k) | `8` |
| `--fill LIST` | banded: probability that a band position is non-zero | `1` |
| `--reps N` | timed GPU repetitions (after one warm-up) | `20` |
| `--cpu-reps N` | timed CPU repetitions | `3` |
| `--no-cpu` | skip the CPU; cuSPARSE becomes the reference | – |
| `--seed N` | random seed (A uses N, x / B use N + 1) | `42` |

`LIST` options take comma-separated values; every combination is run.

SpMV, density sweep on a 100k × 100k random matrix:

```bash
./build/sparse_mm spmv --n 100000 --density 1e-5,1e-4,1e-3
```

SpMV, band-width sweep on a 1M × 1M banded matrix:

```bash
./build/sparse_mm spmv --matrix banded --n 1000000 --band 0,1,4,16,64
```

SpMV, non-square random matrices:

```bash
./build/sparse_mm spmv --rows 10000,100000 --cols 50000 --density 1e-3
```

SpGEMM (A × B, B generated with the same parameters), density sweep:

```bash
./build/sparse_mm spgemm --n 10000 --density 1e-4,1e-3 --cpu-reps 1
```

SpGEMM, banded matrix with a partially filled band:

```bash
./build/sparse_mm spgemm --matrix banded --n 100000 --band 4,16 --fill 0.5
```

Large SpGEMM without the (slow) CPU version:

```bash
./build/sparse_mm spgemm --n 50000 --density 1e-3 --no-cpu
```

For each configuration the output table reports, separately: data generation,
format conversion, H2D copy, compute (kernels / cuSPARSE setup vs compute),
D2H copy, and the relative error against the reference (tolerance 1e-4).

## Tests

```bash
./build/sparse_mm_tests          # all tests
./build/sparse_mm_tests spmv_gpu/ # name filter
ctest --test-dir build           # one ctest entry per suite
```

## Project structure

```
include/, src/
  formats.h               host COO / CSR / CSC (SoA: separate index and value arrays)
  device_formats.cuh      GPU counterparts built on the RAII DeviceBuffer<T>
  conversions             coo2csr, coo2csc, format validation
  generators              random (given density) and banded (given band width) matrices
  cpu_reference           sequential SpMV and SpGEMM (Gustavson) for all formats
  spmv_kernels            GPU SpMV: CSR scalar, CSR vector (warp per row), COO, CSC
  scan                    GPU exclusive scan (Blelloch), used by SpGEMM
  spgemm_kernels          GPU SpGEMM: CSR (upper bound, scan, hash accumulate, sort);
                          CSC via C^T = B^T A^T, COO via CSR
  cusparse_wrappers       cuSPARSE generic API on our device matrices
  benchmark               per-configuration pipeline and result table
  cuda_utils.cuh          error-check macros, CPU/GPU timers, DeviceBuffer, device info
  main.cu                 command-line interface
tests/                    unit tests (one file per module) + a minimal test framework
```
---

**Author:** Krzysztof Wójtowicz<br>
**Course:** Graphic Processors in Computational Applications @ MiNI WUT