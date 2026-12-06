# Sparse Matrix Multiplication (CUDA)

Sparse matrix × vector (**SpMV**) and sparse matrix × matrix (**SpGEMM**) for the
**COO**, **CSR** and **CSC** formats. Each operation has a sequential CPU version,
our own GPU kernels and a **cuSPARSE** reference. Two modes:

- **file mode** – reads A and x (or B) from text files, multiplies, checks the
  result and writes it to a file;
- **generated mode** – benchmarks random (given density) and banded (given band
  width) matrices and prints correctness / time tables.

## Build

Requires CUDA Toolkit 12.x (with cuSPARSE), CMake ≥ 3.22 and a C++17 compiler.
No other libraries are needed.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

The code is built for compute capability 6.1 (GTX 1060) and 7.5 (Tesla T4), plus
PTX that also runs on newer GPUs. CUDA 13+ no longer supports 6.1, so with it
only 7.5 is built. To choose the architecture yourself, pass e.g.
`-DCMAKE_CUDA_ARCHITECTURES=75`; after changing it, delete `build/` first.

The build produces `build/sparse_mm` (the program) and `build/sparse_mm_tests`
(the unit tests).

## Examples from `data/`

```bash
./run_examples.sh [build-dir] [extra sparse_mm options]
```

Runs every product of the example files and writes the results to `results/`:

| Product | Result file |
|---|---|
| MC2 × MR2 (dense 1024 × 1024, all 3.75) | `results/MC2xMR2.csv` |
| MR2 × MC2 (single entry (2, 2) = 3840) | `results/MR2xMC2.csv` |
| RND1 × RND2, RND2 × RND1 | `results/RND1xRND2.csv`, `results/RND2xRND1.csv` |
| MC2 · VEC1024, MR2 · VEC1024 | `results/MC2xVEC1024.csv`, `results/MR2xVEC1024.csv` |
| RND1 · VEC999, RND2 · VEC1023 | `results/RND1xVEC999.csv`, `results/RND2xVEC1023.csv` |

The script ends with `All runs OK`; its exit status is the number of failed runs.

## Usage

```
./build/sparse_mm <spmv|spgemm> [options]
```

### File mode (`--a` given)

| Option | Meaning |
|---|---|
| `--a FILE` | matrix A |
| `--b FILE` | `spgemm`: matrix B (required) |
| `--x FILE` | `spmv`: vector x (default: random, from `--seed`) |
| `--out FILE` | write the result to FILE |

```bash
./build/sparse_mm spgemm --a data/RND1.csv --b data/RND2.csv --out results/RND1xRND2.csv
./build/sparse_mm spmv   --a data/RND1.csv --x data/VEC999.csv --out results/RND1xVEC999.csv
```

Every implementation computes the product and is checked against the CPU result.
The output file is written only if all checks passed; it contains the result of
our GPU kernels (SpGEMM: COO, SpMV: CSR vector).

### Generated mode

`LIST` options take comma-separated values; every combination is run.

| Option | Meaning | Default |
|---|---|---|
| `--matrix random\|banded` | matrix structure | `random` |
| `--n LIST` | size n × n | `10000` |
| `--rows LIST`, `--cols LIST` | random only: non-square sizes | `--n` |
| `--density LIST` | random: probability that an element is non-zero | `1e-3` |
| `--band LIST` | banded: half-width k (a_ij ≠ 0 only if \|i−j\| ≤ k) | `8` |
| `--fill LIST` | banded: probability that a band position is non-zero | `1` |

Generated values are in [0.1, 1). For SpGEMM, B is generated like A (seed + 1).
A configuration that does not fit into memory is reported as `SKIPPED`.

```bash
./build/sparse_mm spmv --n 100000 --density 1e-5,1e-4,1e-3          # density sweep
./build/sparse_mm spmv --matrix banded --n 1000000 --band 0,1,4,16  # band-width sweep
./build/sparse_mm spgemm --n 10000 --density 1e-4,1e-3 --cpu-reps 1
./build/sparse_mm spgemm --n 50000 --density 1e-3 --no-cpu          # skip the slow CPU
```

### Common options

| Option | Meaning | Default |
|---|---|---|
| `--reps N` | timed GPU runs (after one warm-up run) | `20` |
| `--cpu-reps N` | timed CPU runs | `3` |
| `--no-cpu` | skip the CPU; cuSPARSE becomes the reference | – |
| `--seed N` | random seed (A: N, x / B: N + 1) | `42` |
| `--help` | print the usage | – |

Exit status: 0 – all checks passed, 1 – a check failed or an error occurred,
2 – bad options. On a CUDA / cuSPARSE error the program prints the failing call
and frees all GPU memory.

## File formats

Text files.

**Matrix (COO)** – header, then one line per non-zero, 0-based indices, sorted by
(row, col):

```
rows, cols, nnz
row, col, value
...
```

**Vector** – number of elements, then one value per line (zeros included):

```
3
0.5000
0.0000
-1.2500
```

Input files are validated (header, number of entries, index range, order, no
duplicates); an error names the file and the line. Output values have 4 decimal
places. A SpGEMM entry whose products cancel to 0 is kept and written as `0.0000`.

## Output tables

One row per implementation, grouped by format:

| Column | Meaning |
|---|---|
| `H2D ms`, `D2H ms` | copies to / from the GPU |
| `setup ms` | cuSPARSE SpMV: descriptors + workspace |
| `compute ms` | mean ± standard deviation over the repetitions |
| `GFLOP/s` | 2 · multiplications / compute time |
| `GB/s` | SpMV: minimal memory traffic (A, x, y) / compute time |
| `speedup` | CPU time / compute time (same format) |
| `e2e` | CPU time / (H2D + setup + compute + D2H) |
| `rel err`, `check` | error vs the reference, `OK` if ≤ 1e-4 |

For SpGEMM, the lines below the table split the GPU time into stages.

The error of each element is `|a − b| / max(|a|, |b|, 0.01 · max|ref|)`: elements
much smaller than the largest one are compared absolutely, because a sum of signed
values that cancels to ~0 cannot be compared relatively. For SpGEMM the sparsity
structure must also match exactly.

## Tests

```bash
./build/sparse_mm_tests            # all tests
./build/sparse_mm_tests spmv_gpu/  # one suite
ctest --test-dir build
```

## Project structure

```
include/, src/
  formats.h            host COO / CSR / CSC (separate index and value arrays)
  device_formats.cuh   GPU counterparts (RAII DeviceBuffer<T>)
  conversions          coo2csr, coo2csc, format validation
  generators           random and banded matrices
  cpu_reference        sequential SpMV and SpGEMM
  spmv_kernels         GPU SpMV: CSR scalar, CSR vector, COO, CSC
  scan                 GPU exclusive scan, used by SpGEMM
  spgemm_kernels       GPU SpGEMM (hash table per row); CSC via C^T = B^T A^T, COO via CSR
  cusparse_wrappers    cuSPARSE on our device matrices
  benchmark            pipeline per configuration, checks, tables
  file_io              matrix / vector text files
  cuda_utils.cuh       error checking, timers, DeviceBuffer, device info
  main.cu              command line
tests/                 unit tests
data/                  example matrices and vectors
results/               output of run_examples.sh
run_examples.sh        all products of data/ -> results/
```

---

**Author:** Krzysztof Wójtowicz<br>
**Course:** Graphic Processors in Computational Applications @ MiNI WUT
