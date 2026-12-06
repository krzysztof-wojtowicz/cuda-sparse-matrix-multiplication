#!/usr/bin/env bash
# Runs every product of the example files in data/ and writes the results to
# results/. Each run prints the CPU / GPU / cuSPARSE table and checks every result
# against the CPU reference; a result file is written only if all checks passed.
#
# Usage: ./run_examples.sh [build-dir] [extra sparse_mm options, e.g. --reps 5]
# Exit status: number of failed runs (0 = all OK).

set -u
cd "$(dirname "$0")"

BUILD_DIR=${1:-build}
shift $(( $# > 0 ? 1 : 0 ))
BIN="$BUILD_DIR/sparse_mm"

if [[ ! -x "$BIN" ]]; then
    echo "error: $BIN not found - build the project first (see README.md)" >&2
    exit 1
fi
mkdir -p results

failed=0
run() {
    echo
    echo "### sparse_mm $*"
    "$BIN" "$@" || failed=$((failed + 1))
}

# SpGEMM: MC2 x MR2 in both orders (dense outer product / single element), RND1 x RND2
# (and the reverse order, also valid: 999 x 1023 times 1023 x 999)
run spgemm --a data/MC2.csv  --b data/MR2.csv  --out results/MC2xMR2.csv   "$@"
run spgemm --a data/MR2.csv  --b data/MC2.csv  --out results/MR2xMC2.csv   "$@"
run spgemm --a data/RND1.csv --b data/RND2.csv --out results/RND1xRND2.csv "$@"
run spgemm --a data/RND2.csv --b data/RND1.csv --out results/RND2xRND1.csv "$@"

# SpMV with the example vectors (sizes match the column counts)
run spmv --a data/MC2.csv  --x data/VEC1024.csv --out results/MC2xVEC1024.csv  "$@"
run spmv --a data/MR2.csv  --x data/VEC1024.csv --out results/MR2xVEC1024.csv  "$@"
run spmv --a data/RND1.csv --x data/VEC999.csv  --out results/RND1xVEC999.csv  "$@"
run spmv --a data/RND2.csv --x data/VEC1023.csv --out results/RND2xVEC1023.csv "$@"

echo
if [[ $failed -eq 0 ]]; then
    echo "All runs OK, results in results/"
else
    echo "$failed run(s) FAILED"
fi
exit "$failed"
