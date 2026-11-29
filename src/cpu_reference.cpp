#include "cpu_reference.h"
#include "formats.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <vector>

// ---------------------------------------------------------------------------
// SpMV
// ---------------------------------------------------------------------------

void spmvCoo(const CooMatrix &a, const std::vector<float> &x, std::vector<float> &y) {
    if (x.size() != static_cast<size_t>(a.cols)) throw std::invalid_argument("x.size() has to be the same as a.cols.");

    // scatter: entries of one row are spread over the array, so every nnz adds
    // into y[row] - y has to start at zero
    y.assign(a.rows, 0.0f);

    for (int k = 0; k < a.nnz(); ++k) {
        y[a.rowIdx[k]] += a.vals[k] * x[a.colIdx[k]];
    }
}

void spmvCsr(const CsrMatrix &a, const std::vector<float> &x, std::vector<float> &y) {
    if (x.size() != static_cast<size_t>(a.cols)) throw std::invalid_argument("x.size() has to be the same as a.cols.");

    // gather: each y[i] is written exactly once, so no zeroing is needed
    y.resize(a.rows);

    for (int i = 0; i < a.rows; ++i) {
        // accumulate in a register, store to memory once per row
        float sum = 0.0f;
        for (int k = a.rowPtr[i]; k < a.rowPtr[i + 1]; ++k) {
            sum += a.vals[k] * x[a.colIdx[k]];
        }
        y[i] = sum;
    }
}

void spmvCsc(const CscMatrix &a, const std::vector<float> &x, std::vector<float> &y) {
    if (x.size() != static_cast<size_t>(a.cols)) throw std::invalid_argument("x.size() has to be the same as a.cols.");

    // scatter: column j contributes vals * x[j] to many different rows,
    // so y has to start at zero
    y.assign(a.rows, 0.0f);

    for (int j = 0; j < a.cols; ++j) {
        // x[j] is shared by the whole column - load it once
        const float xj = x[j];
        for (int k = a.colPtr[j]; k < a.colPtr[j + 1]; ++k) {
            y[a.rowIdx[k]] += a.vals[k] * xj;
        }
    }
}

// ---------------------------------------------------------------------------
// SpGEMM
//
// Gustavson's algorithm: C(i,:) = sum over nonzero A(i,k) of A(i,k) * B(k,:)
// (CSC: the same per column). Each output row is built in a dense accumulator:
//   acc[c]   - partial sum for column c
//   stamp[c] - equals i + 1 if column c was already touched in row i, so the
//              arrays never need clearing (i + 1, because stamp starts at 0)
//   touched  - touched columns, sorted before output (format invariant)
// p / q are positions in the arrays, k / row / col are matrix indices.
// ---------------------------------------------------------------------------

namespace {

/// Throws if current + added entries would not fit in the int index type.
void checkNnzFits(const size_t current, const size_t added) {
    if (current + added > static_cast<size_t>(INT_MAX))
        throw std::invalid_argument("nnz of the SpGEMM result exceeds INT_MAX.");
}

} // namespace

CsrMatrix spgemmCsr(const CsrMatrix &a, const CsrMatrix &b) {
    if (a.cols != b.rows) throw std::invalid_argument("a.cols has to be the same as b.rows.");

    CsrMatrix res(a.rows, b.cols);
    res.rowPtr.reserve(static_cast<size_t>(a.rows) + 1);
    res.rowPtr.push_back(0);

    std::vector<float> acc(b.cols, 0.0f);
    std::vector<int> stamp(b.cols, 0);
    std::vector<int> touched;
    touched.reserve(b.cols); // max size of one output row

    for (int i = 0; i < a.rows; ++i) {
        touched.clear();

        // add A(i,k) * B(k,:) for every nonzero A(i,k)
        for (int p = a.rowPtr[i]; p < a.rowPtr[i + 1]; ++p) {
            const int k = a.colIdx[p];
            const float aik = a.vals[p];

            for (int q = b.rowPtr[k]; q < b.rowPtr[k + 1]; ++q) {
                const int col = b.colIdx[q];
                if (stamp[col] != i + 1) { // first contribution to C(i,col)
                    stamp[col] = i + 1;
                    acc[col] = 0.0f;
                    touched.push_back(col);
                }
                acc[col] += aik * b.vals[q];
            }
        }

        checkNnzFits(res.vals.size(), touched.size());
        std::sort(touched.begin(), touched.end());
        for (const int col : touched) {
            res.colIdx.push_back(col);
            res.vals.push_back(acc[col]);
        }
        // also for empty rows
        res.rowPtr.push_back(res.nnz());
    }

    return res;
}

CscMatrix spgemmCsc(const CscMatrix &a, const CscMatrix &b) {
    if (a.cols != b.rows) throw std::invalid_argument("a.cols has to be the same as b.rows.");

    // Mirror of spgemmCsr: C(:,j) = sum over nonzero B(k,j) of A(:,k) * B(k,j).
    // The accumulator is indexed by row, so it has a.rows entries.
    CscMatrix res(a.rows, b.cols);
    res.colPtr.reserve(static_cast<size_t>(b.cols) + 1);
    res.colPtr.push_back(0);

    std::vector<float> acc(a.rows, 0.0f);
    std::vector<int> stamp(a.rows, 0);
    std::vector<int> touched;
    touched.reserve(a.rows);

    for (int j = 0; j < b.cols; ++j) {
        touched.clear();

        // add A(:,k) * B(k,j) for every nonzero B(k,j)
        for (int p = b.colPtr[j]; p < b.colPtr[j + 1]; ++p) {
            const int k = b.rowIdx[p];
            const float bkj = b.vals[p];

            for (int q = a.colPtr[k]; q < a.colPtr[k + 1]; ++q) {
                const int row = a.rowIdx[q];
                if (stamp[row] != j + 1) { // first contribution to C(row,j)
                    stamp[row] = j + 1;
                    acc[row] = 0.0f;
                    touched.push_back(row);
                }
                acc[row] += a.vals[q] * bkj;
            }
        }

        checkNnzFits(res.vals.size(), touched.size());
        std::sort(touched.begin(), touched.end());
        for (const int row : touched) {
            res.rowIdx.push_back(row);
            res.vals.push_back(acc[row]);
        }
        res.colPtr.push_back(res.nnz());
    }

    return res;
}

CooMatrix spgemmCoo(const CooMatrix &a, const CooMatrix &b) {
    if (a.cols != b.rows) throw std::invalid_argument("a.cols has to be the same as b.rows.");

    // Same as spgemmCsr, but without rowPtr. COO is sorted by row, so every row
    // is a contiguous run: rows of A are found by scanning forward (empty rows
    // are skipped), rows of B by binary search (std::equal_range).
    CooMatrix res(a.rows, b.cols);

    std::vector<float> acc(b.cols, 0.0f);
    std::vector<int> stamp(b.cols, 0);
    std::vector<int> touched;
    touched.reserve(b.cols);

    const int nnzA = a.nnz();
    int rowBegin = 0;
    while (rowBegin < nnzA) {
        const int i = a.rowIdx[rowBegin];
        int rowEnd = rowBegin;
        while (rowEnd < nnzA && a.rowIdx[rowEnd] == i) ++rowEnd;

        touched.clear();

        // add A(i,k) * B(k,:) for every nonzero A(i,k)
        for (int p = rowBegin; p < rowEnd; ++p) {
            const int k = a.colIdx[p];
            const float aik = a.vals[p];

            // positions of row k in B (empty range if the row is empty)
            const auto [first, last] = std::equal_range(b.rowIdx.begin(), b.rowIdx.end(), k);
            const int qBegin = static_cast<int>(first - b.rowIdx.begin());
            const int qEnd = static_cast<int>(last - b.rowIdx.begin());

            for (int q = qBegin; q < qEnd; ++q) {
                const int col = b.colIdx[q];
                if (stamp[col] != i + 1) { // first contribution to C(i,col)
                    stamp[col] = i + 1;
                    acc[col] = 0.0f;
                    touched.push_back(col);
                }
                acc[col] += aik * b.vals[q];
            }
        }

        checkNnzFits(res.vals.size(), touched.size());
        std::sort(touched.begin(), touched.end());
        for (const int col : touched) {
            res.rowIdx.push_back(i);
            res.colIdx.push_back(col);
            res.vals.push_back(acc[col]);
        }

        rowBegin = rowEnd;
    }

    return res;
}
