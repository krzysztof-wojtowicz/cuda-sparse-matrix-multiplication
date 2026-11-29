#include "cpu_reference.h"
#include "formats.h"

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