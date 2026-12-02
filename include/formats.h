#pragma once

// Host sparse matrix formats (SoA: one std::vector per field).
// Indices are 0-based int, values are float.

#include <cstddef>
#include <vector>

/// COO (coordinate list): one (rowIdx, colIdx, val) entry per nonzero.
/// https://en.wikipedia.org/wiki/Sparse_matrix#Coordinate_list_(COO)
/// Sorted by row, then column; no duplicates.
struct CooMatrix {
    int rows = 0, cols = 0;
    std::vector<int> rowIdx, colIdx;
    std::vector<float> vals;

    [[nodiscard]] int nnz() const { return static_cast<int>(vals.size()); }
    [[nodiscard]] size_t bytes() const {
        return rowIdx.size() * sizeof(int) + colIdx.size() * sizeof(int) + vals.size() * sizeof(float);
    }

    CooMatrix(const int rows, const int cols) : rows(rows), cols(cols) {}
};

/// CSR (compressed sparse row): row i is entries rowPtr[i] .. rowPtr[i+1]-1
/// of colIdx / vals; rowPtr has rows + 1 elements.
/// https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)
/// Column indices strictly increasing within a row.
struct CsrMatrix {
    int rows = 0, cols = 0;
    std::vector<int> rowPtr, colIdx;
    std::vector<float> vals;

    [[nodiscard]] int nnz() const { return static_cast<int>(vals.size()); }
    [[nodiscard]] size_t bytes() const {
        return rowPtr.size() * sizeof(int) + colIdx.size() * sizeof(int) + vals.size() * sizeof(float);
    }

    CsrMatrix(const int rows, const int cols) : rows(rows), cols(cols) {}
};

/// CSC (compressed sparse column): column j is entries colPtr[j] .. colPtr[j+1]-1
/// of rowIdx / vals; colPtr has cols + 1 elements.
/// https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_column_(CSC_or_CCS)
/// Row indices strictly increasing within a column.
struct CscMatrix {
    int rows = 0, cols = 0;
    std::vector<int> colPtr, rowIdx;
    std::vector<float> vals;

    [[nodiscard]] int nnz() const { return static_cast<int>(vals.size()); }
    [[nodiscard]] size_t bytes() const {
        return colPtr.size() * sizeof(int) + rowIdx.size() * sizeof(int) + vals.size() * sizeof(float);
    }

    CscMatrix(const int rows, const int cols) : rows(rows), cols(cols) {}
};