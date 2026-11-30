#pragma once

#include <cstddef>
#include <vector>

/// Holds sparse matrix in the COO format (coordinate list)
/// https://en.wikipedia.org/wiki/Sparse_matrix#Coordinate_list_(COO)
/// Stores a tuples (row, column, value) for each nonzero element in the matrix
/// Entries are sorted first by rowIdx, then by colIdx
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

/// Holds sparse matrix in the CSR format (compressed sparse row)
/// https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)
/// Similar to COO, but compresses the rowIdx vector, entries are sorted by rowPtr, then by colIdx
/// To extract a row we get: row_start = rowPtr[row], row_end = rowPtr[row + 1]
/// rowPtr holds rows + 1 elements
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

/// Holds sparse matrix in the CSC format (compressed sparse column)
/// https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_column_(CSC_or_CCS)
/// Works the same way as CSR, but for colIdx vector, entries are sorted by colPtr, then by rowIdx
/// To extract a column we get: col_start = colPtr[col], col_end = colPtr[col + 1]
/// colPtr holds cols + 1 elements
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