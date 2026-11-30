#include "conversions.h"
#include "formats.h"

#include <vector>
#include <cstddef>

CsrMatrix coo2csr(const CooMatrix &coo) {
    CsrMatrix csr(coo.rows, coo.cols);

    // copy the colIdx and vals, they are already sorted in COO
    csr.colIdx = coo.colIdx;
    csr.vals = coo.vals;

    // resize rowPtr to rows + 1 size
    csr.rowPtr.resize(csr.rows + 1);

    // calculate how many elements in each row
    for (const int k : coo.rowIdx) {
        csr.rowPtr[k + 1]++;
    }

    // calculate prefix sum for rowPtr
    for (int i = 0; i < csr.rows; ++i) {
        csr.rowPtr[i + 1] += csr.rowPtr[i];
    }

    return csr;
}

CscMatrix coo2csc(const CooMatrix &coo) {
    CscMatrix csc(coo.rows, coo.cols);

    // resize colPtr to cols + 1 size
    csc.colPtr.resize(csc.cols + 1);

    // calculate how many elements in each column
    for (const int k : coo.colIdx) {
        csc.colPtr[k + 1]++;
    }

    // calculate prefix sum for colPtr
    for (int i = 0; i < csc.cols; ++i) {
        csc.colPtr[i + 1] += csc.colPtr[i];
    }

    // scatter phase of the counting sort:
    // next[c] is the position where the next element of column c will be written,
    // it starts at the beginning of that column's segment
    std::vector<int> next(csc.colPtr.begin(), csc.colPtr.end() - 1);

    csc.rowIdx.resize(coo.nnz());
    csc.vals.resize(coo.nnz());

    // COO is sorted by (row, col), so we visit elements in increasing row order;
    // the counting sort is stable, therefore rowIdx within each column ends up
    // strictly increasing without any extra sorting
    for (int k = 0; k < coo.nnz(); ++k) {
        const int dst = next[coo.colIdx[k]]++;
        csc.rowIdx[dst] = coo.rowIdx[k];
        csc.vals[dst] = coo.vals[k];
    }

    return csc;
}

bool isValid(const CooMatrix &m) {
    if (m.rows < 0 || m.cols < 0) return false;

    // all three SoA arrays must describe the same number of entries
    if (m.rowIdx.size() != m.vals.size() || m.colIdx.size() != m.vals.size()) return false;

    for (int k = 0; k < m.nnz(); ++k) {
        const int r = m.rowIdx[k], c = m.colIdx[k];
        if (r < 0 || r >= m.rows || c < 0 || c >= m.cols) return false;

        // entries must be strictly increasing in (row, col) lexicographic order;
        // "strictly" also rejects duplicates
        if (k > 0) {
            const int pr = m.rowIdx[k - 1], pc = m.colIdx[k - 1];
            if (r < pr || (r == pr && c <= pc)) return false;
        }
    }
    return true;
}

/// Shared check for CSR and CSC - both are the same structure with swapped roles:
/// CSR: major = rows, minor = cols, ptr = rowPtr, idx = colIdx
/// CSC: major = cols, minor = rows, ptr = colPtr, idx = rowIdx
static bool isValidCompressed(const int major, const int minor, const std::vector<int> &ptr,
                              const std::vector<int> &idx, const std::vector<float> &vals) {
    if (major < 0 || minor < 0) return false;
    if (idx.size() != vals.size()) return false;

    // ptr has one entry per major line plus the final end marker
    if (ptr.size() != static_cast<size_t>(major) + 1) return false;
    // first segment starts at 0, last segment ends at nnz
    if (ptr[0] != 0 || ptr[major] != static_cast<int>(vals.size())) return false;

    for (int i = 0; i < major; ++i) {
        // segments can be empty, but never have negative length
        if (ptr[i] > ptr[i + 1]) return false;

        for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
            if (idx[k] < 0 || idx[k] >= minor) return false;
            // strictly increasing inside a segment (also rejects duplicates);
            // comparison is only within the segment, so it restarts at each line
            if (k > ptr[i] && idx[k - 1] >= idx[k]) return false;
        }
    }
    return true;
}

bool isValid(const CsrMatrix &m) {
    return isValidCompressed(m.rows, m.cols, m.rowPtr, m.colIdx, m.vals);
}

bool isValid(const CscMatrix &m) {
    return isValidCompressed(m.cols, m.rows, m.colPtr, m.rowIdx, m.vals);
}
