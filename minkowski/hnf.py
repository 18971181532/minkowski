"""Row Hermite normal form of an integer matrix, with the transform.

For an m x n integer matrix A, the row HNF H = U A (U an m x m unimodular
integer matrix, so U and U^{-1} are integral and det(U) = +/-1) satisfies:

* zero rows are at the bottom; the first r rows are nonzero (r = rank A);
* row i (i < r) has its first nonzero entry at column j_i, with
  j_1 < j_2 < ... < j_r;
* that pivot H[i][j_i] is positive;
* every entry to the left of a pivot is zero;
* entries above a pivot are reduced: 0 <= H[k][j_i] < H[i][j_i] for k < i.

These rules determine H uniquely from the row lattice of A.  Row operations
only replace rows by integer combinations with determinant +/-1, so H and A
generate the same lattice, and the reduction gives a canonical representative
of that lattice.
"""

from __future__ import annotations

from .matrix import identity, shape


def row_hnf(a):
    """Return (H, U, rank) with H = U A in row Hermite normal form."""
    m, n = shape(a)
    h = [row[:] for row in a]
    u = identity(m)
    r = 0
    for c in range(n):
        if r >= m:
            break
        # Reduce column c among rows r..m-1 until only row r can be nonzero.
        while True:
            nonzero = [i for i in range(r, m) if h[i][c] != 0]
            if not nonzero:
                break
            p = min(nonzero, key=lambda i: (abs(h[i][c]), i))
            if p != r:
                h[r], h[p] = h[p], h[r]
                u[r], u[p] = u[p], u[r]
            pivot = h[r][c]
            for i in range(r + 1, m):
                if h[i][c] != 0:
                    q = h[i][c] // pivot
                    if q:
                        h[i] = [x - q * y for x, y in zip(h[i], h[r])]
                        u[i] = [x - q * y for x, y in zip(u[i], u[r])]
            if all(h[i][c] == 0 for i in range(r + 1, m)):
                break
        if r < m and h[r][c] != 0:
            if h[r][c] < 0:
                h[r] = [-x for x in h[r]]
                u[r] = [-x for x in u[r]]
            pivot = h[r][c]
            for i in range(r):
                q = h[i][c] // pivot
                if q:
                    h[i] = [x - q * y for x, y in zip(h[i], h[r])]
                    u[i] = [x - q * y for x, y in zip(u[i], u[r])]
            r += 1
    return h, u, r
