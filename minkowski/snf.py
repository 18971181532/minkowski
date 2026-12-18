"""Smith normal form of an integer matrix, with both transforms.

For an m x n integer matrix A, the Smith normal form is D = U A V where

* U (m x m) and V (n x n) are unimodular integer matrices, so both are
  invertible over the integers with determinant +/-1;
* D is diagonal: D[i][j] = 0 whenever i != j;
* the diagonal entries d_1, ..., d_r (r = rank A) are positive and form a
  divisibility chain d_1 | d_2 | ... | d_r; everything after d_r is zero.

The invariant factors d_i are determined by A alone.  Over Z the equation
A x = b becomes D y = U b with x = V y, which is what `integer.py` uses to
solve linear systems over the integers: each d_i must divide (U b)_i, and the
last n - r columns of V span the lattice of homogeneous solutions.

The algorithm below is the classical alternating reduction: clear the pivot
column below with row operations, clear its row to the right with column
operations, and whenever an entry of the remaining submatrix is not divisible
by the pivot, add that row to the pivot row so the next Euclidean pass
shrinks the pivot.  |pivot| strictly decreases on every pass that does not
finish, so the loop terminates.
"""

from __future__ import annotations

from .matrix import identity, shape


def smith_normal_form(a):
    """Return (D, U, V, rank) with D = U A V in Smith normal form."""
    m, n = shape(a)
    d = [row[:] for row in a]
    u = identity(m)
    v = identity(n)
    k = 0
    while k < m and k < n:
        pos = None
        for i in range(k, m):
            for j in range(k, n):
                if d[i][j] != 0:
                    pos = (i, j)
                    break
            if pos is not None:
                break
        if pos is None:
            break
        i, j = pos
        if i != k:
            d[k], d[i] = d[i], d[k]
            u[k], u[i] = u[i], u[k]
        if j != k:
            for row in d:
                row[k], row[j] = row[j], row[k]
            for row in v:
                row[k], row[j] = row[j], row[k]

        while True:
            # --- clear column k below row k with row operations ---
            restarted = False
            for i in range(k + 1, m):
                if d[i][k] != 0:
                    q = d[i][k] // d[k][k]
                    if q:
                        d[i] = [x - q * y for x, y in zip(d[i], d[k])]
                        u[i] = [x - q * y for x, y in zip(u[i], u[k])]
                    if d[i][k] != 0:
                        d[k], d[i] = d[i], d[k]
                        u[k], u[i] = u[i], u[k]
                        restarted = True
                        break
            if restarted:
                continue

            # --- clear row k to the right of column k with column ops ---
            for j in range(k + 1, n):
                if d[k][j] != 0:
                    q = d[k][j] // d[k][k]
                    if q:
                        for r in range(m):
                            d[r][j] -= q * d[r][k]
                        for r in range(n):
                            v[r][j] -= q * v[r][k]
                    if d[k][j] != 0:
                        for r in range(m):
                            d[r][k], d[r][j] = d[r][j], d[r][k]
                        for r in range(n):
                            v[r][k], v[r][j] = v[r][j], v[r][k]
                        restarted = True
                        break
            if restarted:
                continue

            # --- both the column below and the row to the right are zero ---
            if d[k][k] < 0:
                d[k] = [-x for x in d[k]]
                u[k] = [-x for x in u[k]]
            pivot = d[k][k]
            bad_row = None
            for i in range(k + 1, m):
                if any(d[i][j] % pivot != 0 for j in range(k + 1, n)):
                    bad_row = i
                    break
            if bad_row is not None:
                d[k] = [x + y for x, y in zip(d[k], d[bad_row])]
                u[k] = [x + y for x, y in zip(u[k], u[bad_row])]
                continue
            break
        k += 1
    return d, u, v, k
