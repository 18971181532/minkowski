"""Integer linear systems and integer kernels, solved through the SNF.

For A x = b with A an m x n integer matrix, the Smith form D = U A V turns
the system into D y = U b with x = V y.  Writing c = U b:

* if c_i != 0 for some i >= rank(A), the system has no rational solution.
  The row w = U[i] then satisfies w A = 0 and w b = c_i != 0: an exact
  rational (Farkas-style) witness that no solution exists.
* otherwise, if d_i does not divide c_i for some i < rank(A), there is a
  rational solution but no integer one.  The same row w = U[i] satisfies
  w A = d_i * (row i of V^{-1}) so every entry of w A is divisible by
  q = d_i > 1, while w b = c_i is not: a modular witness.
* otherwise x0 = V (c_1/d_1, ..., c_r/d_r, 0, ..., 0) is one integer
  solution, and columns r..n-1 of V form a basis of the integer kernel
  lattice.  The corresponding rows of V^{-1} form a dual basis W with
  W^T K = I, certifying that the kernel basis is primitive (saturated in
  Z^n), so every integer solution is x0 + K t with t integral.
"""

from __future__ import annotations

from .errors import InputError
from .matrix import column, inverse_unimodular, matvec, shape
from .snf import smith_normal_form


class Solution:
    __slots__ = (
        "consistent",
        "particular",
        "kernel",
        "dual",
        "witness",
        "modulus",
    )

    def __init__(
        self,
        consistent,
        particular=None,
        kernel=None,
        dual=None,
        witness=None,
        modulus=None,
    ):
        self.consistent = consistent
        self.particular = particular
        self.kernel = kernel
        self.dual = dual
        self.witness = witness
        self.modulus = modulus


def solve_integer(a, b):
    """Solve A x = b over the integers; return a Solution with its certificate."""
    m, n = shape(a)
    if len(b) != m:
        raise InputError(
            f"right-hand side has {len(b)} entries, matrix has {m} rows"
        )
    d, u, v, rank = smith_normal_form(a)
    c = matvec(u, b)
    for i in range(rank, m):
        if c[i] != 0:
            return Solution(False, witness=list(u[i]), modulus=0)
    for i in range(rank):
        divisor = d[i][i]
        if c[i] % divisor != 0:
            return Solution(False, witness=list(u[i]), modulus=divisor)
    y = [0] * n
    for i in range(rank):
        y[i] = c[i] // d[i][i]
    particular = matvec(v, y)
    kernel = [column(v, j) for j in range(rank, n)]
    if kernel:
        inverse = inverse_unimodular(v)
        dual = [list(inverse[r]) for r in range(rank, n)]
    else:
        dual = []
    return Solution(True, particular=particular, kernel=kernel, dual=dual)


def kernel_basis(a):
    """Return (basis, dual, rank) for the integer kernel of A.

    basis is a list of vectors k with A k = 0, spanning the full integer
    kernel lattice; dual is a list of vectors w with w_i . k_j = delta_ij.
    """
    m, n = shape(a)
    solution = solve_integer(a, [0] * m)
    if not solution.consistent:  # pragma: no cover - zero is always a solution
        raise InputError("zero right-hand side must always be consistent")
    rank = n - len(solution.kernel)
    return solution.kernel, solution.dual, rank
