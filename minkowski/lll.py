"""LLL lattice basis reduction with exact rational Gram-Schmidt.

The input is a list of n integer vectors in Z^m with n <= m whose rows are
linearly independent.  The output is (B', U):

* U is an n x n unimodular integer matrix and B' = U B;
* B' satisfies size reduction |mu[i][j]| <= 1/2 for all j < i, and the
  Lovasz condition  ||b*_i||^2 >= (3/4 - mu[i][i-1]^2) * ||b*_{i-1}||^2
  for i = 1, ..., n-1.

Everything in Gram-Schmidt is computed with fractions.Fraction; the nearest
integer used by size reduction is floor(x + 1/2), so ties are broken the same
way on every platform and the reduced basis is deterministic.
"""

from __future__ import annotations

from fractions import Fraction
from math import floor

from .errors import InputError, InternalError
from .matrix import identity, shape

DELTA = Fraction(3, 4)


def nearest_integer(x):
    """Nearest integer to a Fraction, ties rounded up (deterministic)."""
    if not isinstance(x, Fraction):
        x = Fraction(x)
    return floor(x + Fraction(1, 2))


def gram_schmidt(basis):
    """Return (mu, norms) where norms[i] = ||b*_i||^2 and mu[i][j] <b_i, b*_j>/||b*_j||^2.

    Raises InputError when the rows are linearly dependent.
    """
    n, m = shape(basis)
    bstar = []
    mu = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    norms = [Fraction(0) for _ in range(n)]
    for i in range(n):
        vector = [Fraction(value) for value in basis[i]]
        for j in range(i):
            inner = sum(basis[i][k] * bstar[j][k] for k in range(m))
            mu[i][j] = inner / norms[j]
            coefficient = mu[i][j]
            vector = [vector[k] - coefficient * bstar[j][k] for k in range(m)]
        bstar.append(vector)
        norms[i] = sum(value * value for value in vector)
        if norms[i] == 0:
            raise InputError("basis rows are linearly dependent")
    return mu, norms


def _is_reduced(mu, norms, delta):
    n = len(norms)
    half = Fraction(1, 2)
    for i in range(n):
        for j in range(i):
            if abs(mu[i][j]) > half:
                return False
    for i in range(1, n):
        if norms[i] < (delta - mu[i][i - 1] ** 2) * norms[i - 1]:
            return False
    return True


def lll_reduce(basis, delta=DELTA):
    """Reduce a basis of a full-rank lattice; return (reduced_basis, U)."""
    n, m = shape(basis)
    if n > m:
        raise InputError(
            f"{n} rows cannot be independent in Z^{m}; LLL needs rows <= columns"
        )
    if delta <= 0 or delta > 1:
        raise InputError("LLL delta must satisfy 0 < delta <= 1")
    reduced = [row[:] for row in basis]
    transform = identity(n)
    mu, norms = gram_schmidt(reduced)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            q = nearest_integer(mu[k][j])
            if q:
                reduced[k] = [x - q * y for x, y in zip(reduced[k], reduced[j])]
                transform[k] = [
                    x - q * y for x, y in zip(transform[k], transform[j])
                ]
                mu, norms = gram_schmidt(reduced)
        if norms[k] >= (delta - mu[k][k - 1] ** 2) * norms[k - 1]:
            k += 1
        else:
            reduced[k], reduced[k - 1] = reduced[k - 1], reduced[k]
            transform[k], transform[k - 1] = transform[k - 1], transform[k]
            mu, norms = gram_schmidt(reduced)
            k = max(k - 1, 1)
    mu, norms = gram_schmidt(reduced)
    if not _is_reduced(mu, norms, delta):
        raise InternalError("LLL reduction did not reach a reduced basis")
    return reduced, transform
