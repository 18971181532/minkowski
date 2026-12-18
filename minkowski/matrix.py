"""Integer matrices: parsing, formatting, products and the Bareiss determinant.

A matrix is a list of equal-length lists of Python ints, rows first.  Every
number on every path is an exact integer (or a Fraction in the places that
explicitly compute a rational Gram-Schmidt); there is no floating point.

Text format
-----------
One row per line, entries separated by whitespace.  Blank lines and comments
starting with ``#`` (to the end of the line) are ignored.  A vector is the
same format without row boundaries: all non-comment tokens are read in order.
"""

from __future__ import annotations

import re
from fractions import Fraction

from .errors import InputError, InternalError

_INT = re.compile(r"^[+-]?[0-9]+$")


def shape(a):
    """(rows, columns) of a well-formed nonempty matrix."""
    return len(a), len(a[0])


def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def transpose(a):
    return [list(col) for col in zip(*a)]


def column(a, j):
    return [row[j] for row in a]


def dot(u, v):
    if len(u) != len(v):
        raise ValueError("dot product needs equal lengths")
    return sum(x * y for x, y in zip(u, v))


def matmul(a, b):
    if not a or not b or len(a[0]) != len(b):
        raise ValueError("matrix dimensions do not match")
    cols = len(b[0])
    return [
        [sum(row[k] * b[k][j] for k in range(len(b))) for j in range(cols)]
        for row in a
    ]


def matvec(a, x):
    if len(a[0]) != len(x):
        raise ValueError("matrix and vector dimensions do not match")
    return [sum(v * y for v, y in zip(row, x)) for row in a]


def _lines(text, where):
    cleaned = []
    for number, raw in enumerate(text.splitlines(), 1):
        body = raw.split("#", 1)[0].strip()
        if body:
            cleaned.append((number, body))
    return cleaned


def _location(where, number):
    if where:
        return f"{where}:{number}"
    return f"line {number}"


def _integer(token, where, number):
    if not _INT.match(token):
        raise InputError(f"expected an integer, got {token!r}", _location(where, number))
    return int(token)


def parse_matrix(text, where=None):
    """Read rows of integers; raise InputError on anything else."""
    rows = []
    width = None
    for number, body in _lines(text, where):
        tokens = body.split()
        row = [_integer(token, where, number) for token in tokens]
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InputError(
                f"row {len(rows) + 1} has {len(row)} entries, row 1 had {width}",
                _location(where, number),
            )
        rows.append(row)
    if not rows:
        raise InputError("empty matrix", where)
    return rows


def parse_vector(text, where=None):
    """Read a vector of integers, ignoring line breaks."""
    values = []
    for number, body in _lines(text, where):
        for token in body.split():
            values.append(_integer(token, where, number))
    if not values:
        raise InputError("empty vector", where)
    return values


def format_matrix(a):
    """Right-aligned columns, one row per line."""
    cols = len(a[0])
    width = max(len(str(value)) for row in a for value in row)
    return "\n".join(
        "  ".join(str(value).rjust(width) for value in row) for row in a
    )


def vector_text(v):
    return "[" + ", ".join(str(value) for value in v) + "]"


def rectangle(a, rows, cols, what="matrix"):
    """Validate exact dimensions of an already-parsed matrix."""
    if len(a) != rows or any(len(row) != cols for row in a):
        raise InputError(f"{what} must be {rows} x {cols}")
    return a


def determinant(a):
    """Exact determinant of a square integer matrix by Bareiss elimination.

    Fraction-free: every division is exact, so the whole computation stays in
    Python integers.
    """
    n = len(a)
    if any(len(row) != n for row in a):
        raise InputError("determinant needs a square matrix")
    if n == 0:
        raise InputError("determinant of an empty matrix")
    m = [row[:] for row in a]
    sign = 1
    previous = 1
    for k in range(n - 1):
        if m[k][k] == 0:
            swap = None
            for i in range(k + 1, n):
                if m[i][k] != 0:
                    swap = i
                    break
            if swap is None:
                return 0
            m[k], m[swap] = m[swap], m[k]
            sign = -sign
        pivot = m[k][k]
        for i in range(k + 1, n):
            left = m[i][k]
            for j in range(k + 1, n):
                value = m[i][j] * pivot - left * m[k][j]
                if value % previous != 0:
                    raise InternalError("Bareiss division was not exact")
                m[i][j] = value // previous
            m[i][k] = 0
        previous = pivot
    return sign * m[n - 1][n - 1]


def inverse_unimodular(u):
    """Exact inverse of a unimodular integer matrix.

    Raises InternalError if the matrix is singular or its inverse is not
    integral, because callers only ever hand this a matrix they built from
    determinant-preserving row or column operations.
    """
    n = len(u)
    if any(len(row) != n for row in u):
        raise InputError("inverse needs a square matrix")
    aug = [
        [Fraction(u[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise InternalError("matrix is singular; it is not unimodular")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        if scale != 1:
            aug[col] = [value / scale for value in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [
                    x - factor * y for x, y in zip(aug[r], aug[col])
                ]
    out = []
    for i in range(n):
        row = aug[i][n:]
        values = []
        for value in row:
            if value.denominator != 1:
                raise InternalError("inverse is not integral; matrix is not unimodular")
            values.append(value.numerator)
        out.append(values)
    return out
