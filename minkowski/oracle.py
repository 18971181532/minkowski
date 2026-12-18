"""The independent oracle: a second opinion written from scratch.

This module imports no arithmetic from the rest of the package.  It has its
own matrix helpers, its own Bareiss determinant, its own rank by rational
elimination, its own Gram-Schmidt over Fraction, and its own predicates for
Hermite form, Smith form and LLL reduction.

`verify(certificate)` returns a list of problems.  An empty list means the
certificate's claim was checked and holds.  A malformed certificate (missing
fields, wrong types, matrices that are not rectangular) raises InputError; a
well-formed certificate with a false claim yields problems.
"""

from __future__ import annotations

from fractions import Fraction

from .errors import InputError, InternalError

_ZERO = Fraction(0)
_ONE = Fraction(1)
_HALF = Fraction(1, 2)
_DELTA = Fraction(3, 4)


# ---------------------------------------------------------------------------
# Private integer arithmetic


def _mul(a, b):
    rows = len(a)
    inner = len(b)
    cols = len(b[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def _matvec(a, x):
    return [sum(u * v for u, v in zip(row, x)) for row in a]


def _dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def _bareiss_det(a):
    """Determinant of a square integer matrix by fraction-free elimination."""
    n = len(a)
    m = [row[:] for row in a]
    sign = 1
    previous = 1
    for k in range(n - 1):
        if m[k][k] == 0:
            for i in range(k + 1, n):
                if m[i][k] != 0:
                    m[k], m[i] = m[i], m[k]
                    sign = -sign
                    break
            else:
                return 0
        pivot = m[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                value = m[i][j] * pivot - m[i][k] * m[k][j]
                if value % previous != 0:
                    raise InternalError("oracle Bareiss division was not exact")
                m[i][j] = value // previous
            m[i][k] = 0
        previous = pivot
    return sign * m[n - 1][n - 1]


def _rank(a):
    """Rank over Q by Gauss-Jordan elimination with Fractions."""
    rows = len(a)
    cols = len(a[0])
    work = [[Fraction(value) for value in row] for row in a]
    rank = 0
    for c in range(cols):
        pivot = None
        for i in range(rank, rows):
            if work[i][c] != 0:
                pivot = i
                break
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        scale = work[rank][c]
        work[rank] = [value / scale for value in work[rank]]
        for i in range(rows):
            if i != rank and work[i][c] != 0:
                factor = work[i][c]
                work[i] = [
                    x - factor * y for x, y in zip(work[i], work[rank])
                ]
        rank += 1
        if rank == rows:
            break
    return rank


def _gram_schmidt(basis):
    """Exact Gram-Schmidt of independent rows; returns (mu, squared norms)."""
    n = len(basis)
    m = len(basis[0])
    stars = []
    mu = [[_ZERO for _ in range(n)] for _ in range(n)]
    norms = [_ZERO for _ in range(n)]
    for i in range(n):
        vector = [Fraction(value) for value in basis[i]]
        for j in range(i):
            inner = sum(basis[i][k] * stars[j][k] for k in range(m))
            mu[i][j] = inner / norms[j]
            vector = [
                vector[k] - mu[i][j] * stars[j][k] for k in range(m)
            ]
        stars.append(vector)
        norms[i] = sum(value * value for value in vector)
    return mu, norms


# ---------------------------------------------------------------------------
# Reading certificates


def _need(cert, key):
    if key not in cert:
        raise InputError(f"certificate has no {key!r} field")
    return cert[key]


def _integer(value, where):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{where} is not an integer")
    return value


def _matrix(cert, key):
    raw = _need(cert, key)
    if not isinstance(raw, list) or not raw:
        raise InputError(f"certificate {key!r} must be a nonempty list of rows")
    rows = []
    width = None
    for i, row in enumerate(raw):
        if not isinstance(row, list) or not row:
            raise InputError(f"{key} row {i} must be a nonempty list")
        values = []
        for j, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, int):
                raise InputError(f"{key} entry ({i}, {j}) is not an integer")
            values.append(value)
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise InputError(
                f"{key} is not rectangular: row {i} has {len(values)} entries, "
                f"expected {width}"
            )
        rows.append(values)
    return rows


def _int_vector(cert, key, length):
    raw = _need(cert, key)
    if not isinstance(raw, list) or len(raw) != length:
        got = len(raw) if isinstance(raw, list) else type(raw).__name__
        raise InputError(f"certificate {key!r} must have {length} integers, got {got}")
    return [_integer(value, f"{key}[{i}]") for i, value in enumerate(raw)]


def _vector_list(cert, key, length):
    raw = _need(cert, key)
    if not isinstance(raw, list):
        raise InputError(f"certificate {key!r} must be a list of vectors")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, list) or len(item) != length:
            raise InputError(
                f"{key}[{i}] must be a list of {length} integers"
            )
        out.append(
            [_integer(value, f"{key}[{i}][{j}]") for j, value in enumerate(item)]
        )
    return out


def _bool_field(cert, key):
    value = _need(cert, key)
    if not isinstance(value, bool):
        raise InputError(f"certificate {key!r} must be true or false")
    return value


def _integer_field(cert, key):
    return _integer(_need(cert, key), f"certificate {key!r}")


def _require_shape(matrix, rows, cols, key):
    if len(matrix) != rows or len(matrix[0]) != cols:
        raise InputError(
            f"certificate {key!r} must be {rows} x {cols}, "
            f"got {len(matrix)} x {len(matrix[0])}"
        )


def _list_text(values):
    return "[" + ", ".join(str(value) for value in values) + "]"


def _frac_text(value):
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


# ---------------------------------------------------------------------------
# Shared structural predicates


def _unimodular_problems(name, u, problems):
    det = _bareiss_det(u)
    if abs(det) != 1:
        problems.append(
            f"{name} has determinant {det}; a unimodular matrix needs +1 or -1"
        )


def _hnf_problems(h):
    problems = []
    rows = len(h)
    nonzero = [any(value != 0 for value in row) for row in h]
    seen_zero = False
    for i, flag in enumerate(nonzero):
        if not flag:
            seen_zero = True
        elif seen_zero:
            problems.append(f"row {i} is nonzero but comes after a zero row")
    pivots = []
    for i in range(rows):
        if not nonzero[i]:
            continue
        j = next(j for j, value in enumerate(h[i]) if value != 0)
        pivots.append((i, j))
        if h[i][j] <= 0:
            problems.append(
                f"row {i} has pivot {h[i][j]} at column {j}; a pivot must be positive"
            )
    for index in range(1, len(pivots)):
        i, j = pivots[index]
        previous_row, previous_col = pivots[index - 1]
        if j <= previous_col:
            problems.append(
                f"row {i} starts at column {j}, not to the right of row "
                f"{previous_row} at column {previous_col}"
            )
    for i, j in pivots:
        pivot = h[i][j]
        if pivot <= 0:
            continue
        for k in range(i):
            if not nonzero[k]:
                continue
            value = h[k][j]
            if not 0 <= value < pivot:
                problems.append(
                    f"entry ({k}, {j}) above pivot ({i}, {j}) is {value}; "
                    f"expected 0 <= entry < {pivot}"
                )
    return problems


# ---------------------------------------------------------------------------
# Certificate verifiers


def _verify_hnf(cert):
    problems = []
    a = _matrix(cert, "a")
    h = _matrix(cert, "hnf")
    u = _matrix(cert, "u")
    m, n = len(a), len(a[0])
    _require_shape(h, m, n, "hnf")
    _require_shape(u, m, m, "u")
    _unimodular_problems("u", u, problems)
    if _mul(u, a) != h:
        problems.append("u * a does not equal the claimed hnf")
    problems.extend(_hnf_problems(h))
    return problems


def _verify_snf(cert):
    problems = []
    a = _matrix(cert, "a")
    d = _matrix(cert, "d")
    u = _matrix(cert, "u")
    v = _matrix(cert, "v")
    m, n = len(a), len(a[0])
    _require_shape(d, m, n, "d")
    _require_shape(u, m, m, "u")
    _require_shape(v, n, n, "v")
    _unimodular_problems("u", u, problems)
    _unimodular_problems("v", v, problems)
    if _mul(_mul(u, a), v) != d:
        problems.append("u * a * v does not equal the claimed d")
    for i in range(m):
        for j in range(n):
            if i != j and d[i][j] != 0:
                problems.append(f"d is not diagonal: entry ({i}, {j}) is {d[i][j]}")
    size = min(m, n)
    rank = 0
    while rank < size and d[rank][rank] != 0:
        rank += 1
    for i in range(rank, size):
        if d[i][i] != 0:
            problems.append(
                f"diagonal entry ({i}, {i}) is {d[i][i]} after a zero diagonal entry"
            )
    for i in range(rank):
        if d[i][i] < 0:
            problems.append(f"invariant factor d[{i}] = {d[i][i]} is not positive")
    for i in range(rank - 1):
        first = d[i][i]
        second = d[i + 1][i + 1]
        if first != 0 and second % first != 0:
            problems.append(f"d[{i}] = {first} does not divide d[{i + 1}] = {second}")
    return problems


def _verify_lll(cert):
    problems = []
    basis = _matrix(cert, "basis")
    reduced = _matrix(cert, "reduced")
    u = _matrix(cert, "u")
    n, m = len(basis), len(basis[0])
    _require_shape(reduced, n, m, "reduced")
    _require_shape(u, n, n, "u")
    _unimodular_problems("u", u, problems)
    if _mul(u, basis) != reduced:
        problems.append("u * basis does not equal the claimed reduced basis")
    rank = _rank(reduced)
    if rank < n:
        problems.append(
            f"the reduced basis has rank {rank} but {n} rows; "
            "its rows are linearly dependent"
        )
        return problems
    mu, norms = _gram_schmidt(reduced)
    for i in range(n):
        for j in range(i):
            if abs(mu[i][j]) > _HALF:
                problems.append(
                    f"size reduction fails for row {i} against row {j}: "
                    f"|mu| = {_frac_text(abs(mu[i][j]))} > 1/2"
                )
    for i in range(1, n):
        bound = (_DELTA - mu[i][i - 1] ** 2) * norms[i - 1]
        if norms[i] < bound:
            problems.append(
                f"Lovasz condition fails at row {i}: "
                f"||b*_{i}||^2 = {_frac_text(norms[i])} < {_frac_text(bound)}"
            )
    return problems


def _kernel_pair_problems(a, basis, dual, problems):
    rows = len(a)
    cols = len(a[0])
    for index, vector in enumerate(basis):
        image = _matvec(a, vector)
        if any(value != 0 for value in image):
            problems.append(
                f"a * basis[{index}] is {_list_text(image)}, not the zero vector"
            )
    for i in range(len(dual)):
        for j in range(len(basis)):
            value = _dot(dual[i], basis[j])
            wanted = 1 if i == j else 0
            if value != wanted:
                problems.append(
                    f"dual[{i}] . basis[{j}] is {value}, expected {wanted}"
                )
    rank = _rank(a)
    wanted = cols - rank
    if len(basis) != wanted:
        problems.append(
            f"kernel has {len(basis)} vectors, expected n - rank = "
            f"{cols} - {rank} = {wanted}"
        )


def _verify_kernel(cert):
    problems = []
    a = _matrix(cert, "a")
    cols = len(a[0])
    basis = _vector_list(cert, "basis", cols)
    dual = _vector_list(cert, "dual", cols)
    if len(dual) != len(basis):
        problems.append(
            f"dual has {len(dual)} vectors but basis has {len(basis)}"
        )
    _kernel_pair_problems(a, basis, dual, problems)
    return problems


def _verify_solve(cert):
    problems = []
    a = _matrix(cert, "a")
    m, n = len(a), len(a[0])
    b = _int_vector(cert, "b", m)
    consistent = _bool_field(cert, "consistent")
    if consistent:
        particular = _int_vector(cert, "particular", n)
        basis = _vector_list(cert, "kernel", n)
        dual = _vector_list(cert, "dual", n)
        image = _matvec(a, particular)
        if image != b:
            problems.append(
                f"a * particular is {_list_text(image)}, not b = {_list_text(b)}"
            )
        if len(dual) != len(basis):
            problems.append(
                f"dual has {len(dual)} vectors but kernel has {len(basis)}"
            )
        _kernel_pair_problems(a, basis, dual, problems)
        return problems
    witness = _int_vector(cert, "witness", m)
    modulus = _integer_field(cert, "modulus")
    if modulus < 0:
        problems.append("modulus must be 0 (exact witness) or at least 2")
        return problems
    if modulus == 1:
        problems.append("modulus 1 divides everything and cannot separate anything")
        return problems
    product = [
        sum(witness[i] * a[i][j] for i in range(m)) for j in range(n)
    ]
    value = _dot(witness, b)
    if modulus == 0:
        if any(entry != 0 for entry in product):
            problems.append(
                f"witness y has y^T a = {_list_text(product)}, not zero"
            )
        if value == 0:
            problems.append("witness y has y^T b = 0; it does not separate b")
    else:
        if any(entry % modulus != 0 for entry in product):
            problems.append(
                f"witness y has y^T a = {_list_text(product)}, whose entries "
                f"are not all divisible by {modulus}"
            )
        if value % modulus == 0:
            problems.append(
                f"witness y has y^T b = {value}, divisible by {modulus}"
            )
    return problems


def _verify_det(cert):
    problems = []
    a = _matrix(cert, "a")
    if any(len(row) != len(a) for row in a):
        raise InputError("certificate 'a' must be square for a determinant claim")
    claimed = _integer_field(cert, "value")
    actual = _bareiss_det(a)
    if claimed != actual:
        problems.append(f"claimed determinant {claimed}, independent elimination gives {actual}")
    return problems


_VERIFIERS = {
    "hnf": _verify_hnf,
    "snf": _verify_snf,
    "lll": _verify_lll,
    "kernel": _verify_kernel,
    "solve": _verify_solve,
    "det": _verify_det,
}


def supported_claims():
    return tuple(_VERIFIERS)


def verify(cert):
    """Check a certificate object; return a list of problems (empty is ok)."""
    if not isinstance(cert, dict):
        raise InputError("a certificate must be a JSON object")
    claim = cert.get("claim")
    if not isinstance(claim, str):
        raise InputError("a certificate must have a string 'claim'")
    verifier = _VERIFIERS.get(claim)
    if verifier is None:
        raise InputError(
            f"unknown certificate claim {claim!r}; expected one of "
            + ", ".join(_VERIFIERS)
        )
    return verifier(cert)
