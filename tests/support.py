"""Shared helpers for the test modules."""

from __future__ import annotations

import os
from fractions import Fraction

from minkowski.matrix import determinant
from minkowski.oracle import verify


def write_file(directory, name, text):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def is_unimodular(matrix):
    return abs(determinant(matrix)) == 1


def hnf_errors(h):
    """Independent check of the row HNF conditions; empty list means valid."""
    errors = []
    m = len(h)
    flags = [any(value != 0 for value in row) for row in h]
    zero_seen = False
    for i, flag in enumerate(flags):
        if not flag:
            zero_seen = True
        elif zero_seen:
            errors.append(f"nonzero row {i} after a zero row")
    pivots = []
    for i in range(m):
        if not flags[i]:
            continue
        j = next(j for j, value in enumerate(h[i]) if value != 0)
        if h[i][j] <= 0:
            errors.append(f"pivot {h[i][j]} not positive at row {i}")
        pivots.append((i, j))
        for k in range(i):
            if flags[k] and not (0 <= h[k][j] < h[i][j]):
                errors.append(f"entry above pivot not reduced at ({k}, {j})")
    for a, b in zip(pivots, pivots[1:]):
        if b[1] <= a[1]:
            errors.append("leading columns not strictly increasing")
    return errors


def gram_schmidt(basis):
    n = len(basis)
    width = len(basis[0])
    stars = []
    mu = [[Fraction(0)] * n for _ in range(n)]
    norms = [Fraction(0)] * n
    for i in range(n):
        vector = [Fraction(value) for value in basis[i]]
        for j in range(i):
            inner = sum(basis[i][k] * stars[j][k] for k in range(width))
            mu[i][j] = inner / norms[j]
            vector = [vector[k] - mu[i][j] * stars[j][k] for k in range(width)]
        stars.append(vector)
        norms[i] = sum(value * value for value in vector)
    return mu, norms


def reduced_errors(basis, delta=Fraction(3, 4)):
    """Independent check of the LLL conditions; empty list means valid."""
    errors = []
    n = len(basis)
    mu, norms = gram_schmidt(basis)
    for i in range(n):
        if norms[i] == 0:
            errors.append(f"zero Gram-Schmidt norm at row {i}")
    if errors:
        return errors
    for i in range(n):
        for j in range(i):
            if abs(mu[i][j]) > Fraction(1, 2):
                errors.append(f"size reduction fails at ({i}, {j})")
    for i in range(1, n):
        if norms[i] < (delta - mu[i][i - 1] ** 2) * norms[i - 1]:
            errors.append(f"Lovasz fails at {i}")
    return errors


def assert_cert_ok(test_case, cert):
    test_case.assertEqual(verify(cert), [], f"certificate should verify: {cert}")


def assert_problem(test_case, cert, needle):
    problems = verify(cert)
    test_case.assertTrue(problems, f"expected a problem containing {needle!r}")
    joined = " | ".join(problems)
    test_case.assertIn(needle, joined)
    return problems
