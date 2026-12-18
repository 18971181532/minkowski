"""Deterministic integer matrices for demos, tests and experiments.

A small linear congruential generator written here (not Python's random)
means a seed, kind and shape always produce the same matrix on every
platform.

Kinds
  random       entries between -9 and 9
  dependent    the last row is a fixed integer combination of earlier rows,
               so the row rank is strictly less than the number of rows
  unimodular   a square matrix built from row swaps and integer row additions,
               so its determinant is +1 or -1 by construction
"""

from __future__ import annotations

from .errors import InputError

KINDS = ("random", "dependent", "unimodular")
_MASK = (1 << 64) - 1


class Lcg:
    def __init__(self, seed):
        self.state = (int(seed) * 6364136223846793005 + 1442695040888963407) & _MASK

    def next(self):
        self.state = (
            self.state * 6364136223846793005 + 1442695040888963407
        ) & _MASK
        return self.state

    def below(self, n):
        if n <= 0:
            raise ValueError("below() needs a positive bound")
        return (self.next() >> 11) % n

    def between(self, lo, hi):
        return lo + self.below(hi - lo + 1)


def _check_shape(rows, cols):
    for name, value in (("rows", rows), ("cols", cols)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InputError(f"{name} must be an integer")
        if not 1 <= value <= 8:
            raise InputError(f"{name} must be between 1 and 8")


def random_matrix(seed, kind="random", rows=3, cols=4):
    """A deterministic integer matrix of the requested kind and shape."""
    if kind not in KINDS:
        raise InputError(
            f"unknown kind {kind!r}; expected one of " + ", ".join(KINDS)
        )
    _check_shape(rows, cols)
    rng = Lcg(seed)

    if kind == "random":
        return [
            [rng.between(-9, 9) for _ in range(cols)] for _ in range(rows)
        ]

    if kind == "dependent":
        if rows < 2:
            raise InputError("dependent needs at least 2 rows")
        matrix = [
            [rng.between(-9, 9) for _ in range(cols)] for _ in range(rows - 1)
        ]
        weights = [rng.between(-2, 2) for _ in range(rows - 1)]
        if all(weight == 0 for weight in weights):
            weights[0] = 1
        last = [
            sum(weights[i] * matrix[i][j] for i in range(rows - 1))
            for j in range(cols)
        ]
        return matrix + [last]

    if rows != cols:
        raise InputError("unimodular matrices are square; rows must equal cols")
    if rows == 1:
        return [[-1 if rng.below(2) else 1]]
    matrix = [[1 if i == j else 0 for j in range(rows)] for i in range(rows)]
    for _ in range(2 * rows + 5):
        i = rng.below(rows)
        j = (i + 1 + rng.below(rows - 1)) % rows
        if rng.below(3) == 0:
            matrix[i], matrix[j] = matrix[j], matrix[i]
        else:
            factor = rng.between(1, 2) * (1 if rng.below(2) else -1)
            matrix[i] = [
                x + factor * y for x, y in zip(matrix[i], matrix[j])
            ]
    return matrix
