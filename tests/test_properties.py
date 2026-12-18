"""Seeded property tests across HNF, SNF, LLL, kernels and integer systems."""

from __future__ import annotations

import unittest
from fractions import Fraction
from math import gcd

from minkowski.hnf import row_hnf
from minkowski.integer import kernel_basis, solve_integer
from minkowski.lll import lll_reduce
from minkowski.matrix import (
    determinant,
    dot,
    identity,
    inverse_unimodular,
    matmul,
    matvec,
    transpose,
)
from minkowski.oracle import verify
from minkowski.report import (
    cert_det,
    cert_hnf,
    cert_kernel,
    cert_lll,
    cert_snf,
    cert_solve,
)
from minkowski.snf import smith_normal_form
from minkowski.synth import random_matrix
from tests.support import hnf_errors, is_unimodular, reduced_errors

SHAPES = ((3, 4), (4, 3), (3, 3), (2, 5), (1, 3))


def norm_sq(vector):
    return sum(value * value for value in vector)


def max_row_norm_sq(matrix):
    return max(norm_sq(row) for row in matrix)


def gcd_of_entries(matrix):
    value = 0
    for row in matrix:
        for entry in row:
            value = gcd(value, abs(entry))
    return value


def full_rank_bases():
    """(label, basis) pairs with linearly independent rows, square and wide."""
    out = []
    for seed in range(4):
        for size in (2, 3, 4):
            out.append(
                (f"unimodular seed {seed} size {size}",
                 random_matrix(seed, "unimodular", size, size))
            )
        for n in (1, 2, 3):
            head = random_matrix(seed, "unimodular", n, n)
            extra = random_matrix(100 + seed, "random", n, 1)
            out.append(
                (f"wide seed {seed} {n}x{n + 1}",
                 [row + [extra[i][0]] for i, row in enumerate(head)])
            )
    return out


def seeded_systems():
    """(label, matrix, rhs) triples covering consistent and inconsistent cases."""
    out = []
    for seed in range(12):
        if seed < 6:
            matrix = random_matrix(700 + seed, "random", 1 + seed % 4, 1 + (seed * 3) % 4)
            kind = "random"
        elif seed < 9:
            matrix = random_matrix(700 + seed, "dependent", 2 + seed % 3, 1 + (seed * 2) % 4)
            kind = "dependent"
        else:
            n = 1 + seed % 3
            matrix = random_matrix(700 + seed, "unimodular", n, n)
            kind = "unimodular"
        rhs = random_matrix(900 + seed, "random", 1, len(matrix))[0]
        out.append((f"{kind} seed {seed}", matrix, rhs))
    # A system that is solvable by construction, with a kernel.
    singular = [[2, 4, 4, 0], [-6, 6, 12, 0], [1, 2, 2, 0]]
    out.append(("solvable singular 3x4", singular, [22, 42, 11]))
    out.append(("trivial zero system", [[0, 0], [0, 0]], [0, 0]))
    out.append(("2x = 1 modular", [[2, 0]], [1]))
    out.append(("rational witness", [[2, 4], [1, 2]], [1, 0]))
    return out


class HnfProperties(unittest.TestCase):
    def test_invariants_on_seeded_matrices(self):
        for seed in range(6):
            for rows, cols in SHAPES:
                matrix = random_matrix(seed, "random", rows, cols)
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    h, u, rank = row_hnf(matrix)
                    self.assertEqual(matmul(u, matrix), h)
                    self.assertTrue(is_unimodular(u))
                    self.assertEqual(hnf_errors(h), [])
                    self.assertEqual(verify(cert_hnf(matrix, h, u)), [])
                    self.assertEqual(rank, sum(1 for row in h if any(row)))
                    self.assertEqual(len(h), rows)
                    self.assertTrue(all(len(row) == cols for row in h))
                    self.assertEqual(rank, smith_normal_form(matrix)[3])

    def test_idempotent(self):
        for seed in range(6):
            for rows, cols in SHAPES:
                matrix = random_matrix(10 + seed, "random", rows, cols)
                h, _, rank = row_hnf(matrix)
                h2, u2, rank2 = row_hnf(h)
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    self.assertEqual(h2, h)
                    self.assertEqual(u2, identity(rows))
                    self.assertEqual(rank2, rank)

    def test_negation_has_same_canonical_form(self):
        for seed in range(4):
            for rows, cols in SHAPES:
                matrix = random_matrix(seed, "random", rows, cols)
                negated = [[-value for value in row] for row in matrix]
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    h, _, rank = row_hnf(matrix)
                    hn, _, rankn = row_hnf(negated)
                    self.assertEqual(hn, h)
                    self.assertEqual(rankn, rank)

    def test_unimodular_row_operations_leave_the_hnf_alone(self):
        for seed in range(4):
            for rows, cols in SHAPES:
                matrix = random_matrix(seed, "random", rows, cols)
                p = random_matrix(50 + seed, "unimodular", rows, rows)
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    h, _, rank = row_hnf(matrix)
                    hp, _, rankp = row_hnf(matmul(p, matrix))
                    self.assertEqual(hp, h)
                    self.assertEqual(rankp, rank)

    def test_appending_a_zero_row(self):
        for seed in range(4):
            for rows, cols in SHAPES:
                matrix = random_matrix(seed, "random", rows, cols)
                padded = matrix + [[0] * cols]
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    h, _, rank = row_hnf(matrix)
                    hp, up, rankp = row_hnf(padded)
                    self.assertEqual(hp, h + [[0] * cols])
                    self.assertEqual(rankp, rank)
                    self.assertTrue(is_unimodular(up))

    def test_single_column_is_the_gcd(self):
        for seed in range(10):
            column = random_matrix(seed, "random", 8, 1)
            with self.subTest(seed=seed):
                g = gcd_of_entries(column)
                h, u, rank = row_hnf(column)
                expected = [[g]] + [[0] for _ in range(7)]
                self.assertEqual(h, expected)
                self.assertEqual(rank, 1 if g else 0)
                self.assertEqual(matmul(u, column), expected)

    def test_zero_matrix_stays_zero(self):
        for rows, cols in ((1, 1), (2, 3), (4, 2)):
            zero = [[0] * cols for _ in range(rows)]
            h, u, rank = row_hnf(zero)
            self.assertEqual(h, zero)
            self.assertEqual(u, identity(rows))
            self.assertEqual(rank, 0)

    def test_pivot_columns_are_strictly_increasing(self):
        for seed in range(6):
            for rows, cols in SHAPES:
                h, _, rank = row_hnf(random_matrix(seed, "random", rows, cols))
                pivot_columns = []
                for row in h:
                    if any(row):
                        pivot_columns.append(next(j for j, v in enumerate(row) if v))
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    self.assertEqual(len(pivot_columns), rank)
                    self.assertEqual(pivot_columns, sorted(set(pivot_columns)))


class SnfProperties(unittest.TestCase):
    def test_invariants_on_seeded_matrices(self):
        for seed in range(6):
            for rows, cols in SHAPES:
                matrix = random_matrix(seed, "random", rows, cols)
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    d, u, v, rank = smith_normal_form(matrix)
                    self.assertEqual(matmul(matmul(u, matrix), v), d)
                    self.assertTrue(is_unimodular(u))
                    self.assertTrue(is_unimodular(v))
                    self.assertEqual(verify(cert_snf(matrix, d, u, v)), [])
                    size = min(rows, cols)
                    for i in range(rows):
                        for j in range(cols):
                            if i != j:
                                self.assertEqual(d[i][j], 0)
                    factors = [d[i][i] for i in range(rank)]
                    self.assertTrue(all(value > 0 for value in factors))
                    for first, second in zip(factors, factors[1:]):
                        self.assertEqual(second % first, 0)
                    for i in range(rank, size):
                        self.assertEqual(d[i][i], 0)
                    self.assertEqual(rank, row_hnf(matrix)[2])

    def test_first_factor_is_the_gcd_of_entries(self):
        for seed in range(5):
            for kind, rows, cols in (
                ("random", 3, 4),
                ("random", 4, 4),
                ("random", 2, 5),
                ("dependent", 3, 3),
                ("unimodular", 3, 3),
            ):
                matrix = random_matrix(seed, kind, rows, cols)
                d, _, _, rank = smith_normal_form(matrix)
                with self.subTest(seed=seed, kind=kind, rows=rows, cols=cols):
                    self.assertGreater(rank, 0)
                    self.assertEqual(d[0][0], gcd_of_entries(matrix))
                    if kind == "unimodular":
                        self.assertEqual(d[0][0], 1)

    def test_scaling_scales_every_factor(self):
        for seed in range(4):
            for rows, cols in ((3, 3), (3, 4), (2, 4)):
                matrix = random_matrix(seed, "random", rows, cols)
                scaled = [[3 * value for value in row] for row in matrix]
                d, _, _, rank = smith_normal_form(matrix)
                ds, _, _, ranks = smith_normal_form(scaled)
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    self.assertEqual(ranks, rank)
                    self.assertEqual(
                        [ds[i][i] for i in range(ranks)],
                        [3 * d[i][i] for i in range(rank)],
                    )

    def test_unimodular_equivalence_preserves_the_form(self):
        for seed in range(4):
            for rows, cols in ((3, 3), (3, 4), (4, 3)):
                matrix = random_matrix(seed, "random", rows, cols)
                p = random_matrix(60 + seed, "unimodular", rows, rows)
                q = random_matrix(70 + seed, "unimodular", cols, cols)
                d, _, _, rank = smith_normal_form(matrix)
                dp, _, _, rankp = smith_normal_form(matmul(matmul(p, matrix), q))
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    self.assertEqual(dp, d)
                    self.assertEqual(rankp, rank)

    def test_transpose_has_the_same_factors(self):
        for seed in range(5):
            for rows, cols in SHAPES:
                matrix = random_matrix(seed, "random", rows, cols)
                d, _, _, rank = smith_normal_form(matrix)
                dt, _, _, rankt = smith_normal_form(transpose(matrix))
                with self.subTest(seed=seed, rows=rows, cols=cols):
                    self.assertEqual(rankt, rank)
                    self.assertEqual(
                        [dt[i][i] for i in range(rankt)],
                        [d[i][i] for i in range(rank)],
                    )

    def test_square_nonsingular_product_is_the_determinant(self):
        for seed in range(8):
            for size in (1, 2, 3, 4):
                matrix = random_matrix(seed, "random", size, size)
                det = determinant(matrix)
                if det == 0:
                    continue
                d, _, _, rank = smith_normal_form(matrix)
                product = 1
                for i in range(rank):
                    product *= d[i][i]
                with self.subTest(seed=seed, size=size):
                    self.assertEqual(rank, size)
                    self.assertEqual(product, abs(det))
                    self.assertEqual(verify(cert_det(matrix, det)), [])


class LllProperties(unittest.TestCase):
    def test_invariants_on_full_rank_bases(self):
        for label, basis in full_rank_bases():
            n = len(basis)
            with self.subTest(case=label):
                reduced, u = lll_reduce(basis)
                self.assertEqual(reduced_errors(reduced), [])
                self.assertTrue(is_unimodular(u))
                self.assertEqual(matmul(u, basis), reduced)
                self.assertEqual(matmul(inverse_unimodular(u), reduced), basis)
                self.assertEqual(verify(cert_lll(basis, reduced, u)), [])
                self.assertLessEqual(max_row_norm_sq(reduced), max_row_norm_sq(basis))
                if n == len(basis[0]):
                    self.assertEqual(abs(determinant(reduced)), abs(determinant(basis)))

    def test_unimodular_lattices_reduce_to_units(self):
        for seed in range(6):
            for size in (2, 3, 4):
                basis = random_matrix(seed, "unimodular", size, size)
                reduced, u = lll_reduce(basis)
                with self.subTest(seed=seed, size=size):
                    self.assertEqual(max_row_norm_sq(reduced), 1)
                    self.assertEqual(abs(determinant(reduced)), 1)
                    self.assertTrue(all(norm_sq(row) == 1 for row in reduced))

    def test_reduced_basis_is_a_fixed_point(self):
        for label, basis in full_rank_bases():
            n = len(basis)
            reduced, _ = lll_reduce(basis)
            reduced_again, transform = lll_reduce(reduced)
            with self.subTest(case=label):
                self.assertEqual(reduced_again, reduced)
                self.assertEqual(transform, identity(n))

    def test_custom_delta(self):
        basis = random_matrix(5, "unimodular", 3, 3)
        for delta in (Fraction(1, 2), Fraction(9, 10), Fraction(1)):
            reduced, u = lll_reduce(basis, delta)
            with self.subTest(delta=delta):
                self.assertEqual(reduced_errors(reduced, delta), [])
                self.assertEqual(matmul(u, basis), reduced)
                self.assertTrue(is_unimodular(u))

    def test_random_square_full_rank_bases_preserve_the_determinant(self):
        checked = 0
        for seed in range(20):
            basis = random_matrix(seed, "random", 3, 3)
            if determinant(basis) == 0:
                continue
            reduced, u = lll_reduce(basis)
            with self.subTest(seed=seed):
                self.assertEqual(reduced_errors(reduced), [])
                self.assertEqual(abs(determinant(reduced)), abs(determinant(basis)))
                self.assertEqual(matmul(u, basis), reduced)
            checked += 1
        self.assertGreaterEqual(checked, 10)

    def test_lll_never_lengthens_the_longest_row(self):
        for label, basis in full_rank_bases():
            reduced, _ = lll_reduce(basis)
            with self.subTest(case=label):
                self.assertLessEqual(max_row_norm_sq(reduced), max_row_norm_sq(basis))

    def test_row_hnf_and_lll_agree_on_the_lattice_determinant(self):
        # For a square full-rank basis, both the LLL output and the HNF have
        # the same absolute determinant as the input: the lattice is unchanged.
        for seed in range(4):
            basis = random_matrix(20 + seed, "unimodular", 3, 3)
            reduced, _ = lll_reduce(basis)
            h, _, rank = row_hnf(basis)
            with self.subTest(seed=seed):
                self.assertEqual(rank, 3)
                self.assertEqual(abs(determinant(reduced)), 1)
                self.assertEqual(abs(determinant(h)), 1)


class IntegerProperties(unittest.TestCase):
    def test_seeded_systems_satisfy_their_certificate(self):
        for label, matrix, rhs in seeded_systems():
            rows = len(matrix)
            cols = len(matrix[0])
            solution = solve_integer(matrix, rhs)
            with self.subTest(case=label):
                self.assertEqual(verify(cert_solve(matrix, rhs, solution)), [])
                if solution.consistent:
                    self.assertEqual(matvec(matrix, solution.particular), rhs)
                    self.assertEqual(len(solution.kernel), cols - row_hnf(matrix)[2])
                    for vector in solution.kernel:
                        self.assertEqual(matvec(matrix, vector), [0] * rows)
                else:
                    witness = solution.witness
                    product = [
                        sum(witness[i] * matrix[i][j] for i in range(rows))
                        for j in range(cols)
                    ]
                    value = dot(witness, rhs)
                    modulus = solution.modulus
                    if modulus == 0:
                        self.assertEqual(product, [0] * cols)
                        self.assertNotEqual(value, 0)
                    else:
                        self.assertGreaterEqual(modulus, 2)
                        self.assertTrue(all(entry % modulus == 0 for entry in product))
                        self.assertNotEqual(value % modulus, 0)

    def test_constructed_solutions_reconstruct_through_the_kernel(self):
        for label, matrix, _ in seeded_systems():
            rows = len(matrix)
            cols = len(matrix[0])
            x = random_matrix(1300 + len(label), "random", 1, cols)[0]
            rhs = matvec(matrix, x)
            solution = solve_integer(matrix, rhs)
            with self.subTest(case=label):
                self.assertTrue(solution.consistent)
                self.assertEqual(matvec(matrix, solution.particular), rhs)
                difference = [
                    x[i] - solution.particular[i] for i in range(cols)
                ]
                coefficients = [
                    dot(w, difference) for w in solution.dual
                ]
                rebuilt = [
                    sum(
                        coefficient * vector[j]
                        for coefficient, vector in zip(coefficients, solution.kernel)
                    )
                    for j in range(cols)
                ]
                self.assertEqual(rebuilt, difference)
                self.assertEqual(
                    matvec(matrix, solution.particular), matvec(matrix, x)
                )

    def test_zero_rhs_agrees_with_kernel_basis(self):
        for label, matrix, _ in seeded_systems():
            rows = len(matrix)
            cols = len(matrix[0])
            solution = solve_integer(matrix, [0] * rows)
            basis, dual, rank = kernel_basis(matrix)
            with self.subTest(case=label):
                self.assertTrue(solution.consistent)
                self.assertEqual(solution.particular, [0] * cols)
                self.assertEqual(solution.kernel, basis)
                self.assertEqual(solution.dual, dual)
                self.assertEqual(rank + len(basis), cols)
                self.assertEqual(verify(cert_kernel(matrix, basis, dual)), [])

    def test_kernel_basis_rows_are_independent(self):
        for label, matrix, _ in seeded_systems():
            basis, _, rank = kernel_basis(matrix)
            cols = len(matrix[0])
            with self.subTest(case=label):
                if not basis:
                    self.assertEqual(rank, cols)
                    continue
                _, _, basis_rank = row_hnf(basis)
                self.assertEqual(basis_rank, len(basis))
                self.assertEqual(basis_rank, cols - rank)

    def test_modular_witness_modulus_is_an_invariant_factor(self):
        found = 0
        for seed in range(15):
            matrix = random_matrix(2000 + seed, "random", 3, 3)
            rhs = random_matrix(3000 + seed, "random", 1, 3)[0]
            solution = solve_integer(matrix, rhs)
            if solution.consistent or solution.modulus == 0:
                continue
            d, _, _, rank = smith_normal_form(matrix)
            factors = [d[i][i] for i in range(rank)]
            with self.subTest(seed=seed):
                self.assertIn(solution.modulus, factors)
                self.assertGreater(solution.modulus, 1)
            found += 1
        self.assertGreaterEqual(found, 5)

    def test_exact_witness_is_in_the_left_kernel(self):
        cases = [
            ([[2, 4], [1, 2]], [1, 0]),
            ([[2, 4, 4], [-6, 6, 12], [1, 2, 2]], [1, 0, 0]),
            ([[0, 0], [0, 0]], [0, 1]),
            ([[1], [1]], [1, 2]),
        ]
        for matrix, rhs in cases:
            solution = solve_integer(matrix, rhs)
            with self.subTest(matrix=matrix, rhs=rhs):
                self.assertFalse(solution.consistent)
                self.assertEqual(solution.modulus, 0)
                self.assertEqual(matvec(transpose(matrix), solution.witness), [0] * len(matrix[0]))
                self.assertNotEqual(dot(solution.witness, rhs), 0)

    def test_determinant_certificates_on_seeded_matrices(self):
        for seed in range(10):
            for size in (1, 2, 3, 4):
                matrix = random_matrix(seed, "random", size, size)
                det = determinant(matrix)
                with self.subTest(seed=seed, size=size):
                    self.assertEqual(verify(cert_det(matrix, det)), [])
                    self.assertEqual(determinant(transpose(matrix)), det)
                    d, _, _, rank = smith_normal_form(matrix)
                    product = 1
                    for i in range(rank):
                        product *= d[i][i]
                    if det == 0:
                        self.assertEqual(product, 0)
                    else:
                        self.assertEqual(product, abs(det))

    def test_determinant_of_unimodular_products(self):
        for seed in range(4):
            a = random_matrix(seed, "unimodular", 3, 3)
            b = random_matrix(40 + seed, "unimodular", 3, 3)
            with self.subTest(seed=seed):
                self.assertIn(determinant(matmul(a, b)), (1, -1))
                self.assertEqual(determinant(matmul(a, b)), determinant(a) * determinant(b))


if __name__ == "__main__":
    unittest.main()
