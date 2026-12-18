import unittest
from fractions import Fraction

from minkowski.errors import InputError
from minkowski.lll import (
    DELTA,
    gram_schmidt,
    lll_reduce,
    nearest_integer,
)
from minkowski.matrix import determinant, identity, matmul
from minkowski.oracle import verify
from minkowski.report import cert_lll
from minkowski.snf import smith_normal_form
from minkowski.synth import random_matrix
from tests.support import is_unimodular, reduced_errors


class HelperTests(unittest.TestCase):
    def test_nearest_integer_ties_round_up(self):
        cases = [
            (Fraction(1, 2), 1),
            (Fraction(-1, 2), 0),
            (Fraction(3, 2), 2),
            (Fraction(-3, 2), -1),
            (Fraction(5, 2), 3),
            (Fraction(-5, 2), -2),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(nearest_integer(value), expected)

    def test_nearest_integer_plain_values(self):
        self.assertEqual(nearest_integer(0), 0)
        self.assertEqual(nearest_integer(2), 2)
        self.assertEqual(nearest_integer(-3), -3)
        self.assertEqual(nearest_integer(Fraction(7, 5)), 1)
        self.assertEqual(nearest_integer(Fraction(-7, 5)), -1)

    def test_gram_schmidt_orthogonal_basis(self):
        mu, norms = gram_schmidt([[2, 0], [0, 3]])
        self.assertEqual(mu[0][0], 0)
        self.assertEqual(mu[1][0], 0)
        self.assertEqual(norms, [Fraction(4), Fraction(9)])

    def test_gram_schmidt_projection(self):
        mu, norms = gram_schmidt([[1, 0], [1, 1]])
        self.assertEqual(norms, [Fraction(1), Fraction(1)])
        self.assertEqual(mu[1][0], Fraction(1))

    def test_gram_schmidt_fraction_projection(self):
        mu, norms = gram_schmidt([[2, 0], [1, 1]])
        self.assertEqual(norms, [Fraction(4), Fraction(1)])
        self.assertEqual(mu[1][0], Fraction(1, 2))

    def test_gram_schmidt_dependent_rows(self):
        with self.assertRaises(InputError) as caught:
            gram_schmidt([[1, 2], [2, 4]])
        self.assertIn("linearly dependent", str(caught.exception))

    def test_gram_schmidt_zero_row(self):
        with self.assertRaises(InputError):
            gram_schmidt([[0, 0], [1, 0]])


class ExactExamplesTests(unittest.TestCase):
    def test_identity_is_already_reduced(self):
        for n in range(1, 5):
            with self.subTest(n=n):
                reduced, u = lll_reduce(identity(n))
                self.assertEqual(reduced, identity(n))
                self.assertEqual(u, identity(n))

    def test_single_vector_unchanged(self):
        self.assertEqual(lll_reduce([[3, 4]]), ([[3, 4]], [[1]]))

    def test_lovasz_swap_occurs(self):
        reduced, u = lll_reduce([[2, 0], [0, 1]])
        self.assertEqual(reduced, [[0, 1], [2, 0]])
        self.assertEqual(u, [[0, 1], [1, 0]])
        self.assertEqual(matmul(u, [[2, 0], [0, 1]]), reduced)

    def test_no_swap_when_condition_holds(self):
        reduced, u = lll_reduce([[1, 0], [0, 2]])
        self.assertEqual(reduced, [[1, 0], [0, 2]])
        self.assertEqual(u, identity(2))

    def test_three_dim_known_reduction(self):
        basis = [[1, 1, 1], [1, 2, 3], [1, 4, 9]]
        reduced, u = lll_reduce(basis)
        self.assertEqual(reduced, [[0, -1, 0], [-1, 0, 1], [1, 0, 1]])
        self.assertEqual(matmul(u, basis), reduced)
        self.assertEqual(abs(determinant(u)), 1)
        _, norms = gram_schmidt(reduced)
        self.assertEqual(norms, [Fraction(1), Fraction(2), Fraction(2)])
        self.assertEqual(reduced_errors(reduced), [])

    def test_two_dim_known_reduction(self):
        basis = [[201, 37], [120, 22]]
        reduced, u = lll_reduce(basis)
        self.assertEqual(reduced, [[-3, -1], [3, -5]])
        self.assertEqual(matmul(u, basis), reduced)
        _, norms = gram_schmidt(reduced)
        self.assertEqual(norms, [Fraction(10), Fraction(162, 5)])

    def test_scrambled_unimodular_basis_recovers_units(self):
        basis = [[-1, -1, 2, -1], [0, 0, -2, -1], [2, 0, -5, 0], [-1, 0, 3, 0]]
        reduced, u = lll_reduce(basis)
        self.assertTrue(all(sum(x * x for x in row) == 1 for row in reduced))
        self.assertEqual(matmul(u, basis), reduced)
        self.assertEqual(abs(determinant(u)), 1)
        self.assertEqual(verify(cert_lll(basis, reduced, u)), [])

    def test_rectangular_basis(self):
        basis = [[1, 1, 1], [1, 1, 2]]
        reduced, u = lll_reduce(basis)
        self.assertEqual(matmul(u, basis), reduced)
        self.assertEqual(reduced_errors(reduced), [])
        self.assertEqual(len(reduced), 2)
        self.assertEqual(len(reduced[0]), 3)

    def test_delta_one_accepted(self):
        reduced, u = lll_reduce([[2, 0], [0, 1]], delta=Fraction(1))
        self.assertEqual(reduced_errors(reduced, Fraction(1)), [])
        self.assertEqual(matmul(u, [[2, 0], [0, 1]]), reduced)

    def test_input_not_modified(self):
        basis = [[1, 1, 1], [1, 2, 3], [1, 4, 9]]
        original = [row[:] for row in basis]
        lll_reduce(basis)
        self.assertEqual(basis, original)

    def test_deterministic(self):
        basis = [[201, 37], [120, 22]]
        self.assertEqual(lll_reduce(basis), lll_reduce(basis))


class ErrorTests(unittest.TestCase):
    def test_dependent_rows_rejected(self):
        with self.assertRaises(InputError) as caught:
            lll_reduce([[1, 2], [2, 4]])
        self.assertIn("linearly dependent", str(caught.exception))

    def test_more_rows_than_columns(self):
        with self.assertRaises(InputError) as caught:
            lll_reduce([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
        self.assertIn("LLL needs rows <= columns", str(caught.exception))

    def test_bad_delta(self):
        for delta in (0, -1, Fraction(3, 2), 2):
            with self.subTest(delta=delta):
                with self.assertRaises(InputError) as caught:
                    lll_reduce([[1, 0], [0, 1]], delta=delta)
                self.assertIn("delta must satisfy", str(caught.exception))

    def test_dependent_three_vectors(self):
        with self.assertRaises(InputError):
            lll_reduce([[1, 0, 0], [0, 1, 0], [1, 1, 0]])


class PropertyTests(unittest.TestCase):
    def test_certificate_on_known_example(self):
        basis = [[1, 1, 1], [1, 2, 3], [1, 4, 9]]
        reduced, u = lll_reduce(basis)
        self.assertEqual(verify(cert_lll(basis, reduced, u)), [])

    def test_seeded_lattices(self):
        for seed in range(10):
            n = 2 + seed % 3
            m = n + seed % 2
            left = random_matrix(1600 + seed, "unimodular", n, n)
            square = random_matrix(1700 + seed, "unimodular", n, n)
            if m > n:
                extra = random_matrix(1750 + seed, "random", n, m - n)
                core = [row + extra[i] for i, row in enumerate(square)]
            else:
                core = square
            basis = matmul(left, core)
            with self.subTest(seed=seed):
                reduced, u = lll_reduce(basis)
                self.assertEqual(matmul(u, basis), reduced)
                self.assertTrue(is_unimodular(u))
                self.assertEqual(reduced_errors(reduced), [])
                self.assertEqual(verify(cert_lll(basis, reduced, u)), [])
                if n == m:
                    self.assertEqual(abs(determinant(reduced)), abs(determinant(basis)))

    def test_unimodular_scrambles_reduce_to_bounded_norms(self):
        for seed in range(8):
            n = 2 + seed % 3
            basis = random_matrix(1800 + seed, "unimodular", n, n)
            with self.subTest(seed=seed):
                reduced, u = lll_reduce(basis)
                self.assertEqual(reduced_errors(reduced), [])
                self.assertTrue(is_unimodular(u))
                self.assertEqual(verify(cert_lll(basis, reduced, u)), [])

    def test_determinant_abs_preserved_on_square(self):
        for seed in range(6):
            basis = random_matrix(1900 + seed, "unimodular", 3, 3)
            scaled = [
                [3 * value if j == i else value for j, value in enumerate(row)]
                for i, row in enumerate(basis)
            ]
            reduced, u = lll_reduce(scaled)
            with self.subTest(seed=seed):
                self.assertEqual(abs(determinant(reduced)), abs(determinant(scaled)))
                self.assertEqual(abs(determinant(u)), 1)

    def test_size_reduction_removes_large_multiples(self):
        basis = [[1, 0, 0], [0, 1, 0], [100, 100, 100]]
        reduced, u = lll_reduce(basis)
        self.assertEqual(reduced, [[1, 0, 0], [0, 1, 0], [0, 0, 100]])
        self.assertEqual(matmul(u, basis), reduced)
        longest_in = max(sum(x * x for x in row) for row in basis)
        longest_out = max(sum(x * x for x in row) for row in reduced)
        self.assertEqual((longest_in, longest_out), (30000, 10000))
        self.assertEqual(reduced_errors(reduced), [])

    def test_default_delta_constant(self):
        self.assertEqual(DELTA, Fraction(3, 4))


if __name__ == "__main__":
    unittest.main()
