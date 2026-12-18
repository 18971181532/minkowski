import unittest

from minkowski.hnf import row_hnf
from minkowski.matrix import (
    determinant,
    identity,
    inverse_unimodular,
    matmul,
    vector_text,
)
from minkowski.oracle import verify
from minkowski.report import cert_hnf
from minkowski.synth import random_matrix
from tests.support import hnf_errors, is_unimodular, reduced_errors

CLASSIC = [[2, 4, 4], [-6, 6, 12], [10, -4, -16]]


class ExactExamplesTests(unittest.TestCase):
    def test_classic_matrix(self):
        h, u, rank = row_hnf(CLASSIC)
        self.assertEqual(h, [[2, 4, 4], [0, 6, 0], [0, 0, 12]])
        self.assertEqual(rank, 3)
        self.assertEqual(determinant(u), -1)

    def test_classic_transform_identity(self):
        h, u, _ = row_hnf(CLASSIC)
        self.assertEqual(matmul(u, CLASSIC), h)
        self.assertEqual(matmul(inverse_unimodular(u), h), CLASSIC)

    def test_zero_matrix(self):
        h, u, rank = row_hnf([[0, 0, 0], [0, 0, 0]])
        self.assertEqual(h, [[0, 0, 0], [0, 0, 0]])
        self.assertEqual(u, identity(2))
        self.assertEqual(rank, 0)

    def test_zero_rectangular(self):
        h, u, rank = row_hnf([[0, 0, 0, 0]])
        self.assertEqual(h, [[0, 0, 0, 0]])
        self.assertEqual(u, [[1]])
        self.assertEqual(rank, 0)

    def test_single_row_unchanged(self):
        h, u, rank = row_hnf([[4, 6, 8]])
        self.assertEqual(h, [[4, 6, 8]])
        self.assertEqual(u, [[1]])
        self.assertEqual(rank, 1)

    def test_single_column_gcd(self):
        h, u, rank = row_hnf([[4], [6]])
        self.assertEqual(h, [[2], [0]])
        self.assertEqual(rank, 1)
        self.assertEqual(matmul(u, [[4], [6]]), h)
        self.assertTrue(is_unimodular(u))

    def test_single_column_gcd_of_three(self):
        h, u, rank = row_hnf([[6], [10], [15]])
        self.assertEqual(h, [[1], [0], [0]])
        self.assertEqual(rank, 1)
        self.assertEqual(matmul(u, [[6], [10], [15]]), h)

    def test_reduction_above_pivot(self):
        h, u, rank = row_hnf([[2, 0], [1, 3]])
        self.assertEqual(h, [[1, 3], [0, 6]])
        self.assertEqual(rank, 2)
        self.assertEqual(matmul(u, [[2, 0], [1, 3]]), h)

    def test_negative_pivot_flipped(self):
        h, u, rank = row_hnf([[-2, 0], [0, 3]])
        self.assertEqual(h, [[2, 0], [0, 3]])
        self.assertEqual(u, [[-1, 0], [0, 1]])
        self.assertEqual(rank, 2)

    def test_zero_leading_column(self):
        h, u, rank = row_hnf([[0, 1], [0, 0]])
        self.assertEqual(h, [[0, 1], [0, 0]])
        self.assertEqual(rank, 1)
        self.assertEqual(hnf_errors(h), [])

    def test_diagonal_is_already_hnf(self):
        matrix = [[12, 0], [0, 18]]
        h, u, rank = row_hnf(matrix)
        self.assertEqual(h, matrix)
        self.assertEqual(u, identity(2))
        self.assertEqual(rank, 2)

    def test_rank_deficient_rows(self):
        h, u, rank = row_hnf([[2, 4, 6], [1, 2, 3]])
        self.assertEqual(h, [[1, 2, 3], [0, 0, 0]])
        self.assertEqual(rank, 1)
        self.assertEqual(matmul(u, [[2, 4, 6], [1, 2, 3]]), h)

    def test_identity_matrix(self):
        h, u, rank = row_hnf(identity(4))
        self.assertEqual(h, identity(4))
        self.assertEqual(u, identity(4))
        self.assertEqual(rank, 4)

    def test_singular_example(self):
        matrix = [[2, 4, 4, 0], [-6, 6, 12, 0], [1, 2, 2, 0]]
        h, u, rank = row_hnf(matrix)
        self.assertEqual(rank, 2)
        self.assertEqual(hnf_errors(h), [])
        self.assertEqual(matmul(u, matrix), h)
        self.assertTrue(is_unimodular(u))
        self.assertEqual(h[2], [0, 0, 0, 0])

    def test_large_entries(self):
        matrix = [[1000000, 1000001, 3], [1000001, 1000002, 7], [5, 9, 11]]
        h, u, rank = row_hnf(matrix)
        self.assertEqual(rank, 3)
        self.assertEqual(matmul(u, matrix), h)
        self.assertTrue(is_unimodular(u))
        self.assertEqual(hnf_errors(h), [])

    def test_does_not_modify_input(self):
        original = [row[:] for row in CLASSIC]
        row_hnf(CLASSIC)
        self.assertEqual(CLASSIC, original)

    def test_deterministic(self):
        self.assertEqual(row_hnf(CLASSIC), row_hnf(CLASSIC))


class PropertyTests(unittest.TestCase):
    def test_classic_certificate(self):
        h, u, _ = row_hnf(CLASSIC)
        self.assertEqual(verify(cert_hnf(CLASSIC, h, u)), [])

    def test_certificate_verifies_on_samples(self):
        samples = [
            CLASSIC,
            [[0, 0], [0, 0]],
            [[4, 6, 8]],
            [[4], [6]],
            [[2, 0], [1, 3]],
            [[0, 1, 2], [0, 0, 1]],
            [[1, 2, 3, 4], [2, 4, 6, 8], [0, 1, 0, 1]],
            [[-3, 0, 1], [0, 0, 0], [2, 2, 2]],
        ]
        for matrix in samples:
            with self.subTest(matrix=matrix):
                h, u, _ = row_hnf(matrix)
                self.assertEqual(hnf_errors(h), [])
                self.assertEqual(verify(cert_hnf(matrix, h, u)), [])

    def test_idempotent_on_classic(self):
        h, _, rank = row_hnf(CLASSIC)
        h2, u2, rank2 = row_hnf(h)
        self.assertEqual(h2, h)
        self.assertEqual(u2, identity(3))
        self.assertEqual(rank2, rank)

    def test_seeded_matrices(self):
        for seed in range(20):
            rows = 1 + seed % 4
            cols = 1 + (seed * 3) % 4
            matrix = random_matrix(500 + seed, "random", rows, cols)
            with self.subTest(seed=seed):
                h, u, rank = row_hnf(matrix)
                self.assertEqual(matmul(u, matrix), h)
                self.assertTrue(is_unimodular(u))
                self.assertEqual(hnf_errors(h), [])
                self.assertEqual(rank, sum(1 for row in h if any(row)))
                nonzero = [any(row) for row in h]
                self.assertEqual(nonzero, sorted(nonzero, reverse=True))
                h2, u2, rank2 = row_hnf(h)
                self.assertEqual(h2, h)
                self.assertEqual(u2, identity(rows))
                self.assertEqual(rank2, rank)
                self.assertEqual(verify(cert_hnf(matrix, h, u)), [])

    def test_invariant_under_unimodular_row_operations(self):
        for seed in range(6):
            n = 2 + seed % 3
            matrix = random_matrix(700 + seed, "random", n, n)
            change = random_matrix(800 + seed, "unimodular", n, n)
            with self.subTest(seed=seed):
                h, _, rank = row_hnf(matrix)
                h_changed, _, rank_changed = row_hnf(matmul(change, matrix))
                self.assertEqual(h_changed, h)
                self.assertEqual(rank_changed, rank)

    def test_rank_matches_smith_rank(self):
        from minkowski.snf import smith_normal_form

        for seed in range(10):
            matrix = random_matrix(900 + seed, "random", 2 + seed % 3, 2 + (seed + 1) % 3)
            h, _, rank = row_hnf(matrix)
            _, _, _, snf_rank = smith_normal_form(matrix)
            with self.subTest(seed=seed):
                self.assertEqual(rank, snf_rank)
                self.assertEqual(rank, sum(1 for row in h if any(row)))

    def test_reduced_row_rational_reconstruction(self):
        # U A = H means A = U^{-1} H; the inverse of U is integral.
        h, u, _ = row_hnf(CLASSIC)
        inverse = inverse_unimodular(u)
        self.assertEqual(matmul(inverse, h), CLASSIC)
        self.assertEqual(determinant(u) * determinant(inverse), 1)


if __name__ == "__main__":
    unittest.main()
