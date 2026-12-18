import unittest
from math import gcd
from functools import reduce

from minkowski.matrix import determinant, identity, matmul
from minkowski.oracle import verify
from minkowski.report import cert_snf
from minkowski.snf import smith_normal_form
from minkowski.synth import random_matrix
from tests.support import is_unimodular

CLASSIC = [[2, 4, 4], [-6, 6, 12], [10, -4, -16]]


def diagonal_entries(d):
    return [d[i][i] for i in range(min(len(d), len(d[0]))) if d[i][i] != 0]


class ExactExamplesTests(unittest.TestCase):
    def test_classic_smith_form(self):
        d, u, v, rank = smith_normal_form(CLASSIC)
        self.assertEqual(d, [[2, 0, 0], [0, 6, 0], [0, 0, 12]])
        self.assertEqual(rank, 3)

    def test_classic_transforms(self):
        d, u, v, _ = smith_normal_form(CLASSIC)
        self.assertEqual(matmul(matmul(u, CLASSIC), v), d)
        self.assertEqual(abs(determinant(u)), 1)
        self.assertEqual(abs(determinant(v)), 1)
        self.assertEqual(determinant(u) * determinant(v), -1)

    def test_diagonal_four_and_six(self):
        d, _, _, rank = smith_normal_form([[4, 0], [0, 6]])
        self.assertEqual(d, [[2, 0], [0, 12]])
        self.assertEqual(rank, 2)

    def test_diagonal_two_and_three(self):
        d, _, _, rank = smith_normal_form([[2, 0], [0, 3]])
        self.assertEqual(d, [[1, 0], [0, 6]])
        self.assertEqual(rank, 2)

    def test_fibonacci_matrix(self):
        d, _, _, rank = smith_normal_form([[1, 2], [3, 4]])
        self.assertEqual(d, [[1, 0], [0, 2]])
        self.assertEqual(rank, 2)

    def test_zero_matrix(self):
        d, u, v, rank = smith_normal_form([[0, 0], [0, 0]])
        self.assertEqual(d, [[0, 0], [0, 0]])
        self.assertEqual(u, identity(2))
        self.assertEqual(v, identity(2))
        self.assertEqual(rank, 0)

    def test_zero_single_row(self):
        d, u, v, rank = smith_normal_form([[0, 0, 0]])
        self.assertEqual(d, [[0, 0, 0]])
        self.assertEqual(u, [[1]])
        self.assertEqual(v, identity(3))
        self.assertEqual(rank, 0)

    def test_off_diagonal_entry_moves_to_pivot(self):
        d, u, v, rank = smith_normal_form([[0, 2], [0, 0]])
        self.assertEqual(d, [[2, 0], [0, 0]])
        self.assertEqual(rank, 1)
        self.assertEqual(matmul(matmul(u, [[0, 2], [0, 0]]), v), d)

    def test_negative_diagonal(self):
        d, _, _, rank = smith_normal_form([[-2, 0], [0, -3]])
        self.assertEqual(d, [[1, 0], [0, 6]])
        self.assertEqual(rank, 2)

    def test_three_invariant_factors(self):
        matrix = [[6, 0, 0], [0, 10, 0], [0, 0, 15]]
        d, _, _, rank = smith_normal_form(matrix)
        self.assertEqual(d, [[1, 0, 0], [0, 30, 0], [0, 0, 30]])
        self.assertEqual(rank, 3)
        self.assertEqual(determinant(matrix), 900)

    def test_single_row(self):
        d, _, _, rank = smith_normal_form([[0, 0, 1]])
        self.assertEqual(d, [[1, 0, 0]])
        self.assertEqual(rank, 1)

    def test_single_column(self):
        d, _, _, rank = smith_normal_form([[2], [4], [6]])
        self.assertEqual(d, [[2], [0], [0]])
        self.assertEqual(rank, 1)

    def test_rank_one_matrix_of_ones(self):
        d, _, _, rank = smith_normal_form([[1, 1], [1, 1]])
        self.assertEqual(d, [[1, 0], [0, 0]])
        self.assertEqual(rank, 1)

    def test_rank_deficient_rectangular(self):
        matrix = [[2, 0, 0], [0, 0, 0]]
        d, u, v, rank = smith_normal_form(matrix)
        self.assertEqual(d, matrix)
        self.assertEqual(rank, 1)
        self.assertEqual(u, identity(2))
        self.assertEqual(v, identity(3))

    def test_single_negative_entry(self):
        d, u, v, rank = smith_normal_form([[-5]])
        self.assertEqual(d, [[5]])
        self.assertEqual(rank, 1)
        self.assertEqual(matmul(matmul(u, [[-5]]), v), d)
        self.assertEqual(abs(determinant(u)), 1)

    def test_large_entries(self):
        big = 10 ** 9
        matrix = [[big, big + 1], [big + 1, big + 3]]
        d, _, _, rank = smith_normal_form(matrix)
        self.assertEqual(rank, 2)
        self.assertEqual(d[0][0], 1)
        self.assertEqual(d[0][0] * d[1][1], abs(determinant(matrix)))

    def test_does_not_modify_input(self):
        original = [row[:] for row in CLASSIC]
        smith_normal_form(CLASSIC)
        self.assertEqual(CLASSIC, original)

    def test_deterministic(self):
        self.assertEqual(smith_normal_form(CLASSIC), smith_normal_form(CLASSIC))


class PropertyTests(unittest.TestCase):
    def test_fixed_point(self):
        d, _, _, _ = smith_normal_form(CLASSIC)
        d2, u2, v2, rank2 = smith_normal_form(d)
        self.assertEqual(d2, d)
        self.assertEqual(u2, identity(3))
        self.assertEqual(v2, identity(3))
        self.assertEqual(rank2, 3)

    def test_certificates_verify_on_samples(self):
        samples = [
            CLASSIC,
            [[0, 0], [0, 0]],
            [[4, 0], [0, 6]],
            [[2, 0], [0, 3]],
            [[6, 0, 0], [0, 10, 0], [0, 0, 15]],
            [[0, 2], [0, 0]],
            [[2], [4], [6]],
            [[-5]],
            [[1, 2, 3], [4, 5, 6]],
        ]
        for matrix in samples:
            with self.subTest(matrix=matrix):
                d, u, v, _ = smith_normal_form(matrix)
                self.assertEqual(verify(cert_snf(matrix, d, u, v)), [])

    def test_seeded_matrices(self):
        for seed in range(20):
            rows = 1 + seed % 4
            cols = 1 + (seed * 3) % 4
            matrix = random_matrix(1100 + seed, "random", rows, cols)
            with self.subTest(seed=seed):
                d, u, v, rank = smith_normal_form(matrix)
                self.assertEqual(matmul(matmul(u, matrix), v), d)
                self.assertTrue(is_unimodular(u))
                self.assertTrue(is_unimodular(v))
                size = min(rows, cols)
                for i in range(rows):
                    for j in range(cols):
                        if i != j:
                            self.assertEqual(d[i][j], 0)
                self.assertEqual(rank, sum(1 for k in range(size) if d[k][k] != 0))
                self.assertTrue(all(d[k][k] > 0 for k in range(rank)))
                self.assertTrue(all(d[k][k] == 0 for k in range(rank, size)))
                for k in range(rank - 1):
                    self.assertEqual(d[k + 1][k + 1] % d[k][k], 0)
                self.assertEqual(verify(cert_snf(matrix, d, u, v)), [])
                if rows == cols and determinant(matrix) != 0:
                    product = 1
                    for k in range(rank):
                        product *= d[k][k]
                    self.assertEqual(product, abs(determinant(matrix)))

    def test_invariant_under_unimodular_operations(self):
        for seed in range(6):
            n = 2 + seed % 3
            matrix = random_matrix(1200 + seed, "random", n, n)
            left = random_matrix(1300 + seed, "unimodular", n, n)
            right = random_matrix(1400 + seed, "unimodular", n, n)
            with self.subTest(seed=seed):
                d, _, _, _ = smith_normal_form(matrix)
                changed, _, _, rank = smith_normal_form(
                    matmul(matmul(left, matrix), right)
                )
                self.assertEqual(changed, d)
                self.assertEqual(rank, sum(1 for k in range(n) if d[k][k] != 0))

    def test_first_invariant_factor_is_gcd_of_entries(self):
        for seed in range(10):
            matrix = random_matrix(1500 + seed, "random", 2 + seed % 3, 2 + (seed + 1) % 3)
            values = [value for row in matrix for value in row]
            nonzero = [abs(value) for value in values if value != 0]
            with self.subTest(seed=seed):
                d, _, _, rank = smith_normal_form(matrix)
                if not nonzero:
                    self.assertEqual(rank, 0)
                else:
                    expected = reduce(gcd, nonzero)
                    self.assertEqual(d[0][0], expected)

    def test_diagonal_entries_are_sorted_and_dividing(self):
        matrix = [[0, 0, 0], [0, 0, 0]]
        d, _, _, rank = smith_normal_form(matrix)
        self.assertEqual(diagonal_entries(d), [])
        self.assertEqual(rank, 0)


if __name__ == "__main__":
    unittest.main()
