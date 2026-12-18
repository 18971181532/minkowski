"""Tests for the deterministic generator: LCG, random, dependent, unimodular."""

from __future__ import annotations

import unittest

from minkowski.errors import InputError
from minkowski.hnf import row_hnf
from minkowski.matrix import determinant
from minkowski.snf import smith_normal_form
from minkowski.synth import KINDS, Lcg, random_matrix

MASK = (1 << 64) - 1


class LcgTests(unittest.TestCase):
    def test_same_seed_same_sequence(self):
        first = Lcg(7)
        second = Lcg(7)
        self.assertEqual(
            [first.next() for _ in range(20)], [second.next() for _ in range(20)]
        )

    def test_known_prefix(self):
        rng = Lcg(1)
        self.assertEqual(
            [rng.next(), rng.next(), rng.next()],
            [9396908728118811419, 11960119808228829710, 7062582979898595269],
        )

    def test_known_seed_42_prefix(self):
        rng = Lcg(42)
        self.assertEqual(
            [rng.next() for _ in range(4)],
            [
                4159066171780167020,
                7615522811268512075,
                11628791489956661374,
                12546512532490043765,
            ],
        )

    def test_different_seeds_differ(self):
        self.assertNotEqual(Lcg(1).next(), Lcg(2).next())

    def test_states_stay_in_64_bits(self):
        rng = Lcg(123456789)
        for _ in range(200):
            value = rng.next()
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, MASK)

    def test_negative_seed_is_accepted(self):
        self.assertEqual(Lcg(-5).next(), Lcg(-5).next())
        self.assertNotEqual(Lcg(-5).next(), Lcg(5).next())

    def test_below_stays_in_range(self):
        rng = Lcg(99)
        for bound in (1, 2, 3, 7, 10, 1000):
            for _ in range(40):
                value = rng.below(bound)
                self.assertGreaterEqual(value, 0)
                self.assertLess(value, bound)

    def test_between_is_inclusive(self):
        rng = Lcg(3)
        for lo, hi in ((-5, 5), (3, 3), (0, 1), (-9, -1)):
            seen = set()
            for _ in range(100):
                value = rng.between(lo, hi)
                self.assertGreaterEqual(value, lo)
                self.assertLessEqual(value, hi)
                seen.add(value)
            if lo == hi:
                self.assertEqual(seen, {lo})
            else:
                self.assertGreater(len(seen), 1)

    def test_below_needs_a_positive_bound(self):
        rng = Lcg(1)
        for bad in (0, -1, -100):
            with self.assertRaises(ValueError) as ctx:
                rng.below(bad)
            self.assertEqual(str(ctx.exception), "below() needs a positive bound")

    def test_below_interleaves_with_next(self):
        first = Lcg(11)
        second = Lcg(11)
        self.assertEqual(first.next(), second.next())
        self.assertEqual(first.below(100), second.below(100))
        self.assertEqual(first.next(), second.next())


class RandomKind(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(KINDS, ("random", "dependent", "unimodular"))

    def test_default_shape_and_range(self):
        matrix = random_matrix(7)
        self.assertEqual(len(matrix), 3)
        self.assertTrue(all(len(row) == 4 for row in matrix))
        for row in matrix:
            for value in row:
                self.assertGreaterEqual(value, -9)
                self.assertLessEqual(value, 9)
        self.assertEqual(
            matrix,
            [[-1, -1, 3, -4], [6, 5, -2, 3], [0, 8, 3, 1]],
        )

    def test_seeded_square_literal(self):
        self.assertEqual(
            random_matrix(7, "random", 4, 4),
            [
                [-1, -1, 3, -4],
                [6, 5, -2, 3],
                [0, 8, 3, 1],
                [5, -7, 2, -2],
            ],
        )

    def test_is_deterministic(self):
        for seed in (0, 1, 2, 50):
            self.assertEqual(
                random_matrix(seed, "random", 3, 5),
                random_matrix(seed, "random", 3, 5),
            )

    def test_different_seeds_give_different_matrices(self):
        self.assertNotEqual(
            random_matrix(1, "random", 3, 4),
            random_matrix(2, "random", 3, 4),
        )

    def test_shapes_from_one_to_eight(self):
        for rows in (1, 2, 3, 5, 8):
            for cols in (1, 4, 8):
                matrix = random_matrix(rows * 31 + cols, "random", rows, cols)
                self.assertEqual(len(matrix), rows)
                self.assertTrue(all(len(row) == cols for row in matrix))
                for row in matrix:
                    for value in row:
                        self.assertTrue(-9 <= value <= 9)

    def test_prefix_consistency(self):
        wide = random_matrix(21, "random", 3, 4)
        narrow = random_matrix(21, "random", 2, 4)
        self.assertEqual(wide[:2], narrow)

    def test_unknown_kind(self):
        with self.assertRaises(InputError) as ctx:
            random_matrix(1, "weird", 2, 2)
        self.assertEqual(
            str(ctx.exception),
            "unknown kind 'weird'; expected one of random, dependent, unimodular",
        )

    def test_shape_bounds(self):
        for rows, cols, word in ((0, 3, "rows"), (9, 3, "rows"), (3, 0, "cols"), (3, 9, "cols")):
            with self.assertRaises(InputError) as ctx:
                random_matrix(1, "random", rows, cols)
            self.assertEqual(str(ctx.exception), f"{word} must be between 1 and 8")

    def test_shape_types(self):
        for bad in (True, 2.0, "3", None):
            with self.assertRaises(InputError) as ctx:
                random_matrix(1, "random", bad, 3)
            self.assertEqual(str(ctx.exception), "rows must be an integer")
            with self.assertRaises(InputError) as ctx:
                random_matrix(1, "random", 3, bad)
            self.assertEqual(str(ctx.exception), "cols must be an integer")


class DependentKind(unittest.TestCase):
    def test_square_matrices_are_singular(self):
        for rows in (2, 3, 4, 5):
            for seed in range(4):
                matrix = random_matrix(seed, "dependent", rows, rows)
                self.assertEqual(len(matrix), rows)
                self.assertEqual(determinant(matrix), 0)

    def test_rank_is_strictly_less_than_rows(self):
        for rows, cols in ((2, 2), (3, 5), (4, 3), (5, 2)):
            for seed in range(3):
                matrix = random_matrix(seed, "dependent", rows, cols)
                _, _, rank = row_hnf(matrix)
                self.assertLess(rank, rows)

    def test_last_row_is_the_combination(self):
        for seed in (0, 1, 2, 3, 4):
            matrix = random_matrix(seed, "dependent", 4, 3)
            head = matrix[:-1]
            last = matrix[-1]
            # The dependent row lies in the row lattice of the first rows.
            _, _, rank_all = row_hnf(matrix)
            _, _, rank_head = row_hnf(head)
            self.assertEqual(rank_all, rank_head)

    def test_first_rows_match_a_random_prefix(self):
        for seed in (5, 6, 7):
            matrix = random_matrix(seed, "dependent", 4, 3)
            self.assertEqual(matrix[:3], random_matrix(seed, "random", 3, 3))

    def test_smith_form_has_a_zero_factor(self):
        matrix = random_matrix(2, "dependent", 3, 3)
        d, _, _, rank = smith_normal_form(matrix)
        self.assertLess(rank, 3)
        self.assertEqual(d[2][2], 0)

    def test_needs_two_rows(self):
        with self.assertRaises(InputError) as ctx:
            random_matrix(1, "dependent", 1, 3)
        self.assertEqual(str(ctx.exception), "dependent needs at least 2 rows")

    def test_single_column_dependent(self):
        for seed in range(5):
            matrix = random_matrix(seed, "dependent", 4, 1)
            self.assertLess(row_hnf(matrix)[2], 4)

    def test_some_seed_forces_nonzero_weight(self):
        # When the drawn weights are all zero the builder must still make a
        # dependent row: weights[0] becomes 1, so row 1 equals row 0.
        forced = []
        for seed in range(60):
            matrix = random_matrix(seed, "dependent", 2, 2)
            if matrix[1] == matrix[0]:
                forced.append(seed)
        self.assertTrue(forced, "expected at least one seed with forced weights")


class UnimodularKind(unittest.TestCase):
    def test_small_sizes_have_determinant_plus_or_minus_one(self):
        for size in (1, 2, 3, 4, 5, 6):
            for seed in range(5):
                matrix = random_matrix(seed, "unimodular", size, size)
                self.assertEqual(len(matrix), size)
                self.assertTrue(all(len(row) == size for row in matrix))
                self.assertIn(determinant(matrix), (1, -1))

    def test_larger_square(self):
        matrix = random_matrix(4, "unimodular", 8, 8)
        self.assertEqual(len(matrix), 8)
        self.assertIn(determinant(matrix), (1, -1))

    def test_one_by_one_is_a_sign(self):
        for seed in range(10):
            matrix = random_matrix(seed, "unimodular", 1, 1)
            self.assertEqual(len(matrix), 1)
            self.assertEqual(len(matrix[0]), 1)
            self.assertIn(matrix[0][0], (1, -1))

    def test_seeded_literal(self):
        self.assertEqual(
            random_matrix(7, "unimodular", 3, 3),
            [[-1, 1, 1], [1, -4, 0], [-2, -2, 3]],
        )

    def test_is_deterministic(self):
        self.assertEqual(
            random_matrix(12, "unimodular", 4, 4),
            random_matrix(12, "unimodular", 4, 4),
        )

    def test_smith_form_is_identity(self):
        for size in (2, 3, 4):
            matrix = random_matrix(3, "unimodular", size, size)
            d, _, _, rank = smith_normal_form(matrix)
            self.assertEqual(rank, size)
            self.assertEqual(d, [[1 if i == j else 0 for j in range(size)] for i in range(size)])

    def test_row_hnf_is_identity(self):
        for size in (2, 3, 4):
            matrix = random_matrix(6, "unimodular", size, size)
            h, _, rank = row_hnf(matrix)
            self.assertEqual(rank, size)
            self.assertEqual(h, [[1 if i == j else 0 for j in range(size)] for i in range(size)])

    def test_must_be_square(self):
        with self.assertRaises(InputError) as ctx:
            random_matrix(1, "unimodular", 2, 3)
        self.assertEqual(
            str(ctx.exception),
            "unimodular matrices are square; rows must equal cols",
        )

    def test_not_identity_very_often(self):
        non_identity = 0
        for seed in range(10):
            matrix = random_matrix(seed, "unimodular", 4, 4)
            if matrix != [[1 if i == j else 0 for j in range(4)] for i in range(4)]:
                non_identity += 1
        self.assertGreaterEqual(non_identity, 8)


if __name__ == "__main__":
    unittest.main()
