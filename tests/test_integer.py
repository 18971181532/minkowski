import unittest

from minkowski.errors import InputError
from minkowski.hnf import row_hnf
from minkowski.integer import Solution, kernel_basis, solve_integer
from minkowski.matrix import dot, matvec
from minkowski.oracle import verify
from minkowski.report import cert_kernel, cert_solve
from minkowski.synth import random_matrix

SINGULAR3 = [[2, 4, 4], [-6, 6, 12], [1, 2, 2]]
SINGULAR34 = [[2, 4, 4, 0], [-6, 6, 12, 0], [1, 2, 2, 0]]


def assert_solution_identity(test_case, a, b, solution):
    if solution.consistent:
        test_case.assertEqual(matvec(a, solution.particular), b)
        for vector in solution.kernel:
            test_case.assertEqual(matvec(a, vector), [0] * len(a))
        test_case.assertEqual(len(solution.kernel), len(solution.dual))
        for i, dual in enumerate(solution.dual):
            for j, vector in enumerate(solution.kernel):
                test_case.assertEqual(dot(dual, vector), 1 if i == j else 0)
    else:
        witness = solution.witness
        product = [
            sum(witness[i] * a[i][j] for i in range(len(a)))
            for j in range(len(a[0]))
        ]
        value = dot(witness, b)
        if solution.modulus == 0:
            test_case.assertTrue(all(v == 0 for v in product))
            test_case.assertNotEqual(value, 0)
        else:
            test_case.assertGreater(solution.modulus, 1)
            test_case.assertTrue(all(v % solution.modulus == 0 for v in product))
            test_case.assertNotEqual(value % solution.modulus, 0)


class ConsistentTests(unittest.TestCase):
    def test_identity_system_unique(self):
        solution = solve_integer([[1, 0], [0, 1]], [3, -4])
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [3, -4])
        self.assertEqual(solution.kernel, [])
        self.assertEqual(solution.dual, [])
        self.assertIsNone(solution.witness)
        self.assertIsNone(solution.modulus)

    def test_singular_three_by_three(self):
        a = SINGULAR3
        b = [10, 0, 5]
        solution = solve_integer(a, b)
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [5, -5, 5])
        self.assertEqual(solution.kernel, [[-2, 4, -3]])
        self.assertEqual(solution.dual, [[0, 1, 1]])
        assert_solution_identity(self, a, b, solution)

    def test_singular_three_by_four(self):
        a = SINGULAR34
        b = [22, 42, 11]
        solution = solve_integer(a, b)
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [11, -18, 18, 0])
        self.assertEqual(
            solution.kernel, [[-2, 4, -3, 0], [0, 0, 0, 1]]
        )
        self.assertEqual(solution.dual, [[0, 1, 1, 0], [0, 0, 0, 1]])
        assert_solution_identity(self, a, b, solution)

    def test_zero_matrix_zero_rhs(self):
        solution = solve_integer([[0, 0], [0, 0]], [0, 0])
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [0, 0])
        self.assertEqual(solution.kernel, [[1, 0], [0, 1]])
        self.assertEqual(solution.dual, [[1, 0], [0, 1]])

    def test_zero_rhs_single_row(self):
        solution = solve_integer([[1, 2, 3]], [0])
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [0, 0, 0])
        self.assertEqual(solution.kernel, [[-2, 1, 0], [-3, 0, 1]])
        self.assertEqual(solution.dual, [[0, 1, 0], [0, 0, 1]])
        assert_solution_identity(self, [[1, 2, 3]], [0], solution)

    def test_single_row_nonzero_rhs(self):
        solution = solve_integer([[1, 2, 3]], [1])
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [1, 0, 0])
        assert_solution_identity(self, [[1, 2, 3]], [1], solution)

    def test_column_system_consistent(self):
        solution = solve_integer([[1], [1]], [2, 2])
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [2])
        self.assertEqual(solution.kernel, [])
        solution2 = solve_integer([[2], [4]], [2, 4])
        self.assertTrue(solution2.consistent)
        self.assertEqual(solution2.particular, [1])

    def test_negative_entries_system(self):
        a = [[-2, 0], [0, 3]]
        b = [4, -6]
        solution = solve_integer(a, b)
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [-2, -2])
        assert_solution_identity(self, a, b, solution)

    def test_single_variable_consistent(self):
        solution = solve_integer([[5]], [10])
        self.assertTrue(solution.consistent)
        self.assertEqual(solution.particular, [2])

    def test_input_not_modified(self):
        a = [row[:] for row in SINGULAR3]
        solution = solve_integer(SINGULAR3, [10, 0, 5])
        self.assertEqual(SINGULAR3, a)
        solution2 = solve_integer(SINGULAR3, [10, 0, 5])
        self.assertEqual(solution.kernel, solution2.kernel)
        self.assertEqual(solution.particular, solution2.particular)


class InconsistentTests(unittest.TestCase):
    def test_two_x_equals_one_modular_witness(self):
        solution = solve_integer([[2]], [1])
        self.assertFalse(solution.consistent)
        self.assertEqual(solution.witness, [1])
        self.assertEqual(solution.modulus, 2)
        self.assertIsNone(solution.particular)
        assert_solution_identity(self, [[2]], [1], solution)

    def test_one_by_two_modular_witness(self):
        solution = solve_integer([[2, 0]], [1])
        self.assertFalse(solution.consistent)
        self.assertEqual((solution.witness, solution.modulus), ([1], 2))
        assert_solution_identity(self, [[2, 0]], [1], solution)

    def test_diagonal_modular_witness(self):
        solution = solve_integer([[4, 0], [0, 6]], [2, 6])
        self.assertFalse(solution.consistent)
        self.assertEqual((solution.witness, solution.modulus), ([3, 2], 12))
        assert_solution_identity(self, [[4, 0], [0, 6]], [2, 6], solution)

    def test_single_variable_modular_witness(self):
        solution = solve_integer([[5]], [3])
        self.assertFalse(solution.consistent)
        self.assertEqual((solution.witness, solution.modulus), ([1], 5))
        assert_solution_identity(self, [[5]], [3], solution)

    def test_rational_witness_dependent_rows(self):
        solution = solve_integer([[2, 4], [1, 2]], [1, 0])
        self.assertFalse(solution.consistent)
        self.assertEqual((solution.witness, solution.modulus), ([1, -2], 0))
        assert_solution_identity(self, [[2, 4], [1, 2]], [1, 0], solution)

    def test_zero_matrix_nonzero_rhs(self):
        solution = solve_integer([[0, 0], [0, 0]], [0, 1])
        self.assertFalse(solution.consistent)
        self.assertEqual(solution.modulus, 0)
        self.assertEqual(solution.witness, [0, 1])
        assert_solution_identity(self, [[0, 0], [0, 0]], [0, 1], solution)

    def test_column_system_rational_witness(self):
        solution = solve_integer([[1], [1]], [1, 2])
        self.assertFalse(solution.consistent)
        self.assertEqual((solution.witness, solution.modulus), ([-1, 1], 0))
        assert_solution_identity(self, [[1], [1]], [1, 2], solution)

    def test_column_system_scaled_rational_witness(self):
        solution = solve_integer([[2], [4]], [1, 1])
        self.assertFalse(solution.consistent)
        self.assertEqual((solution.witness, solution.modulus), ([-2, 1], 0))
        assert_solution_identity(self, [[2], [4]], [1, 1], solution)

    def test_rhs_length_mismatch(self):
        with self.assertRaises(InputError) as caught:
            solve_integer([[1, 2], [3, 4]], [1])
        self.assertEqual(
            str(caught.exception),
            "right-hand side has 1 entries, matrix has 2 rows",
        )

    def test_solution_object_defaults(self):
        solution = Solution(True)
        self.assertTrue(solution.consistent)
        self.assertIsNone(solution.particular)
        self.assertIsNone(solution.kernel)
        self.assertIsNone(solution.dual)
        self.assertIsNone(solution.witness)
        self.assertIsNone(solution.modulus)


class KernelTests(unittest.TestCase):
    def test_identity_kernel_trivial(self):
        basis, dual, rank = kernel_basis([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual((basis, dual, rank), ([], [], 3))

    def test_zero_matrix_kernel_is_everything(self):
        basis, dual, rank = kernel_basis([[0, 0, 0], [0, 0, 0]])
        self.assertEqual(basis, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(dual, basis)
        self.assertEqual(rank, 0)

    def test_single_row_kernel(self):
        basis, dual, rank = kernel_basis([[1, 2, 3]])
        self.assertEqual(basis, [[-2, 1, 0], [-3, 0, 1]])
        self.assertEqual(dual, [[0, 1, 0], [0, 0, 1]])
        self.assertEqual(rank, 1)

    def test_coordinate_projection_kernel(self):
        basis, dual, rank = kernel_basis([[1, 0, 0], [0, 1, 0]])
        self.assertEqual((basis, dual, rank), ([[0, 0, 1]], [[0, 0, 1]], 2))

    def test_singular_three_by_four_kernel(self):
        basis, dual, rank = kernel_basis(SINGULAR34)
        self.assertEqual(basis, [[-2, 4, -3, 0], [0, 0, 0, 1]])
        self.assertEqual(dual, [[0, 1, 1, 0], [0, 0, 0, 1]])
        self.assertEqual(rank, 2)
        for vector in basis:
            self.assertEqual(matvec(SINGULAR34, vector), [0, 0, 0])
        for i, left in enumerate(dual):
            for j, vector in enumerate(basis):
                self.assertEqual(dot(left, vector), 1 if i == j else 0)


class PropertyTests(unittest.TestCase):
    def test_certificates_verify_on_cases(self):
        cases = [
            (SINGULAR3, [10, 0, 5]),
            (SINGULAR34, [22, 42, 11]),
            ([[2]], [1]),
            ([[2, 4], [1, 2]], [1, 0]),
            ([[0, 0], [0, 0]], [0, 1]),
            ([[1, 2, 3]], [1]),
            ([[4, 0], [0, 6]], [2, 6]),
        ]
        for matrix, rhs in cases:
            with self.subTest(matrix=matrix, rhs=rhs):
                solution = solve_integer(matrix, rhs)
                self.assertEqual(verify(cert_solve(matrix, rhs, solution)), [])

    def test_seeded_systems(self):
        from minkowski.synth import Lcg

        rng = Lcg(20261218)
        consistent = 0
        inconsistent = 0
        for seed in range(24):
            rows = 1 + rng.below(4)
            cols = 1 + rng.below(4)
            matrix = random_matrix(2100 + seed, "random", rows, cols)
            rhs = [rng.between(-9, 9) for _ in range(rows)]
            with self.subTest(seed=seed):
                solution = solve_integer(matrix, rhs)
                assert_solution_identity(self, matrix, rhs, solution)
                self.assertEqual(verify(cert_solve(matrix, rhs, solution)), [])
                rank = row_hnf(matrix)[2]
                if solution.consistent:
                    consistent += 1
                    self.assertEqual(len(solution.kernel), cols - rank)
                else:
                    inconsistent += 1
        self.assertGreater(consistent, 0)
        self.assertGreater(inconsistent, 0)

    def test_every_constructed_solution_is_complete(self):
        from minkowski.synth import Lcg

        rng = Lcg(77)
        for seed in range(10):
            rows = 1 + rng.below(4)
            cols = 2 + rng.below(3)
            matrix = random_matrix(2200 + seed, "random", rows, cols)
            target = [rng.between(-5, 5) for _ in range(cols)]
            rhs = matvec(matrix, target)
            with self.subTest(seed=seed):
                solution = solve_integer(matrix, rhs)
                self.assertTrue(solution.consistent)
                self.assertEqual(verify(cert_solve(matrix, rhs, solution)), [])
                difference = [
                    target[i] - solution.particular[i] for i in range(cols)
                ]
                coefficients = [dot(w, difference) for w in solution.dual]
                rebuilt = [0] * cols
                for coefficient, vector in zip(coefficients, solution.kernel):
                    rebuilt = [
                        a + coefficient * b for a, b in zip(rebuilt, vector)
                    ]
                self.assertEqual(rebuilt, difference)

    def test_constructed_solutions_shift_by_kernel(self):
        solution = solve_integer(SINGULAR34, [22, 42, 11])
        for shift in ([1, 0], [0, -2], [3, 5]):
            vector = solution.particular[:]
            for coefficient, basis_vector in zip(shift, solution.kernel):
                vector = [
                    a + coefficient * b
                    for a, b in zip(vector, basis_vector)
                ]
            self.assertEqual(matvec(SINGULAR34, vector), [22, 42, 11])

    def test_seeded_kernels(self):
        for seed in range(12):
            rows = 1 + seed % 4
            cols = 2 + (seed * 3) % 3
            matrix = random_matrix(2300 + seed, "random", rows, cols)
            with self.subTest(seed=seed):
                basis, dual, rank = kernel_basis(matrix)
                self.assertEqual(len(basis), cols - row_hnf(matrix)[2])
                self.assertEqual(len(dual), len(basis))
                self.assertEqual(rank, row_hnf(matrix)[2])
                for vector in basis:
                    self.assertEqual(matvec(matrix, vector), [0] * rows)
                for i, left in enumerate(dual):
                    for j, vector in enumerate(basis):
                        self.assertEqual(dot(left, vector), 1 if i == j else 0)
                self.assertEqual(verify(cert_kernel(matrix, basis, dual)), [])


if __name__ == "__main__":
    unittest.main()
