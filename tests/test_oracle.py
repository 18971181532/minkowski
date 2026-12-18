"""Tests for the independent oracle: valid certificates, tampered claims, malformed input."""

from __future__ import annotations

import os
import unittest
from copy import deepcopy

import minkowski.oracle as oracle
from minkowski.errors import InputError
from minkowski.oracle import supported_claims, verify

from tests.support import assert_cert_ok, assert_problem

A = [[2, 4, 4], [-6, 6, 12], [10, -4, -16]]

CERT_HNF = {
    "claim": "hnf",
    "a": A,
    "hnf": [[2, 4, 4], [0, 6, 0], [0, 0, 12]],
    "u": [[1, 0, 0], [-1, 3, 2], [3, -4, -3]],
}
CERT_SNF = {
    "claim": "snf",
    "a": A,
    "d": [[2, 0, 0], [0, 6, 0], [0, 0, 12]],
    "u": [[1, 0, 0], [2, -1, -1], [3, -4, -3]],
    "v": [[1, -2, 2], [0, 1, -2], [0, 0, 1]],
}
CERT_LLL = {
    "claim": "lll",
    "basis": [[1, 1, 1], [1, 2, 3], [1, 4, 9]],
    "reduced": [[0, -1, 0], [-1, 0, 1], [1, 0, 1]],
    "u": [[3, -4, 1], [-2, 1, 0], [4, -4, 1]],
}
SINGULAR = [[2, 4, 4, 0], [-6, 6, 12, 0], [1, 2, 2, 0]]
CERT_KERNEL = {
    "claim": "kernel",
    "a": SINGULAR,
    "basis": [[-2, 4, -3, 0], [0, 0, 0, 1]],
    "dual": [[0, 1, 1, 0], [0, 0, 0, 1]],
}
CERT_SOLVE_OK = {
    "claim": "solve",
    "a": SINGULAR,
    "b": [22, 42, 11],
    "consistent": True,
    "particular": [11, -18, 18, 0],
    "kernel": [[-2, 4, -3, 0], [0, 0, 0, 1]],
    "dual": [[0, 1, 1, 0], [0, 0, 0, 1]],
}
CERT_SOLVE_EXACT = {
    "claim": "solve",
    "a": [[2, 4], [1, 2]],
    "b": [1, 0],
    "consistent": False,
    "witness": [1, -2],
    "modulus": 0,
}
CERT_SOLVE_MOD = {
    "claim": "solve",
    "a": [[2, 0]],
    "b": [1],
    "consistent": False,
    "witness": [1],
    "modulus": 2,
}
CERT_DET = {"claim": "det", "a": A, "value": -144}


class OracleBasics(unittest.TestCase):
    def test_supported_claims(self):
        self.assertEqual(
            supported_claims(), ("hnf", "snf", "lll", "kernel", "solve", "det")
        )

    def test_supported_claims_is_fresh_each_call(self):
        self.assertIsNot(supported_claims(), supported_claims())

    def test_oracle_does_not_import_package_arithmetic(self):
        with open(oracle.__file__, encoding="utf-8") as handle:
            source = handle.read()
        for banned in (
            "from .matrix",
            "from .hnf",
            "from .snf",
            "from .lll",
            "from .integer",
            "from .report",
            "import minkowski",
        ):
            self.assertNotIn(banned, source)
        self.assertIn("from .errors import InputError, InternalError", source)

    def test_verify_does_not_mutate_certificate(self):
        for base in (
            CERT_HNF,
            CERT_SNF,
            CERT_LLL,
            CERT_KERNEL,
            CERT_SOLVE_OK,
            CERT_SOLVE_EXACT,
            CERT_DET,
        ):
            before = deepcopy(base)
            verify(base)
            self.assertEqual(base, before)

    def test_non_object_certificate(self):
        for value in ([], None, 3, "hnf", True):
            with self.assertRaises(InputError) as ctx:
                verify(value)
            self.assertEqual(str(ctx.exception), "a certificate must be a JSON object")

    def test_missing_or_non_string_claim(self):
        for cert in ({}, {"claim": 1}, {"claim": None}, {"a": [[1]]}):
            with self.assertRaises(InputError) as ctx:
                verify(cert)
            self.assertEqual(
                str(ctx.exception), "a certificate must have a string 'claim'"
            )

    def test_unknown_claim_lists_the_supported_ones(self):
        with self.assertRaises(InputError) as ctx:
            verify({"claim": "rank"})
        self.assertEqual(
            str(ctx.exception),
            "unknown certificate claim 'rank'; expected one of "
            "hnf, snf, lll, kernel, solve, det",
        )


class HnfOracle(unittest.TestCase):
    def test_valid_certificate(self):
        assert_cert_ok(self, deepcopy(CERT_HNF))

    def test_missing_field(self):
        for key in ("a", "hnf", "u"):
            cert = deepcopy(CERT_HNF)
            del cert[key]
            with self.assertRaises(InputError) as ctx:
                verify(cert)
            self.assertEqual(str(ctx.exception), f"certificate has no {key!r} field")

    def test_non_unimodular_transform(self):
        cert = deepcopy(CERT_HNF)
        cert["u"][0][0] = 2
        problems = assert_problem(
            self, cert, "u has determinant -2; a unimodular matrix needs +1 or -1"
        )
        self.assertIn("u * a does not equal the claimed hnf", problems)

    def test_wrong_product(self):
        cert = deepcopy(CERT_HNF)
        cert["hnf"][2][2] = 13
        assert_problem(self, cert, "u * a does not equal the claimed hnf")

    def test_entry_above_pivot_not_reduced(self):
        cert = {
            "claim": "hnf",
            "a": [[2, 8, 4], [0, 6, 0], [0, 0, 12]],
            "hnf": [[2, 8, 4], [0, 6, 0], [0, 0, 12]],
            "u": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        }
        self.assertEqual(
            verify(cert),
            ["entry (0, 1) above pivot (1, 1) is 8; expected 0 <= entry < 6"],
        )

    def test_negative_pivot(self):
        cert = {
            "claim": "hnf",
            "a": [[-1, 0], [0, 1]],
            "hnf": [[-1, 0], [0, 1]],
            "u": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert),
            ["row 0 has pivot -1 at column 0; a pivot must be positive"],
        )

    def test_leading_columns_out_of_order(self):
        cert = {
            "claim": "hnf",
            "a": [[0, 1], [1, 0]],
            "hnf": [[0, 1], [1, 0]],
            "u": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert),
            ["row 1 starts at column 0, not to the right of row 0 at column 1"],
        )

    def test_nonzero_row_after_zero_row(self):
        cert = {
            "claim": "hnf",
            "a": [[0, 0], [1, 1]],
            "hnf": [[0, 0], [1, 1]],
            "u": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert), ["row 1 is nonzero but comes after a zero row"]
        )

    def test_wrong_shape(self):
        cert = deepcopy(CERT_HNF)
        cert["hnf"] = [[2, 4], [0, 6]]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'hnf' must be 3 x 3, got 2 x 2"
        )
        cert = deepcopy(CERT_HNF)
        cert["u"] = [[1, 0], [0, 1]]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'u' must be 3 x 3, got 2 x 2"
        )

    def test_rectangular_input_rejected(self):
        cert = deepcopy(CERT_HNF)
        cert["hnf"] = [[2, 4, 4], [0, 6]]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception),
            "hnf is not rectangular: row 1 has 2 entries, expected 3",
        )


class SnfOracle(unittest.TestCase):
    def test_valid_certificate(self):
        assert_cert_ok(self, deepcopy(CERT_SNF))

    def test_divisibility_chain_broken(self):
        cert = {
            "claim": "snf",
            "a": [[2, 0], [0, 3]],
            "d": [[2, 0], [0, 3]],
            "u": [[1, 0], [0, 1]],
            "v": [[1, 0], [0, 1]],
        }
        self.assertEqual(verify(cert), ["d[0] = 2 does not divide d[1] = 3"])

    def test_negative_invariant_factor(self):
        cert = {
            "claim": "snf",
            "a": [[-2, 0], [0, 2]],
            "d": [[-2, 0], [0, 2]],
            "u": [[1, 0], [0, 1]],
            "v": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert), ["invariant factor d[0] = -2 is not positive"]
        )

    def test_zero_diagonal_followed_by_nonzero(self):
        cert = {
            "claim": "snf",
            "a": [[0, 0], [0, 1]],
            "d": [[0, 0], [0, 1]],
            "u": [[1, 0], [0, 1]],
            "v": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert),
            ["diagonal entry (1, 1) is 1 after a zero diagonal entry"],
        )

    def test_non_diagonal_claim(self):
        cert = {
            "claim": "snf",
            "a": [[1, 1], [0, 1]],
            "d": [[1, 1], [0, 1]],
            "u": [[1, 0], [0, 1]],
            "v": [[1, 0], [0, 1]],
        }
        self.assertEqual(verify(cert), ["d is not diagonal: entry (0, 1) is 1"])

    def test_wrong_product(self):
        cert = deepcopy(CERT_SNF)
        cert["a"][0][0] = 3
        self.assertEqual(verify(cert), ["u * a * v does not equal the claimed d"])

    def test_non_unimodular_u(self):
        cert = deepcopy(CERT_SNF)
        cert["u"][0][0] = 2
        assert_problem(
            self, cert, "u has determinant -2; a unimodular matrix needs +1 or -1"
        )

    def test_non_unimodular_v(self):
        cert = deepcopy(CERT_SNF)
        cert["v"][0][0] = 2
        assert_problem(
            self, cert, "v has determinant 2; a unimodular matrix needs +1 or -1"
        )

    def test_rectangular_smith_form_is_allowed(self):
        cert = {
            "claim": "snf",
            "a": [[1, 2, 3], [4, 5, 6]],
            "d": [[1, 0, 0], [0, 3, 0]],
            "u": [[1, 0], [4, -1]],
            "v": [[1, -2, 1], [0, 1, -2], [0, 0, 1]],
        }
        assert_cert_ok(self, cert)

    def test_wrong_shape(self):
        cert = deepcopy(CERT_SNF)
        cert["d"] = [[2, 0, 0], [0, 6, 0]]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'd' must be 3 x 3, got 2 x 3"
        )
        cert = deepcopy(CERT_SNF)
        cert["v"] = [[1, 0], [0, 1]]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'v' must be 3 x 3, got 2 x 2"
        )


class LllOracle(unittest.TestCase):
    def test_valid_certificate(self):
        assert_cert_ok(self, deepcopy(CERT_LLL))

    def test_product_mismatch(self):
        cert = deepcopy(CERT_LLL)
        cert["u"] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.assertEqual(
            verify(cert), ["u * basis does not equal the claimed reduced basis"]
        )

    def test_non_unimodular_transform(self):
        cert = deepcopy(CERT_LLL)
        cert["u"] = [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
        assert_problem(
            self, cert, "u has determinant 2; a unimodular matrix needs +1 or -1"
        )

    def test_size_reduction_failure(self):
        cert = {
            "claim": "lll",
            "basis": [[1, 0], [2, 1]],
            "reduced": [[1, 0], [2, 1]],
            "u": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert),
            ["size reduction fails for row 1 against row 0: |mu| = 2 > 1/2"],
        )

    def test_lovasz_failure(self):
        cert = {
            "claim": "lll",
            "basis": [[2, 0], [1, 1]],
            "reduced": [[2, 0], [1, 1]],
            "u": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert),
            ["Lovasz condition fails at row 1: ||b*_1||^2 = 1 < 2"],
        )

    def test_dependent_reduced_basis(self):
        cert = {
            "claim": "lll",
            "basis": [[1, 0], [2, 0]],
            "reduced": [[1, 0], [2, 0]],
            "u": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert),
            ["the reduced basis has rank 1 but 2 rows; its rows are linearly dependent"],
        )

    def test_fractional_mu_is_printed_as_a_fraction(self):
        cert = {
            "claim": "lll",
            "basis": [[2, 0], [3, 1]],
            "reduced": [[2, 0], [3, 1]],
            "u": [[1, 0], [0, 1]],
        }
        self.assertEqual(
            verify(cert),
            ["size reduction fails for row 1 against row 0: |mu| = 3/2 > 1/2"],
        )

    def test_wrong_shape(self):
        cert = deepcopy(CERT_LLL)
        cert["reduced"] = [[0, -1, 0], [-1, 0, 1]]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'reduced' must be 3 x 3, got 2 x 3"
        )

    def test_rectangular_basis_is_allowed(self):
        cert = {
            "claim": "lll",
            "basis": [[1, 1, 1], [1, 1, 2]],
            "reduced": [[0, 0, 1], [1, 1, 0]],
            "u": [[-1, 1], [2, -1]],
        }
        assert_cert_ok(self, cert)


class KernelOracle(unittest.TestCase):
    def test_valid_certificate(self):
        assert_cert_ok(self, deepcopy(CERT_KERNEL))

    def test_nonzero_image(self):
        cert = deepcopy(CERT_KERNEL)
        cert["basis"][0] = [1, 0, 0, 0]
        problems = assert_problem(
            self, cert, "a * basis[0] is [2, -6, 1], not the zero vector"
        )
        self.assertIn("dual[0] . basis[0] is 0, expected 1", problems)

    def test_wrong_basis_count(self):
        cert = deepcopy(CERT_KERNEL)
        cert["basis"] = [cert["basis"][0]]
        cert["dual"] = [cert["dual"][0]]
        # dual[0] . basis[0] is still 1, so only the count is wrong.
        self.assertEqual(
            verify(cert),
            ["kernel has 1 vectors, expected n - rank = 4 - 2 = 2"],
        )

    def test_dual_count_mismatch(self):
        cert = deepcopy(CERT_KERNEL)
        cert["dual"] = [cert["dual"][0]]
        self.assertEqual(verify(cert), ["dual has 1 vectors but basis has 2"])

    def test_dual_not_dual(self):
        cert = deepcopy(CERT_KERNEL)
        cert["dual"][0] = [0, 1, 0, 0]
        self.assertEqual(verify(cert), ["dual[0] . basis[0] is 4, expected 1"])

    def test_dual_second_vector_wrong(self):
        cert = deepcopy(CERT_KERNEL)
        cert["dual"][1] = [0, 0, 0, 2]
        self.assertEqual(
            verify(cert),
            ["dual[1] . basis[1] is 2, expected 1"],
        )

    def test_dual_of_wrong_length(self):
        cert = deepcopy(CERT_KERNEL)
        cert["dual"][0] = [0, 1, 0]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "dual[0] must be a list of 4 integers"
        )

    def test_non_list_dual(self):
        cert = deepcopy(CERT_KERNEL)
        cert["dual"] = 5
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'dual' must be a list of vectors"
        )

    def test_empty_basis_certificate(self):
        cert = {"claim": "kernel", "a": [[1, 0], [0, 1]], "basis": [], "dual": []}
        assert_cert_ok(self, cert)

    def test_empty_basis_for_nonzero_kernel(self):
        cert = {"claim": "kernel", "a": [[1, 1]], "basis": [], "dual": []}
        self.assertEqual(
            verify(cert),
            ["kernel has 0 vectors, expected n - rank = 2 - 1 = 1"],
        )


class SolveOracle(unittest.TestCase):
    def test_valid_consistent(self):
        assert_cert_ok(self, deepcopy(CERT_SOLVE_OK))

    def test_valid_exact_witness(self):
        assert_cert_ok(self, deepcopy(CERT_SOLVE_EXACT))

    def test_valid_modular_witness(self):
        assert_cert_ok(self, deepcopy(CERT_SOLVE_MOD))

    def test_missing_field(self):
        for key in ("a", "b", "consistent"):
            cert = deepcopy(CERT_SOLVE_OK)
            del cert[key]
            with self.assertRaises(InputError) as ctx:
                verify(cert)
            self.assertEqual(str(ctx.exception), f"certificate has no {key!r} field")

    def test_consistent_false_field(self):
        cert = deepcopy(CERT_SOLVE_OK)
        cert["consistent"] = 1
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'consistent' must be true or false"
        )

    def test_wrong_particular(self):
        cert = deepcopy(CERT_SOLVE_OK)
        cert["particular"][0] = 12
        problems = assert_problem(
            self, cert, "not b = [22, 42, 11]"
        )
        self.assertTrue(
            any(p.startswith("a * particular is [") for p in problems), problems
        )

    def test_consistent_wrong_kernel_count(self):
        cert = deepcopy(CERT_SOLVE_OK)
        cert["kernel"] = [cert["kernel"][0]]
        cert["dual"] = [cert["dual"][0]]
        assert_problem(
            self, cert, "kernel has 1 vectors, expected n - rank = 4 - 2 = 2"
        )

    def test_consistent_extra_dual(self):
        cert = deepcopy(CERT_SOLVE_OK)
        cert["dual"].append([0, 0, 0, 0])
        assert_problem(self, cert, "dual has 3 vectors but kernel has 2")

    def test_consistent_kernel_not_in_kernel(self):
        cert = deepcopy(CERT_SOLVE_OK)
        cert["kernel"] = [[1, 0, 0, 0], cert["kernel"][1]]
        assert_problem(
            self, cert, "a * basis[0] is [2, -6, 1], not the zero vector"
        )

    def test_exact_witness_not_in_left_nullspace(self):
        cert = {
            "claim": "solve",
            "a": [[2, 4], [1, 2]],
            "b": [1, 0],
            "consistent": False,
            "witness": [1, 0],
            "modulus": 0,
        }
        self.assertEqual(
            verify(cert), ["witness y has y^T a = [2, 4], not zero"]
        )

    def test_exact_witness_does_not_separate(self):
        cert = {
            "claim": "solve",
            "a": [[2, 4], [1, 2]],
            "b": [0, 0],
            "consistent": False,
            "witness": [1, -2],
            "modulus": 0,
        }
        self.assertEqual(
            verify(cert), ["witness y has y^T b = 0; it does not separate b"]
        )

    def test_modular_witness_not_divisible(self):
        cert = {
            "claim": "solve",
            "a": [[2, 3]],
            "b": [1],
            "consistent": False,
            "witness": [1],
            "modulus": 2,
        }
        self.assertEqual(
            verify(cert),
            ["witness y has y^T a = [2, 3], whose entries are not all divisible by 2"],
        )

    def test_modular_witness_does_not_separate(self):
        cert = {
            "claim": "solve",
            "a": [[2, 0]],
            "b": [2],
            "consistent": False,
            "witness": [1],
            "modulus": 2,
        }
        self.assertEqual(
            verify(cert), ["witness y has y^T b = 2, divisible by 2"]
        )

    def test_modulus_one_is_rejected(self):
        cert = {
            "claim": "solve",
            "a": [[2, 0]],
            "b": [1],
            "consistent": False,
            "witness": [1],
            "modulus": 1,
        }
        self.assertEqual(
            verify(cert),
            ["modulus 1 divides everything and cannot separate anything"],
        )

    def test_negative_modulus_is_rejected(self):
        cert = {
            "claim": "solve",
            "a": [[2, 0]],
            "b": [1],
            "consistent": False,
            "witness": [1],
            "modulus": -2,
        }
        self.assertEqual(
            verify(cert), ["modulus must be 0 (exact witness) or at least 2"]
        )

    def test_modular_witness_with_modulus_three(self):
        cert = {
            "claim": "solve",
            "a": [[3]],
            "b": [1],
            "consistent": False,
            "witness": [1],
            "modulus": 3,
        }
        assert_cert_ok(self, cert)

    def test_rhs_length_must_match_rows(self):
        cert = deepcopy(CERT_SOLVE_OK)
        cert["b"] = [22, 42]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'b' must have 3 integers, got 2"
        )

    def test_rhs_must_be_a_list(self):
        cert = deepcopy(CERT_SOLVE_OK)
        cert["b"] = 5
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'b' must have 3 integers, got int"
        )

    def test_bool_witness_entry_rejected(self):
        cert = {
            "claim": "solve",
            "a": [[2, 0]],
            "b": [1],
            "consistent": False,
            "witness": [True],
            "modulus": 2,
        }
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(str(ctx.exception), "witness[0] is not an integer")

    def test_non_integer_modulus_rejected(self):
        cert = deepcopy(CERT_SOLVE_MOD)
        cert["modulus"] = 2.0
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'modulus' is not an integer"
        )

    def test_witness_length_must_match_rows(self):
        cert = deepcopy(CERT_SOLVE_EXACT)
        cert["witness"] = [1, -2, 0]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate 'witness' must have 2 integers, got 3"
        )

    def test_consistent_certificate_needs_particular(self):
        cert = deepcopy(CERT_SOLVE_OK)
        del cert["particular"]
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception), "certificate has no 'particular' field"
        )

    def test_square_system_without_kernel(self):
        cert = {
            "claim": "solve",
            "a": [[1, 0], [0, 2]],
            "b": [3, 4],
            "consistent": True,
            "particular": [3, 2],
            "kernel": [],
            "dual": [],
        }
        assert_cert_ok(self, cert)


class DetOracle(unittest.TestCase):
    def test_valid_certificate(self):
        assert_cert_ok(self, deepcopy(CERT_DET))

    def test_wrong_value(self):
        cert = {"claim": "det", "a": [[1, 2], [3, 4]], "value": 5}
        self.assertEqual(
            verify(cert), ["claimed determinant 5, independent elimination gives -2"]
        )

    def test_one_by_one(self):
        assert_cert_ok(self, {"claim": "det", "a": [[7]], "value": 7})
        assert_cert_ok(self, {"claim": "det", "a": [[-3]], "value": -3})
        self.assertEqual(
            verify({"claim": "det", "a": [[2]], "value": 3}),
            ["claimed determinant 3, independent elimination gives 2"],
        )

    def test_singular_matrix(self):
        cert = {"claim": "det", "a": [[1, 2], [2, 4]], "value": 0}
        assert_cert_ok(self, cert)
        cert["value"] = 1
        self.assertEqual(
            verify(cert), ["claimed determinant 1, independent elimination gives 0"]
        )

    def test_row_swaps(self):
        a = [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]]
        assert_cert_ok(self, {"claim": "det", "a": a, "value": 1})
        self.assertEqual(
            verify({"claim": "det", "a": a, "value": -1}),
            ["claimed determinant -1, independent elimination gives 1"],
        )

    def test_zero_matrix(self):
        assert_cert_ok(
            self, {"claim": "det", "a": [[0, 0], [0, 0]], "value": 0}
        )

    def test_non_square_rejected(self):
        with self.assertRaises(InputError) as ctx:
            verify({"claim": "det", "a": [[1, 2]], "value": 1})
        self.assertEqual(
            str(ctx.exception),
            "certificate 'a' must be square for a determinant claim",
        )

    def test_non_integer_value(self):
        with self.assertRaises(InputError) as ctx:
            verify({"claim": "det", "a": [[1]], "value": "1"})
        self.assertEqual(
            str(ctx.exception), "certificate 'value' is not an integer"
        )
        with self.assertRaises(InputError) as ctx:
            verify({"claim": "det", "a": [[1]], "value": True})
        self.assertEqual(
            str(ctx.exception), "certificate 'value' is not an integer"
        )


class MalformedMatrices(unittest.TestCase):
    def test_empty_matrix_field(self):
        for bad in ([], None, 3, "abc"):
            with self.assertRaises(InputError) as ctx:
                verify({"claim": "det", "a": bad, "value": 0})
            self.assertEqual(
                str(ctx.exception),
                "certificate 'a' must be a nonempty list of rows",
            )

    def test_row_must_be_a_nonempty_list(self):
        for bad in ([], "12", 2):
            cert = {"claim": "det", "a": [[1], bad], "value": 0}
            with self.assertRaises(InputError) as ctx:
                verify(cert)
            self.assertEqual(
                str(ctx.exception), "a row 1 must be a nonempty list"
            )

    def test_entries_must_be_integers(self):
        for bad in (1.5, "2", None, [1], True):
            cert = {"claim": "det", "a": [[1, bad], [0, 1]], "value": 1}
            with self.assertRaises(InputError) as ctx:
                verify(cert)
            self.assertEqual(
                str(ctx.exception), "a entry (0, 1) is not an integer"
            )

    def test_ragged_matrix(self):
        cert = {"claim": "det", "a": [[1, 2], [3]], "value": 0}
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(
            str(ctx.exception),
            "a is not rectangular: row 1 has 1 entries, expected 2",
        )

    def test_vector_entry_type_error_in_kernel(self):
        cert = {
            "claim": "kernel",
            "a": [[1, 0]],
            "basis": [[1.0, 0]],
            "dual": [[1, 0]],
        }
        with self.assertRaises(InputError) as ctx:
            verify(cert)
        self.assertEqual(str(ctx.exception), "basis[0][0] is not an integer")


if __name__ == "__main__":
    unittest.main()
