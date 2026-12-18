"""Tests for certificates, deterministic JSON, and human-readable reports."""

from __future__ import annotations

import json
import unittest
from fractions import Fraction

from minkowski import report
from minkowski.hnf import row_hnf
from minkowski.integer import kernel_basis, solve_integer
from minkowski.lll import lll_reduce
from minkowski.matrix import determinant, identity
from minkowski.snf import smith_normal_form

A = [[2, 4, 4], [-6, 6, 12], [10, -4, -16]]
B = [[1, 1, 1], [1, 2, 3], [1, 4, 9]]
S = [[2, 4, 4, 0], [-6, 6, 12, 0], [1, 2, 2, 0]]
RHS = [22, 42, 11]


class Plural(unittest.TestCase):
    def test_singular_and_plural(self):
        self.assertEqual(report.plural(0, "problem"), "0 problems")
        self.assertEqual(report.plural(1, "problem"), "1 problem")
        self.assertEqual(report.plural(2, "problem"), "2 problems")
        self.assertEqual(report.plural(1, "vector"), "1 vector")
        self.assertEqual(report.plural(5, "row"), "5 rows")


class JsonText(unittest.TestCase):
    def test_scalars(self):
        self.assertEqual(report.json_text(0), "0")
        self.assertEqual(report.json_text(-17), "-17")
        self.assertEqual(report.json_text(True), "true")
        self.assertEqual(report.json_text(False), "false")
        self.assertEqual(report.json_text("hnf"), '"hnf"')
        self.assertEqual(report.json_text('a"b'), '"a\\"b"')
        self.assertEqual(report.json_text("格"), '"格"')

    def test_empty_containers(self):
        self.assertEqual(report.json_text({}), "{}")
        self.assertEqual(report.json_text([]), "[]")
        self.assertEqual(report.json_text({"a": [], "b": {}}), '{\n  "a": [],\n  "b": {}\n}')

    def test_scalar_list_is_inline(self):
        self.assertEqual(report.json_text([1, 2, 3]), "[1, 2, 3]")
        self.assertEqual(report.json_text(["x", "y"]), '["x", "y"]')
        self.assertEqual(report.json_text([True, False]), "[true, false]")

    def test_nested_layout_is_deterministic(self):
        value = {
            "a": 1,
            "b": [1, 2],
            "c": [[1, 2], [3, 4]],
            "ok": True,
            "e": {},
            "f": [],
        }
        expected = (
            "{\n"
            '  "a": 1,\n'
            '  "b": [1, 2],\n'
            '  "c": [\n'
            "    [1, 2],\n"
            "    [3, 4]\n"
            "  ],\n"
            '  "ok": true,\n'
            '  "e": {},\n'
            '  "f": []\n'
            "}"
        )
        self.assertEqual(report.json_text(value), expected)

    def test_lists_of_objects(self):
        value = [{"x": 1}, {"x": 2}]
        self.assertEqual(
            report.json_text(value),
            '[\n  {\n    "x": 1\n  },\n  {\n    "x": 2\n  }\n]',
        )

    def test_round_trip(self):
        values = [
            {"claim": "det", "a": [[1, 2], [3, 4]], "value": -2},
            {"claim": "lll", "basis": [[1, 0]], "reduced": [[1, 0]], "u": [[1]]},
            {"x": [1, [2, [3, 4]]], "y": {"z": []}},
            [],
            {},
            7,
            "text",
        ]
        for value in values:
            self.assertEqual(json.loads(report.json_text(value)), value)

    def test_unsupported_values_raise_type_error(self):
        with self.assertRaises(TypeError) as ctx:
            report.json_text(Fraction(1, 2))
        self.assertEqual(str(ctx.exception), "cannot serialise Fraction to JSON")
        with self.assertRaises(TypeError) as ctx:
            report.json_text(None)
        self.assertEqual(str(ctx.exception), "cannot serialise NoneType to JSON")
        with self.assertRaises(TypeError) as ctx:
            report.json_text({"a": (1, 2)})
        self.assertEqual(str(ctx.exception), "cannot serialise tuple to JSON")


class CertificateBuilders(unittest.TestCase):
    def test_cert_hnf(self):
        h, u, _ = row_hnf(A)
        cert = report.cert_hnf(A, h, u)
        self.assertEqual(list(cert), ["claim", "a", "hnf", "u"])
        self.assertEqual(
            cert,
            {
                "claim": "hnf",
                "a": A,
                "hnf": [[2, 4, 4], [0, 6, 0], [0, 0, 12]],
                "u": [[1, 0, 0], [-1, 3, 2], [3, -4, -3]],
            },
        )

    def test_cert_hnf_copies_rows(self):
        h, u, _ = row_hnf(A)
        cert = report.cert_hnf(A, h, u)
        self.assertIsNot(cert["a"], A)
        self.assertIsNot(cert["a"][0], A[0])
        self.assertIsNot(cert["hnf"][0], h[0])
        A[0][0] = 99
        try:
            self.assertEqual(cert["a"][0][0], 2)
        finally:
            A[0][0] = 2

    def test_cert_snf(self):
        d, u, v, _ = smith_normal_form(A)
        cert = report.cert_snf(A, d, u, v)
        self.assertEqual(list(cert), ["claim", "a", "d", "u", "v"])
        self.assertEqual(
            cert,
            {
                "claim": "snf",
                "a": A,
                "d": [[2, 0, 0], [0, 6, 0], [0, 0, 12]],
                "u": [[1, 0, 0], [2, -1, -1], [3, -4, -3]],
                "v": [[1, -2, 2], [0, 1, -2], [0, 0, 1]],
            },
        )

    def test_cert_lll(self):
        reduced, u = lll_reduce(B)
        cert = report.cert_lll(B, reduced, u)
        self.assertEqual(list(cert), ["claim", "basis", "reduced", "u"])
        self.assertEqual(
            cert,
            {
                "claim": "lll",
                "basis": B,
                "reduced": [[0, -1, 0], [-1, 0, 1], [1, 0, 1]],
                "u": [[3, -4, 1], [-2, 1, 0], [4, -4, 1]],
            },
        )

    def test_cert_kernel(self):
        basis, dual, _ = kernel_basis(S)
        cert = report.cert_kernel(S, basis, dual)
        self.assertEqual(list(cert), ["claim", "a", "basis", "dual"])
        self.assertEqual(
            cert,
            {
                "claim": "kernel",
                "a": S,
                "basis": [[-2, 4, -3, 0], [0, 0, 0, 1]],
                "dual": [[0, 1, 1, 0], [0, 0, 0, 1]],
            },
        )

    def test_cert_solve_consistent(self):
        solution = solve_integer(S, RHS)
        cert = report.cert_solve(S, RHS, solution)
        self.assertEqual(
            list(cert),
            ["claim", "a", "b", "consistent", "particular", "kernel", "dual"],
        )
        self.assertIs(cert["consistent"], True)
        self.assertEqual(
            cert,
            {
                "claim": "solve",
                "a": S,
                "b": RHS,
                "consistent": True,
                "particular": [11, -18, 18, 0],
                "kernel": [[-2, 4, -3, 0], [0, 0, 0, 1]],
                "dual": [[0, 1, 1, 0], [0, 0, 0, 1]],
            },
        )

    def test_cert_solve_inconsistent_modular(self):
        solution = solve_integer([[2, 0]], [1])
        cert = report.cert_solve([[2, 0]], [1], solution)
        self.assertEqual(
            list(cert),
            ["claim", "a", "b", "consistent", "witness", "modulus"],
        )
        self.assertIs(cert["consistent"], False)
        self.assertEqual(cert["witness"], [1])
        self.assertEqual(cert["modulus"], 2)
        self.assertIsInstance(cert["modulus"], int)

    def test_cert_solve_inconsistent_exact(self):
        solution = solve_integer([[2, 4], [1, 2]], [1, 0])
        cert = report.cert_solve([[2, 4], [1, 2]], [1, 0], solution)
        self.assertEqual(cert["witness"], [1, -2])
        self.assertEqual(cert["modulus"], 0)
        self.assertNotIn("particular", cert)

    def test_cert_det(self):
        cert = report.cert_det(A, determinant(A))
        self.assertEqual(list(cert), ["claim", "a", "value"])
        self.assertEqual(cert, {"claim": "det", "a": A, "value": -144})
        self.assertIsInstance(cert["value"], int)


class LineReports(unittest.TestCase):
    def test_hnf_lines(self):
        h, u, rank = row_hnf(A)
        self.assertEqual(
            report.hnf_lines(A, h, u, rank),
            [
                "row HNF of 3 x 3 matrix",
                "  rank 3, det(U) = -1",
                "  H = U A:",
                "     2   4   4\n     0   6   0\n     0   0  12",
                "  U:",
                "     1   0   0\n    -1   3   2\n     3  -4  -3",
            ],
        )

    def test_snf_lines(self):
        d, u, v, rank = smith_normal_form(A)
        self.assertEqual(
            report.snf_lines(A, d, u, v, rank),
            [
                "Smith normal form of 3 x 3 matrix",
                "  rank 3, invariant factors 2, 6, 12",
                "  D = U A V:",
                "     2   0   0\n     0   6   0\n     0   0  12",
                "  U (det -1):",
                "     1   0   0\n     2  -1  -1\n     3  -4  -3",
                "  V (det 1):",
                "     1  -2   2\n     0   1  -2\n     0   0   1",
            ],
        )

    def test_snf_lines_zero_matrix(self):
        zero = [[0, 0], [0, 0]]
        d, u, v, rank = smith_normal_form(zero)
        self.assertEqual(
            report.snf_lines(zero, d, u, v, rank),
            [
                "Smith normal form of 2 x 2 matrix",
                "  rank 0, invariant factors: none (zero matrix)",
                "  D = U A V:",
                "    0  0\n    0  0",
                "  U (det 1):",
                "    1  0\n    0  1",
                "  V (det 1):",
                "    1  0\n    0  1",
            ],
        )

    def test_lll_lines(self):
        reduced, u = lll_reduce(B)
        self.assertEqual(
            report.lll_lines(B, reduced, u),
            [
                "LLL-reduced basis (delta = 3/4) of 3 vectors in Z^3",
                "  det(U) = -1",
                "  B' = U B:",
                "     0  -1   0\n    -1   0   1\n     1   0   1",
                "  U:",
                "     3  -4   1\n    -2   1   0\n     4  -4   1",
            ],
        )

    def test_lll_lines_single_vector(self):
        reduced, u = lll_reduce([[1, 2]])
        lines = report.lll_lines([[1, 2]], reduced, u)
        self.assertEqual(
            lines[0], "LLL-reduced basis (delta = 3/4) of 1 vector in Z^2"
        )
        self.assertEqual(lines[1], "  det(U) = 1")

    def test_solve_lines_consistent(self):
        solution = solve_integer(S, RHS)
        self.assertEqual(
            report.solve_lines(S, RHS, solution),
            [
                "integer system A x = b: 3 rows, 4 columns",
                "  consistent",
                "  particular solution x0 = [11, -18, 18, 0]",
                "  kernel basis (2 vectors):",
                "    -2   4  -3   0\n     0   0   0   1",
                "  dual basis (2 vectors):",
                "    0  1  1  0\n    0  0  0  1",
            ],
        )

    def test_solve_lines_unique_solution(self):
        a = [[1, 0], [0, 2]]
        b = [3, 4]
        solution = solve_integer(a, b)
        self.assertEqual(
            report.solve_lines(a, b, solution),
            [
                "integer system A x = b: 2 rows, 2 columns",
                "  consistent",
                "  particular solution x0 = [3, 2]",
                "  kernel basis: empty (the solution is unique)",
            ],
        )

    def test_solve_lines_exact_witness(self):
        a = [[2, 4], [1, 2]]
        b = [1, 0]
        solution = solve_integer(a, b)
        self.assertEqual(
            report.solve_lines(a, b, solution),
            [
                "integer system A x = b: 2 rows, 2 columns",
                "  no integer solution",
                "  witness y = [1, -2], modulus 0",
                "  y^T A = [0, 0]  (zero)",
                "  y^T b = 1  (nonzero)",
            ],
        )

    def test_solve_lines_modular_witness(self):
        a = [[2, 0]]
        b = [1]
        solution = solve_integer(a, b)
        self.assertEqual(
            report.solve_lines(a, b, solution),
            [
                "integer system A x = b: 1 row, 2 columns",
                "  no integer solution",
                "  witness y = [1], modulus 2",
                "  y^T A = [2, 0]  (entries divisible by 2)",
                "  y^T b = 1  (not divisible by 2)",
            ],
        )

    def test_solve_lines_tall_system(self):
        a = [[2], [4]]
        b = [1, 1]
        solution = solve_integer(a, b)
        lines = report.solve_lines(a, b, solution)
        self.assertEqual(lines[0], "integer system A x = b: 2 rows, 1 column")
        self.assertEqual(lines[1], "  no integer solution")
        self.assertEqual(lines[2], "  witness y = [-2, 1], modulus 0")

    def test_kernel_lines(self):
        basis, dual, rank = kernel_basis(S)
        self.assertEqual(
            report.kernel_lines(S, basis, dual, rank),
            [
                "integer kernel of 3 x 4 matrix",
                "  rank 2, kernel rank 2",
                "  basis (2 vectors):",
                "    -2   4  -3   0\n     0   0   0   1",
                "  dual basis (2 vectors):",
                "    0  1  1  0\n    0  0  0  1",
            ],
        )

    def test_kernel_lines_trivial(self):
        a = identity(2)
        basis, dual, rank = kernel_basis(a)
        self.assertEqual(
            report.kernel_lines(a, basis, dual, rank),
            [
                "integer kernel of 2 x 2 matrix",
                "  rank 2, kernel rank 0",
                "  the kernel is trivial: only the zero vector",
            ],
        )

    def test_kernel_lines_rectangular(self):
        a = [[1, 2, 3]]
        basis, dual, rank = kernel_basis(a)
        lines = report.kernel_lines(a, basis, dual, rank)
        self.assertEqual(lines[0], "integer kernel of 1 x 3 matrix")
        self.assertEqual(lines[1], "  rank 1, kernel rank 2")
        self.assertEqual(lines[2], "  basis (2 vectors):")

    def test_det_lines(self):
        self.assertEqual(
            report.det_lines(A, -144),
            ["determinant of 3 x 3 matrix", "  det = -144"],
        )
        self.assertEqual(
            report.det_lines([[3]], 3),
            ["determinant of 1 x 1 matrix", "  det = 3"],
        )


class CheckTarget(unittest.TestCase):
    def test_hnf(self):
        self.assertEqual(
            report.check_target({"claim": "hnf", "a": A, "hnf": [[2, 4, 4]]}),
            "row HNF of 3 x 3 matrix",
        )
        self.assertEqual(
            report.check_target({"claim": "hnf"}), "row HNF certificate"
        )
        self.assertEqual(
            report.check_target({"claim": "hnf", "a": A}),
            "row HNF certificate",
        )
        self.assertEqual(
            report.check_target({"claim": "hnf", "a": A, "hnf": []}),
            "row HNF certificate",
        )
        self.assertEqual(
            report.check_target({"claim": "hnf", "a": A, "hnf": "nope"}),
            "row HNF certificate",
        )
        self.assertEqual(
            report.check_target({"claim": "hnf", "a": [], "hnf": [[2]]}),
            "row HNF certificate",
        )

    def test_snf(self):
        self.assertEqual(
            report.check_target({"claim": "snf", "a": [[1, 2, 3], [4, 5, 6]]}),
            "Smith normal form of 2 x 3 matrix",
        )
        self.assertEqual(
            report.check_target({"claim": "snf"}), "Smith normal form certificate"
        )
        self.assertEqual(
            report.check_target({"claim": "snf", "a": []}),
            "Smith normal form certificate",
        )

    def test_lll(self):
        self.assertEqual(
            report.check_target({"claim": "lll", "basis": B}),
            "LLL reduction of 3 vectors in Z^3",
        )
        self.assertEqual(
            report.check_target({"claim": "lll"}), "LLL reduction certificate"
        )
        self.assertEqual(
            report.check_target({"claim": "lll", "basis": []}),
            "LLL reduction certificate",
        )
        self.assertEqual(
            report.check_target({"claim": "lll", "basis": [3]}),
            "LLL reduction certificate",
        )

    def test_kernel(self):
        self.assertEqual(
            report.check_target({"claim": "kernel", "a": S}),
            "integer kernel of 3 x 4 matrix",
        )
        self.assertEqual(
            report.check_target({"claim": "kernel"}), "integer kernel certificate"
        )

    def test_solve(self):
        self.assertEqual(
            report.check_target({"claim": "solve", "a": S}),
            "integer linear system with 3 equations in 4 unknowns",
        )
        self.assertEqual(
            report.check_target({"claim": "solve"}),
            "integer linear system certificate",
        )

    def test_det(self):
        self.assertEqual(
            report.check_target({"claim": "det", "a": A}),
            "determinant of 3 x 3 matrix",
        )
        self.assertEqual(
            report.check_target({"claim": "det"}), "determinant certificate"
        )

    def test_unknown_claim(self):
        self.assertEqual(report.check_target({}), "certificate")
        self.assertEqual(report.check_target({"claim": "other"}), "certificate")


class CheckLines(unittest.TestCase):
    def test_ok_note_for_each_claim(self):
        cases = [
            (
                {"claim": "hnf", "a": A},
                "U is unimodular, H = U A, and H satisfies the row HNF conditions",
            ),
            (
                {"claim": "snf", "a": A},
                "U and V are unimodular, U A V = D, and D is diagonal with "
                "positive invariant factors d1 | d2 | ...",
            ),
            (
                {"claim": "lll", "basis": B},
                "B' = U B, U is unimodular, and B' satisfies size reduction "
                "and the Lovasz condition (delta = 3/4)",
            ),
            (
                {"claim": "kernel", "a": S},
                "A K = 0, W^T K = I, and the basis count matches n - rank(A)",
            ),
            (
                {"claim": "det", "a": A},
                "independent Bareiss elimination agrees",
            ),
            (
                {"claim": "solve", "a": S, "consistent": True},
                "A x0 = b, A K = 0, W^T K = I, and the kernel count matches "
                "n - rank(A)",
            ),
        ]
        for cert, note in cases:
            lines = report.check_lines(cert, [])
            self.assertEqual(lines[0], f"certificate: {report.check_target(cert)}")
            self.assertEqual(lines[1], f"  {note}")
            self.assertEqual(lines[2], "  ok")
            self.assertEqual(len(lines), 3)

    def test_inconsistent_solve_note(self):
        cert = {"claim": "solve", "a": [[2, 0]], "consistent": False}
        self.assertEqual(
            report.check_lines(cert, []),
            [
                "certificate: integer linear system with 1 equations in 2 unknowns",
                "  the witness separates b from the column lattice of A",
                "  ok",
            ],
        )

    def test_solve_note_only_depends_on_consistent_true(self):
        cert = {"claim": "solve", "a": [[1]], "consistent": 1}
        lines = report.check_lines(cert, [])
        self.assertEqual(
            lines[1], "  the witness separates b from the column lattice of A"
        )

    def test_unknown_claim_gets_no_note(self):
        self.assertEqual(
            report.check_lines({"claim": "x"}, []),
            ["certificate: certificate", "  ok"],
        )

    def test_single_problem(self):
        cert = {"claim": "hnf", "a": A, "hnf": [[2, 4, 4], [0, 6, 0], [0, 0, 12]]}
        self.assertEqual(
            report.check_lines(cert, ["u has determinant 2; bad"]),
            [
                "certificate: row HNF of 3 x 3 matrix",
                "  problem: u has determinant 2; bad",
                "  1 problem",
            ],
        )

    def test_multiple_problems(self):
        cert = {"claim": "hnf", "a": A, "hnf": [[2, 4, 4], [0, 6, 0], [0, 0, 12]]}
        self.assertEqual(
            report.check_lines(cert, ["a", "b"]),
            [
                "certificate: row HNF of 3 x 3 matrix",
                "  problem: a",
                "  problem: b",
                "  2 problems",
            ],
        )

    def test_problem_text_is_not_truncated(self):
        cert = {"claim": "det", "a": A}
        long_problem = "x" * 300
        lines = report.check_lines(cert, [long_problem])
        self.assertEqual(lines[1], "  problem: " + long_problem)

    def test_check_lines_does_not_inspect_certificate_fields(self):
        # check_lines only formats; a garbage certificate and a problem list works.
        cert = {"claim": "kernel"}
        lines = report.check_lines(cert, ["bad"])
        self.assertEqual(lines, ["certificate: integer kernel certificate", "  problem: bad", "  1 problem"])


if __name__ == "__main__":
    unittest.main()
