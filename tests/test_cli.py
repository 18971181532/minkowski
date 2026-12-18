"""Tests for the command line: ten verbs, four exit codes, stdin and errors."""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from minkowski import __version__, report
from minkowski.cli import main
from minkowski.errors import InternalError
from minkowski.hnf import row_hnf
from minkowski.integer import kernel_basis, solve_integer
from minkowski.matrix import format_matrix, parse_matrix
from minkowski.snf import smith_normal_form
from minkowski.synth import random_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")

A_TEXT = "# A rank-3 lattice in Z^3.\n2 4 4\n-6 6 12\n10 -4 -16\n"
A = [[2, 4, 4], [-6, 6, 12], [10, -4, -16]]
SINGULAR_TEXT = "2 4 4 0\n-6 6 12 0\n1 2 2 0\n"
SINGULAR = [[2, 4, 4, 0], [-6, 6, 12, 0], [1, 2, 2, 0]]
RHS = [22, 42, 11]
RHS_TEXT = "22 42 11\n"
BASIS_TEXT = "-1 -1 2 -1\n0 0 -2 -1\n2 0 -5 0\n-1 0 3 0\n"


def run(argv, stdin_text=None):
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        if stdin_text is None:
            code = main(argv)
        else:
            with patch("sys.stdin", io.StringIO(stdin_text)):
                code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.lattice = self.write("lattice.mat", A_TEXT)
        self.singular = self.write("singular.mat", SINGULAR_TEXT)
        self.rhs = self.write("rhs.vec", RHS_TEXT)
        self.basis = self.write("basis.mat", BASIS_TEXT)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name, text, encoding="utf-8"):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding=encoding, newline="\n") as handle:
            handle.write(text)
        return path

    def write_bytes(self, name, data):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as handle:
            handle.write(data)
        return path


class Basics(CliCase):
    def test_version(self):
        self.assertEqual(
            run(["version"]), (0, f"minkowski {__version__}\n", "")
        )
        self.assertEqual(__version__, "1.0.0")

    def test_no_command(self):
        code, out, err = run([])
        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertEqual(
            err,
            "minkowski: error: no command given; try 'minkowski --help' "
            "(commands: hnf, snf, lll, solve, kernel, det, check, gen, demo, version)\n",
        )

    def test_unknown_command(self):
        code, out, err = run(["frobnicate"])
        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith("minkowski: error: argument command: invalid choice"), err)
        self.assertIn("frobnicate", err)

    def test_top_level_help(self):
        code, out, err = run(["--help"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("usage: minkowski", out)
        self.assertIn("row Hermite normal form", out)
        self.assertIn("Smith normal form", out)
        self.assertIn("LLL basis reduction", out)
        self.assertIn("LLL-reduce a basis of a full-rank lattice", out)

    def test_subcommand_help(self):
        code, out, err = run(["lll", "--help"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("usage: minkowski lll", out)
        self.assertIn("matrix file whose rows are the basis", out)
        self.assertIn("print a checkable certificate", out)

    def test_missing_operand(self):
        code, out, err = run(["hnf"])
        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertIn("the following arguments are required: a", err)

    def test_broken_pipe_is_quiet(self):
        with patch("minkowski.cli._emit", side_effect=BrokenPipeError):
            code, out, err = run(["version"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")

    def test_internal_error_exits_two(self):
        with patch("minkowski.cli.run_demo", side_effect=InternalError("boom")):
            code, out, err = run(["demo"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err, "minkowski: internal error: boom\n")

    def test_internal_error_during_report_exits_two(self):
        with patch("minkowski.cli.run_demo", side_effect=InternalError("bad invariant")):
            code, _, err = run(["demo"])
        self.assertEqual(code, 2)
        self.assertIn("minkowski: internal error: bad invariant", err)


class TextOutputs(CliCase):
    def test_hnf_text(self):
        code, out, err = run(["hnf", self.lattice])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            out, "\n".join(report.hnf_lines(A, *row_hnf(A))) + "\n"
        )

    def test_snf_text(self):
        code, out, err = run(["snf", self.lattice])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            out, "\n".join(report.snf_lines(A, *smith_normal_form(A))) + "\n"
        )
        self.assertIn("invariant factors 2, 6, 12", out)

    def test_lll_text(self):
        code, out, err = run(["lll", self.basis])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        lines = out.splitlines()
        self.assertEqual(lines[0], "LLL-reduced basis (delta = 3/4) of 4 vectors in Z^4")
        self.assertIn("  det(U) = -1", lines)

    def test_det_text(self):
        code, out, err = run(["det", self.lattice])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(out, "determinant of 3 x 3 matrix\n  det = -144\n")

    def test_kernel_text(self):
        code, out, err = run(["kernel", self.singular])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            out,
            "\n".join(report.kernel_lines(SINGULAR, *kernel_basis(SINGULAR))) + "\n",
        )

    def test_solve_consistent_text(self):
        code, out, err = run(["solve", self.singular, self.rhs])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            out,
            "\n".join(report.solve_lines(SINGULAR, RHS, solve_integer(SINGULAR, RHS))) + "\n",
        )
        self.assertIn("particular solution x0 = [11, -18, 18, 0]", out)

    def test_solve_modular_text(self):
        modular = self.write("modular.mat", "2 0\n")
        one = self.write("one.vec", "1\n")
        code, out, err = run(["solve", modular, one])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            out.splitlines(),
            [
                "integer system A x = b: 1 row, 2 columns",
                "  no integer solution",
                "  witness y = [1], modulus 2",
                "  y^T A = [2, 0]  (entries divisible by 2)",
                "  y^T b = 1  (not divisible by 2)",
            ],
        )

    def test_solve_exact_witness_text(self):
        unsolvable = self.write("unsolvable.mat", "2 4\n1 2\n")
        rhs = self.write("unsolvable.vec", "1 0\n")
        code, out, err = run(["solve", unsolvable, rhs])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        lines = out.splitlines()
        self.assertEqual(lines[2], "  witness y = [1, -2], modulus 0")
        self.assertEqual(lines[3], "  y^T A = [0, 0]  (zero)")
        self.assertEqual(lines[4], "  y^T b = 1  (nonzero)")


class Stdin(CliCase):
    def test_hnf_from_stdin(self):
        code, out, err = run(["hnf", "-"], stdin_text=A_TEXT)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            out, "\n".join(report.hnf_lines(A, *row_hnf(A))) + "\n"
        )

    def test_det_from_stdin(self):
        code, out, err = run(["det", "-"], stdin_text="1 2\n3 4\n")
        self.assertEqual(code, 0)
        self.assertEqual(out, "determinant of 2 x 2 matrix\n  det = -2\n")

    def test_solve_matrix_from_stdin(self):
        code, out, err = run(["solve", "-", self.rhs], stdin_text=SINGULAR_TEXT)
        self.assertEqual(code, 0)
        self.assertIn("particular solution x0 = [11, -18, 18, 0]", out)

    def test_solve_rhs_from_stdin(self):
        code, out, err = run(["solve", self.singular, "-"], stdin_text=RHS_TEXT)
        self.assertEqual(code, 0)
        self.assertIn("particular solution x0 = [11, -18, 18, 0]", out)

    def test_check_from_stdin(self):
        cert = report.json_text(
            report.cert_det([[1, 2], [3, 4]], -2)
        )
        code, out, err = run(["check", "-"], stdin_text=cert)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            out,
            "certificate: determinant of 2 x 2 matrix\n"
            "  independent Bareiss elimination agrees\n"
            "  ok\n",
        )

    def test_stdin_error_names_line(self):
        code, out, err = run(["hnf", "-"], stdin_text="1 2\n3 x\n")
        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertEqual(
            err, "minkowski: error: <stdin>:2: expected an integer, got 'x'\n"
        )


class JsonCertificates(CliCase):
    def check_round_trip(self, argv, target):
        code, out, err = run(argv + ["--json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        cert = json.loads(out)
        self.assertEqual(cert["claim"], argv[0])
        code, verdict, err = run(["check", "-"], stdin_text=out)
        self.assertEqual(code, 0, verdict + err)
        self.assertEqual(err, "")
        self.assertEqual(verdict.splitlines()[0], f"certificate: {target}")
        self.assertEqual(verdict.splitlines()[-1], "  ok")
        code, payload_text, err = run(["check", "--json", "-"], stdin_text=out)
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(payload_text),
            {"claim": argv[0], "ok": True, "problems": []},
        )
        return cert

    def test_hnf(self):
        cert = self.check_round_trip(["hnf", self.lattice], "row HNF of 3 x 3 matrix")
        self.assertEqual(cert, report.cert_hnf(A, *row_hnf(A)[:2]))

    def test_snf(self):
        cert = self.check_round_trip(["snf", self.lattice], "Smith normal form of 3 x 3 matrix")
        self.assertEqual(cert, report.cert_snf(A, *smith_normal_form(A)[:3]))

    def test_lll(self):
        code, out, _ = run(["lll", self.basis, "--json"])
        self.check_round_trip(["lll", self.basis], "LLL reduction of 4 vectors in Z^4")
        self.assertEqual(json.loads(out)["claim"], "lll")

    def test_solve_consistent(self):
        cert = self.check_round_trip(
            ["solve", self.singular, self.rhs],
            "integer linear system with 3 equations in 4 unknowns",
        )
        self.assertIs(cert["consistent"], True)
        self.assertEqual(cert["particular"], [11, -18, 18, 0])

    def test_solve_inconsistent_exact(self):
        unsolvable = self.write("unsolvable.mat", "2 4\n1 2\n")
        rhs = self.write("unsolvable.vec", "1 0\n")
        cert = self.check_round_trip(
            ["solve", unsolvable, rhs],
            "integer linear system with 2 equations in 2 unknowns",
        )
        self.assertIs(cert["consistent"], False)
        self.assertEqual(cert["witness"], [1, -2])
        self.assertEqual(cert["modulus"], 0)

    def test_solve_inconsistent_modular(self):
        modular = self.write("modular.mat", "2 0\n")
        one = self.write("one.vec", "1\n")
        cert = self.check_round_trip(
            ["solve", modular, one],
            "integer linear system with 1 equations in 2 unknowns",
        )
        self.assertEqual(cert["witness"], [1])
        self.assertEqual(cert["modulus"], 2)

    def test_kernel(self):
        cert = self.check_round_trip(
            ["kernel", self.singular], "integer kernel of 3 x 4 matrix"
        )
        self.assertEqual(cert["basis"], [[-2, 4, -3, 0], [0, 0, 0, 1]])

    def test_det(self):
        cert = self.check_round_trip(
            ["det", self.lattice], "determinant of 3 x 3 matrix"
        )
        self.assertEqual(cert, {"claim": "det", "a": A, "value": -144})

    def test_json_is_pretty_printed(self):
        code, out, _ = run(["det", self.lattice, "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(
            out,
            "{\n"
            '  "claim": "det",\n'
            '  "a": [\n'
            "    [2, 4, 4],\n"
            "    [-6, 6, 12],\n"
            "    [10, -4, -16]\n"
            "  ],\n"
            '  "value": -144\n'
            "}\n",
        )


class InputErrors(CliCase):
    def test_bad_token_in_file(self):
        path = self.write("bad.mat", "1 2\n3 x\n")
        code, out, err = run(["hnf", path])
        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertEqual(
            err, f"minkowski: error: {path}:2: expected an integer, got 'x'\n"
        )

    def test_decimal_token(self):
        path = self.write("decimal.mat", "1.5 2\n")
        code, _, err = run(["det", path])
        self.assertEqual(code, 3)
        self.assertIn(f"{path}:1: expected an integer, got '1.5'", err)

    def test_ragged_rows(self):
        path = self.write("ragged.mat", "1 2 3\n4 5\n")
        code, _, err = run(["hnf", path])
        self.assertEqual(code, 3)
        self.assertEqual(
            err,
            f"minkowski: error: {path}:2: row 2 has 2 entries, row 1 had 3\n",
        )

    def test_empty_matrix(self):
        path = self.write("empty.mat", "# nothing here\n\n")
        code, _, err = run(["hnf", path])
        self.assertEqual(code, 3)
        self.assertEqual(err, f"minkowski: error: {path}: empty matrix\n")

    def test_empty_vector(self):
        path = self.write("empty.vec", "# nothing\n")
        code, _, err = run(["solve", self.singular, path])
        self.assertEqual(code, 3)
        self.assertEqual(err, f"minkowski: error: {path}: empty vector\n")

    def test_missing_file(self):
        missing = os.path.join(self.tmp, "nope.mat")
        code, out, err = run(["hnf", missing])
        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertIn(f"minkowski: error: {missing}: cannot read matrix:", err)

    def test_missing_vector_file(self):
        missing = os.path.join(self.tmp, "nope.vec")
        code, _, err = run(["solve", self.lattice, missing])
        self.assertEqual(code, 3)
        self.assertIn(f"{missing}: cannot read vector:", err)

    def test_directory_as_input(self):
        code, _, err = run(["hnf", self.tmp])
        self.assertEqual(code, 3)
        self.assertIn("cannot read matrix:", err)

    def test_non_utf8_input(self):
        path = self.write_bytes("binary.mat", b"\xff\xfe\x00\x01")
        code, _, err = run(["hnf", path])
        self.assertEqual(code, 3)
        self.assertIn(f"{path}: cannot read matrix: not UTF-8 text", err)

    def test_utf8_bom_is_accepted(self):
        path = self.write("bom.mat", "\ufeff1 2\n3 4\n")
        code, out, err = run(["det", path])
        self.assertEqual(code, 0)
        self.assertEqual(out, "determinant of 2 x 2 matrix\n  det = -2\n")

    def test_rhs_length_mismatch(self):
        short = self.write("short.vec", "1 2\n")
        code, _, err = run(["solve", self.lattice, short])
        self.assertEqual(code, 3)
        self.assertEqual(
            err,
            "minkowski: error: right-hand side has 2 entries, matrix has 3 rows\n",
        )

    def test_lll_dependent_rows(self):
        path = self.write("dep.mat", "1 1\n2 2\n")
        code, _, err = run(["lll", path])
        self.assertEqual(code, 3)
        self.assertEqual(
            err, "minkowski: error: basis rows are linearly dependent\n"
        )

    def test_lll_more_rows_than_columns(self):
        path = self.write("tall.mat", "1 2\n3 4\n5 6\n")
        code, _, err = run(["lll", path])
        self.assertEqual(code, 3)
        self.assertIn(
            "3 rows cannot be independent in Z^2; LLL needs rows <= columns", err
        )

    def test_det_non_square(self):
        path = self.write("rect.mat", "1 2 3\n4 5 6\n")
        code, _, err = run(["det", path])
        self.assertEqual(code, 3)
        self.assertEqual(
            err, "minkowski: error: determinant needs a square matrix\n"
        )


class CheckErrors(CliCase):
    def test_invalid_json(self):
        path = self.write("broken.json", "{")
        code, out, err = run(["check", path])
        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertIn(f"minkowski: error: {path}: not valid JSON:", err)
        self.assertIn("line 1", err)

    def test_unknown_claim(self):
        path = self.write("unknown.json", '{"claim": "rank"}')
        code, _, err = run(["check", path])
        self.assertEqual(code, 3)
        self.assertEqual(
            err,
            f"minkowski: error: {path}: unknown certificate claim 'rank'; "
            "expected one of hnf, snf, lll, kernel, solve, det\n",
        )

    def test_missing_field(self):
        path = self.write("missing.json", '{"claim": "hnf"}')
        code, _, err = run(["check", path])
        self.assertEqual(code, 3)
        self.assertEqual(
            err, f"minkowski: error: {path}: certificate has no 'a' field\n"
        )

    def test_json_array_is_not_a_certificate(self):
        path = self.write("array.json", "[1, 2]")
        code, _, err = run(["check", path])
        self.assertEqual(code, 3)
        self.assertEqual(
            err,
            f"minkowski: error: {path}: a certificate must be a JSON object\n",
        )

    def test_claim_must_be_a_string(self):
        path = self.write("claim.json", '{"claim": 4}')
        code, _, err = run(["check", path])
        self.assertEqual(code, 3)
        self.assertIn("a certificate must have a string 'claim'", err)

    def test_stdin_label(self):
        code, _, err = run(["check", "-"], stdin_text="[]")
        self.assertEqual(code, 3)
        self.assertEqual(
            err, "minkowski: error: <stdin>: a certificate must be a JSON object\n"
        )

    def test_missing_certificate_file(self):
        missing = os.path.join(self.tmp, "nope.json")
        code, _, err = run(["check", missing])
        self.assertEqual(code, 3)
        self.assertIn(f"minkowski: error: {missing}: cannot read certificate:", err)

    def test_rectangular_entry_error_is_located(self):
        path = self.write("ragged.json", '{"claim": "det", "a": [[1, 2], [3]], "value": 0}')
        code, _, err = run(["check", path])
        self.assertEqual(code, 3)
        self.assertIn(
            f"{path}: a is not rectangular: row 1 has 1 entries, expected 2", err
        )


class CheckVerdicts(CliCase):
    def tampered(self):
        cert = report.cert_hnf(A, *row_hnf(A)[:2])
        cert["u"][0][0] += 1
        return cert

    def test_tampered_certificate_exits_one(self):
        path = self.write("tampered.json", report.json_text(self.tampered()))
        code, out, err = run(["check", path])
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        self.assertEqual(
            out.splitlines(),
            [
                "certificate: row HNF of 3 x 3 matrix",
                "  problem: u has determinant -2; a unimodular matrix needs +1 or -1",
                "  problem: u * a does not equal the claimed hnf",
                "  2 problems",
            ],
        )

    def test_tampered_certificate_json_verdict(self):
        path = self.write("tampered.json", report.json_text(self.tampered()))
        code, out, err = run(["check", "--json", path])
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertEqual(list(payload), ["claim", "ok", "problems"])
        self.assertEqual(payload["claim"], "hnf")
        self.assertIs(payload["ok"], False)
        self.assertEqual(
            payload["problems"],
            [
                "u has determinant -2; a unimodular matrix needs +1 or -1",
                "u * a does not equal the claimed hnf",
            ],
        )

    def test_degenerate_modulus_exits_one(self):
        cert = {
            "claim": "solve",
            "a": [[2, 0]],
            "b": [1],
            "consistent": False,
            "witness": [1],
            "modulus": 1,
        }
        path = self.write("badmod.json", report.json_text(cert))
        code, out, err = run(["check", path])
        self.assertEqual(code, 1)
        self.assertIn("modulus 1 divides everything", out)
        self.assertIn("  1 problem\n", out)

    def test_valid_certificate_json_verdict(self):
        path = self.write(
            "good.json", report.json_text(report.cert_det([[1, 2], [3, 4]], -2))
        )
        code, out, err = run(["check", "--json", path])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            out,
            '{\n  "claim": "det",\n  "ok": true,\n  "problems": []\n}\n',
        )


class Generate(CliCase):
    def test_gen_defaults(self):
        code, out, err = run(["gen"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(parse_matrix(out), random_matrix(1, "random", 3, 4))

    def test_gen_unimodular_literal(self):
        code, out, err = run(
            ["gen", "--seed", "7", "--kind", "unimodular", "--rows", "3", "--cols", "3"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(out, format_matrix([[-1, 1, 1], [1, -4, 0], [-2, -2, 3]]) + "\n")

    def test_gen_output_feeds_other_commands(self):
        code, out, err = run(["gen", "--seed", "3", "--kind", "unimodular", "--rows", "4", "--cols", "4"])
        self.assertEqual(code, 0)
        self.assertEqual(parse_matrix(out), random_matrix(3, "unimodular", 4, 4))
        code, hnf_out, err = run(["hnf", "-"], stdin_text=out)
        self.assertEqual(code, 0)
        self.assertIn("row HNF of 4 x 4 matrix", hnf_out)
        self.assertIn("rank 4", hnf_out)

    def test_gen_dependent(self):
        code, out, err = run(["gen", "--seed", "5", "--kind", "dependent", "--rows", "3", "--cols", "3"])
        self.assertEqual(code, 0)
        matrix = parse_matrix(out)
        self.assertEqual(matrix, random_matrix(5, "dependent", 3, 3))
        code, det_out, _ = run(["det", "-"], stdin_text=out)
        self.assertEqual(code, 0)
        self.assertIn("  det = 0", det_out)

    def test_gen_invalid_kind(self):
        code, _, err = run(["gen", "--kind", "weird"])
        self.assertEqual(code, 3)
        self.assertIn("invalid choice", err)

    def test_gen_rows_out_of_range(self):
        code, _, err = run(["gen", "--rows", "9"])
        self.assertEqual(code, 3)
        self.assertEqual(err, "minkowski: error: rows must be between 1 and 8\n")

    def test_gen_dependent_needs_two_rows(self):
        code, _, err = run(["gen", "--kind", "dependent", "--rows", "1"])
        self.assertEqual(code, 3)
        self.assertEqual(err, "minkowski: error: dependent needs at least 2 rows\n")

    def test_gen_unimodular_must_be_square(self):
        code, _, err = run(["gen", "--kind", "unimodular", "--rows", "2", "--cols", "3"])
        self.assertEqual(code, 3)
        self.assertEqual(
            err,
            "minkowski: error: unimodular matrices are square; rows must equal cols\n",
        )

    def test_gen_bad_seed(self):
        code, _, err = run(["gen", "--seed", "abc"])
        self.assertEqual(code, 3)
        self.assertIn("invalid int value", err)


class Demo(CliCase):
    def test_demo(self):
        code, out, err = run(["demo"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        claims = re.findall(r"(?m)^[1-7]\. ", out)
        self.assertEqual(len(claims), 7)
        self.assertIn("all 7 claims hold", out)
        self.assertEqual(out.strip().splitlines()[-1], "all 7 claims hold")

    def test_demo_reports_each_claim_as_holding(self):
        code, out, _ = run(["demo"])
        self.assertEqual(code, 0)
        self.assertEqual(out.count("\n   holds\n"), 7)


class Examples(CliCase):
    def test_examples_present(self):
        names = sorted(os.listdir(EXAMPLES))
        for name in (
            "basis.mat",
            "lattice.mat",
            "rhs.vec",
            "singular.mat",
            "unsolvable.mat",
            "unsolvable.vec",
            "modular.mat",
            "modular.vec",
        ):
            self.assertIn(name, names)

    def test_examples_round_trip_through_check(self):
        commands = [
            (["hnf", "examples/lattice.mat"], "row HNF of 3 x 3 matrix"),
            (["snf", "examples/lattice.mat"], "Smith normal form of 3 x 3 matrix"),
            (["lll", "examples/basis.mat"], "LLL reduction of 4 vectors in Z^4"),
            (
                ["solve", "examples/lattice.mat", "examples/rhs.vec"],
                "integer linear system with 3 equations in 3 unknowns",
            ),
            (
                ["solve", "examples/singular.mat", "examples/rhs.vec"],
                "integer linear system with 3 equations in 4 unknowns",
            ),
            (
                ["solve", "examples/unsolvable.mat", "examples/unsolvable.vec"],
                "integer linear system with 2 equations in 2 unknowns",
            ),
            (
                ["solve", "examples/modular.mat", "examples/modular.vec"],
                "integer linear system with 1 equations in 2 unknowns",
            ),
            (["kernel", "examples/singular.mat"], "integer kernel of 3 x 4 matrix"),
            (["det", "examples/lattice.mat"], "determinant of 3 x 3 matrix"),
        ]
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            for argv, target in commands:
                code, out, err = run(argv + ["--json"])
                self.assertEqual(code, 0, f"{argv}: {err}")
                self.assertEqual(err, "", argv)
                self.assertEqual(json.loads(out)["claim"], argv[0])
                code, verdict, err = run(["check", "-"], stdin_text=out)
                self.assertEqual(code, 0, f"{argv}: {verdict}{err}")
                self.assertEqual(verdict.splitlines()[0], f"certificate: {target}")
                self.assertEqual(verdict.splitlines()[-1], "  ok")
        finally:
            os.chdir(cwd)

    def test_lattice_example_is_the_classic_matrix(self):
        code, out, _ = run(["det", os.path.join(EXAMPLES, "lattice.mat")])
        self.assertEqual(code, 0)
        self.assertIn("det = -144", out)


if __name__ == "__main__":
    unittest.main()
