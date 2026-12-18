"""The command line: ten verbs and four exit codes.

Exit codes
  0  the command produced its answer; for `check`, the certificate survived
  1  `check` found a problem in a well-formed certificate
  2  an invariant inside minkowski broke
  3  the input is not a matrix, vector or certificate, a file cannot be read,
     or the command line itself is wrong
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, report
from .demo import run_demo
from .errors import InputError, InternalError
from .hnf import row_hnf
from .integer import kernel_basis, solve_integer
from .lll import lll_reduce
from .matrix import (
    determinant,
    format_matrix,
    parse_matrix,
    parse_vector,
)
from .oracle import verify
from .snf import smith_normal_form
from .synth import KINDS, random_matrix


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise InputError(message)


def _force_utf8():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _label(path):
    return "<stdin>" if path == "-" else path


def _read_text(path, what):
    if path == "-":
        try:
            return sys.stdin.read()
        except OSError as exc:
            raise InputError(f"cannot read standard input: {exc}") from None
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            return handle.read()
    except OSError as exc:
        reason = exc.strerror or str(exc)
        raise InputError(f"cannot read {what}: {reason}", path) from None
    except UnicodeDecodeError:
        raise InputError(f"cannot read {what}: not UTF-8 text", path) from None


def _read_matrix(path):
    return parse_matrix(_read_text(path, "matrix"), _label(path))


def _read_vector(path):
    return parse_vector(_read_text(path, "vector"), _label(path))


def _read_certificate(path):
    label = _label(path)
    text = _read_text(path, "certificate")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputError(
            f"not valid JSON: {exc.msg} (line {exc.lineno})", label
        ) from None


def _emit(text):
    sys.stdout.write(text + "\n")


def _cmd_hnf(args):
    a = _read_matrix(args.a)
    h, u, rank = row_hnf(a)
    if args.json:
        _emit(report.json_text(report.cert_hnf(a, h, u)))
    else:
        for line in report.hnf_lines(a, h, u, rank):
            _emit(line)
    return 0


def _cmd_snf(args):
    a = _read_matrix(args.a)
    d, u, v, rank = smith_normal_form(a)
    if args.json:
        _emit(report.json_text(report.cert_snf(a, d, u, v)))
    else:
        for line in report.snf_lines(a, d, u, v, rank):
            _emit(line)
    return 0


def _cmd_lll(args):
    basis = _read_matrix(args.basis)
    reduced, u = lll_reduce(basis)
    if args.json:
        _emit(report.json_text(report.cert_lll(basis, reduced, u)))
    else:
        for line in report.lll_lines(basis, reduced, u):
            _emit(line)
    return 0


def _cmd_solve(args):
    a = _read_matrix(args.a)
    b = _read_vector(args.b)
    solution = solve_integer(a, b)
    if args.json:
        _emit(report.json_text(report.cert_solve(a, b, solution)))
    else:
        for line in report.solve_lines(a, b, solution):
            _emit(line)
    return 0


def _cmd_kernel(args):
    a = _read_matrix(args.a)
    basis, dual, rank = kernel_basis(a)
    if args.json:
        _emit(report.json_text(report.cert_kernel(a, basis, dual)))
    else:
        for line in report.kernel_lines(a, basis, dual, rank):
            _emit(line)
    return 0


def _cmd_det(args):
    a = _read_matrix(args.a)
    value = determinant(a)
    if args.json:
        _emit(report.json_text(report.cert_det(a, value)))
    else:
        for line in report.det_lines(a, value):
            _emit(line)
    return 0


def _cmd_check(args):
    label = _label(args.cert)
    cert = _read_certificate(args.cert)
    try:
        problems = verify(cert)
    except InputError as exc:
        if exc.where:
            raise
        raise InputError(exc.message, label) from None
    claim = cert.get("claim") if isinstance(cert, dict) else None
    if args.json:
        payload = {"claim": claim, "ok": not problems, "problems": problems}
        _emit(report.json_text(payload))
    else:
        for line in report.check_lines(cert, problems):
            _emit(line)
    return 0 if not problems else 1


def _cmd_gen(args):
    matrix = random_matrix(args.seed, args.kind, args.rows, args.cols)
    text = format_matrix(matrix)
    if parse_matrix(text) != matrix:
        raise InternalError("generated matrix did not read back the same")
    _emit(text)
    return 0


def _cmd_demo(args):
    for line in run_demo():
        _emit(line)
    return 0


def _cmd_version(args):
    _emit(f"minkowski {__version__}")
    return 0


def _build_parser():
    parser = _Parser(
        prog="minkowski",
        description=(
            "Exact integer linear algebra on lattices: row Hermite normal form, "
            "Smith normal form, LLL basis reduction, integer linear systems "
            "and kernel bases, each with a certificate checked by an "
            "independent oracle."
        ),
    )
    sub = parser.add_subparsers(dest="verb", metavar="command")

    p = sub.add_parser("hnf", help="row Hermite normal form with the unimodular transform")
    p.add_argument("a", help="matrix file, or - for standard input")
    p.add_argument("--json", action="store_true", help="print a checkable certificate")
    p.set_defaults(handler=_cmd_hnf)

    p = sub.add_parser("snf", help="Smith normal form with both unimodular transforms")
    p.add_argument("a", help="matrix file, or - for standard input")
    p.add_argument("--json", action="store_true", help="print a checkable certificate")
    p.set_defaults(handler=_cmd_snf)

    p = sub.add_parser("lll", help="LLL-reduce a basis of a full-rank lattice")
    p.add_argument("basis", help="matrix file whose rows are the basis, or -")
    p.add_argument("--json", action="store_true", help="print a checkable certificate")
    p.set_defaults(handler=_cmd_lll)

    p = sub.add_parser("solve", help="solve A x = b over the integers, or produce an obstruction")
    p.add_argument("a", help="matrix file, or - for standard input")
    p.add_argument("b", help="right-hand side vector file, or - for standard input")
    p.add_argument("--json", action="store_true", help="print a checkable certificate")
    p.set_defaults(handler=_cmd_solve)

    p = sub.add_parser("kernel", help="basis of the integer kernel of a matrix")
    p.add_argument("a", help="matrix file, or - for standard input")
    p.add_argument("--json", action="store_true", help="print a checkable certificate")
    p.set_defaults(handler=_cmd_kernel)

    p = sub.add_parser("det", help="exact determinant of a square matrix")
    p.add_argument("a", help="square matrix file, or - for standard input")
    p.add_argument("--json", action="store_true", help="print a checkable certificate")
    p.set_defaults(handler=_cmd_det)

    p = sub.add_parser("check", help="verify a JSON certificate with the independent oracle")
    p.add_argument("cert", help="path to a certificate, or - for standard input")
    p.add_argument("--json", action="store_true", help="print the verdict as JSON")
    p.set_defaults(handler=_cmd_check)

    p = sub.add_parser("gen", help="write a deterministic random matrix")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--kind", choices=KINDS, default="random")
    p.add_argument("--rows", type=int, default=3)
    p.add_argument("--cols", type=int, default=4)
    p.set_defaults(handler=_cmd_gen)

    p = sub.add_parser("demo", help="run the seven checked claims")
    p.set_defaults(handler=_cmd_demo)

    p = sub.add_parser("version", help="print the version")
    p.set_defaults(handler=_cmd_version)

    return parser


def _run(argv):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "verb", None):
        raise InputError(
            "no command given; try 'minkowski --help' (commands: hnf, snf, lll, "
            "solve, kernel, det, check, gen, demo, version)"
        )
    return args.handler(args)


def main(argv=None):
    _force_utf8()
    if argv is None:
        argv = sys.argv[1:]
    try:
        return _run(argv)
    except InputError as exc:
        print(f"minkowski: error: {exc}", file=sys.stderr)
        return 3
    except InternalError as exc:
        print(f"minkowski: internal error: {exc}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    except BrokenPipeError:
        return 0
