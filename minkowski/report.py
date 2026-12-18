"""Human-readable reports, certificates and deterministic JSON text."""

from __future__ import annotations

import json

from .matrix import determinant, format_matrix, matvec, vector_text


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------------------
# Deterministic JSON: objects one key per line, scalar lists inline, lists of
# rows one row per line.  The result is ordinary JSON (json.loads accepts it).


def _render(value, level):
    pad = "  " * level
    inner = "  " * (level + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [
            f"{inner}{json.dumps(str(k))}: {_render(v, level + 1)}"
            for k, v in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list):
        if not value:
            return "[]"
        if all(not isinstance(item, (list, dict)) for item in value):
            return "[" + ", ".join(_render(item, level + 1) for item in value) + "]"
        items = [f"{inner}{_render(item, level + 1)}" for item in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise TypeError(f"cannot serialise {type(value).__name__} to JSON")


def json_text(value):
    return _render(value, 0)


def _rows(matrix):
    return [list(row) for row in matrix]


def _vectors(vectors):
    return [list(vector) for vector in vectors]


# ---------------------------------------------------------------------------
# Certificates (the JSON objects that `minkowski check` verifies)


def cert_hnf(a, h, u):
    return {"claim": "hnf", "a": _rows(a), "hnf": _rows(h), "u": _rows(u)}


def cert_snf(a, d, u, v):
    return {
        "claim": "snf",
        "a": _rows(a),
        "d": _rows(d),
        "u": _rows(u),
        "v": _rows(v),
    }


def cert_lll(basis, reduced, u):
    return {
        "claim": "lll",
        "basis": _rows(basis),
        "reduced": _rows(reduced),
        "u": _rows(u),
    }


def cert_kernel(a, basis, dual):
    return {
        "claim": "kernel",
        "a": _rows(a),
        "basis": _vectors(basis),
        "dual": _vectors(dual),
    }


def cert_solve(a, b, solution):
    cert = {
        "claim": "solve",
        "a": _rows(a),
        "b": list(b),
        "consistent": bool(solution.consistent),
    }
    if solution.consistent:
        cert["particular"] = list(solution.particular)
        cert["kernel"] = _vectors(solution.kernel)
        cert["dual"] = _vectors(solution.dual)
    else:
        cert["witness"] = list(solution.witness)
        cert["modulus"] = int(solution.modulus)
    return cert


def cert_det(a, value):
    return {"claim": "det", "a": _rows(a), "value": int(value)}


# ---------------------------------------------------------------------------
# Human-readable output


def _indented_block(text, indent="    "):
    return "\n".join(indent + line for line in text.splitlines())


def hnf_lines(a, h, u, rank):
    m, n = len(a), len(a[0])
    det_u = determinant(u)
    lines = [
        f"row HNF of {m} x {n} matrix",
        f"  rank {rank}, det(U) = {det_u}",
        "  H = U A:",
        _indented_block(format_matrix(h)),
        "  U:",
        _indented_block(format_matrix(u)),
    ]
    return lines


def snf_lines(a, d, u, v, rank):
    m, n = len(a), len(a[0])
    factors = [d[i][i] for i in range(rank)]
    if factors:
        factor_text = "invariant factors " + ", ".join(str(x) for x in factors)
    else:
        factor_text = "invariant factors: none (zero matrix)"
    lines = [
        f"Smith normal form of {m} x {n} matrix",
        f"  rank {rank}, {factor_text}",
        "  D = U A V:",
        _indented_block(format_matrix(d)),
        f"  U (det {determinant(u)}):",
        _indented_block(format_matrix(u)),
        f"  V (det {determinant(v)}):",
        _indented_block(format_matrix(v)),
    ]
    return lines


def lll_lines(basis, reduced, u):
    n, m = len(basis), len(basis[0])
    lines = [
        f"LLL-reduced basis (delta = 3/4) of {plural(n, 'vector')} in Z^{m}",
        f"  det(U) = {determinant(u)}",
        "  B' = U B:",
        _indented_block(format_matrix(reduced)),
        "  U:",
        _indented_block(format_matrix(u)),
    ]
    return lines


def solve_lines(a, b, solution):
    m, n = len(a), len(a[0])
    lines = [
        f"integer system A x = b: {plural(m, 'row')}, {plural(n, 'column')}"
    ]
    if solution.consistent:
        lines.append("  consistent")
        lines.append(
            f"  particular solution x0 = {vector_text(solution.particular)}"
        )
        count = len(solution.kernel)
        if count == 0:
            lines.append("  kernel basis: empty (the solution is unique)")
        else:
            lines.append(f"  kernel basis ({plural(count, 'vector')}):")
            lines.append(_indented_block(format_matrix(solution.kernel)))
            lines.append(f"  dual basis ({plural(count, 'vector')}):")
            lines.append(_indented_block(format_matrix(solution.dual)))
    else:
        lines.append("  no integer solution")
        lines.append(
            f"  witness y = {vector_text(solution.witness)}, "
            f"modulus {solution.modulus}"
        )
        product = matvec(
            [[a[i][j] for i in range(m)] for j in range(n)], solution.witness
        )
        value = sum(w * b_i for w, b_i in zip(solution.witness, b))
        if solution.modulus == 0:
            tail_a = "zero" if all(v == 0 for v in product) else "not zero"
            tail_b = "nonzero" if value != 0 else "zero"
            lines.append(
                f"  y^T A = {vector_text(product)}  ({tail_a})"
            )
            lines.append(f"  y^T b = {value}  ({tail_b})")
        else:
            q = solution.modulus
            lines.append(
                f"  y^T A = {vector_text(product)}  "
                f"(entries divisible by {q})"
            )
            lines.append(f"  y^T b = {value}  (not divisible by {q})")
    return lines


def kernel_lines(a, basis, dual, rank):
    m, n = len(a), len(a[0])
    kernel_rank = len(basis)
    lines = [
        f"integer kernel of {m} x {n} matrix",
        f"  rank {rank}, kernel rank {kernel_rank}",
    ]
    if kernel_rank == 0:
        lines.append("  the kernel is trivial: only the zero vector")
    else:
        lines.append(f"  basis ({plural(kernel_rank, 'vector')}):")
        lines.append(_indented_block(format_matrix(basis)))
        lines.append(f"  dual basis ({plural(kernel_rank, 'vector')}):")
        lines.append(_indented_block(format_matrix(dual)))
    return lines


def det_lines(a, value):
    n = len(a)
    return [f"determinant of {n} x {n} matrix", f"  det = {value}"]


# ---------------------------------------------------------------------------
# Checker output


def check_target(cert):
    claim = cert.get("claim")
    if claim == "hnf":
        a = cert.get("a")
        h = cert.get("hnf")
        if isinstance(a, list) and a and isinstance(h, list) and h:
            return f"row HNF of {len(a)} x {len(a[0])} matrix"
        return "row HNF certificate"
    if claim == "snf":
        a = cert.get("a")
        if isinstance(a, list) and a:
            return f"Smith normal form of {len(a)} x {len(a[0])} matrix"
        return "Smith normal form certificate"
    if claim == "lll":
        basis = cert.get("basis")
        if isinstance(basis, list) and basis and isinstance(basis[0], list):
            return (
                f"LLL reduction of {len(basis)} vectors in Z^{len(basis[0])}"
            )
        return "LLL reduction certificate"
    if claim == "kernel":
        a = cert.get("a")
        if isinstance(a, list) and a:
            return f"integer kernel of {len(a)} x {len(a[0])} matrix"
        return "integer kernel certificate"
    if claim == "solve":
        a = cert.get("a")
        if isinstance(a, list) and a:
            return (
                f"integer linear system with {len(a)} equations in "
                f"{len(a[0])} unknowns"
            )
        return "integer linear system certificate"
    if claim == "det":
        a = cert.get("a")
        if isinstance(a, list) and a:
            return f"determinant of {len(a)} x {len(a[0])} matrix"
        return "determinant certificate"
    return "certificate"


_CHECK_NOTES = {
    "hnf": "U is unimodular, H = U A, and H satisfies the row HNF conditions",
    "snf": "U and V are unimodular, U A V = D, and D is diagonal with positive invariant factors d1 | d2 | ...",
    "lll": "B' = U B, U is unimodular, and B' satisfies size reduction and the Lovasz condition (delta = 3/4)",
    "kernel": "A K = 0, W^T K = I, and the basis count matches n - rank(A)",
    "det": "independent Bareiss elimination agrees",
}


def _note_for(cert):
    claim = cert.get("claim")
    if claim == "solve":
        if cert.get("consistent") is True:
            return (
                "A x0 = b, A K = 0, W^T K = I, and the kernel count matches "
                "n - rank(A)"
            )
        return "the witness separates b from the column lattice of A"
    return _CHECK_NOTES.get(claim)


def check_lines(cert, problems):
    lines = [f"certificate: {check_target(cert)}"]
    if problems:
        for problem in problems:
            lines.append(f"  problem: {problem}")
        lines.append(f"  {plural(len(problems), 'problem')}")
    else:
        note = _note_for(cert)
        if note:
            lines.append(f"  {note}")
        lines.append("  ok")
    return lines
