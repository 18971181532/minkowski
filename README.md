# minkowski

[![tests](https://github.com/18971181532/minkowski/actions/workflows/tests.yml/badge.svg)](https://github.com/18971181532/minkowski/actions/workflows/tests.yml)

**Exact integer linear algebra on lattices: Hermite and Smith normal forms, LLL basis reduction, integer linear systems and kernel bases — every answer carrying a certificate that a second implementation tries to refute.**

`minkowski` works on integer matrices and integer vectors. Every number on every path is an exact Python `int` (a `fractions.Fraction` only inside Gram–Schmidt, the rank computation and the unimodular inverse); decimals are refused on input, never rounded. There are no runtime dependencies, no floating point and no configuration.

Each result can be emitted as a small JSON **certificate**. `minkowski check` re-verifies that certificate with an **independent oracle** (`oracle.py`) that shares no arithmetic with the solvers: its own multiplication, matrix-vector product, Bareiss determinant, rational rank, exact Gram–Schmidt, and its own predicates for Hermite form, Smith form and LLL reduction.

![The minkowski pipeline](docs/pipeline.svg)

## What it computes

All outputs below are real runs on the files in [`examples/`](examples).

| Operation | Command | Measured result |
| --- | --- | --- |
| Row Hermite normal form | `hnf examples/lattice.mat` | `H = [2 4 4; 0 6 0; 0 0 12]`, `rank 3`, `det(U) = -1` |
| Smith normal form | `snf examples/lattice.mat` | `D = diag(2, 6, 12)`, invariant factors `2, 6, 12`, `U (det -1)`, `V (det 1)` |
| LLL basis reduction | `lll examples/basis.mat` | 4 vectors in `Z^4`, `det(U) = -1`; longest squared row length `29 -> 1` |
| Integer system, solvable | `solve examples/singular.mat examples/rhs.vec` | `x0 = [11, -18, 18, 0]`, kernel rank 2, dual basis `[0 1 1 0]`, `[0 0 0 1]` |
| Modular witness | `solve examples/lattice.mat examples/rhs.vec` | `y = [2, -1, -1]`, modulus 6; `y^T A = [0, 6, 12]`, `y^T b = -9` |
| Exact witness | `solve examples/unsolvable.mat examples/unsolvable.vec` | `y = [1, -2]`, modulus 0; `y^T A = [0, 0]`, `y^T b = 1` |
| Integer kernel | `kernel examples/singular.mat` | `rank 2, kernel rank 2`, 2 basis vectors and their dual basis (2 vectors) |
| Exact determinant | `det examples/lattice.mat` | `det = -144` |
| Seeded matrix | `gen --seed 7 --kind unimodular --rows 3 --cols 3` | `[-1 1 1; 1 -4 0; -2 -2 3]` |
| Certificate check | `check cert.json` | `ok`, exit 0; a tampered certificate prints 2 problems and exits 1 |
| Self-checking demo | `demo` | seven claims, each re-checked while it runs: `all 7 claims hold` |

## Requirements and installation

* **Python 3.10 or newer** (tested on 3.10, 3.11, 3.12 and 3.13).
* **Zero runtime dependencies** — only the standard library (`argparse`, `fractions`, `json`, `math`, `re`, `sys`, `unittest`).
* No network access at any point; no environment variables; no configuration files.

Run in place, without installing anything:

```console
$ git clone https://github.com/18971181532/minkowski.git
$ cd minkowski
$ python -m minkowski version
minkowski 1.0.0
$ python run_tests.py
...
Ran 415 tests in 1.239s

OK
$ python -m minkowski demo
...
all 7 claims hold
```

Optionally install the console command (the distribution is named `minkowski-exact` so it does not shadow the unrelated PyPI package `minkowski`; the import package and the command are both `minkowski`):

```console
$ python -m pip install .
$ minkowski version
minkowski 1.0.0
```

## Usage

### Row Hermite normal form

```console
$ python -m minkowski hnf examples/lattice.mat
row HNF of 3 x 3 matrix
  rank 3, det(U) = -1
  H = U A:
     2   4   4
     0   6   0
     0   0  12
  U:
     1   0   0
    -1   3   2
     3  -4  -3
```

`H = U A` with `U` unimodular (`det(U) = ±1`). `H` has zero rows at the bottom, positive pivots in strictly increasing columns, zeros to the left of every pivot, and entries above each pivot reduced to `0 <= H[k][j] < H[i][j]`. These rules make `H` the unique canonical representative of the row lattice of `A`, so reducing `H` again returns `H` with `U = I`.

### Smith normal form

```console
$ python -m minkowski snf examples/lattice.mat
Smith normal form of 3 x 3 matrix
  rank 3, invariant factors 2, 6, 12
  D = U A V:
     2   0   0
     0   6   0
     0   0  12
  U (det -1):
     1   0   0
     2  -1  -1
     3  -4  -3
  V (det 1):
     1  -2   2
     0   1  -2
     0   0   1
```

`D = U A V` with `U` and `V` unimodular. `D` is diagonal with positive invariant factors `d1 | d2 | ... | dr` followed by zeros; `r = rank(A)` and, for a nonsingular square matrix, `|det A| = d1 * ... * dr` (`144 = 2 * 6 * 12` here). The Smith form is the workhorse: integer systems, integer kernels and their dual bases all go through it.

### LLL basis reduction

```console
$ python -m minkowski lll examples/basis.mat
LLL-reduced basis (delta = 3/4) of 4 vectors in Z^4
  det(U) = -1
  B' = U B:
     0   0   1   0
     0   0   0  -1
     1   0   0   0
     0  -1   0   0
  U:
     0   0   1   2
     0   1   2   4
     0   0   3   5
     1  -1  -1  -3
```

The input rows must be linearly independent and there must be at least as many columns as rows (`n <= m`). `delta` satisfies `0 < delta <= 1` and defaults to `3/4`. Gram–Schmidt is computed with `Fraction`; the nearest integer in size reduction is `floor(x + 1/2)`, so ties always break the same way and the reduced basis is deterministic. `B' = U B` with `U` unimodular, `|mu[i][j]| <= 1/2` for `j < i`, and `||b*_i||^2 >= (delta - mu[i][i-1]^2) ||b*_{i-1}||^2`.

### Integer linear systems and witnesses

A system `A x = b` has three possible answers, and each comes with data that proves it:

```console
$ python -m minkowski solve examples/singular.mat examples/rhs.vec
integer system A x = b: 3 rows, 4 columns
  consistent
  particular solution x0 = [11, -18, 18, 0]
  kernel basis (2 vectors):
    -2   4  -3   0
     0   0   0   1
  dual basis (2 vectors):
    0  1  1  0
    0  0  0  1
```

```console
$ python -m minkowski solve examples/lattice.mat examples/rhs.vec
integer system A x = b: 3 rows, 3 columns
  no integer solution
  witness y = [2, -1, -1], modulus 6
  y^T A = [0, 6, 12]  (entries divisible by 6)
  y^T b = -9  (not divisible by 6)
```

```console
$ python -m minkowski solve examples/unsolvable.mat examples/unsolvable.vec
integer system A x = b: 2 rows, 2 columns
  no integer solution
  witness y = [1, -2], modulus 0
  y^T A = [0, 0]  (zero)
  y^T b = 1  (nonzero)
```

```console
$ python -m minkowski solve examples/modular.mat examples/modular.vec
integer system A x = b: 1 row, 2 columns
  no integer solution
  witness y = [1], modulus 2
  y^T A = [2, 0]  (entries divisible by 2)
  y^T b = 1  (not divisible by 2)
```

How the three cases arise: the Smith form `D = U A V` turns `A x = b` into `D y = c` with `c = U b` and `x = V y`.

* If `c_i != 0` for some `i >= rank(A)`, there is no rational solution. The row `w = U[i]` of the Smith transform satisfies `w A = 0` and `w b = c_i != 0`: an **exact witness** (modulus 0).
* Otherwise, if `d_i` does not divide `c_i` for some `i < rank(A)`, a rational solution exists but no integer one. The same row `w = U[i]` satisfies `w A = d_i * (row i of V^{-1})`, so every entry of `w A` is divisible by `q = d_i > 1`, while `w b = c_i` is not: a **modular witness** (modulus `q`).
* Otherwise `x0 = V (c_1/d_1, ..., c_r/d_r, 0, ..., 0)` is an integer solution. The last `n - r` columns of `V` form the kernel basis `K`; the corresponding rows of `V^{-1}` form the dual basis `W` with `W^T K = I`. That identity makes `K` a saturated (primitive) basis of the full integer kernel, so **every** integer solution is `x0 + K t` with `t` integral.

A witness is a proof: if `A x = b` had an integer solution, then `y^T A x = y^T b`; with modulus 0 the left side is 0 while `y^T b != 0`, and with modulus `q` the left side is divisible by `q` while `y^T b` is not.

### Integer kernel

```console
$ python -m minkowski kernel examples/singular.mat
integer kernel of 3 x 4 matrix
  rank 2, kernel rank 2
  basis (2 vectors):
    -2   4  -3   0
     0   0   0   1
  dual basis (2 vectors):
    0  1  1  0
    0  0  0  1
```

`kernel_basis(A)` returns `(basis, dual, rank)` where `A K = 0`, `W^T K = I` and `len(basis) = n - rank(A)`. A trivial kernel prints `the kernel is trivial: only the zero vector`.

### Exact determinant

```console
$ python -m minkowski det examples/lattice.mat
determinant of 3 x 3 matrix
  det = -144
```

Fraction-free Bareiss elimination: every division is exact and checked, so the determinant stays in Python integers from start to finish.

### Certificates and the checker

Every solver verb accepts `--json` and prints a certificate instead of prose:

```console
$ python -m minkowski hnf examples/lattice.mat --json > cert.json
$ cat cert.json
{
  "claim": "hnf",
  "a": [
    [2, 4, 4],
    [-6, 6, 12],
    [10, -4, -16]
  ],
  "hnf": [
    [2, 4, 4],
    [0, 6, 0],
    [0, 0, 12]
  ],
  "u": [
    [1, 0, 0],
    [-1, 3, 2],
    [3, -4, -3]
  ]
}
$ python -m minkowski check cert.json
certificate: row HNF of 3 x 3 matrix
  U is unimodular, H = U A, and H satisfies the row HNF conditions
  ok
```

Damage one entry of `U` and the checker says exactly what breaks:

```console
$ python -c "import json; c=json.load(open('cert.json')); c['u'][0][0]+=1; json.dump(c,open('bad.json','w'))"
$ python -m minkowski check bad.json
certificate: row HNF of 3 x 3 matrix
  problem: u has determinant -2; a unimodular matrix needs +1 or -1
  problem: u * a does not equal the claimed hnf
  2 problems
$ echo $?
1
```

`check --json` turns the verdict into data:

```json
{
  "claim": "hnf",
  "ok": false,
  "problems": ["u has determinant -2; a unimodular matrix needs +1 or -1", "u * a does not equal the claimed hnf"]
}
```

The JSON is ordinary JSON (any parser accepts it) rendered deterministically: object keys in insertion order with one key per line, scalar lists inline, lists of rows one row per line.

| Claim | Produced by | Fields | What the oracle checks |
| --- | --- | --- | --- |
| `hnf` | `row_hnf` | `a`, `hnf`, `u` | `det(u) = ±1`; `u * a = hnf`; zero rows last; pivots positive, columns increasing; `0 <= entry above pivot < pivot` |
| `snf` | `smith_normal_form` | `a`, `d`, `u`, `v` | `det(u)`, `det(v) = ±1`; `u * a * v = d`; `d` diagonal; positive `d1 \| d2 \| ... \| dr`; zero diagonal entries last |
| `lll` | `lll_reduce` | `basis`, `reduced`, `u` | `det(u) = ±1`; `u * basis = reduced`; reduced rows independent; `\|mu[i][j]\| <= 1/2`; Lovász condition with delta `3/4` |
| `kernel` | `kernel_basis` | `a`, `basis`, `dual` | `a * k = 0` for every vector; `W^T K = I`; vector count matches `n - rank(a)` |
| `solve` | `solve_integer` | `a`, `b`, `consistent`, then `particular`/`kernel`/`dual` or `witness`/`modulus` | consistent: `a * x0 = b`, `a * k = 0`, `W^T K = I`, kernel count `n - rank(a)`; modulus 0: `y^T A = 0` and `y^T b != 0`; modulus `q >= 2`: `q` divides every `y^T A` entry and not `y^T b`; modulus 1 or negative is refused |
| `det` | `determinant` | `a`, `value` | `a` square, `value` an integer, independent Bareiss elimination agrees |

![Six certificates, six sets of identities](docs/identities.svg)

A well-formed certificate with a false claim returns a list of problems. A malformed certificate (missing field, wrong type, ragged matrix, unknown claim) raises an input error and exits with code 3. The oracle imports nothing from the package beyond the two exception classes; it even computes rank by rational Gauss–Jordan and Gram–Schmidt from scratch.

### Deterministic generator

`gen` writes a matrix built by a small 64-bit LCG written in the package (not Python's `random`), so a seed, kind and shape give the same matrix on every platform.

| Kind | Guarantee |
| --- | --- |
| `random` | square or rectangular, entries between `-9` and `9` |
| `dependent` | at least 2 rows; last row is a fixed integer combination of the earlier rows, so the row rank is strictly smaller than the row count |
| `unimodular` | square; built from row swaps and integer row additions, so `det = ±1` by construction |

```console
$ python -m minkowski gen --seed 7 --kind unimodular --rows 3 --cols 3
-1   1   1
 1  -4   0
-2  -2   3
```

`--rows` and `--cols` accept 1 through 8; defaults are `--seed 1 --kind random --rows 3 --cols 4`.

### The demo

`python -m minkowski demo` runs seven claims and re-checks each one while it runs; if any assertion fails it raises instead of printing success.

```console
$ python -m minkowski demo
minkowski demo — seven claims, each one checkable

1. row HNF is canonical and comes with a unimodular transform
   [2 4 4; -6 6 12; 10 -4 -16] reduces to [2 4 4; 0 6 0; 0 0 12] (rank 3) with det(U) = -1;
   reducing H again leaves it unchanged with U = I; the oracle confirms H = U A, det(U) = +-1 and every canonical condition
   holds

2. Smith normal form separates the lattice into invariant factors
   the same matrix has D = [2 0 0; 0 6 0; 0 0 12]: invariant factors 2, 6, 12 with 2 | 6 | 12;
   |det A| = 144 = 2 * 6 * 12, and the oracle confirms U A V = D with both U and V unimodular
   holds

3. LLL turns a scrambled unimodular basis into short vectors
   seed 3: [-1 -1 2 -1; 0 0 -2 -1; 2 0 -5 0; -1 0 3 0], largest squared row length 29, reduces to [0 0 1 0; 0 0 0 -1; 1 0 0 0; 0 -1 0 0];
   the largest squared length drops to 1, det(U) = -1, and the oracle confirms B' = U B with U unimodular, size reduction and the Lovasz condition
   holds

4. an integer system is solved through the Smith form, with a verified kernel
   A = [2 4 4; -6 6 12; 1 2 2], b = [10, 0, 5]: x0 = [5, -5, 5], kernel generated by [-2, 4, -3];
   the dual vector [0, 1, 1] satisfies W^T K = 1, and the oracle checks A x0 = b, A K = 0, W^T K = I and the count n - rank(A) = 1
   holds

5. an unsolvable integer system comes with a separating witness
   2*x = 1 has no integer solution: y = [1] gives y A = [2, 0], divisible by 2, while y b = 1 is not;
   [2 4; 1 2] x = [1; 0] has no rational solution: y = [1, -2] gives y A = [0, 0] and y b = 1;
   the oracle confirms both witnesses, so neither system has a solution
   holds

6. HNF, SNF and the determinant agree on seeded matrices
   12 seeded random square matrices (sizes 1..4): every certificate verifies and rank(HNF) = rank(SNF) in all 12 cases;
   all 12 are nonsingular and in each case |det A| equals the product of the invariant factors;
   8 seeded dependent square matrices all have det 0 and a zero invariant factor;
   12 seeded unimodular matrices all have HNF = I, SNF = I and |det| = 1, every certificate verified
   holds

7. the checker notices a damaged certificate
   adding 1 to one entry of U turns det(U) from -1 into -2 and breaks U A = H, giving 2 problems,
   the first being: u has determinant -2; a unimodular matrix needs +1 or -1
   holds

all 7 claims hold
```

## Command reference

| Command | Arguments | Output |
| --- | --- | --- |
| `hnf` | `A [--json]` | row HNF `H`, transform `U`, rank |
| `snf` | `A [--json]` | diagonal `D`, transforms `U`, `V`, rank, invariant factors |
| `lll` | `B [--json]` | reduced basis `B'`, transform `U` |
| `solve` | `A b [--json]` | particular solution + kernel + dual, or a witness + modulus |
| `kernel` | `A [--json]` | kernel basis, dual basis, rank |
| `det` | `A [--json]` | exact determinant |
| `check` | `CERT [--json]` | verdict for a JSON certificate; exit 1 if it has problems |
| `gen` | `[--seed N] [--kind random\|dependent\|unimodular] [--rows R] [--cols C]` | deterministic matrix as text |
| `demo` | — | seven checked claims |
| `version` | — | `minkowski 1.0.0` |

Any file argument may be `-` to read from standard input. The console script `minkowski` and `python -m minkowski` are the same program.

### Input format

A matrix is one row per line, entries separated by whitespace. A vector is the same format without row boundaries: all tokens are read in order. Blank lines are ignored, and `#` starts a comment that runs to the end of the line. Only tokens matching `^[+-]?[0-9]+$` are accepted, so `1.5`, `2e3`, words and commas are rejected with a location (`file:line` for files, `line N` without a filename, `<stdin>:N` on standard input). Files are read as UTF-8, with an optional byte-order mark.

```console
$ printf '1 2\n3 x\n' > bad.mat
$ python -m minkowski hnf bad.mat
minkowski: error: bad.mat:2: expected an integer, got 'x'
$ printf '1 2 3\n4 5\n' > ragged.mat
$ python -m minkowski hnf ragged.mat
minkowski: error: ragged.mat:2: row 2 has 2 entries, row 1 had 3
$ python -m minkowski det examples/singular.mat
minkowski: error: determinant needs a square matrix
$ python -m minkowski check examples/lattice.mat
minkowski: error: examples/lattice.mat: not valid JSON: Expecting value (line 1)
```

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | the command produced its answer; for `check`, the certificate survived |
| `1` | `check` found one or more problems in a well-formed certificate |
| `2` | an invariant inside `minkowski` broke (`InternalError`) — a bug, not bad input |
| `3` | unreadable input, malformed matrix/vector/certificate, or a bad command line |

A false claim is data, not an exception: the oracle returns a list of problems, `check` prints them and exits 1. Messages on standard error are always prefixed `minkowski: error: ` (or `minkowski: internal error: `).

## Why the checks are enough

The oracle never re-runs the solvers; it only checks identities that pin each answer down:

* **hnf** — `U` unimodular, `U A = H`, and `H` obeys the defining conditions. A unimodular `U` keeps the row lattice, and those conditions determine at most one matrix per lattice, so `H` is the canonical form of `A`'s row lattice.
* **snf** — `U A V = D` with `U`, `V` unimodular and `D` diagonal with positive divisibility chain. Divisibility forces `D` to be the Smith form, so the invariant factors are correct, not merely some diagonal equivalent.
* **lll** — `B' = U B` with `U` unimodular (same lattice), independent rows, size reduction and the Lovász condition. Those are exactly the definition of a `3/4`-LLL-reduced basis.
* **kernel** — `A K = 0` puts the span of `K` inside the kernel; `W^T K = I` proves the rows of `K` are independent and primitive, so `|basis| = n - rank(A)` forces it to be the whole integer kernel.
* **solve** — a consistent certificate is an actual solution plus a proven-complete kernel. An inconsistent certificate is a witness `y` whose modular or exact separation makes `A x = b` impossible for any integer `x`.
* **det** — a second, independently written Bareiss determinant must agree entry for entry.

The oracle lives in one file, [`minkowski/oracle.py`](minkowski/oracle.py), and imports only `fractions` and the two exception names from `errors.py`.

## Tests

```console
$ python run_tests.py
...
Ran 415 tests in 1.239s

OK
```

The suite is plain `unittest` (no test framework to install) and is split by module:

| Module | Tests | Covers |
| --- | --- | --- |
| `tests/test_matrix.py` | 43 | parsing, formatting and located errors; products; Bareiss determinant; unimodular inverse |
| `tests/test_hnf.py` | 24 | canonical conditions, transform, idempotence, seeded matrices |
| `tests/test_snf.py` | 24 | invariant factors, both transforms, seeds, unimodular invariance |
| `tests/test_lll.py` | 28 | nearest-integer ties, Gram–Schmidt, reduction, delta, seeded bases |
| `tests/test_integer.py` | 30 | solvable systems, modular and exact witnesses, kernels, completeness |
| `tests/test_oracle.py` | 82 | each verifier on valid, tampered and malformed certificates; independence of the oracle source |
| `tests/test_report.py` | 46 | certificates, deterministic JSON, text reports, checker lines |
| `tests/test_synth.py` | 37 | LCG determinism, the three matrix kinds, shape bounds |
| `tests/test_cli.py` | 72 | all ten verbs, stdin, `--json` round trips through `check`, exit codes 0/1/2/3, examples |
| `tests/test_properties.py` | 29 | seeded cross-module invariants: HNF under unimodular row ops, SNF under equivalence and scaling, LLL fixed points, kernel reconstruction |

CI runs the same suite, the demo and the exit-code checks on Ubuntu, macOS and Windows across Python 3.10–3.13 (`.github/workflows/tests.yml`).

## Project layout

```
minkowski/
├── minkowski/
│   ├── __init__.py      version 1.0.0
│   ├── __main__.py      python -m minkowski
│   ├── errors.py        InputError (exit 3) and InternalError (exit 2)
│   ├── matrix.py        parse/format, matrix products, Bareiss determinant, inverse_unimodular
│   ├── hnf.py           row_hnf: H = U A, canonical row Hermite form
│   ├── snf.py           smith_normal_form: D = U A V, invariant factors
│   ├── lll.py           lll_reduce, gram_schmidt, nearest_integer (exact Fractions)
│   ├── integer.py       solve_integer, kernel_basis, Solution
│   ├── oracle.py        independent verifier: verify, supported_claims
│   ├── report.py        certificate builders, deterministic json_text, text reports
│   ├── synth.py         Lcg, random_matrix (random, dependent, unimodular)
│   ├── demo.py          run_demo: seven claims, each re-checked
│   └── cli.py           ten verbs and four exit codes
├── examples/            8 sample inputs: lattice, singular, basis, modular, unsolvable (.mat/.vec)
├── docs/                pipeline.svg, identities.svg
├── tests/               support.py and the ten test modules
├── run_tests.py         unittest discovery entry point
├── pyproject.toml       distribution minkowski-exact, console script minkowski
├── LICENSE              MIT
└── README.md
```

## Design notes and limits

* **No floating point anywhere.** Matrices are lists of Python `int`; `Fraction` appears only inside Gram–Schmidt, the rank computation and `inverse_unimodular`. No size cap: Python integers are arbitrary precision and the algorithms are bounded only by time and memory.
* **LLL inputs must be full row rank** (`n <= m`, independent rows). Dependent rows raise `InputError("basis rows are linearly dependent")` instead of silently reducing a smaller lattice. `delta` must satisfy `0 < delta <= 1`.
* **HNF is the row form**, not the column form. SNF returns both transforms in full; certificates carry the input and the transforms, so their size grows like `O(n^2)` entries, all exact.
* **The oracle is a second implementation, not a proof assistant.** It is written independently and tested against tampering, but it shares the specification (and the Python runtime) with the solvers; what it removes is the risk of a bug in the solvers being invisible.
* **Witnesses can be large** when the Smith transform has large entries; they are exact integers, so they stay verifiable even when they are big.
* **Platforms.** Developed and CI-tested on Linux, macOS and Windows with Python 3.10–3.13. The CLI forces UTF-8 output so `±`, `—` and matrix alignment survive any console code page; input files are read as UTF-8 (BOM tolerated).

## License

MIT — see [LICENSE](LICENSE).
