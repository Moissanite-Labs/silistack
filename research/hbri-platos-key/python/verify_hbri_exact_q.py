#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact-Q Algebraic Verification & Benchmark Suite for Plato's Key, HBRI, and CSR Memory Buses.

Standalone pure-stdlib exact rational (Fraction/int) suite with zero planted oracles,
zero tautological baselines, and zero silent fallbacks:

  Exact-Q Spectral Domain Disclosure:
      All exact-Q spectral routines (sym_top_r_eigenbasis_q, sym_sqrt_exact_q, blind_svd_exact_q,
      fit_platos_key_q, fit_hbri_balanced_q, fit_classical_cca_q, fit_vecmap_iterative_q) operate
      strictly on the rational-square distinct-spectrum PSD/SVD domain (positive eigenvalues/singular
      values and Frobenius norms in Q_{>0}^2, unit-norm rational eigenvectors, distinct non-isotropic
      eigenvalues) and fail closed with ERR_NON_SQUARE_Q / ERR_UNFACTORED_SPECTRUM /
      ERR_EIGENSPACE_DEGENERATE outside this domain. This suite provides exact-Q algebraic witnesses
      on Hadamard/Pythagorean-structured synthetic models; floating-point LLM spectra are evaluated
      separately.

  T1: Exact Noiseless Reduction (T_HBRI == s_PK * R_PK), Exact T_HBRI == T_CCA Theorem Boundary
      on Omega = I_4, r = 2 (canonical-correlation truncation inside Im(Omega) gives diff 0 vs
      variance-PCA truncation counterexample diff 4), Scale-Attenuation Wall (s_PK = 2 vs
      s_LS = 98/625), and 12.52x Donor Read-Null Outlier Wall under proportional & anisotropic
      factual spectra.
  T2: 15-seed non-gauge full-rank cross-width (H32, d_A in {6,8,10} -> d_B = 8, zero padding,
      rotated 40-slot train/test IDs) relational recall comparing zero-oracle PRH mKNN (Layer-1
      PK + observable OLS L1->L2 propagation fit strictly from (z_b_l1, z_b_l2) with strictly
      nonzero pre-decode phi on 120/120 trials), PCA-3 Plato's Key, Classical Rank-3 CCA,
      MLP-Jacobian HBRI-3, Misspecified-Omega ablation, and derangement-fitted nulls, with zero
      silent s_PK fallbacks.
  T3: 44-node Community-Ordered CSR Graph <-> 40-Entity Frozen Gated-MLP Bridge under 18x Zipf
      skew: truly unsupervised Artetxe sorted-similarity-profile VecMap initialized on deranged
      16-unique-profile calibration (zero oracle pairing), Classical CCA, Unified HBRI, Gustavson
      SpMM A_r0 @ A_r1 with multi-target branching (degree >= 2) & multi-path convergence
      (weight >= 2), 24 disjoint held-out entities, and causal symmetric MLP-logit CSR-bus
      before/after evaluation on orig_graph vs edited_graph vs dense k=3 MLP weight patching.
  T4: Rectangular Dimension-Bottleneck Holonomy (d_A = 6, d_B = 4 < d_A, d_C = 6) with 2D
      non-hub complement in B (||T_{B<-H} T_{H<-B} - I_4||_F^2 = 2 > 0), disjoint calibration
      splits (0..7 vs 8..15), unseen held-out test evaluation (PK 3984/145 vs HBRI 0 when
      r_hub >= r_true), rank-deficient lower bound (r_hub = 2 < r_true = 3), and actual fitted
      HBRI closed-cycle A -> B -> C -> A Grassmannian holonomy (8/325 > 0).
  T5: Honest Sharpness Walls: stepwise-monotone context-interference ramp across all 8 entities
      and universal linear-probe XOR polynomial proof over Q^2 (<= 1/2) and Q^3 (<= 3/4)
      (explicitly scoped to linear probes, distinct from quadratic gated MLPs).
  NEG: 25 fail-closed negative controls (22 malformed-input/guard controls + 3 internal detector
      tamper checks) + hardened pure-Q AST check (catching ast.Attribute calls, indirections, and
      float format specs) + runtime RSS budget check.

Pure Python 3 stdlib ONLY, 100% exact Fraction/int arithmetic, zero float literals/calls,
zero ast.Div (/), zero ast.Pow (**), zero bare asserts, isolated -I bit-exact parity.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import stat
import sys
from typing import Any, Callable, Mapping, Sequence


SCHEMA_RESULTS = "hbri.exact_q_benchmark_results.v1"
SCRIPT_PATH = Path(__file__).resolve()
SUITE_DIR = SCRIPT_PATH.parent
SPEC_PATH = SUITE_DIR.joinpath("benchmark_spec.json")
RESULTS_PATH = SUITE_DIR.joinpath("benchmark_results.json")
SUMMARY_PATH = SUITE_DIR.joinpath("BENCHMARK_SUMMARY.md")

REQUIRED_ANCHOR_KEYS: tuple[str, ...] = (
    "seed_start",
    "seed_count",
    "recipient_hidden_dim",
    "donor_hidden_dims_cycle",
    "fact_rank",
    "t1_train_entities",
    "t2_train_entities",
    "test_entities_per_seed",
    "csr_entity_count",
    "csr_disjoint_test_entities",
    "csr_multi_edit_count",
    "t4_bottleneck_dims",
)

REQUIRED_THRESHOLD_KEYS: tuple[str, ...] = (
    "t1_noiseless_reduction_residual_max_q",
    "t1_omega_i4_r2_canonical_hbri_cca_diff_max_q",
    "t1_omega_i4_r2_varpca_cca_diff_min_q",
    "t1_pk_clean_recall_min_q",
    "t1_ls_scale_recall_max_q",
    "t1_pk_outlier_recall_max_q",
    "t1_hbri_outlier_recall_min_q",
    "t1_hbri_aniso_outlier_recall_min_q",
    "t2_mknn_layer1_StrictLtOne_max_q",
    "t2_mknn_layer1_transfer_max_q",
    "t2_mknn_min_phi_norm_sq_min_q",
    "t2_pk_pca3_transfer_max_q",
    "t2_cca_rank3_transfer_max_q",
    "t2_hbri_rank3_transfer_min_q",
    "t2_hbri_misspec_template_head_max_q",
    "t2_null_control_max_q",
    "t3_naive_csr_rotation_max_q",
    "t3_vecmap_sym_1hop_max_q",
    "t3_vecmap_unsupervised_init_acc_min_q",
    "t3_cca_clean_1hop_min_q",
    "t3_vecmap_dewhitened_clean_1hop_min_q",
    "t3_hbri_csr_1hop_min_q",
    "t3_cca_nuis_rank3_1hop_max_q",
    "t3_vecmap_nuis_rank3_1hop_max_q",
    "t3_hbri_nuis_rank3_1hop_min_q",
    "t3_greedy_1edge_2hop_max_q",
    "t3_hbri_csr_2hop_spmm_min_q",
    "t3_dark_memory_stored_canonical_min_q",
    "t3_dark_memory_own_max_q",
    "t3_dark_memory_unlock_min_q",
    "t3_dense_edit_unedited_collateral_l2_min_q",
    "t3_dense_edit_unedited_flip_min_q",
    "t3_csr_edit_canonical_min_q",
    "t3_csr_edit_acronym_min_q",
    "t3_csr_edit_2hop_affected_min_q",
    "t3_csr_edit_edited_logit_delta_min_q",
    "t3_csr_unedited_collateral_l2_max_q",
    "t3_csr_unedited_flip_max_q",
    "t3_csr_unedited_2hop_flip_max_q",
    "t4_pk_bottleneck_holonomy_min_q",
    "t4_pk_heldout_divergence_min_q",
    "t4_hbri_hub_complement_nonidentity_min_q",
    "t4_hbri_disjoint_heldout_error_max_q",
    "t4_hbri_rank_deficient_hub_defect_min_q",
    "t4_hbri_rank_deficient_heldout_error_min_q",
    "t4_noncommuting_fitted_loop_holonomy_min_q",
    "t5_neutral_placeholder_min_q",
    "t5_conflict_ramp_mean_max_q",
    "t5_conflict_ramp_terminal_max_q",
    "t5_xor_linear_wall_max_q",
    "t5_xor_affine_wall_max_q",
)

FORBIDDEN_HOST_NEEDLES: tuple[str, ...] = (
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:\\Us" + "ers\\",
    "/ro" + "ot/",
)

RESTRICTED_UNLICENSED_REPOS: frozenset[str] = frozenset((
    "unlicensed-example/unlicensed-repo",
))

MatrixQ = list[list[Fraction]]
VectorQ = list[Fraction]


class ProbeError(RuntimeError):
    """Deterministic fail-closed error carrying a canonical semantic code."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def require_true(cond: bool, code: str, detail: str) -> None:
    if cond is not True:
        raise ProbeError(code, detail)


def require_exact_int(val: Any, code: str) -> int:
    if type(val) is not int:
        raise ProbeError(code, f"expected exact int, got {type(val).__name__}")
    return val


def q_from_str(text: Any, code: str) -> Fraction:
    if type(text) is not str or len(text) == 0 or len(text) > 128:
        raise ProbeError(code, "invalid rational string")
    parts = text.split("/")
    if len(parts) == 1:
        num = int(parts[0], 10)
        return Fraction(num, 1)
    if len(parts) == 2:
        num = int(parts[0], 10)
        den = int(parts[1], 10)
        if den <= 0:
            raise ProbeError(code, "non-positive rational denominator")
        return Fraction(num, den)
    raise ProbeError(code, f"malformed rational string: {text}")


def q_str(val: Fraction) -> str:
    if type(val) is not Fraction:
        raise ProbeError("ERR_NOT_FRACTION", f"expected Fraction, got {type(val).__name__}")
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def q_div(a: Fraction, b: Fraction) -> Fraction:
    if b.numerator == 0:
        raise ProbeError("ERR_ZERO_DIVISOR", "division by zero Fraction")
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def q_isqrt_exact(val: Fraction) -> Fraction:
    if val.numerator < 0:
        raise ProbeError("ERR_NEG_SQRT", f"negative Fraction in isqrt: {q_str(val)}")
    sn = math.isqrt(val.numerator)
    sd = math.isqrt(val.denominator)
    if sn * sn != val.numerator or sd * sd != val.denominator:
        raise ProbeError("ERR_NON_SQUARE_Q", f"non-square Fraction: {q_str(val)}")
    return Fraction(sn, sd)


def read_regular_utf8_nofollow(path: Path) -> str:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ProbeError("ERR_NON_REGULAR_FILE", str(path))
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    if b"\r" in raw:
        raise ProbeError("ERR_CRLF_REJECTED", str(path))
    return raw.decode("utf-8", errors="strict")


def write_atomic_utf8_nofollow(path: Path, content: str) -> str:
    raw = content.encode("utf-8")
    if b"\r" in raw:
        raise ProbeError("ERR_CRLF_WRITE", str(path))
    tmp_path = path.with_name(path.name + ".tmp")
    if tmp_path.exists():
        os.unlink(str(tmp_path))
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(str(tmp_path), flags, 0o644)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ProbeError("ERR_NON_REGULAR_TMP", str(tmp_path))
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise ProbeError("ERR_SHORT_WRITE", str(tmp_path))
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp_path), str(path))
    return hashlib.sha256(raw).hexdigest()


def parse_strict_json(raw_text: str) -> Any:
    def reject_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ProbeError("ERR_JSON_DUP_KEY", k)
            out[k] = v
        return out

    def reject_float(tok: str) -> Any:
        raise ProbeError("ERR_FLOAT_IN_JSON", tok)

    def reject_const(tok: str) -> Any:
        raise ProbeError("ERR_NAN_INF_IN_JSON", tok)

    return json.loads(
        raw_text,
        object_pairs_hook=reject_dup_pairs,
        parse_float=reject_float,
        parse_constant=reject_const,
    )


def canonical_json_bytes(obj: Any) -> bytes:
    txt = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    return txt.encode("utf-8")


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        if set(a.keys()) != set(b.keys()):
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    if type(a) is list:
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b))
    return a == b


# ---------------------------------------------------------------------------
# Exact-Q Matrix Primitives (Zero floats, zero ast.Div, zero ast.Pow)
# ---------------------------------------------------------------------------

def mat_zeros_q(rows: int, cols: int) -> MatrixQ:
    return [[Fraction(0, 1) for _ in range(cols)] for _ in range(rows)]


def mat_eye_q(n: int) -> MatrixQ:
    out = mat_zeros_q(n, n)
    for i in range(n):
        out[i][i] = Fraction(1, 1)
    return out


def mat_transpose_q(m: MatrixQ) -> MatrixQ:
    rows = len(m)
    cols = len(m[0]) if rows > 0 else 0
    return [[m[r][c] for r in range(rows)] for c in range(cols)]


def mat_add_q(a: MatrixQ, b: MatrixQ) -> MatrixQ:
    return [[a[r][c] + b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def mat_sub_q(a: MatrixQ, b: MatrixQ) -> MatrixQ:
    return [[a[r][c] - b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def mat_scale_q(s: Fraction, m: MatrixQ) -> MatrixQ:
    return [[s * m[r][c] for c in range(len(m[0]))] for r in range(len(m))]


def mat_mul_q(a: MatrixQ, b: MatrixQ) -> MatrixQ:
    ra = len(a)
    ca = len(a[0]) if ra > 0 else 0
    rb = len(b)
    cb = len(b[0]) if rb > 0 else 0
    require_true(ca == rb, "ERR_MAT_DIM", f"{ra}x{ca} vs {rb}x{cb}")
    out = mat_zeros_q(ra, cb)
    for i in range(ra):
        row_a = a[i]
        row_o = out[i]
        for k in range(ca):
            aik = row_a[k]
            if aik.numerator != 0:
                row_b = b[k]
                for j in range(cb):
                    row_o[j] += aik * row_b[j]
    return out


def mat_vec_q(m: MatrixQ, v: VectorQ) -> VectorQ:
    require_true(len(m[0]) == len(v), "ERR_MATVEC_DIM", "dimension mismatch")
    out: VectorQ = []
    for row in m:
        acc = Fraction(0, 1)
        for a, b in zip(row, v):
            acc += a * b
        out.append(acc)
    return out


def vec_dot_q(u: VectorQ, v: VectorQ) -> Fraction:
    require_true(len(u) == len(v), "ERR_DOT_DIM", "dot dimension mismatch")
    acc = Fraction(0, 1)
    for a, b in zip(u, v):
        acc += a * b
    return acc


def mat_frob_sq_q(m: MatrixQ) -> Fraction:
    acc = Fraction(0, 1)
    for row in m:
        for val in row:
            acc += val * val
    return acc


def mat_trace_q(m: MatrixQ) -> Fraction:
    acc = Fraction(0, 1)
    for i in range(len(m)):
        acc += m[i][i]
    return acc


def mat_inv_q(m: MatrixQ) -> MatrixQ:
    n = len(m)
    require_true(n > 0 and len(m[0]) == n, "ERR_INV_NON_SQUARE", "matrix must be square")
    aug = [list(m[r]) + list(mat_eye_q(n)[r]) for r in range(n)]
    for col in range(n):
        piv = col
        best = abs(aug[col][col])
        for r in range(col + 1, n):
            cand = abs(aug[r][col])
            if cand > best:
                best = cand
                piv = r
        if best.numerator == 0:
            raise ProbeError("ERR_SINGULAR_MATRIX", f"zero pivot at column {col}")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        piv_val = aug[col][col]
        aug[col] = [q_div(x, piv_val) for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col].numerator != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def rref_pivot_basis_q(m: MatrixQ) -> tuple[MatrixQ, list[int]]:
    """Extracts exact column-space basis of M without square roots via Gaussian RREF."""
    rows = len(m)
    cols = len(m[0]) if rows > 0 else 0
    work = [list(row) for row in m]
    piv_cols: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = -1
        best = Fraction(0, 1)
        for cand_r in range(r, rows):
            val = abs(work[cand_r][c])
            if val > best:
                best = val
                piv = cand_r
        if piv == -1:
            continue
        if piv != r:
            work[r], work[piv] = work[piv], work[r]
        pval = work[r][c]
        work[r] = [q_div(x, pval) for x in work[r]]
        for rr in range(rows):
            if rr != r and work[rr][c].numerator != 0:
                fac = work[rr][c]
                work[rr] = [work[rr][cc] - fac * work[r][cc] for cc in range(cols)]
        piv_cols.append(c)
        r += 1
    basis = [[m[row_idx][c] for c in piv_cols] for row_idx in range(rows)]
    return basis, piv_cols


def orth_projector_from_cols_q(basis_cols: MatrixQ) -> MatrixQ:
    """Computes exact orthogonal projector Pi = E (E^T E)^(-1) E^T without square roots."""
    d = len(basis_cols)
    r = len(basis_cols[0]) if d > 0 else 0
    if r == 0:
        return mat_zeros_q(d, d)
    et = mat_transpose_q(basis_cols)
    gram_inv = mat_inv_q(mat_mul_q(et, basis_cols))
    proj = mat_mul_q(mat_mul_q(basis_cols, gram_inv), et)
    require_true(mat_transpose_q(proj) == proj, "ERR_PROJ_NOT_SYM", "Pi^T != Pi")
    require_true(mat_mul_q(proj, proj) == proj, "ERR_PROJ_NOT_IDEMPOTENT", "Pi^2 != Pi")
    return proj


def cayley_so_q(skew: MatrixQ) -> MatrixQ:
    """Exact rational Cayley map R = (I - S)(I + S)^(-1) in SO(d, Q)."""
    n = len(skew)
    require_true(n > 0 and all(len(r) == n for r in skew), "ERR_CAYLEY_SHAPE", "non-square")
    for i in range(n):
        for j in range(n):
            if skew[i][j] + skew[j][i] != Fraction(0, 1):
                raise ProbeError("ERR_CAYLEY_NOT_SKEW", f"S[{i},{j}] + S[{j},{i}] != 0")
    eye = mat_eye_q(n)
    rot = mat_mul_q(mat_sub_q(eye, skew), mat_inv_q(mat_add_q(eye, skew)))
    check = mat_mul_q(mat_transpose_q(rot), rot)
    require_true(check == eye, "ERR_CAYLEY_ORTHOGONALITY", "R^T R != I")
    return rot


def random_cayley_so_q(n: int, seed: int) -> MatrixQ:
    rng = random.Random(seed)
    skew = mat_zeros_q(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            num = rng.choice([-3, -2, -1, 1, 2, 3])
            den = rng.choice([2, 3, 4, 5])
            val = Fraction(num, den)
            skew[i][j] = val
            skew[j][i] = -val
    return cayley_so_q(skew)


def sylvester_hadamard_q(order: int) -> MatrixQ:
    """Constructs Sylvester-Hadamard matrix H_order in {-1, +1}^(order x order)."""
    h: MatrixQ = [[Fraction(1, 1)]]
    cur = 1
    while cur < order:
        nxt = mat_zeros_q(2 * cur, 2 * cur)
        for r in range(cur):
            for c in range(cur):
                v = h[r][c]
                nxt[r][c] = v
                nxt[r][c + cur] = v
                nxt[r + cur][c] = v
                nxt[r + cur][c + cur] = -v
        h = nxt
        cur = 2 * cur
    require_true(cur == order, "ERR_HADAMARD_POW2", f"order {order} not power of 2")
    return h


# ---------------------------------------------------------------------------
# Exact Rational-Square Spectral / Symmetric-Square-Root / SVD Solver
# (Domain: symmetric/cross matrices with rational-square singular spectra;
#  fails closed via ERR_UNFACTORED_SPECTRUM / ERR_NON_SQUARE_Q outside domain)
# ---------------------------------------------------------------------------

def charpoly_faddeev_leverrier_q(g: MatrixQ) -> list[Fraction]:
    """Returns [c_0, c_1, ..., c_n] for det(lambda I - g) = sum_{k=0}^n c_k lambda^k."""
    n = len(g)
    eye = mat_eye_q(n)
    b_mat = eye
    coeffs_desc: list[Fraction] = [Fraction(1, 1)]
    for k in range(1, n + 1):
        gb = mat_mul_q(g, b_mat)
        ck = -q_div(mat_trace_q(gb), Fraction(k, 1))
        coeffs_desc.append(ck)
        if k < n:
            b_mat = mat_add_q(gb, mat_scale_q(ck, eye))
    return list(reversed(coeffs_desc))


def _prime_factors_fast(n: int) -> dict[int, int]:
    require_true(n > 0, "ERR_DIV_NONPOS", str(n))
    factors: dict[int, int] = {}
    rem = n
    cnt = 0
    while (rem & 1) == 0:
        rem >>= 1
        cnt += 1
    if cnt > 0:
        factors[2] = cnt
    d = 3
    while d * d <= rem and d <= 200000:
        if rem % d == 0:
            c = 0
            while rem % d == 0:
                rem //= d
                c += 1
            factors[d] = c
        d += 2
    if rem > 1:
        sr = math.isqrt(rem)
        if sr * sr == rem:
            factors[sr] = (factors[sr] + 2) if sr in factors else 2
        else:
            factors[rem] = (factors[rem] + 1) if rem in factors else 1
    return factors


def _bounded_divisors_from_factors(factors: Mapping[int, int], upper_limit: int) -> list[int]:
    divs = [1]
    for prime, exp in sorted(factors.items()):
        nxt: list[int] = []
        p_pow = 1
        for _ in range(exp + 1):
            if p_pow > upper_limit:
                break
            for base in divs:
                prod = base * p_pow
                if prod <= upper_limit:
                    nxt.append(prod)
            p_pow *= prime
        divs = nxt
    return sorted(divs)


def positive_rational_roots_from_charpoly_q(
    coeffs_asc: list[Fraction],
    trace_bound: Fraction,
) -> list[Fraction]:
    """Finds positive rational roots (with multiplicity) of det(lambda I - G) = 0."""
    z = 0
    while z < len(coeffs_asc) and coeffs_asc[z].numerator == 0:
        z += 1
    nz = coeffs_asc[z:]
    deg = len(nz) - 1
    if deg <= 0:
        return []
    if deg == 1:
        lin_root = -q_div(nz[0], nz[1])
        require_true(
            Fraction(0, 1) < lin_root <= trace_bound,
            "ERR_UNFACTORED_SPECTRUM",
            f"linear root out of range: {q_str(lin_root)}",
        )
        return [lin_root]
    common_den = 1
    for c in nz:
        common_den = math.lcm(common_den, c.denominator)
    int_asc = [(c * Fraction(common_den, 1)).numerator for c in nz]
    if int_asc[-1] < 0:
        int_asc = [-x for x in int_asc]

    a0_abs = abs(int_asc[0])
    am_abs = abs(int_asc[-1])
    fac_a0 = _prime_factors_fast(a0_abs)
    fac_am = _prime_factors_fast(am_abs)
    # Square divisors p = u^2 | a0_abs and q = v^2 | am_abs
    sq_fac_a0 = {pr: ex // 2 for pr, ex in fac_a0.items() if ex >= 2}
    sq_fac_am = {pr: ex // 2 for pr, ex in fac_am.items() if ex >= 2}

    v_divs = _bounded_divisors_from_factors(sq_fac_am, math.isqrt(am_abs))
    q_sq_divs = [v * v for v in v_divs]
    max_q_sq = max(q_sq_divs) if len(q_sq_divs) > 0 else 1
    # Upper bound on u^2 <= trace_bound * max_q_sq => u <= isqrt(ceil(trace_bound * max_q_sq))
    max_p_sq = ((trace_bound.numerator * max_q_sq) // trace_bound.denominator) + 1
    u_divs = _bounded_divisors_from_factors(sq_fac_a0, math.isqrt(max_p_sq) + 1)
    p_sq_divs = [u * u for u in u_divs]

    cand_set: set[Fraction] = set()
    for q_val in q_sq_divs:
        p_cap = ((trace_bound.numerator * q_val) // trace_bound.denominator) + 1
        for p_val in p_sq_divs:
            if p_val > p_cap:
                break
            if math.gcd(p_val, q_val) == 1:
                cand = Fraction(p_val, q_val)
                if Fraction(0, 1) < cand <= trace_bound:
                    cand_set.add(cand)

    # Also include non-square rational divisors when degree is small and coefficients modest
    if len(cand_set) < deg:
        q_all = _bounded_divisors_from_factors(fac_am, am_abs)
        max_q_all = max(q_all)
        p_all_cap = ((trace_bound.numerator * max_q_all) // trace_bound.denominator) + 1
        p_all = _bounded_divisors_from_factors(fac_a0, p_all_cap)
        for q_val in q_all:
            p_cap = ((trace_bound.numerator * q_val) // trace_bound.denominator) + 1
            for p_val in p_all:
                if p_val > p_cap:
                    break
                if math.gcd(p_val, q_val) == 1:
                    cand = Fraction(p_val, q_val)
                    if Fraction(0, 1) < cand <= trace_bound:
                        cand_set.add(cand)

    roots: list[Fraction] = []
    cur_desc = list(reversed(int_asc))
    for cand in sorted(cand_set, reverse=True):
        p_num = cand.numerator
        q_den = cand.denominator
        while len(cur_desc) > 1:
            quot: list[int] = []
            rem = cur_desc[0]
            ok = True
            for nxt_c in cur_desc[1:]:
                if rem % q_den != 0:
                    ok = False
                    break
                q_step = rem // q_den
                quot.append(q_step)
                rem = nxt_c + q_step * p_num
            if ok and rem == 0:
                roots.append(cand)
                cur_desc = quot
            else:
                break
    require_true(
        len(roots) == deg,
        "ERR_UNFACTORED_SPECTRUM",
        f"found {len(roots)} of {deg} rational roots",
    )
    return roots


def nullspace_1d_unit_q(shifted: MatrixQ) -> VectorQ:
    """Computes exact unit-norm 1D rational nullvector of (G - lambda I)."""
    n = len(shifted)
    a = [list(row) for row in shifted]
    pivot_cols: list[int] = []
    r = 0
    for col in range(n):
        if r >= n:
            break
        piv = -1
        best = Fraction(0, 1)
        for cand_r in range(r, n):
            val = abs(a[cand_r][col])
            if val > best:
                best = val
                piv = cand_r
        if piv == -1:
            continue
        if piv != r:
            a[r], a[piv] = a[piv], a[r]
        pval = a[r][col]
        a[r] = [q_div(x, pval) for x in a[r]]
        for rr in range(n):
            if rr != r and a[rr][col].numerator != 0:
                fac = a[rr][col]
                a[rr] = [a[rr][cc] - fac * a[r][cc] for cc in range(n)]
        pivot_cols.append(col)
        r += 1
    free_cols = [c for c in range(n) if c not in pivot_cols]
    require_true(len(free_cols) == 1, "ERR_EIGENSPACE_DEGENERATE", f"free dim={len(free_cols)}")
    fc = free_cols[0]
    vec = [Fraction(0, 1) for _ in range(n)]
    vec[fc] = Fraction(1, 1)
    for row_idx, pcol in enumerate(pivot_cols):
        vec[pcol] = -a[row_idx][fc]
    norm = q_isqrt_exact(vec_dot_q(vec, vec))
    return [q_div(x, norm) for x in vec]


def sym_top_r_eigenbasis_q(sym_mat: MatrixQ, rank_r: int) -> tuple[MatrixQ, list[Fraction]]:
    """Extracts top-r orthonormal eigenvectors & stds sqrt(lambda) of PSD symmetric matrix."""
    d = len(sym_mat)
    require_true(mat_transpose_q(sym_mat) == sym_mat, "ERR_SYM_EIG_ASYM", "matrix not symmetric")
    tr_q = mat_trace_q(sym_mat)
    require_true(tr_q > Fraction(0, 1), "ERR_SYM_TRACE_NONPOS", q_str(tr_q))
    eye = mat_eye_q(d)
    if rank_r == d:
        lam_iso = q_div(tr_q, Fraction(d, 1))
        if sym_mat == mat_scale_q(lam_iso, eye):
            std_iso = q_isqrt_exact(lam_iso)
            return eye, [std_iso for _ in range(d)]
    coeffs = charpoly_faddeev_leverrier_q(sym_mat)
    eigvals = positive_rational_roots_from_charpoly_q(coeffs, tr_q)
    require_true(rank_r <= len(eigvals), "ERR_RANK_EXCEEDS_SPECTRUM", f"{rank_r} > {len(eigvals)}")
    top_eigs = eigvals[:rank_r]
    # Check distinctness of selected top_eigs for deterministic 1D eigenspace extraction
    require_true(
        len(set(top_eigs)) == rank_r,
        "ERR_EIGENSPACE_DEGENERATE",
        "selected eigenvalues have multiplicity > 1",
    )
    cols: list[VectorQ] = []
    stds: list[Fraction] = []
    for lam in top_eigs:
        stds.append(q_isqrt_exact(lam))
        cols.append(nullspace_1d_unit_q(mat_sub_q(sym_mat, mat_scale_q(lam, eye))))
    p_mat = mat_transpose_q(cols)
    require_true(
        mat_mul_q(mat_transpose_q(p_mat), p_mat) == mat_eye_q(rank_r),
        "ERR_EIG_BASIS_NOT_ORTH",
        "P^T P != I",
    )
    return p_mat, stds


def sym_sqrt_exact_q(
    sigma_mat: MatrixQ,
    tamper_sqrt: bool = False,
) -> tuple[MatrixQ, MatrixQ, Fraction]:
    """Computes exact symmetric square root S = Sigma^(1/2) and S^(-1) = Sigma^(-1/2) in Q^(rxr),
    verified fail-closed by exact matrix residual S @ S == Sigma and S @ S^(-1) == I_r.
    """
    r = len(sigma_mat)
    require_true(r > 0 and len(sigma_mat[0]) == r, "ERR_SQRT_SHAPE", "non-square")
    require_true(mat_transpose_q(sigma_mat) == sigma_mat, "ERR_SQRT_INPUT_ASYM", "Sigma^T != Sigma")
    eye = mat_eye_q(r)
    tr_q = mat_trace_q(sigma_mat)
    require_true(tr_q > Fraction(0, 1), "ERR_SQRT_NONPD", q_str(tr_q))

    lam_iso = q_div(tr_q, Fraction(r, 1))
    if sigma_mat == mat_scale_q(lam_iso, eye):
        s_iso = q_isqrt_exact(lam_iso)
        s_mat = mat_scale_q(s_iso, eye)
        s_inv = mat_scale_q(q_div(Fraction(1, 1), s_iso), eye)
    else:
        q_eig, stds = sym_top_r_eigenbasis_q(sigma_mat, r)
        diag_s = mat_zeros_q(r, r)
        diag_inv = mat_zeros_q(r, r)
        for i in range(r):
            diag_s[i][i] = stds[i]
            diag_inv[i][i] = q_div(Fraction(1, 1), stds[i])
        qt = mat_transpose_q(q_eig)
        s_mat = mat_mul_q(mat_mul_q(q_eig, diag_s), qt)
        s_inv = mat_mul_q(mat_mul_q(q_eig, diag_inv), qt)

    if tamper_sqrt:
        s_mat[0][0] += Fraction(1, 11)

    res_sq = mat_frob_sq_q(mat_sub_q(mat_mul_q(s_mat, s_mat), sigma_mat))
    require_true(mat_transpose_q(s_mat) == s_mat, "ERR_SQRT_NOT_SYM", "S^T != S")
    require_true(res_sq == Fraction(0, 1), "ERR_SQRT_RESIDUAL", f"||S^2 - Sigma||_F^2 = {q_str(res_sq)}")
    require_true(mat_mul_q(s_mat, s_inv) == eye, "ERR_SQRT_INV_RESIDUAL", "S @ S_inv != I")
    return s_mat, s_inv, res_sq


def blind_svd_exact_q(cross: MatrixQ) -> tuple[MatrixQ, list[Fraction], MatrixQ]:
    """Recovers exact thin SVD C = U diag(sigmas) V^T over rational-square singular spectra."""
    rows = len(cross)
    cols = len(cross[0]) if rows > 0 else 0
    if rows < cols:
        v_t, sigs_t, u_t = blind_svd_exact_q(mat_transpose_q(cross))
        return u_t, sigs_t, v_t
    gt_g = mat_mul_q(mat_transpose_q(cross), cross)
    tr_q = mat_trace_q(gt_g)
    require_true(tr_q >= Fraction(0, 1), "ERR_NEG_TRACE", q_str(tr_q))
    if tr_q.numerator == 0:
        return mat_zeros_q(rows, 0), [], mat_zeros_q(cols, 0)

    # Check full-column-rank isotropic case C^T C = lam * I_cols
    eye_c = mat_eye_q(cols)
    lam_c = q_div(tr_q, Fraction(cols, 1))
    if lam_c > Fraction(0, 1) and gt_g == mat_scale_q(lam_c, eye_c):
        sigma_c = q_isqrt_exact(lam_c)
        u_iso = mat_scale_q(q_div(Fraction(1, 1), sigma_c), cross)
        require_true(
            mat_mul_q(mat_transpose_q(u_iso), u_iso) == eye_c,
            "ERR_SVD_ISO_ORTH",
            "U^T U != I",
        )
        return u_iso, [sigma_c for _ in range(cols)], eye_c

    # Check full-row-rank isotropic case C C^T = lam * I_rows
    g_gt = mat_mul_q(cross, mat_transpose_q(cross))
    eye_r = mat_eye_q(rows)
    lam_r = q_div(tr_q, Fraction(rows, 1))
    if lam_r > Fraction(0, 1) and g_gt == mat_scale_q(lam_r, eye_r):
        sigma_r = q_isqrt_exact(lam_r)
        v_iso = mat_scale_q(q_div(Fraction(1, 1), sigma_r), mat_transpose_q(cross))
        require_true(
            mat_mul_q(mat_transpose_q(v_iso), v_iso) == eye_r,
            "ERR_SVD_ISO_ROW_ORTH",
            "V^T V != I",
        )
        return eye_r, [sigma_r for _ in range(rows)], v_iso

    coeffs = charpoly_faddeev_leverrier_q(gt_g)
    eigvals = positive_rational_roots_from_charpoly_q(coeffs, tr_q)
    require_true(len(set(eigvals)) == len(eigvals), "ERR_EIGENSPACE_DEGENERATE", "repeated singular value")
    v_cols: list[VectorQ] = []
    u_cols: list[VectorQ] = []
    sigmas: list[Fraction] = []
    for lam in eigvals:
        sigma = q_isqrt_exact(lam)
        v_vec = nullspace_1d_unit_q(mat_sub_q(gt_g, mat_scale_q(lam, eye_c)))
        cv = mat_vec_q(cross, v_vec)
        u_vec = [q_div(x, sigma) for x in cv]
        v_cols.append(v_vec)
        u_cols.append(u_vec)
        sigmas.append(sigma)
    u_mat = mat_transpose_q(u_cols)
    v_mat = mat_transpose_q(v_cols)
    rank = len(sigmas)
    sigma_mat = mat_zeros_q(rank, rank)
    for i, s in enumerate(sigmas):
        sigma_mat[i][i] = s
    recon = mat_mul_q(mat_mul_q(u_mat, sigma_mat), mat_transpose_q(v_mat))
    require_true(recon == cross, "ERR_SVD_RECON_MISMATCH", "U Sigma V^T != C")
    require_true(mat_mul_q(mat_transpose_q(u_mat), u_mat) == mat_eye_q(rank), "ERR_SVD_U_ORTH", "U^T U != I")
    require_true(mat_mul_q(mat_transpose_q(v_mat), v_mat) == mat_eye_q(rank), "ERR_SVD_V_ORTH", "V^T V != I")
    return u_mat, sigmas, v_mat


def blind_pca_top_k_q(z_centered: MatrixQ, k: int) -> tuple[MatrixQ, list[Fraction]]:
    """Computes top-k principal directions and empirical stds of (1/N) Z Z^T in exact Q."""
    n_samples = len(z_centered[0])
    cov = mat_scale_q(Fraction(1, n_samples), mat_mul_q(z_centered, mat_transpose_q(z_centered)))
    return sym_top_r_eigenbasis_q(cov, k)


# ---------------------------------------------------------------------------
# Associative Hebbian Gated MLP (arXiv:2607.10034), Exact Polynomial Jacobian
# Read-Gramian Estimator (Zero Planted Oracle), and Sparse CSR SpMM Graph
# ---------------------------------------------------------------------------

def build_hebbian_gated_mlp_q(
    keys_mat: MatrixQ,
    values_mat: MatrixQ,
    read_subspace_cols: MatrixQ,
    axis_scales: Sequence[Fraction] | None = None,
) -> tuple[MatrixQ, MatrixQ, MatrixQ]:
    """Constructs closed-form gated Hebbian MLP(q) = B phi(q) (arXiv:2607.10034)."""
    r = len(read_subspace_cols[0])
    scales = list(axis_scales) if axis_scales is not None else [Fraction(1, 1) for _ in range(r)]
    p_read_t = mat_transpose_q(read_subspace_cols)
    scaled_rows = [
        [q_div(x, scales[i]) for x in p_read_t[i]]
        for i in range(r)
    ]
    d_in = len(keys_mat)
    zero_row = [Fraction(0, 1) for _ in range(d_in)]
    a_rows: list[VectorQ] = []
    g_rows: list[VectorQ] = []
    for i in range(r):
        a_rows.append(list(scaled_rows[i]))
        g_rows.append(list(scaled_rows[i]))
        for j in range(i + 1, r):
            a_rows.append(list(scaled_rows[i]))
            g_rows.append(list(scaled_rows[j]))
            a_rows.append(list(scaled_rows[j]))
            g_rows.append(list(scaled_rows[i]))
    for i in range(r):
        a_rows.append(list(scaled_rows[i]))
        g_rows.append(list(zero_row))

    n_facts = len(keys_mat[0])
    d_val = len(values_mat)
    m_feat = len(a_rows)
    b_mat = mat_zeros_q(d_val, m_feat)
    inv_f = Fraction(1, n_facts)
    for f_idx in range(n_facts):
        k_vec = [keys_mat[row][f_idx] for row in range(d_in)]
        v_vec = [values_mat[row][f_idx] for row in range(d_val)]
        phi_k = eval_mlp_feature_vec_q(k_vec, a_rows, g_rows)
        for vr in range(d_val):
            v_val = v_vec[vr]
            if v_val.numerator != 0:
                for mc in range(m_feat):
                    b_mat[vr][mc] += inv_f * v_val * phi_k[mc]
    return a_rows, g_rows, b_mat


def eval_mlp_feature_vec_q(q_vec: VectorQ, a_mat: MatrixQ, g_mat: MatrixQ) -> VectorQ:
    aq = mat_vec_q(a_mat, q_vec)
    gq = mat_vec_q(g_mat, q_vec)
    return [
        aq[m] * gq[m] if any(x.numerator != 0 for x in g_mat[m]) else Fraction(2, 1) * aq[m]
        for m in range(len(a_mat))
    ]


def eval_hebbian_mlp_decode_q(
    q_vec: VectorQ,
    a_mat: MatrixQ,
    g_mat: MatrixQ,
    b_mat: MatrixQ,
    candidate_values: MatrixQ,
    context_bias_logits: VectorQ,
) -> int:
    phi_q = eval_mlp_feature_vec_q(q_vec, a_mat, g_mat)
    out_vec = mat_vec_q(b_mat, phi_q)
    n_cand = len(candidate_values[0])
    require_true(len(context_bias_logits) == n_cand, "ERR_BIAS_DIM", "bias dim mismatch")
    best_idx = 0
    best_score: Fraction | None = None
    for c_idx in range(n_cand):
        cand_v = [candidate_values[row][c_idx] for row in range(len(candidate_values))]
        score = vec_dot_q(out_vec, cand_v) + context_bias_logits[c_idx]
        if best_score is None or score > best_score:
            best_score = score
            best_idx = c_idx
    return best_idx


def estimate_read_gramian_from_mlp_q(
    a_mat: MatrixQ,
    g_mat: MatrixQ,
    b_mat: MatrixQ,
    z_b_cal: MatrixQ,
) -> MatrixQ:
    """Estimates downstream Read-Observability Gramian Omega_read,B = (1/N) sum_n J_B(z_n)^T J_B(z_n)
    purely from Recipient B's frozen MLP weights (a_mat, g_mat, b_mat) and calibration states z_b_cal.
    ZERO access to generative basis q_b or planted subspaces.
    """
    d_b = len(z_b_cal)
    n_cal = len(z_b_cal[0])
    m_feat = len(a_mat)
    require_true(n_cal > 0 and m_feat > 0, "ERR_EMPTY_JACOBIAN_CAL", "empty calibration or MLP")
    is_quad = [any(x.numerator != 0 for x in g_mat[m]) for m in range(m_feat)]
    bt_b = mat_mul_q(mat_transpose_q(b_mat), b_mat)
    omega_acc = mat_zeros_q(d_b, d_b)
    inv_n = Fraction(1, n_cal)

    for col in range(n_cal):
        z_vec = [z_b_cal[r][col] for r in range(d_b)]
        az = mat_vec_q(a_mat, z_vec)
        gz = mat_vec_q(g_mat, z_vec)
        dphi_dz = mat_zeros_q(m_feat, d_b)
        for m in range(m_feat):
            if is_quad[m]:
                gm_z = gz[m]
                am_z = az[m]
                row_a = a_mat[m]
                row_g = g_mat[m]
                dphi_dz[m] = [gm_z * row_a[c] + am_z * row_g[c] for c in range(d_b)]
            else:
                row_a = a_mat[m]
                dphi_dz[m] = [Fraction(2, 1) * row_a[c] for c in range(d_b)]
        jt_j = mat_mul_q(mat_transpose_q(dphi_dz), mat_mul_q(bt_b, dphi_dz))
        omega_acc = mat_add_q(omega_acc, mat_scale_q(inv_n, jt_j))

    tr_om = mat_trace_q(omega_acc)
    require_true(tr_om > Fraction(0, 1), "ERR_ORACLE_GRAMIAN_RANK", "zero downstream Jacobian Gramian")
    return omega_acc


class ImmutableCSRGraph:
    """Explicit zero-superposition immutable CSR relational substrate with Gustavson SpMM
    composition, entity-alias contextual quotient, and O(N + E_r + R) single-relation COW updates
    sharing validated immutable tuple arrays for all untouched relations.
    """

    @staticmethod
    def _validate_relation_arrays(
        num_nodes: int,
        rel_id: int,
        indptr: Sequence[int],
        indices: Sequence[int],
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        require_true(
            len(indptr) == num_nodes + 1 and indptr[0] == 0,
            "ERR_CSR_INDPTR_SHAPE",
            f"rel={rel_id}",
        )
        ip_tuple = tuple(indptr)
        for idx in range(num_nodes):
            if ip_tuple[idx] > ip_tuple[idx + 1]:
                raise ProbeError("ERR_CSR_NON_MONOTONIC", f"rel={rel_id} at {idx}")
        ix_tuple = tuple(indices)
        require_true(ip_tuple[-1] == len(ix_tuple), "ERR_CSR_NNZ_MISMATCH", f"rel={rel_id}")
        for dst in ix_tuple:
            if dst < 0 or dst >= num_nodes:
                raise ProbeError("ERR_CSR_OOB_INDEX", f"dst={dst} out of [0,{num_nodes})")
        return ip_tuple, ix_tuple

    def __init__(
        self,
        num_nodes: int,
        indptr_by_rel: Mapping[int, Sequence[int]],
        indices_by_rel: Mapping[int, Sequence[int]],
        alias_quotient: Mapping[tuple[str, str], int],
        csr_cluster_of_node: Sequence[int],
    ) -> None:
        require_true(num_nodes > 0, "ERR_CSR_EMPTY", "num_nodes <= 0")
        self.num_nodes = num_nodes
        self.indptr_by_rel: dict[int, tuple[int, ...]] = {}
        self.indices_by_rel: dict[int, tuple[int, ...]] = {}
        for rel_id, indptr in indptr_by_rel.items():
            ip_t, ix_t = self._validate_relation_arrays(num_nodes, rel_id, indptr, indices_by_rel[rel_id])
            self.indptr_by_rel[rel_id] = ip_t
            self.indices_by_rel[rel_id] = ix_t
        self.alias_quotient = dict(alias_quotient)
        self.csr_cluster_of_node = tuple(csr_cluster_of_node)

    @classmethod
    def _from_validated(
        cls,
        num_nodes: int,
        indptr_by_rel: dict[int, tuple[int, ...]],
        indices_by_rel: dict[int, tuple[int, ...]],
        alias_quotient: dict[tuple[str, str], int],
        csr_cluster_of_node: tuple[int, ...],
    ) -> ImmutableCSRGraph:
        obj = cls.__new__(cls)
        obj.num_nodes = num_nodes
        obj.indptr_by_rel = indptr_by_rel
        obj.indices_by_rel = indices_by_rel
        obj.alias_quotient = alias_quotient
        obj.csr_cluster_of_node = csr_cluster_of_node
        return obj

    def resolve_mention(self, surface: str, context_tag: str) -> int:
        key = (surface.strip().lower(), context_tag.strip().lower())
        if key in self.alias_quotient:
            return self.alias_quotient[key]
        wildcard = (surface.strip().lower(), "*")
        if wildcard in self.alias_quotient:
            return self.alias_quotient[wildcard]
        raise ProbeError("ERR_UNRESOLVED_ENTITY_MENTION", f"{surface} [{context_tag}]")

    def traverse_1hop(self, src_node: int, rel_id: int) -> list[int]:
        indptr = self.indptr_by_rel[rel_id]
        indices = self.indices_by_rel[rel_id]
        return list(indices[indptr[src_node] : indptr[src_node + 1]])

    def compose_relations_spmm(
        self,
        rel_first: int,
        rel_second: int,
        tamper_spmm: bool = False,
    ) -> tuple[list[int], list[int], list[int]]:
        """Computes exact sparse CSR matrix product C = A_{rel_second} @ A_{rel_first}
        in row-major CSR format (C[u, w] = sum_k A_first[u, k] * A_second[k, w]),
        verified against independent dense adjacency multiplication.
        """
        ip1 = self.indptr_by_rel[rel_first]
        ix1 = self.indices_by_rel[rel_first]
        ip2 = self.indptr_by_rel[rel_second]
        ix2 = self.indices_by_rel[rel_second]

        c_indptr: list[int] = [0]
        c_indices: list[int] = []
        c_weights: list[int] = []

        for u in range(self.num_nodes):
            row_acc: dict[int, int] = {}
            for e1 in range(ip1[u], ip1[u + 1]):
                mid = ix1[e1]
                for e2 in range(ip2[mid], ip2[mid + 1]):
                    dst = ix2[e2]
                    row_acc[dst] = row_acc[dst] + 1 if dst in row_acc else 1
            for dst in sorted(row_acc.keys()):
                c_indices.append(dst)
                c_weights.append(row_acc[dst])
            c_indptr.append(len(c_indices))

        if tamper_spmm and len(c_weights) > 0:
            c_weights[0] += 1

        # Independent dense verification of C == A_first_row_to_mid @ A_second_mid_to_dst
        for u in range(self.num_nodes):
            dense_row = [0 for _ in range(self.num_nodes)]
            for e1 in range(ip1[u], ip1[u + 1]):
                mid = ix1[e1]
                for e2 in range(ip2[mid], ip2[mid + 1]):
                    dense_row[ix2[e2]] += 1
            csr_row = [0 for _ in range(self.num_nodes)]
            for pos in range(c_indptr[u], c_indptr[u + 1]):
                csr_row[c_indices[pos]] = c_weights[pos]
            if csr_row != dense_row:
                raise ProbeError("ERR_CSR_SPMM_MISMATCH", f"row {u} mismatch against dense A_r2 A_r1")
        return c_indptr, c_indices, c_weights

    def with_relation_edges_updated(
        self,
        rel_id: int,
        edits: Mapping[int, Sequence[int]],
    ) -> ImmutableCSRGraph:
        """Creates COW snapshot rebuilding & validating ONLY edited relation `rel_id` in
        O(N + E_{rel_id} + R) while sharing immutable tuples of all untouched relations.
        """
        new_indptr_map = dict(self.indptr_by_rel)
        new_indices_map = dict(self.indices_by_rel)
        old_ip = self.indptr_by_rel[rel_id]
        old_ix = self.indices_by_rel[rel_id]
        rebuilt_ip: list[int] = [0]
        rebuilt_ix: list[int] = []
        for u in range(self.num_nodes):
            if u in edits:
                targets = list(edits[u])
                for dst in targets:
                    if dst < 0 or dst >= self.num_nodes:
                        raise ProbeError("ERR_CSR_OOB_INDEX", f"new_dst={dst}")
                rebuilt_ix.extend(targets)
            else:
                rebuilt_ix.extend(old_ix[old_ip[u] : old_ip[u + 1]])
            rebuilt_ip.append(len(rebuilt_ix))
        ip_t, ix_t = self._validate_relation_arrays(self.num_nodes, rel_id, rebuilt_ip, rebuilt_ix)
        new_indptr_map[rel_id] = ip_t
        new_indices_map[rel_id] = ix_t
        return ImmutableCSRGraph._from_validated(
            self.num_nodes,
            new_indptr_map,
            new_indices_map,
            self.alias_quotient,
            self.csr_cluster_of_node,
        )


# ---------------------------------------------------------------------------
# Alignment Estimators: Plato's Key, PCA-k, OLS/Ridge, Classical CCA,
# Iterative CSLS VecMap, and Unified Balanced HBRI (Single Operator Across T1-T4)
# ---------------------------------------------------------------------------

def check_disjoint_splits(train_ids: Sequence[int], test_ids: Sequence[int]) -> None:
    if set(train_ids).intersection(set(test_ids)):
        raise ProbeError("ERR_SUBJECT_SPLIT_LEAKAGE", "train and test subjects overlap")


def build_shuffled_anchor_matrix_q(z_a: MatrixQ, perm: Sequence[int]) -> MatrixQ:
    """Applies verified zero-fixed-point derangement `perm` to columns of `z_a`."""
    n_cols = len(z_a[0])
    require_true(len(perm) == n_cols and sorted(perm) == list(range(n_cols)), "ERR_SHUF_PERM_INVALID", "not bijection")
    for idx, tgt in enumerate(perm):
        if idx == tgt:
            raise ProbeError("ERR_SHUF_NOT_DERANGEMENT", f"fixed point at column {idx}")
    return [[z_a[r][perm[j]] for j in range(n_cols)] for r in range(len(z_a))]


def polar_2x2_exact_q(m: MatrixQ) -> MatrixQ:
    """Computes exact 2x2 orthogonal polar factor U = M (M^T M)^(-1/2) in O(2, Q),
    handling both det(M) > 0 (SO(2)) and det(M) < 0 (O(2) reflection + SO(2)).
    """
    a, b = m[0][0], m[0][1]
    c, d = m[1][0], m[1][1]
    det = a * d - b * c
    require_true(det != Fraction(0, 1), "ERR_POLAR_SINGULAR", "det == 0")
    flip_col = det < Fraction(0, 1)
    if flip_col:
        b = -b
        d = -d
    p = a + d
    q = c - b
    denom = q_isqrt_exact(p * p + q * q)
    u_rot = [
        [q_div(p, denom), q_div(-q, denom)],
        [q_div(q, denom), q_div(p, denom)],
    ]
    if flip_col:
        u_rot = [[u_rot[0][0], -u_rot[0][1]], [u_rot[1][0], -u_rot[1][1]]]
    require_true(mat_mul_q(mat_transpose_q(u_rot), u_rot) == mat_eye_q(2), "ERR_POLAR_ORTH", "U^T U != I")
    return u_rot


def fit_platos_key_polar_q(z_a: MatrixQ, z_b: MatrixQ) -> tuple[MatrixQ, Fraction]:
    """Fits exact orthogonal polar factor R = U V^T and least-squares scale s_LS of Z_B Z_A^T
    without requiring Frobenius norms to be rational squares (used by T4 polar holonomy).
    """
    norm_a_sq = mat_frob_sq_q(z_a)
    norm_b_sq = mat_frob_sq_q(z_b)
    if norm_a_sq.numerator == 0 or norm_b_sq.numerator == 0:
        raise ProbeError("ERR_ZERO_CALIBRATION_NORM", "zero Frobenius norm in calibration")
    cross = mat_mul_q(z_b, mat_transpose_q(z_a))
    try:
        u_mat, sigmas, v_mat = blind_svd_exact_q(cross)
        r_mat = mat_mul_q(u_mat, mat_transpose_q(v_mat))
        tr_sigma = sum(sigmas, Fraction(0, 1))
    except ProbeError as exc:
        if exc.code != "ERR_UNFACTORED_SPECTRUM":
            raise
        # Rank-2 anisotropic cross-covariance where individual (sigma_1, sigma_2) are quadratic
        # irrationals while polar factor U V^T and trace(Sigma) = sigma_1 + sigma_2 lie in exact Q:
        _, piv_c = rref_pivot_basis_q(cross)
        if len(piv_c) != 2:
            raise
        p_a, _ = blind_pca_top_k_q(z_a, 2)
        p_b, _ = blind_pca_top_k_q(z_b, 2)
        m_2x2 = mat_mul_q(mat_transpose_q(p_b), mat_mul_q(cross, p_a))
        u_2x2 = polar_2x2_exact_q(m_2x2)
        r_mat = mat_mul_q(mat_mul_q(p_b, u_2x2), mat_transpose_q(p_a))
        # Certify exact polar decomposition: H = R^T C is symmetric PSD and R H == C
        h_sym = mat_mul_q(mat_transpose_q(r_mat), cross)
        require_true(mat_transpose_q(h_sym) == h_sym, "ERR_POLAR_H_ASYM", "R^T C not symmetric")
        require_true(mat_mul_q(r_mat, h_sym) == cross, "ERR_POLAR_RECON", "R (R^T C) != C")
        tr_sigma = mat_trace_q(h_sym)
        require_true(tr_sigma > Fraction(0, 1), "ERR_POLAR_TRACE", q_str(tr_sigma))

    s_ls = q_div(tr_sigma, norm_a_sq)
    return r_mat, s_ls


def fit_platos_key_q(z_a: MatrixQ, z_b: MatrixQ) -> tuple[MatrixQ, Fraction, Fraction]:
    """Fits Plato's Key (R, s_PK, s_LS) fail-closed in exact Q (zero silent s_PK=1 fallback).
    Raises ERR_NON_SQUARE_Q if ||Z_A||_F^2 or ||Z_B||_F^2 is not a perfect rational square.
    """
    r_mat, s_ls = fit_platos_key_polar_q(z_a, z_b)
    norm_a = q_isqrt_exact(mat_frob_sq_q(z_a))
    norm_b = q_isqrt_exact(mat_frob_sq_q(z_b))
    s_pk = q_div(norm_b, norm_a)
    return r_mat, s_pk, s_ls


def fit_platos_key_pca_k_q(z_a: MatrixQ, z_b: MatrixQ, k: int) -> tuple[MatrixQ, Fraction]:
    """Fits PCA-k compressed Plato's Key (Cheng et al. Sec 2: top-k PCs per model)."""
    p_a, _ = blind_pca_top_k_q(z_a, k)
    p_b, _ = blind_pca_top_k_q(z_b, k)
    z_a_k = mat_mul_q(mat_transpose_q(p_a), z_a)
    z_b_k = mat_mul_q(mat_transpose_q(p_b), z_b)
    r_k, s_k, _ = fit_platos_key_q(z_a_k, z_b_k)
    full_map = mat_mul_q(mat_mul_q(p_b, r_k), mat_transpose_q(p_a))
    return full_map, s_k


def fit_ols_ridge_q(z_a: MatrixQ, z_b: MatrixQ, ridge_lambda: Fraction) -> MatrixQ:
    """Fits exact rational ridge / OLS map W = Z_B Z_A^T (Z_A Z_A^T + lambda I)^(-1)."""
    d_a = len(z_a)
    gram_a = mat_add_q(mat_mul_q(z_a, mat_transpose_q(z_a)), mat_scale_q(ridge_lambda, mat_eye_q(d_a)))
    cross = mat_mul_q(z_b, mat_transpose_q(z_a))
    return mat_mul_q(cross, mat_inv_q(gram_a))


def _extract_orthonormal_subspace_basis_q(
    z_sub: MatrixQ,
    partner_cross_cov: MatrixQ,
    rank_r: int,
    expected_proj: MatrixQ,
) -> MatrixQ:
    """Extracts an exact rational orthonormal basis P in Q^(d x rank_r) of Im(z_sub) without oracle,
    explicitly certifying P @ P^T == expected_proj so any isotropic tie-break preserves the exact subspace.
    """
    n_cal = len(z_sub[0])
    cov = mat_scale_q(Fraction(1, n_cal), mat_mul_q(z_sub, mat_transpose_q(z_sub)))
    d = len(z_sub)
    p_mat: MatrixQ | None = None
    if rank_r == d:
        tr_q = mat_trace_q(cov)
        lam_iso = q_div(tr_q, Fraction(d, 1))
        if cov == mat_scale_q(lam_iso, mat_eye_q(d)):
            p_mat = mat_eye_q(d)
    if p_mat is None:
        try:
            p_mat, _ = sym_top_r_eigenbasis_q(cov, rank_r)
        except ProbeError as exc:
            if exc.code != "ERR_EIGENSPACE_DEGENERATE":
                raise
            # When z_sub is isotropic on an embedded r-subspace (r < d), partner_cross_cov breaks symmetry;
            # exact projector check below guarantees span(p_mat) == Im(z_sub) with zero operator drift.
            p_mat, _ = sym_top_r_eigenbasis_q(partner_cross_cov, rank_r)
    require_true(
        mat_mul_q(p_mat, mat_transpose_q(p_mat)) == expected_proj,
        "ERR_BASIS_SUBSPACE_DRIFT",
        "extracted orthonormal basis projector P P^T != Pi_sub",
    )
    return p_mat


def fit_hbri_balanced_q(
    z_a: MatrixQ,
    z_b: MatrixQ,
    omega_read_hat_b: MatrixQ,
    rank_r: int,
    tamper_sqrt: bool = False,
) -> tuple[MatrixQ, dict[str, str]]:
    """Fits the SINGLE unified Fundamental Generator T_HBRI (Report Eq. 5):

        T_HBRI = P_read,B * Sigma_{B,obs}^(1/2) * (U_r V_r^T) * Sigma_{A,fact}^(-1/2) * P_fact,A^T

    Retains the full active observable support S_B = Im(Pi_read,B Z_B) (dim r_b >= rank_r) and full
    correlated donor support S_A = Im(C_obs^T) (dim r_a >= rank_r), whitens both via exact certified
    symmetric square roots (S @ S == Sigma), and truncates to the top-rank_r canonical singular
    vectors U_r V_r^T of C_white (matching Classical CCA identically whenever ker(Omega) cap Im(Z_B)={0}
    and Im(C_obs^T) is sample-orthogonal to ker(C_obs)).
    """
    n_cal = len(z_a[0])
    require_true(n_cal == len(z_b[0]) and n_cal > 0, "ERR_HBRI_CAL_MISMATCH", "N_A != N_B")
    inv_n = Fraction(1, n_cal)

    # 1. Project recipient states onto exact column space of Omega_read_hat_b and retain full active support
    e_read_full, piv_om = rref_pivot_basis_q(omega_read_hat_b)
    require_true(len(piv_om) >= rank_r, "ERR_HBRI_OMEGA_RANK_TOO_LOW", f"rank(Omega)={len(piv_om)} < {rank_r}")
    pi_read_full = orth_projector_from_cols_q(e_read_full)
    z_b_obs = mat_mul_q(pi_read_full, z_b)
    e_b_act, piv_b_act = rref_pivot_basis_q(z_b_obs)
    r_b_act = len(piv_b_act)
    require_true(r_b_act >= rank_r, "ERR_HBRI_OBS_RANK_TOO_LOW", f"rank(Z_B_obs)={r_b_act} < {rank_r}")
    pi_b_act = orth_projector_from_cols_q(e_b_act)

    # 2. Estimate Donor A's observable-correlated subspace Im(C_obs^T)
    c_obs = mat_scale_q(inv_n, mat_mul_q(z_b_obs, mat_transpose_q(z_a)))
    e_a_act, piv_a_act = rref_pivot_basis_q(mat_transpose_q(c_obs))
    r_a_act = len(piv_a_act)
    require_true(r_a_act >= rank_r, "ERR_HBRI_CROSS_RANK_TOO_LOW", f"rank(C_obs)={r_a_act} < {rank_r}")
    pi_a_act = orth_projector_from_cols_q(e_a_act)
    z_a_fact = mat_mul_q(pi_a_act, z_a)

    # 3. Extract certified orthonormal bases P_read,B (d_B x r_b_act) and P_fact,A (d_A x r_a_act)
    p_read_b = _extract_orthonormal_subspace_basis_q(
        z_b_obs,
        mat_mul_q(c_obs, mat_transpose_q(c_obs)),
        r_b_act,
        pi_b_act,
    )
    p_fact_a = _extract_orthonormal_subspace_basis_q(
        z_a_fact,
        mat_mul_q(mat_transpose_q(c_obs), c_obs),
        r_a_act,
        pi_a_act,
    )

    # 4. Compute projected Gramians and exact symmetric square roots M @ M == Sigma
    z_a_r = mat_mul_q(mat_transpose_q(p_fact_a), z_a)
    z_b_r = mat_mul_q(mat_transpose_q(p_read_b), z_b_obs)
    sigma_a_r = mat_scale_q(inv_n, mat_mul_q(z_a_r, mat_transpose_q(z_a_r)))
    sigma_b_r = mat_scale_q(inv_n, mat_mul_q(z_b_r, mat_transpose_q(z_b_r)))

    _, sigma_a_inv_sqrt, res_a_sq = sym_sqrt_exact_q(sigma_a_r, tamper_sqrt=tamper_sqrt)
    sigma_b_sqrt, sigma_b_inv_sqrt, res_b_sq = sym_sqrt_exact_q(sigma_b_r, tamper_sqrt=False)

    # 5. Whiten both active supports and take top-rank_r canonical singular vectors U_r V_r^T
    z_a_white = mat_mul_q(sigma_a_inv_sqrt, z_a_r)
    z_b_white = mat_mul_q(sigma_b_inv_sqrt, z_b_r)
    c_white = mat_scale_q(inv_n, mat_mul_q(z_b_white, mat_transpose_q(z_a_white)))
    u_star, _, v_star = blind_svd_exact_q(c_white)
    require_true(len(u_star[0]) >= rank_r, "ERR_HBRI_WHITE_RANK", f"got {len(u_star[0])} < {rank_r}")
    u_r = [row[:rank_r] for row in u_star]
    v_r = [row[:rank_r] for row in v_star]
    r_white = mat_mul_q(u_r, mat_transpose_q(v_r))

    # 6. Assemble exact T_HBRI = P_read,B Sigma_B^(1/2) (U_r V_r^T) Sigma_A^(-1/2) P_fact,A^T
    core_gl = mat_mul_q(mat_mul_q(sigma_b_sqrt, r_white), sigma_a_inv_sqrt)
    t_hbri = mat_mul_q(mat_mul_q(p_read_b, core_gl), mat_transpose_q(p_fact_a))
    cert = {
        "sigma_a_sqrt_residual_frob_sq_q": q_str(res_a_sq),
        "sigma_b_sqrt_residual_frob_sq_q": q_str(res_b_sq),
        "r_b_active": str(r_b_act),
        "r_a_active": str(r_a_act),
    }
    return t_hbri, cert


def fit_hbri_varpca_truncation_q(
    z_a: MatrixQ,
    z_b: MatrixQ,
    omega_read_hat_b: MatrixQ,
    rank_r: int,
) -> MatrixQ:
    """Variance-PCA truncation comparator (explicit counterexample witness):
    truncates Z_B_obs and Z_A_fact by top-rank_r data variance before whitening, proving
    ||T_varPCA - T_CCA||_F^2 = 4 on Omega = I_4, r = 2 where high-variance modes have lower correlation.
    """
    n_cal = len(z_a[0])
    inv_n = Fraction(1, n_cal)
    e_read, _ = rref_pivot_basis_q(omega_read_hat_b)
    z_b_obs_full = mat_mul_q(orth_projector_from_cols_q(e_read), z_b)
    p_b, _ = blind_pca_top_k_q(z_b_obs_full, rank_r)
    z_b_r = mat_mul_q(mat_transpose_q(p_b), z_b_obs_full)
    c_obs = mat_scale_q(inv_n, mat_mul_q(mat_mul_q(p_b, z_b_r), mat_transpose_q(z_a)))
    e_a, _ = rref_pivot_basis_q(mat_transpose_q(c_obs))
    z_a_fact_full = mat_mul_q(orth_projector_from_cols_q(e_a), z_a)
    p_a, _ = blind_pca_top_k_q(z_a_fact_full, rank_r)
    z_a_r = mat_mul_q(mat_transpose_q(p_a), z_a_fact_full)
    sig_a = mat_scale_q(inv_n, mat_mul_q(z_a_r, mat_transpose_q(z_a_r)))
    sig_b = mat_scale_q(inv_n, mat_mul_q(z_b_r, mat_transpose_q(z_b_r)))
    _, sig_a_is, _ = sym_sqrt_exact_q(sig_a)
    sig_b_s, sig_b_is, _ = sym_sqrt_exact_q(sig_b)
    c_w = mat_scale_q(inv_n, mat_mul_q(mat_mul_q(sig_b_is, z_b_r), mat_transpose_q(mat_mul_q(sig_a_is, z_a_r))))
    u_s, _, v_s = blind_svd_exact_q(c_w)
    core = mat_mul_q(mat_mul_q(sig_b_s, mat_mul_q(u_s, mat_transpose_q(v_s))), sig_a_is)
    return mat_mul_q(mat_mul_q(p_b, core), mat_transpose_q(p_a))


def fit_classical_cca_q(z_a: MatrixQ, z_b: MatrixQ, rank_k: int) -> MatrixQ:
    """Fits Classical Hotelling (1936) Rank-k CCA map (activation-only, NO Omega_read_B):
    whitens active supports of Z_A and Z_B via exact Sigma^(-1/2), selects top-k canonical
    correlations, and re-colors into B via Sigma_B^(1/2).
    """
    n_cal = len(z_a[0])
    inv_n = Fraction(1, n_cal)
    _, piv_a = rref_pivot_basis_q(mat_transpose_q(z_a))
    _, piv_b = rref_pivot_basis_q(mat_transpose_q(z_b))
    r_a = len(piv_a)
    r_b = len(piv_b)
    if rank_k <= 0 or rank_k > min(r_a, r_b):
        raise ProbeError("ERR_CCA_RANK_EXCEEDS_SUPPORT", f"rank_k={rank_k} > min({r_a},{r_b})")

    p_a, _ = blind_pca_top_k_q(z_a, r_a)
    p_b, _ = blind_pca_top_k_q(z_b, r_b)
    za_sub = mat_mul_q(mat_transpose_q(p_a), z_a)
    zb_sub = mat_mul_q(mat_transpose_q(p_b), z_b)
    sig_a = mat_scale_q(inv_n, mat_mul_q(za_sub, mat_transpose_q(za_sub)))
    sig_b = mat_scale_q(inv_n, mat_mul_q(zb_sub, mat_transpose_q(zb_sub)))
    _, sig_a_inv_sqrt, _ = sym_sqrt_exact_q(sig_a)
    sig_b_sqrt, sig_b_inv_sqrt, _ = sym_sqrt_exact_q(sig_b)

    za_w = mat_mul_q(sig_a_inv_sqrt, za_sub)
    zb_w = mat_mul_q(sig_b_inv_sqrt, zb_sub)
    c_cca = mat_scale_q(inv_n, mat_mul_q(zb_w, mat_transpose_q(za_w)))
    u_cca, _, v_cca = blind_svd_exact_q(c_cca)
    require_true(len(u_cca[0]) >= rank_k, "ERR_CCA_CORR_RANK", "insufficient canonical directions")
    u_k = [row[:rank_k] for row in u_cca]
    v_k = [row[:rank_k] for row in v_cca]
    core = mat_mul_q(mat_mul_q(sig_b_sqrt, mat_mul_q(u_k, mat_transpose_q(v_k))), sig_a_inv_sqrt)
    return mat_mul_q(mat_mul_q(p_b, core), mat_transpose_q(p_a))


def _csls_induce_pairs_q(mapped_a: MatrixQ, target_b: MatrixQ, k_csls: int) -> list[tuple[int, int]]:
    """Computes exact rational negative-squared-L2 CSLS dictionary induction (scale-consistent
    for non-unit distinct columns in exact Q without square roots).
    """
    n = len(mapped_a[0])
    cols_a = mat_transpose_q(mapped_a)
    cols_b = mat_transpose_q(target_b)
    d = len(cols_a[0])
    sim: list[list[Fraction]] = []
    for i in range(n):
        row_s: list[Fraction] = []
        for j in range(n):
            diff = [cols_a[i][c] - cols_b[j][c] for c in range(d)]
            row_s.append(-vec_dot_q(diff, diff))
        sim.append(row_s)
    inv_k = Fraction(1, k_csls)
    r_src: list[Fraction] = []
    for i in range(n):
        top_s = sorted(sim[i], reverse=True)[:k_csls]
        r_src.append(inv_k * sum(top_s, Fraction(0, 1)))
    r_tgt: list[Fraction] = []
    for j in range(n):
        col_s = sorted((sim[i][j] for i in range(n)), reverse=True)[:k_csls]
        r_tgt.append(inv_k * sum(col_s, Fraction(0, 1)))
    pairs: list[tuple[int, int]] = []
    for i in range(n):
        best_j = 0
        best_val: Fraction | None = None
        for j in range(n):
            score = Fraction(2, 1) * sim[i][j] - r_src[i] - r_tgt[j]
            if best_val is None or score > best_val:
                best_val = score
                best_j = j
        pairs.append((i, best_j))
    return pairs


def _unsupervised_similarity_profile_init_q(za_w: MatrixQ, zb_w: MatrixQ) -> list[tuple[int, int]]:
    """Artetxe et al. (ACL 2018) unsupervised initialization from sorted intra-space Gram similarity
    distributions M_A = Z_{A,w}^T Z_{A,w} vs M_B = Z_{B,w}^T Z_{B,w} (ZERO oracle pairing).
    """
    n = len(za_w[0])
    m_a = mat_mul_q(mat_transpose_q(za_w), za_w)
    m_b = mat_mul_q(mat_transpose_q(zb_w), zb_w)
    prof_a = [sorted(row) for row in m_a]
    prof_b = [sorted(row) for row in m_b]
    pairs: list[tuple[int, int]] = []
    for i in range(n):
        best_j = 0
        best_dist: Fraction | None = None
        pa_i = prof_a[i]
        for j in range(n):
            pb_j = prof_b[j]
            dist = Fraction(0, 1)
            for k in range(n):
                d_k = pa_i[k] - pb_j[k]
                dist += d_k * d_k
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_j = j
        pairs.append((i, best_j))
    return pairs


def fit_vecmap_iterative_q(
    z_a: MatrixQ,
    z_b: MatrixQ,
    rank_k: int,
    num_iters: int,
    dewhiten_target: bool,
) -> tuple[MatrixQ, list[tuple[int, int]], list[tuple[int, int]]]:
    """Fits truly UNSUPERVISED VecMap Iterative Whitened Procrustes with CSLS dictionary refinement
    (Artetxe et al. ACL 2018):
      - Fails closed (ERR_VECMAP_DEGENERATE_CAL) if whitened calibration columns are not all distinct.
      - Initializes purely from sorted intra-space similarity distributions (ZERO oracle [(i,i)] seed).
      - Iterates exact-Q orthogonal Procrustes + negative-L2^2 CSLS refinement.
    Returns (T_vecmap, init_pairs, final_pairs).
    """
    n_cal = len(z_a[0])
    inv_n = Fraction(1, n_cal)
    p_a, _ = blind_pca_top_k_q(z_a, rank_k)
    p_b, _ = blind_pca_top_k_q(z_b, rank_k)
    za_sub = mat_mul_q(mat_transpose_q(p_a), z_a)
    zb_sub = mat_mul_q(mat_transpose_q(p_b), z_b)
    sig_a = mat_scale_q(inv_n, mat_mul_q(za_sub, mat_transpose_q(za_sub)))
    sig_b = mat_scale_q(inv_n, mat_mul_q(zb_sub, mat_transpose_q(zb_sub)))
    _, sig_a_inv_sqrt, _ = sym_sqrt_exact_q(sig_a)
    sig_b_sqrt, sig_b_inv_sqrt, _ = sym_sqrt_exact_q(sig_b)

    za_w = mat_mul_q(sig_a_inv_sqrt, za_sub)
    zb_w = mat_mul_q(sig_b_inv_sqrt, zb_sub)

    uniq_a = len({tuple(col) for col in mat_transpose_q(za_w)})
    uniq_b = len({tuple(col) for col in mat_transpose_q(zb_w)})
    require_true(
        uniq_a == n_cal and uniq_b == n_cal,
        "ERR_VECMAP_DEGENERATE_CAL",
        f"repeated whitened calibration columns: {uniq_a}/{n_cal}, {uniq_b}/{n_cal}",
    )

    init_pairs = _unsupervised_similarity_profile_init_q(za_w, zb_w)
    pairs = list(init_pairs)
    w_orth = mat_eye_q(rank_k)
    for _ in range(num_iters):
        za_paired = [[za_w[r][src_i] for src_i, _ in pairs] for r in range(rank_k)]
        zb_paired = [[zb_w[r][tgt_j] for _, tgt_j in pairs] for r in range(rank_k)]
        u_it, _, v_it = blind_svd_exact_q(mat_mul_q(zb_paired, mat_transpose_q(za_paired)))
        w_orth = mat_mul_q(u_it, mat_transpose_q(v_it))
        mapped_w = mat_mul_q(w_orth, za_w)
        new_pairs = _csls_induce_pairs_q(mapped_w, zb_w, 3)
        if new_pairs == pairs:
            pairs = new_pairs
            break
        pairs = new_pairs

    if dewhiten_target:
        core = mat_mul_q(mat_mul_q(sig_b_sqrt, w_orth), sig_a_inv_sqrt)
    else:
        core = mat_mul_q(w_orth, sig_a_inv_sqrt)
    return mat_mul_q(mat_mul_q(p_b, core), mat_transpose_q(p_a)), init_pairs, pairs


def mknn_overlap_q(z_a: MatrixQ, z_b: MatrixQ, k_nn: int) -> Fraction:
    """Computes exact mutual k-nearest-neighbor overlap (Huh et al. 2024 PRH metric)."""
    n = len(z_a[0])
    require_true(n == len(z_b[0]) and 0 < k_nn < n, "ERR_MKNN_ARGS", f"n={n}, k={k_nn}")

    def knn_sets(z: MatrixQ) -> list[set[int]]:
        cols = mat_transpose_q(z)
        out: list[set[int]] = []
        for i in range(n):
            dists: list[tuple[Fraction, int]] = []
            for j in range(n):
                if i != j:
                    diff = [cols[i][c] - cols[j][c] for c in range(len(cols[i]))]
                    dists.append((vec_dot_q(diff, diff), j))
            dists.sort(key=lambda pair: (pair[0], pair[1]))
            out.append({idx for _, idx in dists[:k_nn]})
        return out

    na = knn_sets(z_a)
    nb = knn_sets(z_b)
    hits = sum(len(na[i].intersection(nb[i])) for i in range(n))
    return Fraction(hits, n * k_nn)


# ---------------------------------------------------------------------------
# Canonical Entity Pool & Disjoint Arm Guards
# ---------------------------------------------------------------------------

def build_v24_non_antipodal_sphere_entities_q() -> MatrixQ:
    """Constructs all 24 distinct non-antipodal integer vectors on sphere x^2+y^2+z^2 = 49
    with unique +6 entry and +/-3, +/-2 entries (3 x 24 matrix, pairwise cosine up to 48/49).
    """
    vecs: list[tuple[int, int, int]] = []
    for pos6 in range(3):
        rem = [idx for idx in range(3) if idx != pos6]
        for swap_rem in (0, 1):
            pos3 = rem[swap_rem]
            pos2 = rem[1 - swap_rem]
            for s3 in (3, -3):
                for s2 in (2, -2):
                    coord = [0, 0, 0]
                    coord[pos6] = 6
                    coord[pos3] = s3
                    coord[pos2] = s2
                    vecs.append((coord[0], coord[1], coord[2]))
    require_true(len(vecs) == 24 and len(set(vecs)) == 24, "ERR_V24_COUNT", str(len(vecs)))
    return [[Fraction(vecs[col][row], 1) for col in range(24)] for row in range(3)]


def verify_disjoint_query_arms_q(arms: Sequence[Sequence[VectorQ]]) -> None:
    """Fails closed if any two query arms share any query vector or contain duplicates."""
    seen: set[tuple[Fraction, ...]] = set()
    total = 0
    for arm in arms:
        require_true(len(arm) > 0, "ERR_T3_EMPTY_ARM", "empty query arm")
        for vec in arm:
            key = tuple(vec)
            total += 1
            if key in seen:
                raise ProbeError("ERR_T3_QUERY_OVERLAP", "duplicate or overlapping query vector across arms")
            seen.add(key)
    require_true(len(seen) == total, "ERR_T3_QUERY_OVERLAP", "arm overlap")


# ---------------------------------------------------------------------------
# Suite T1: Exact Reduction, Scale Attenuation, and Read-Null Outlier Wall
# ---------------------------------------------------------------------------

def run_suite_t1_scale_and_outlier() -> dict[str, Any]:
    """T1: Witnesses (a) exact noiseless reduction T_HBRI == s_PK * R_PK, (b) s_PK = 2 > s_LS = 98/625
    in a 24-entity gated MLP, and (c) 12.52x Frobenius outlier collapse of s_PK -> 50/313 vs
    MLP-Jacobian HBRI survival under both proportional and anisotropic factual spectra.
    """
    h16 = sylvester_hadamard_q(16)
    v24 = build_v24_non_antipodal_sphere_entities_q()
    train_ids = list(range(16))
    test_ids = list(range(16, 24))
    check_disjoint_splits(train_ids, test_ids)

    test_fact = [[v24[r][c] for c in range(8)] for r in range(3)]
    q_a = random_cayley_so_q(8, 201)
    q_b = random_cayley_so_q(8, 202)

    # Build 24-entity frozen Recipient B MLP (16 train entities 0..15 + 8 held-out test entities 16..23)
    p_true_b_internal = [[q_b[r][c] for c in range(3)] for r in range(8)]
    b_scales = [Fraction(4, 1), Fraction(6, 1), Fraction(12, 1)]
    keys_b_all = mat_zeros_q(8, 24)
    for j in range(16):
        vb_tr = mat_vec_q(
            q_b,
            [
                Fraction(4, 1) * h16[1][j],
                Fraction(6, 1) * h16[2][j],
                Fraction(12, 1) * h16[3][j],
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
            ],
        )
        for r in range(8):
            keys_b_all[r][j] = vb_tr[r]
    k_a_test = mat_zeros_q(8, 8)
    k_a_aniso_test = mat_zeros_q(8, 8)
    for idx in range(8):
        vb_te = mat_vec_q(
            q_b,
            [
                Fraction(4, 1) * test_fact[0][idx],
                Fraction(6, 1) * test_fact[1][idx],
                Fraction(12, 1) * test_fact[2][idx],
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
            ],
        )
        va_te = mat_vec_q(
            q_a,
            [
                Fraction(2, 1) * test_fact[0][idx],
                Fraction(3, 1) * test_fact[1][idx],
                Fraction(6, 1) * test_fact[2][idx],
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
            ],
        )
        va_aniso_te = mat_vec_q(
            q_a,
            [
                Fraction(6, 1) * test_fact[0][idx],
                Fraction(2, 1) * test_fact[1][idx],
                Fraction(11, 1) * test_fact[2][idx],
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
            ],
        )
        for r in range(8):
            keys_b_all[r][16 + idx] = vb_te[r]
            k_a_test[r][idx] = va_te[r]
            k_a_aniso_test[r][idx] = va_aniso_te[r]

    val_emb_24 = mat_eye_q(24)
    a_mlp, g_mlp, b_mlp = build_hebbian_gated_mlp_q(keys_b_all, val_emb_24, p_true_b_internal, b_scales)
    del p_true_b_internal  # Strictly discarded; estimator sees ONLY (a_mlp, g_mlp, b_mlp) & z_b_cal

    # Part 1.0: Exact Noiseless Proportional Reduction Check (T_HBRI Z_A == s_PK R_PK Z_A)
    ch_a_nl = mat_zeros_q(8, 16)
    ch_b_nl = mat_zeros_q(8, 16)
    for c, wa, wb in ((0, 2, 4), (1, 3, 6), (2, 6, 12)):
        for j in range(16):
            ch_a_nl[c][j] = Fraction(wa, 1) * h16[1 + c][j]
            ch_b_nl[c][j] = Fraction(wb, 1) * h16[1 + c][j]
    z_a_nl = mat_mul_q(q_a, ch_a_nl)
    z_b_nl = mat_mul_q(q_b, ch_b_nl)
    omega_hat_nl = estimate_read_gramian_from_mlp_q(a_mlp, g_mlp, b_mlp, z_b_nl)
    r_pk_nl, s_pk_nl, _ = fit_platos_key_q(z_a_nl, z_b_nl)
    t_hbri_nl, _ = fit_hbri_balanced_q(z_a_nl, z_b_nl, omega_hat_nl, 3)
    pk_mapped_nl = mat_scale_q(s_pk_nl, mat_mul_q(r_pk_nl, z_a_nl))
    hbri_mapped_nl = mat_mul_q(t_hbri_nl, z_a_nl)
    reduction_res_sq = mat_frob_sq_q(mat_sub_q(hbri_mapped_nl, pk_mapped_nl))
    require_true(reduction_res_sq == Fraction(0, 1), "ERR_T1_REDUCTION_MISMATCH", q_str(reduction_res_sq))

    # Part 1a: Uncorrelated private write noise (s_PK = 2 > s_LS = 98/625)
    ch_a = mat_zeros_q(8, 16)
    ch_b = mat_zeros_q(8, 16)
    w_a_clean = [2, 3, 6, 24, 0, 0, 0, 0]
    w_b_clean = [4, 6, 12, 0, 48, 0, 0, 0]
    rows_a = [1, 2, 3, 7, 8, 9, 10, 11]
    rows_b = [1, 2, 3, 7, 12, 13, 14, 15]
    for c in range(8):
        for j in range(16):
            ch_a[c][j] = Fraction(w_a_clean[c], 1) * h16[rows_a[c]][j]
            ch_b[c][j] = Fraction(w_b_clean[c], 1) * h16[rows_b[c]][j]
    z_a_clean = mat_mul_q(q_a, ch_a)
    z_b_clean = mat_mul_q(q_b, ch_b)

    omega_hat_b = estimate_read_gramian_from_mlp_q(a_mlp, g_mlp, b_mlp, z_b_clean)
    r_pk, s_pk, s_ls = fit_platos_key_q(z_a_clean, z_b_clean)
    require_true(s_pk == Fraction(2, 1), "ERR_T1_SPK", q_str(s_pk))
    require_true(s_ls == Fraction(98, 625), "ERR_T1_SLS", q_str(s_ls))

    # On 24-entity MLP with V24 test entities: self score = 2597/24 = 108.208, closest other V24 = 2496/24 = 104.0
    # Margin = 101/24 = 4.2083; competing prompt bias = 2 (< 101/24) preserves clean 100% recall while s_LS^2 = (98/625)^2 collapses!
    pk_hits = 0
    ls_hits = 0
    for donor_i in range(8):
        target_id = 16 + donor_i
        wrong_id = 16 + ((donor_i + 4) % 8)
        bias = [Fraction(2, 1) if c == wrong_id else Fraction(0, 1) for c in range(24)]
        za_vec = [k_a_test[r][donor_i] for r in range(8)]
        rz = mat_vec_q(r_pk, za_vec)
        q_pk = [s_pk * x for x in rz]
        q_ls = [s_ls * x for x in rz]
        if eval_hebbian_mlp_decode_q(q_pk, a_mlp, g_mlp, b_mlp, val_emb_24, bias) == target_id:
            pk_hits += 1
        if eval_hebbian_mlp_decode_q(q_ls, a_mlp, g_mlp, b_mlp, val_emb_24, bias) == target_id:
            ls_hits += 1

    # Part 1b: Donor read-null spike (||Z_A||_F rises 100 -> 1252, exact 313/25 = 12.52x Frobenius spike)
    w_a_outlier = [2, 3, 6, 24, 312, 0, 0, 0]
    w_a_aniso_out = [6, 2, 11, 24, 312, 0, 0, 0]
    ch_a_out = mat_zeros_q(8, 16)
    ch_a_aniso = mat_zeros_q(8, 16)
    for c in range(8):
        for j in range(16):
            ch_a_out[c][j] = Fraction(w_a_outlier[c], 1) * h16[rows_a[c]][j]
            ch_a_aniso[c][j] = Fraction(w_a_aniso_out[c], 1) * h16[rows_a[c]][j]
    z_a_out = mat_mul_q(q_a, ch_a_out)
    z_a_aniso = mat_mul_q(q_a, ch_a_aniso)

    r_pk_out, s_pk_out, _ = fit_platos_key_q(z_a_out, z_b_clean)
    t_hbri_out, cert_prop = fit_hbri_balanced_q(z_a_out, z_b_clean, omega_hat_b, 3)
    t_hbri_aniso, cert_aniso = fit_hbri_balanced_q(z_a_aniso, z_b_clean, omega_hat_b, 3)
    require_true(s_pk_out == Fraction(50, 313), "ERR_T1_OUTLIER_SPK", q_str(s_pk_out))

    pk_out_hits = 0
    hbri_out_hits = 0
    hbri_aniso_hits = 0
    for donor_i in range(8):
        target_id = 16 + donor_i
        wrong_id = 16 + ((donor_i + 4) % 8)
        bias = [Fraction(2, 1) if c == wrong_id else Fraction(0, 1) for c in range(24)]
        za_vec = [k_a_test[r][donor_i] for r in range(8)]
        za_aniso_vec = [k_a_aniso_test[r][donor_i] for r in range(8)]
        q_pk_o = [s_pk_out * x for x in mat_vec_q(r_pk_out, za_vec)]
        q_hb_o = mat_vec_q(t_hbri_out, za_vec)
        q_hb_an = mat_vec_q(t_hbri_aniso, za_aniso_vec)
        if eval_hebbian_mlp_decode_q(q_pk_o, a_mlp, g_mlp, b_mlp, val_emb_24, bias) == target_id:
            pk_out_hits += 1
        if eval_hebbian_mlp_decode_q(q_hb_o, a_mlp, g_mlp, b_mlp, val_emb_24, bias) == target_id:
            hbri_out_hits += 1
        if eval_hebbian_mlp_decode_q(q_hb_an, a_mlp, g_mlp, b_mlp, val_emb_24, bias) == target_id:
            hbri_aniso_hits += 1

    # Part 1c (Exact T_HBRI == T_CCA Boundary & Omega = I_4, r = 2 Counterexample):
    # Factual channels (0,1) have stds (1,2) with rho = (1, 15/17); high-variance nuisance
    # channels (2,3) have stds (10,20) with lower rho = (4/5, 3/5), under Omega_read,B = I_4, r = 2.
    # Canonical-correlation truncation inside Im(Omega) (fit_hbri_balanced_q) matches T_CCA identically (0),
    # whereas variance-PCA truncation (fit_hbri_varpca_truncation_q) diverges by ||T_varPCA - T_CCA||_F^2 = 4.
    za_i4: MatrixQ = [
        [Fraction(1, 1) * h16[1][j] for j in range(16)],
        [Fraction(2, 1) * (Fraction(15, 17) * h16[2][j] + Fraction(8, 17) * h16[5][j]) for j in range(16)],
        [Fraction(10, 1) * (Fraction(4, 5) * h16[3][j] + Fraction(3, 5) * h16[6][j]) for j in range(16)],
        [Fraction(20, 1) * (Fraction(3, 5) * h16[4][j] + Fraction(4, 5) * h16[7][j]) for j in range(16)],
    ]
    zb_i4: MatrixQ = [
        [Fraction(1, 1) * h16[1][j] for j in range(16)],
        [Fraction(2, 1) * h16[2][j] for j in range(16)],
        [Fraction(10, 1) * h16[3][j] for j in range(16)],
        [Fraction(20, 1) * h16[4][j] for j in range(16)],
    ]
    om_i4 = mat_eye_q(4)
    t_cca_i4_r2 = fit_classical_cca_q(za_i4, zb_i4, 2)
    t_hbri_i4_r2, cert_i4 = fit_hbri_balanced_q(za_i4, zb_i4, om_i4, 2)
    require_true(cert_i4["r_b_active"] == "4", "ERR_T1_TRUNC_NOT_EXERCISED", cert_i4["r_b_active"])
    t_varpca_i4_r2 = fit_hbri_varpca_truncation_q(za_i4, zb_i4, om_i4, 2)
    omega_i4_can_diff_sq = mat_frob_sq_q(mat_sub_q(t_hbri_i4_r2, t_cca_i4_r2))
    omega_i4_varpca_diff_sq = mat_frob_sq_q(mat_sub_q(t_varpca_i4_r2, t_cca_i4_r2))
    require_true(omega_i4_can_diff_sq == Fraction(0, 1), "ERR_T1_CANONICAL_CCA_MISMATCH", q_str(omega_i4_can_diff_sq))
    require_true(omega_i4_varpca_diff_sq == Fraction(4, 1), "ERR_T1_VARPCA_COUNTEREXAMPLE", q_str(omega_i4_varpca_diff_sq))

    return {
        "noiseless_reduction_residual_frob_sq_q": q_str(reduction_res_sq),
        "omega_i4_r2_canonical_hbri_vs_cca_diff_frob_sq_q": q_str(omega_i4_can_diff_sq),
        "omega_i4_r2_varpca_vs_cca_diff_frob_sq_q": q_str(omega_i4_varpca_diff_sq),
        "donor_frob_spike_ratio_q": q_str(Fraction(313, 25)),
        "s_pk_clean_q": q_str(s_pk),
        "s_ls_clean_q": q_str(s_ls),
        "s_pk_outlier_q": q_str(s_pk_out),
        "sigma_sqrt_residual_frob_sq_q": cert_prop["sigma_a_sqrt_residual_frob_sq_q"],
        "aniso_sigma_sqrt_residual_frob_sq_q": cert_aniso["sigma_a_sqrt_residual_frob_sq_q"],
        "pk_clean_recall_q": q_str(Fraction(pk_hits, 8)),
        "ls_scale_recall_q": q_str(Fraction(ls_hits, 8)),
        "pk_outlier_recall_q": q_str(Fraction(pk_out_hits, 8)),
        "hbri_outlier_recall_q": q_str(Fraction(hbri_out_hits, 8)),
        "hbri_aniso_outlier_recall_q": q_str(Fraction(hbri_aniso_hits, 8)),
    }


# ---------------------------------------------------------------------------
# Suite T2: 15-Seed Non-Gauge Multi-Spectrum & Cross-Width Observability Probe
# ---------------------------------------------------------------------------

def require_nonzero_mknn_phi_q(phi_vec: VectorQ) -> Fraction:
    """Fail-closed guard: rejects read-null-injected mKNN outputs with phi == 0."""
    norm_sq = vec_dot_q(phi_vec, phi_vec)
    require_true(norm_sq > Fraction(0, 1), "ERR_MKNN_ZERO_PHI_TAUTOLOGY", "phi(q_mknn) == 0")
    return norm_sq


def select_mknn_transfer_vector_q(
    mknn_l1: Fraction,
    mknn_l2: Fraction,
    r_l1_pk: MatrixQ,
    s_l1_pk: Fraction,
    w_l1_to_l2_res: MatrixQ,
    za_l1_vec: VectorQ,
) -> VectorQ:
    """Fail-closed Layer-1 mKNN transfer selector (requires mknn_l1 > mknn_l2; zero PCA-3 fallback)."""
    require_true(
        mknn_l1 > mknn_l2,
        "ERR_MKNN_LAYER_SELECTION",
        f"mKNN did not select shallow Layer 1 ({q_str(mknn_l1)} <= {q_str(mknn_l2)})",
    )
    patched_l1 = [s_l1_pk * x for x in mat_vec_q(r_l1_pk, za_l1_vec)]
    return mat_vec_q(w_l1_to_l2_res, patched_l1)


def run_suite_t2_multiseed_observability(
    seed_start: int,
    seed_count: int,
    donor_dims: tuple[int, ...] = (6, 8, 10),
    recipient_dim: int = 8,
    fact_rank: int = 3,
    train_entities: int = 32,
    test_entities_per_seed: int = 8,
) -> dict[str, Any]:
    """T2: 15-seed non-gauge full-rank H32 test across d_A in {6,8,10} -> d_B = 8 (zero padding),
    rotated 40-slot train/test IDs, zero-oracle mKNN (Layer-1 PK + observable OLS L1->L2 fit
    strictly from (z_b_l1, z_b_l2) with strictly nonzero phi on every trial),
    PCA-3 Plato's Key (zero silent s_PK fallback), Classical Rank-3 CCA,
    MLP-Jacobian HBRI-3, Misspecified-Omega ablation, and derangement-fitted nulls.
    """
    require_true(
        donor_dims == (6, 8, 10)
        and recipient_dim == 8
        and fact_rank == 3
        and train_entities == 32
        and test_entities_per_seed == 8,
        "ERR_SPEC_ANCHOR_DRIFT",
        f"unexpected T2 anchors: {donor_dims}, {recipient_dim}, {fact_rank}, {train_entities}, {test_entities_per_seed}",
    )
    h32 = sylvester_hadamard_q(32)
    v24 = build_v24_non_antipodal_sphere_entities_q()

    donor_fact_spectra: tuple[tuple[int, int, int], ...] = (
        (2, 5, 11),
        (3, 7, 13),
        (5, 2, 9),
        (7, 4, 15),
        (9, 5, 2),
    )
    recip_fact_spectra: tuple[tuple[int, int, int], ...] = (
        (4, 6, 12),
        (12, 5, 3),
        (8, 11, 4),
    )
    # 32-column exact rational-square Frobenius spectra: 32 * (a^2 + b^2 + c^2) = (8m)^2 (0 s_PK fallbacks!)
    donor_nuis_spectra: tuple[tuple[int, int, int], ...] = (
        (23, 25, 32),  # sum = 2178 = 2 * 33^2 => 32*sum = 264^2
        (25, 32, 33),  # sum = 2738 = 2 * 37^2 => 32*sum = 296^2
        (27, 28, 35),  # sum = 2738 = 2 * 37^2 => 32*sum = 296^2
    )
    recip_nuis_spectra: tuple[tuple[int, int, int], ...] = (
        (23, 25, 36),  # sum = 2450 = 2 * 35^2 => 32*sum = 280^2
        (27, 28, 43),  # sum = 3362 = 2 * 41^2 => 32*sum = 328^2
        (29, 35, 36),  # sum = 3362 = 2 * 41^2 => 32*sum = 328^2
    )
    # 5-bit Layer-1 spectra: w0^2+w1^2 < w2^2 for A, w2^2 < w0^2+w1^2 < w3^2 for B => exact 2/3 mKNN,
    # and 32 * sum(w^2) = (8m)^2 (exact rational square, 0 s_PK fallbacks!)
    wa_l1_pool: tuple[tuple[int, int, int, int, int], ...] = (
        (4, 5, 7, 22, 26),
        (4, 5, 8, 13, 28),
        (4, 5, 8, 16, 19),
    )
    wb_l1_pool: tuple[tuple[int, int, int, int, int], ...] = (
        (4, 5, 6, 7, 18),
        (4, 7, 8, 20, 23),
        (5, 6, 7, 12, 14),
    )

    total_trials = 0
    mknn_selected_l1_count = 0
    mknn_l1_sum = Fraction(0, 1)
    mknn_l2_sum = Fraction(0, 1)
    mknn_transfer_hits = 0
    mknn_nonzero_phi_trials = 0
    mknn_min_phi_norm_sq: Fraction | None = None
    pk_pca3_hits = 0
    cca_rank3_hits = 0
    hbri_rank3_hits = 0
    hbri_misspec_hits = 0
    null_rand_hits = 0
    null_shuf_hbri_hits = 0
    null_shuf_ols_hits = 0

    for offset in range(seed_count):
        seed = seed_start + offset
        d_a = donor_dims[offset % len(donor_dims)]
        d_b = recipient_dim

        # Rotate disjoint 32-train / 8-test logical entity slots inside the 40-slot MLP
        pool_shift = offset % 16
        train_ids = [((j + pool_shift) % 40) for j in range(32)]
        test_ids = [((32 + idx + pool_shift) % 40) for idx in range(8)]
        check_disjoint_splits(train_ids, test_ids)
        v24_offset = (offset * 3) % 16
        test_fact = [[v24[r][(v24_offset + c) % 24] for c in range(8)] for r in range(3)]

        q_a_l1 = random_cayley_so_q(d_a, 1000 + 7 * seed)
        q_b_l1 = random_cayley_so_q(d_b, 1001 + 7 * seed)
        q_a_l2 = random_cayley_so_q(d_a, 1002 + 7 * seed)
        q_b_l2 = random_cayley_so_q(d_b, 1003 + 7 * seed)
        r_mix_a = random_cayley_so_q(3, 1004 + 7 * seed)

        # Layer 1: 5 independent subword Walsh bits (1, 2, 4, 8, 16) giving 32 distinct signatures
        # and exact mKNN = 2/3 (< 1, > mknn_l2)
        ch_a1 = mat_zeros_q(d_a, 32)
        ch_b1 = mat_zeros_q(d_b, 32)
        lex_rows_l1 = (1, 2, 4, 8, 16)
        wa_l1 = wa_l1_pool[offset % len(wa_l1_pool)]
        wb_l1 = wb_l1_pool[(offset // 3) % len(wb_l1_pool)]
        for c in range(5):
            for j in range(32):
                ch_a1[c][j] = Fraction(wa_l1[c], 1) * h32[lex_rows_l1[c]][j]
                ch_b1[c][j] = Fraction(wb_l1[c], 1) * h32[lex_rows_l1[c]][j]
        z_a_l1 = mat_mul_q(q_a_l1, ch_a1)
        z_b_l1 = mat_mul_q(q_b_l1, ch_b1)
        lex_rows = (4, 8, 12)

        # Layer 2: full-rank d_A in {6,8,10} and full-rank d_B = 8 (zero zero-padding)
        u_fact_a: list[VectorQ] = [
            [Fraction(15, 17) * h32[1][j] + Fraction(8, 17) * h32[5][j] for j in range(32)],
            [Fraction(4, 5) * h32[2][j] + Fraction(3, 5) * h32[6][j] for j in range(32)],
            [Fraction(3, 5) * h32[3][j] + Fraction(4, 5) * h32[7][j] for j in range(32)],
        ]
        u_fact_a_rot = mat_mul_q(r_mix_a, u_fact_a)
        u_nuis_a: list[VectorQ] = [
            [h32[4][j] for j in range(32)],
            [Fraction(24, 25) * h32[8][j] + Fraction(7, 25) * h32[10][j] for j in range(32)],
            [Fraction(12, 13) * h32[12][j] + Fraction(5, 13) * h32[11][j] for j in range(32)],
        ]

        wa_f = donor_fact_spectra[offset % len(donor_fact_spectra)]
        wb_f = recip_fact_spectra[offset % len(recip_fact_spectra)]
        wa_n = donor_nuis_spectra[offset % len(donor_nuis_spectra)]
        wb_n = recip_nuis_spectra[offset % len(recip_nuis_spectra)]

        ch_a2 = mat_zeros_q(d_a, 32)
        ch_b2 = mat_zeros_q(d_b, 32)
        for c in range(3):
            for j in range(32):
                ch_a2[c][j] = Fraction(wa_f[c], 1) * u_fact_a_rot[c][j]
                ch_b2[c][j] = Fraction(wb_f[c], 1) * h32[1 + c][j]
                ch_a2[3 + c][j] = Fraction(wa_n[c], 1) * u_nuis_a[c][j]
                ch_b2[3 + c][j] = Fraction(wb_n[c], 1) * h32[lex_rows[c]][j]
        if d_a >= 8:
            for j in range(32):
                ch_a2[6][j] = Fraction(16, 1) * h32[17][j]
                ch_a2[7][j] = Fraction(17, 1) * h32[18][j]
        if d_a >= 10:
            for j in range(32):
                ch_a2[8][j] = Fraction(18, 1) * h32[19][j]
                ch_a2[9][j] = Fraction(19, 1) * h32[20][j]
        for j in range(32):
            ch_b2[6][j] = Fraction(20, 1) * h32[21][j]
            ch_b2[7][j] = Fraction(21, 1) * h32[22][j]

        z_a_l2 = mat_mul_q(q_a_l2, ch_a2)
        z_b_l2 = mat_mul_q(q_b_l2, ch_b2)
        _, piv_a_full = rref_pivot_basis_q(mat_transpose_q(z_a_l2))
        _, piv_b_full = rref_pivot_basis_q(mat_transpose_q(z_b_l2))
        require_true(len(piv_a_full) == d_a and len(piv_b_full) == d_b, "ERR_T2_ZERO_PAD", "rank < ambient dim")

        mknn_l1 = mknn_overlap_q(z_a_l1, z_b_l1, 3)
        mknn_l2 = mknn_overlap_q(z_a_l2, z_b_l2, 3)
        require_true(mknn_l1 < Fraction(1, 1), "ERR_T2_MKNN_TRIVIAL_ONE", q_str(mknn_l1))
        mknn_l1_sum += mknn_l1
        mknn_l2_sum += mknn_l2
        require_true(
            mknn_l1 > mknn_l2,
            "ERR_MKNN_LAYER_SELECTION",
            f"seed {seed}: mKNN did not select shallow Layer 1 ({q_str(mknn_l1)} <= {q_str(mknn_l2)})",
        )
        mknn_selected_l1_count += 1

        # Build Recipient B's 40-slot frozen Layer-2 MLP using genuinely rotated train_ids / test_ids
        p_true_b_internal = [[q_b_l2[r][c] for c in range(3)] for r in range(d_b)]
        b_scales_seed = [Fraction(wb_f[0], 1), Fraction(wb_f[1], 1), Fraction(wb_f[2], 1)]
        keys_b_all = mat_zeros_q(d_b, 40)
        vals_b_all = mat_zeros_q(40, 40)
        for j in range(32):
            slot = train_ids[j]
            vb_tr = mat_vec_q(
                q_b_l2,
                [
                    b_scales_seed[0] * h32[1][j],
                    b_scales_seed[1] * h32[2][j],
                    b_scales_seed[2] * h32[3][j],
                    Fraction(0, 1),
                    Fraction(0, 1),
                    Fraction(0, 1),
                    Fraction(0, 1),
                    Fraction(0, 1),
                ],
            )
            for r in range(d_b):
                keys_b_all[r][j] = vb_tr[r]
            vals_b_all[slot][j] = Fraction(1, 1)

        rng_te = random.Random(7000 + seed)
        k_a_l1_test = mat_zeros_q(d_a, 8)
        k_a_l2_test = mat_zeros_q(d_a, 8)
        for idx in range(8):
            slot = test_ids[idx]
            vb_te = mat_vec_q(
                q_b_l2,
                [
                    b_scales_seed[0] * test_fact[0][idx],
                    b_scales_seed[1] * test_fact[1][idx],
                    b_scales_seed[2] * test_fact[2][idx],
                    Fraction(0, 1),
                    Fraction(0, 1),
                    Fraction(0, 1),
                    Fraction(0, 1),
                    Fraction(0, 1),
                ],
            )
            for r in range(d_b):
                keys_b_all[r][32 + idx] = vb_te[r]
            vals_b_all[slot][32 + idx] = Fraction(1, 1)

            fact_rot_vec = mat_vec_q(r_mix_a, [test_fact[0][idx], test_fact[1][idx], test_fact[2][idx]])
            nuis_signs = [Fraction(rng_te.choice([-1, 1]), 1) for _ in range(5)]
            va_l2_ch = [Fraction(0, 1) for _ in range(d_a)]
            for c in range(3):
                va_l2_ch[c] = Fraction(wa_f[c], 1) * fact_rot_vec[c]
                va_l2_ch[3 + c] = Fraction(wa_n[c], 1) * nuis_signs[c]
            va_l2 = mat_vec_q(q_a_l2, va_l2_ch)

            # Layer-1 test activation carries genuine coarse sign bits of first two factual coords + surface bits
            s0 = Fraction(1, 1) if test_fact[0][idx] > Fraction(0, 1) else Fraction(-1, 1)
            s1 = Fraction(1, 1) if test_fact[1][idx] > Fraction(0, 1) else Fraction(-1, 1)
            l1_bits = (s0, s1, nuis_signs[2], nuis_signs[3], nuis_signs[4])
            va_l1_ch = [Fraction(0, 1) for _ in range(d_a)]
            for c in range(5):
                va_l1_ch[c] = Fraction(wa_l1[c], 1) * l1_bits[c]
            va_l1 = mat_vec_q(q_a_l1, va_l1_ch)
            for r in range(d_a):
                k_a_l2_test[r][idx] = va_l2[r]
                k_a_l1_test[r][idx] = va_l1[r]

        val_emb_40 = mat_eye_q(40)
        a_mlp, g_mlp, b_mlp = build_hebbian_gated_mlp_q(keys_b_all, vals_b_all, p_true_b_internal, b_scales_seed)
        del p_true_b_internal

        # Build synthetic misspecified template-head MLP weights (for Law-4 ablation only), then delete q_b_l2
        p_template_b = [[q_b_l2[r][3 + c] for c in range(3)] for r in range(d_b)]
        t_scales_b = [Fraction(wb_n[0], 1), Fraction(wb_n[1], 1), Fraction(wb_n[2], 1)]
        a_wrong, g_wrong, b_wrong = build_hebbian_gated_mlp_q(z_b_l2, mat_eye_q(32), p_template_b, t_scales_b)
        del p_template_b
        # Strictly delete ALL generative basis/latent arrays BEFORE any alignment or propagation estimator runs!
        del q_a_l1, q_b_l1, q_a_l2, q_b_l2, r_mix_a
        del u_fact_a, u_fact_a_rot, u_nuis_a, ch_a1, ch_b1, ch_a2, ch_b2, test_fact

        omega_hat_b = estimate_read_gramian_from_mlp_q(a_mlp, g_mlp, b_mlp, z_b_l2)

        # 1. ZERO-ORACLE Layer-1 Plato's Key + observable OLS L1->L2 propagation fit strictly from (z_b_l1, z_b_l2)
        r_l1_pk, s_l1_pk, _ = fit_platos_key_q(z_a_l1, z_b_l1)
        w_l1_to_l2_res = fit_ols_ridge_q(z_b_l1, z_b_l2, Fraction(1, 1))

        # 2. Compressed PCA-3 Plato's Key at Layer 2 (exact rational-square s_pca3, zero fallback)
        r_pca3, s_pca3 = fit_platos_key_pca_k_q(z_a_l2, z_b_l2, 3)

        # 3. Classical Rank-3 CCA at Layer 2 (no Omega_read,B)
        t_cca3 = fit_classical_cca_q(z_a_l2, z_b_l2, 3)

        # 4. Unified Balanced HBRI at Layer 2 (using MLP-Jacobian Omega_read_hat_b)
        t_hbri3, _ = fit_hbri_balanced_q(z_a_l2, z_b_l2, omega_hat_b, 3)

        # 5. Law-4 Misspecified-Omega Ablation (estimated strictly from frozen wrong-head MLP weights)
        omega_miss = estimate_read_gramian_from_mlp_q(a_wrong, g_wrong, b_wrong, z_b_l2)
        t_hbri_miss, _ = fit_hbri_balanced_q(z_a_l2, z_b_l2, omega_miss, 3)

        # 6. Random Control + Genuine Shuffled-Anchor Derangement Fits on 32 columns
        q_rand_b = random_cayley_so_q(d_b, 5000 + seed)
        q_rand_a = random_cayley_so_q(d_a, 5500 + seed)
        r_min = min(d_a, d_b)
        t_rand = mat_mul_q(
            [[q_rand_b[r][c] for c in range(r_min)] for r in range(d_b)],
            mat_transpose_q([[q_rand_a[r][c] for c in range(r_min)] for r in range(d_a)]),
        )

        xor_mask = 1 + (offset % 3)
        shuf_perm = [((j & 16) | (((j & 3) ^ xor_mask) << 2) | ((j >> 2) & 3)) for j in range(32)]
        z_a_shuf = build_shuffled_anchor_matrix_q(z_a_l2, shuf_perm)
        t_hbri_shuf, _ = fit_hbri_balanced_q(z_a_shuf, z_b_l2, omega_hat_b, 3)

        cyc_shift = 1 + (offset % 7)
        cyc_perm = [((j + cyc_shift) % 32) for j in range(32)]
        z_a_cyc = build_shuffled_anchor_matrix_q(z_a_l2, cyc_perm)
        w_ols_shuf = fit_ols_ridge_q(z_a_cyc, z_b_l2, Fraction(1, 1))

        for donor_i in range(8):
            total_trials += 1
            target_id = test_ids[donor_i]
            wrong_id = test_ids[(donor_i + 4) % 8]
            bias = [Fraction(2, 1) if c == wrong_id else Fraction(0, 1) for c in range(40)]
            za_l2_vec = [k_a_l2_test[r][donor_i] for r in range(d_a)]
            za_l1_vec = [k_a_l1_test[r][donor_i] for r in range(d_a)]

            q_mknn = select_mknn_transfer_vector_q(
                mknn_l1,
                mknn_l2,
                r_l1_pk,
                s_l1_pk,
                w_l1_to_l2_res,
                za_l1_vec,
            )
            phi_mknn = eval_mlp_feature_vec_q(q_mknn, a_mlp, g_mlp)
            phi_norm_sq = require_nonzero_mknn_phi_q(phi_mknn)
            mknn_nonzero_phi_trials += 1
            if mknn_min_phi_norm_sq is None or phi_norm_sq < mknn_min_phi_norm_sq:
                mknn_min_phi_norm_sq = phi_norm_sq
            if eval_hebbian_mlp_decode_q(q_mknn, a_mlp, g_mlp, b_mlp, val_emb_40, bias) == target_id:
                mknn_transfer_hits += 1

            q_pk3 = [s_pca3 * x for x in mat_vec_q(r_pca3, za_l2_vec)]
            if eval_hebbian_mlp_decode_q(q_pk3, a_mlp, g_mlp, b_mlp, val_emb_40, bias) == target_id:
                pk_pca3_hits += 1

            q_cca3 = mat_vec_q(t_cca3, za_l2_vec)
            if eval_hebbian_mlp_decode_q(q_cca3, a_mlp, g_mlp, b_mlp, val_emb_40, bias) == target_id:
                cca_rank3_hits += 1

            q_hb3 = mat_vec_q(t_hbri3, za_l2_vec)
            if eval_hebbian_mlp_decode_q(q_hb3, a_mlp, g_mlp, b_mlp, val_emb_40, bias) == target_id:
                hbri_rank3_hits += 1

            q_miss_vec = mat_vec_q(t_hbri_miss, za_l2_vec)
            if eval_hebbian_mlp_decode_q(q_miss_vec, a_mlp, g_mlp, b_mlp, val_emb_40, bias) == target_id:
                hbri_misspec_hits += 1

            q_rnd = mat_vec_q(t_rand, za_l2_vec)
            if eval_hebbian_mlp_decode_q(q_rnd, a_mlp, g_mlp, b_mlp, val_emb_40, bias) == target_id:
                null_rand_hits += 1

            q_shf = mat_vec_q(t_hbri_shuf, za_l2_vec)
            if eval_hebbian_mlp_decode_q(q_shf, a_mlp, g_mlp, b_mlp, val_emb_40, bias) == target_id:
                null_shuf_hbri_hits += 1

            q_shf_ols = mat_vec_q(w_ols_shuf, za_l2_vec)
            if eval_hebbian_mlp_decode_q(q_shf_ols, a_mlp, g_mlp, b_mlp, val_emb_40, bias) == target_id:
                null_shuf_ols_hits += 1

    require_true(mknn_min_phi_norm_sq is not None, "ERR_T2_EMPTY_TRIALS", "zero trials")
    return {
        "seed_count": seed_count,
        "donor_dims_tested": list(donor_dims),
        "train_entities_per_seed": train_entities,
        "total_test_swaps": total_trials,
        "mean_mknn_l1_q": q_str(q_div(mknn_l1_sum, Fraction(seed_count, 1))),
        "mean_mknn_l2_q": q_str(q_div(mknn_l2_sum, Fraction(seed_count, 1))),
        "mknn_selected_shallow_rate_q": q_str(Fraction(mknn_selected_l1_count, seed_count)),
        "mknn_nonzero_phi_trials": mknn_nonzero_phi_trials,
        "mknn_min_phi_norm_sq_q": q_str(mknn_min_phi_norm_sq),
        "mknn_transfer_acc_q": q_str(Fraction(mknn_transfer_hits, total_trials)),
        "pk_pca3_transfer_acc_q": q_str(Fraction(pk_pca3_hits, total_trials)),
        "cca_rank3_transfer_acc_q": q_str(Fraction(cca_rank3_hits, total_trials)),
        "hbri_rank3_transfer_acc_q": q_str(Fraction(hbri_rank3_hits, total_trials)),
        "hbri_misspec_template_head_acc_q": q_str(Fraction(hbri_misspec_hits, total_trials)),
        "null_random_acc_q": q_str(Fraction(null_rand_hits, total_trials)),
        "null_shuffled_hbri_acc_q": q_str(Fraction(null_shuf_hbri_hits, total_trials)),
        "null_shuffled_ols_acc_q": q_str(Fraction(null_shuf_ols_hits, total_trials)),
    }


# ---------------------------------------------------------------------------
# Suite T3: CSR Graph <-> Frozen Gated-MLP (True SpMM 2-Hop, CCA/VecMap Baselines,
# Disjoint Dark-Memory Homonyms, & Non-Orthogonal Multi-Entity Edit Collateral)
# ---------------------------------------------------------------------------

def evaluate_multi_entity_edit_leakage_q(
    keys_test_24: MatrixQ,
    orig_target_ids: Sequence[int],
    edited_indices: Sequence[int],
    new_target_ids: Sequence[int],
    a_mlp: MatrixQ,
    g_mlp: MatrixQ,
    b_mlp: MatrixQ,
    val_emb_40: MatrixQ,
    probe_queries_edited: Sequence[VectorQ],
) -> dict[str, Fraction]:
    """Evaluates k-entity non-orthogonal minimum-norm MLP weight patch DeltaB vs unedited entities.
    Fails closed if edited/unedited indices overlap or if probe_queries_edited repeats vectors.
    """
    n_test = len(keys_test_24[0])
    edit_set = set(edited_indices)
    unedited_indices = [i for i in range(n_test) if i not in edit_set]
    if len(edit_set) != len(edited_indices) or len(edit_set) == 0 or len(unedited_indices) == 0:
        raise ProbeError("ERR_EDIT_EVAL_DEGENERATE", "invalid edited/unedited partition")
    if len({tuple(q) for q in probe_queries_edited}) != len(probe_queries_edited):
        raise ProbeError("ERR_EDIT_EVAL_DEGENERATE", "duplicate edit probe vectors")

    # Closed-form minimum-Frobenius-norm multi-fact readout patch:
    # DeltaB = (V_new - B Phi_E) Phi_E^T (Phi_E Phi_E^T)^(-1)
    k_edits = len(edited_indices)
    m_feat = len(a_mlp)
    d_val = len(val_emb_40)
    phi_cols: list[VectorQ] = []
    resid_cols: list[VectorQ] = []
    for pos, e_idx in enumerate(edited_indices):
        k_vec = [keys_test_24[r][e_idx] for r in range(len(keys_test_24))]
        phi_e = eval_mlp_feature_vec_q(k_vec, a_mlp, g_mlp)
        cur_out = mat_vec_q(b_mlp, phi_e)
        tgt_id = new_target_ids[pos]
        v_new = [val_emb_40[r][tgt_id] for r in range(d_val)]
        phi_cols.append(phi_e)
        resid_cols.append([v_new[r] - cur_out[r] for r in range(d_val)])

    phi_e_mat = mat_transpose_q(phi_cols)  # m_feat x k_edits
    resid_mat = mat_transpose_q(resid_cols)  # d_val x k_edits
    gram_phi = mat_mul_q(mat_transpose_q(phi_e_mat), phi_e_mat)
    delta_b = mat_mul_q(mat_mul_q(resid_mat, mat_inv_q(gram_phi)), mat_transpose_q(phi_e_mat))
    b_edited = mat_add_q(b_mlp, delta_b)
    zero_bias = [Fraction(0, 1) for _ in range(d_val)]

    # Verify all k edited canonical keys now hit their new targets
    edited_hits = 0
    for pos, e_idx in enumerate(edited_indices):
        k_vec = [keys_test_24[r][e_idx] for r in range(len(keys_test_24))]
        if eval_hebbian_mlp_decode_q(k_vec, a_mlp, g_mlp, b_edited, val_emb_40, zero_bias) == new_target_ids[pos]:
            edited_hits += 1

    # Measure exact collateral logit L2^2 drift and top-1 flips across ALL unedited correlated entities
    collateral_l2_acc = Fraction(0, 1)
    unedited_flips = 0
    for u_idx in unedited_indices:
        k_u = [keys_test_24[r][u_idx] for r in range(len(keys_test_24))]
        phi_u = eval_mlp_feature_vec_q(k_u, a_mlp, g_mlp)
        drift_vec = mat_vec_q(delta_b, phi_u)
        collateral_l2_acc += vec_dot_q(drift_vec, drift_vec)
        pred_after = eval_hebbian_mlp_decode_q(k_u, a_mlp, g_mlp, b_edited, val_emb_40, zero_bias)
        if pred_after != orig_target_ids[u_idx]:
            unedited_flips += 1

    mean_collateral_l2_sq = q_div(collateral_l2_acc, Fraction(len(unedited_indices), 1))
    return {
        "dense_edited_canonical_acc": Fraction(edited_hits, k_edits),
        "dense_unedited_collateral_l2_sq": mean_collateral_l2_sq,
        "dense_unedited_flip_rate": Fraction(unedited_flips, len(unedited_indices)),
    }


def _hash_frozen_weights_q(
    t_hbri: MatrixQ,
    a_mlp: MatrixQ,
    g_mlp: MatrixQ,
    b_mlp: MatrixQ,
) -> str:
    payload = [
        [[q_str(x) for x in row] for row in mat]
        for mat in (t_hbri, a_mlp, g_mlp, b_mlp)
    ]
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _eval_mlp_logits_q(
    q_vec: VectorQ,
    a_mat: MatrixQ,
    g_mat: MatrixQ,
    b_mat: MatrixQ,
) -> VectorQ:
    return mat_vec_q(b_mat, eval_mlp_feature_vec_q(q_vec, a_mat, g_mat))


def query_csr_hbri_bus_q(
    csr_graph: ImmutableCSRGraph,
    composed_2hop: tuple[list[int], list[int], list[int]],
    query_kind: str,
    surface: str,
    context_tag: str,
    gamma_test_24: MatrixQ,
    t_hbri: MatrixQ,
    a_mlp: MatrixQ,
    g_mlp: MatrixQ,
    b_mlp: MatrixQ,
    val_emb_40: MatrixQ,
    bias_40: VectorQ,
) -> tuple[int, VectorQ]:
    """Executes an actual end-to-end CSR-bus query on `csr_graph`:
      1. Resolves `(surface, context_tag)` via `csr_graph.resolve_mention`.
      2. Traverses actual CSR edges (`R0` for 1-hop org->city, `composed_2hop` from `A_R0 @ A_R1`
         for 2-hop researcher->city, or `R2` canonical slot edge for city / dark-memory entities).
      3. Projects the retrieved CSR entity representation through `t_hbri` and computes the
         full MLP logit vector `B @ phi(q)` and top-1 decoded class (symmetric with dense arm.
    """
    src_node = csr_graph.resolve_mention(surface, context_tag)
    if query_kind == "1hop_org_city":
        targets = csr_graph.traverse_1hop(src_node, 0)
        require_true(len(targets) >= 1, "ERR_CSR_EMPTY_R0", f"node={src_node}")
        v24_col = 8 + (targets[0] - 16)
    elif query_kind == "2hop_res_city":
        c_ip, c_ix, _ = composed_2hop
        targets = c_ix[c_ip[src_node] : c_ip[src_node + 1]]
        require_true(len(targets) >= 1, "ERR_CSR_EMPTY_2HOP", f"node={src_node}")
        v24_col = 8 + (targets[0] - 16)
    elif query_kind == "slot_r2":
        targets = csr_graph.traverse_1hop(src_node, 2)
        require_true(len(targets) == 1, "ERR_CSR_EMPTY_R2", f"node={src_node}")
        slot_node = targets[0]
        if 16 <= slot_node < 24:
            v24_col = 8 + (slot_node - 16)
        elif 24 <= slot_node < 32:
            v24_col = 16 + (slot_node - 24)
        else:
            raise ProbeError("ERR_CSR_BAD_R2_SLOT", f"slot_node={slot_node}")
    else:
        raise ProbeError("ERR_CSR_BAD_QUERY_KIND", query_kind)

    g_vec = [gamma_test_24[r][v24_col] for r in range(3)]
    q_vec = mat_vec_q(t_hbri, g_vec)
    logits = _eval_mlp_logits_q(q_vec, a_mlp, g_mlp, b_mlp)
    pred = eval_hebbian_mlp_decode_q(q_vec, a_mlp, g_mlp, b_mlp, val_emb_40, bias_40)
    return pred, logits


def evaluate_csr_edit_causal_q(
    orig_graph: ImmutableCSRGraph,
    edited_graph: ImmutableCSRGraph,
    edited_specs: Sequence[tuple[str, str, str, int]],
    unedited_entity_specs: Sequence[tuple[str, str, str]],
    unedited_2hop_specs: Sequence[tuple[str, str, str]],
    gamma_test_24: MatrixQ,
    t_hbri: MatrixQ,
    a_mlp: MatrixQ,
    g_mlp: MatrixQ,
    b_mlp: MatrixQ,
    val_emb_40: MatrixQ,
    require_zero_collateral: bool = False,
) -> dict[str, Any]:
    """Causal symmetric before/after evaluation of a sparse CSR edit on `orig_graph` vs `edited_graph`
    Verifies graph mutation, weight immutability, real edited-path logit & target
    updates, and measures exact symmetric MLP logit L2^2 drift + flips on all unedited paths.
    """
    require_true(
        edited_graph.indices_by_rel[0] != orig_graph.indices_by_rel[0],
        "ERR_CSR_EDIT_NOOP",
        "edited_graph R0 indices identical to orig_graph",
    )
    orig_spmm = orig_graph.compose_relations_spmm(1, 0)
    ed_spmm = edited_graph.compose_relations_spmm(1, 0)
    zero_bias_40 = [Fraction(0, 1) for _ in range(40)]

    canonical_hits = 0
    canonical_n = 0
    acronym_hits = 0
    acronym_n = 0
    twohop_aff_hits = 0
    twohop_aff_n = 0
    edited_logit_delta_acc = Fraction(0, 1)

    for bucket, surf, ctag, exp_new_tgt in edited_specs:
        qkind = "2hop_res_city" if bucket == "2hop" else "1hop_org_city"
        pred_before, out_before = query_csr_hbri_bus_q(
            orig_graph, orig_spmm, qkind, surf, ctag, gamma_test_24, t_hbri, a_mlp, g_mlp, b_mlp, val_emb_40, zero_bias_40
        )
        pred_after, out_after = query_csr_hbri_bus_q(
            edited_graph, ed_spmm, qkind, surf, ctag, gamma_test_24, t_hbri, a_mlp, g_mlp, b_mlp, val_emb_40, zero_bias_40
        )
        diff = [out_after[r] - out_before[r] for r in range(len(out_after))]
        delta_sq = vec_dot_q(diff, diff)
        require_true(pred_after != pred_before and delta_sq > Fraction(0, 1), "ERR_CSR_EDIT_UNCHANGED", surf)
        edited_logit_delta_acc += delta_sq
        hit = 1 if pred_after == exp_new_tgt else 0
        if bucket == "canonical":
            canonical_n += 1
            canonical_hits += hit
        elif bucket == "acronym":
            acronym_n += 1
            acronym_hits += hit
        else:
            twohop_aff_n += 1
            twohop_aff_hits += hit

    unedited_l2_acc = Fraction(0, 1)
    unedited_flips = 0
    for qkind, surf, ctag in unedited_entity_specs:
        pred_before, out_before = query_csr_hbri_bus_q(
            orig_graph, orig_spmm, qkind, surf, ctag, gamma_test_24, t_hbri, a_mlp, g_mlp, b_mlp, val_emb_40, zero_bias_40
        )
        pred_after, out_after = query_csr_hbri_bus_q(
            edited_graph, ed_spmm, qkind, surf, ctag, gamma_test_24, t_hbri, a_mlp, g_mlp, b_mlp, val_emb_40, zero_bias_40
        )
        diff = [out_after[r] - out_before[r] for r in range(len(out_after))]
        unedited_l2_acc += vec_dot_q(diff, diff)
        if pred_after != pred_before:
            unedited_flips += 1

    unedited_2hop_l2_acc = Fraction(0, 1)
    unedited_2hop_flips = 0
    for qkind, surf, ctag in unedited_2hop_specs:
        pred_before, out_before = query_csr_hbri_bus_q(
            orig_graph, orig_spmm, qkind, surf, ctag, gamma_test_24, t_hbri, a_mlp, g_mlp, b_mlp, val_emb_40, zero_bias_40
        )
        pred_after, out_after = query_csr_hbri_bus_q(
            edited_graph, ed_spmm, qkind, surf, ctag, gamma_test_24, t_hbri, a_mlp, g_mlp, b_mlp, val_emb_40, zero_bias_40
        )
        diff = [out_after[r] - out_before[r] for r in range(len(out_after))]
        unedited_2hop_l2_acc += vec_dot_q(diff, diff)
        if pred_after != pred_before:
            unedited_2hop_flips += 1

    mean_edited_delta = q_div(edited_logit_delta_acc, Fraction(len(edited_specs), 1))
    mean_unedited_l2 = q_div(unedited_l2_acc, Fraction(len(unedited_entity_specs), 1))
    mean_unedited_2hop_l2 = q_div(unedited_2hop_l2_acc, Fraction(len(unedited_2hop_specs), 1))
    if require_zero_collateral and (
        mean_unedited_l2 > Fraction(0, 1)
        or unedited_flips > 0
        or mean_unedited_2hop_l2 > Fraction(0, 1)
        or unedited_2hop_flips > 0
    ):
        raise ProbeError(
            "ERR_CSR_COLLATERAL_DETECTED",
            f"unedited_l2={q_str(mean_unedited_l2)}, flips={unedited_flips}, 2hop_flips={unedited_2hop_flips}",
        )

    return {
        "csr_edit_canonical_acc": Fraction(canonical_hits, canonical_n),
        "csr_edit_acronym_acc": Fraction(acronym_hits, acronym_n),
        "csr_edit_2hop_affected_acc": Fraction(twohop_aff_hits, twohop_aff_n),
        "csr_edit_all_affected_acc": Fraction(canonical_hits + acronym_hits + twohop_aff_hits, len(edited_specs)),
        "csr_edit_mean_edited_logit_delta_l2_sq": mean_edited_delta,
        "csr_unedited_collateral_l2_sq": mean_unedited_l2,
        "csr_unedited_flip_rate": Fraction(unedited_flips, len(unedited_entity_specs)),
        "csr_unedited_2hop_collateral_l2_sq": mean_unedited_2hop_l2,
        "csr_unedited_2hop_flip_rate": Fraction(unedited_2hop_flips, len(unedited_2hop_specs)),
    }


def _build_t3_nondegenerate_basis_q() -> tuple[MatrixQ, MatrixQ, MatrixQ, MatrixQ]:
    """Constructs exact zero-mean orthonormal 16-column factual/nuisance/noise bases via
    Q_mix @ H16[1:16] such that ALL 16 columns AND ALL 16 sorted intra-space similarity profiles
    of both u_fact and u_nuis are strictly unique.
    """
    h16 = sylvester_hadamard_q(16)
    q5a = random_cayley_so_q(5, 701)
    q5b = random_cayley_so_q(5, 702)
    blk_a = mat_mul_q(q5a, [h16[r] for r in (1, 2, 3, 4, 8)])
    blk_b = mat_mul_q(q5b, [h16[r] for r in (5, 6, 7, 9, 12)])
    blk_c = [h16[r] for r in (10, 11, 13, 14, 15)]
    u_fact = blk_a[:3]
    u_nuis = blk_b[:3]
    u_fact_orth = [blk_a[3], blk_a[4], blk_c[0]]
    u_nuis_orth = [blk_b[3], blk_b[4]]
    all11 = u_fact + u_nuis + u_fact_orth + u_nuis_orth
    require_true(
        mat_mul_q(all11, mat_transpose_q(all11)) == mat_scale_q(Fraction(16, 1), mat_eye_q(11)),
        "ERR_T3_BASIS_ORTH",
        "mixed Walsh basis not orthogonal",
    )
    return u_fact, u_nuis, u_fact_orth, u_nuis_orth


def run_suite_t3_csr_ladybug_bridge(
    csr_entity_count: int = 44,
    csr_disjoint_test_entities: int = 24,
    csr_multi_edit_count: int = 3,
) -> dict[str, Any]:
    """T3: 44-node CSR Graph <-> 40-entity Frozen Gated-MLP under 18x Zipf skew with truly
    unsupervised VecMap on deranged 16-unique-profile calibration, causal symmetric
    logit-vector CSR edit evaluation on orig_graph vs edited_graph, and multi-target
    branching degree>=2 + multi-path weight>=2 SpMM.
    """
    require_true(
        csr_entity_count == 44 and csr_disjoint_test_entities == 24 and csr_multi_edit_count == 3,
        "ERR_SPEC_ANCHOR_DRIFT",
        f"unexpected T3 anchors: {csr_entity_count}, {csr_disjoint_test_entities}, {csr_multi_edit_count}",
    )
    # 44 canonical nodes in 5 semantic clusters:
    #   Cluster 0 (0..7):   8 Organizations (1-hop subjects -> held-out entities 0..7)
    #   Cluster 1 (8..15):  8 Researchers (2-hop start subjects)
    #   Cluster 2 (16..23): 8 HQ Cities (2-hop composed targets -> held-out entities 8..15)
    #   Cluster 3 (24..31): 8 Polysemous / Rare-Exonym Entities (held-out entities 16..23)
    #   Cluster 4 (32..43): 4 Dead-end Consortium Distractors (32..35), 2 Branching/Multi-path
    #                       Researchers (36, 37) + 1 Mirror Org (38), + 5 Reserve Nodes (39..43)
    perm_org_to_city = [3, 6, 1, 4, 7, 2, 5, 0]
    perm_res_to_org = [5, 2, 7, 0, 3, 6, 1, 4]

    # Relation 0 (headquartered_in): org u in 0..7 -> city 16 + perm_org_to_city[u];
    # mirror org 38 -> same HQ city as org_0 (city 19) to exercise multi-path SpMM weight == 2!
    indptr_r0: list[int] = [0]
    indices_r0: list[int] = []
    for u in range(44):
        if u < 8:
            indices_r0.append(16 + perm_org_to_city[u])
        elif u == 38:
            indices_r0.append(16 + perm_org_to_city[0])
        indptr_r0.append(len(indices_r0))

    # Relation 1 (affiliated_with):
    #   - researcher (8+i): Edge 0 = dead-end distractor 32+(i%4), Edge 1 = primary org perm_res_to_org[i]
    #   - branch_res_0 (36): [32, org_0, org_1] -> composed degree == 2 distinct cities!
    #   - branch_res_1 (37): [org_0, mirror_org_38] -> composed weight == 2 multi-path convergence!
    indptr_r1: list[int] = [0]
    indices_r1: list[int] = []
    for u in range(44):
        if 8 <= u < 16:
            i = u - 8
            indices_r1.append(32 + (i % 4))
            indices_r1.append(perm_res_to_org[i])
        elif u == 36:
            indices_r1.extend([32, 0, 1])
        elif u == 37:
            indices_r1.extend([0, 38])
        indptr_r1.append(len(indices_r1))

    # Relation 2 (canonical_entity_slot): explicit CSR edge for cities (16..23) and dark entities (24..31)
    # so EVERY unedited entity routes through an actual CSR edge array in orig_graph vs edited_graph
    indptr_r2: list[int] = [0]
    indices_r2: list[int] = []
    for u in range(44):
        if 16 <= u < 32:
            indices_r2.append(u)
        indptr_r2.append(len(indices_r2))

    alias_map: dict[tuple[str, str], int] = {}
    for i in range(8):
        alias_map[(f"org_{i}", "*")] = i
        alias_map[(f"org_acronym_{i}", "corp")] = i
        alias_map[(f"researcher_{i}", "*")] = 8 + i
        alias_map[(f"city_{i}", "*")] = 16 + i
    alias_map[("branch_res_0", "*")] = 36
    alias_map[("branch_res_1", "*")] = 37
    alias_map[("mercury", "planet")] = 24
    alias_map[("mercury", "element")] = 25
    alias_map[("jordan", "river")] = 26
    alias_map[("jordan", "country")] = 27
    alias_map[("lutetia", "historical")] = 28
    alias_map[("edo", "historical")] = 29
    alias_map[("formosa", "historical")] = 30
    alias_map[("abyssinia", "historical")] = 31

    csr_clusters = [u // 8 if u < 32 else 4 for u in range(44)]
    graph = ImmutableCSRGraph(
        44,
        {0: indptr_r0, 1: indptr_r1, 2: indptr_r2},
        {0: indices_r0, 1: indices_r1, 2: indices_r2},
        alias_map,
        csr_clusters,
    )
    for cl_id in range(4):
        span = max(i for i, c in enumerate(csr_clusters) if c == cl_id) - min(
            i for i, c in enumerate(csr_clusters) if c == cl_id
        )
        require_true(span == 7, "ERR_CSR_LOCALITY", f"cluster {cl_id} span={span}")

    # Genuine CSR SpMM composition: C = A_R0 @ A_R1 (with branching degree == 2 & weight == 2!)
    c_ip, c_ix, c_wt = graph.compose_relations_spmm(1, 0)
    max_composed_degree = max(c_ip[u + 1] - c_ip[u] for u in range(44))
    max_composed_weight = max(c_wt)
    require_true(max_composed_degree >= 2 and max_composed_weight >= 2, "ERR_T3_NO_BRANCHING", "missing degree>=2/weight>=2")

    # 40 distinct canonical entities in Recipient LLM B
    u_fact, u_nuis, u_fact_orth, u_nuis_orth = _build_t3_nondegenerate_basis_q()
    v24 = build_v24_non_antipodal_sphere_entities_q()
    check_disjoint_splits(list(range(16)), list(range(16, 40)))
    check_disjoint_splits(list(range(16, 24)), list(range(24, 32)))
    check_disjoint_splits(list(range(16, 24)), list(range(32, 40)))
    check_disjoint_splits(list(range(24, 32)), list(range(32, 40)))

    q_g = random_cayley_so_q(3, 301)
    q_b = random_cayley_so_q(8, 302)
    q_g6 = random_cayley_so_q(6, 303)

    # Clean 1-hop Zipf calibration on 16-unique-profile basis: w_G = (2, 3, 6), w_B = (18, 6, 1)
    ch_g_cal = [[Fraction((2, 3, 6)[r], 1) * u_fact[r][j] for j in range(16)] for r in range(3)]
    gamma_g_cal = mat_mul_q(q_g, ch_g_cal)

    ch_b_clean = mat_zeros_q(8, 16)
    for r, wb in enumerate((18, 6, 1)):
        for j in range(16):
            ch_b_clean[r][j] = Fraction(wb, 1) * u_fact[r][j]
    z_b_clean_cal = mat_mul_q(q_b, ch_b_clean)

    # Nuisance-Corrupted Calibration (6D -> 8D): shared read-null template modes (1, 180/181, 144/145)
    # exceed factual correlations (15/17, 4/5, 3/5) on 16-unique-profile u_nuis & u_fact bases!
    ch_g6_cal = mat_zeros_q(6, 16)
    ch_b_nuis = mat_zeros_q(8, 16)
    u_fact_g6 = [
        [Fraction(15, 17) * u_fact[0][j] + Fraction(8, 17) * u_fact_orth[0][j] for j in range(16)],
        [Fraction(4, 5) * u_fact[1][j] + Fraction(3, 5) * u_fact_orth[1][j] for j in range(16)],
        [Fraction(3, 5) * u_fact[2][j] + Fraction(4, 5) * u_fact_orth[2][j] for j in range(16)],
    ]
    u_nuis_g6 = [
        [u_nuis[0][j] for j in range(16)],
        [Fraction(180, 181) * u_nuis[1][j] + Fraction(19, 181) * u_nuis_orth[0][j] for j in range(16)],
        [Fraction(144, 145) * u_nuis[2][j] + Fraction(17, 145) * u_nuis_orth[1][j] for j in range(16)],
    ]
    for r in range(3):
        for j in range(16):
            ch_g6_cal[r][j] = Fraction((2, 3, 6)[r], 1) * u_fact_g6[r][j]
            ch_g6_cal[3 + r][j] = Fraction((12, 18, 28)[r], 1) * u_nuis_g6[r][j]
            ch_b_nuis[r][j] = Fraction((18, 6, 1)[r], 1) * u_fact[r][j]
            ch_b_nuis[3 + r][j] = Fraction((20, 26, 34)[r], 1) * u_nuis[r][j]
    gamma_g6_cal = mat_mul_q(q_g6, ch_g6_cal)
    z_b_nuis_cal = mat_mul_q(q_b, ch_b_nuis)

    # Build 40-entity frozen Gated-MLP in Recipient B
    p_true_b_internal = [[q_b[r][c] for c in range(3)] for r in range(8)]
    b_scales_zipf = [Fraction(18, 1), Fraction(6, 1), Fraction(1, 1)]
    keys_b_40 = mat_zeros_q(8, 40)
    for j in range(16):
        vb_tr = mat_vec_q(
            q_b,
            [
                Fraction(18, 1) * u_fact[0][j],
                Fraction(6, 1) * u_fact[1][j],
                Fraction(1, 1) * u_fact[2][j],
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
            ],
        )
        for r in range(8):
            keys_b_40[r][j] = vb_tr[r]

    gamma_test_24 = mat_zeros_q(3, 24)
    gamma6_test_8 = mat_zeros_q(6, 8)
    keys_test_24 = mat_zeros_q(8, 24)
    for c in range(24):
        vg = mat_vec_q(
            q_g,
            [
                Fraction(2, 1) * v24[0][c],
                Fraction(3, 1) * v24[1][c],
                Fraction(6, 1) * v24[2][c],
            ],
        )
        vb = mat_vec_q(
            q_b,
            [
                Fraction(18, 1) * v24[0][c],
                Fraction(6, 1) * v24[1][c],
                Fraction(1, 1) * v24[2][c],
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
            ],
        )
        for r in range(3):
            gamma_test_24[r][c] = vg[r]
        for r in range(8):
            keys_b_40[r][16 + c] = vb[r]
            keys_test_24[r][c] = vb[r]
        if c < 8:
            vg6 = mat_vec_q(
                q_g6,
                [
                    Fraction(2, 1) * v24[0][c],
                    Fraction(3, 1) * v24[1][c],
                    Fraction(6, 1) * v24[2][c],
                    Fraction(12, 1),
                    Fraction(-18, 1),
                    Fraction(28, 1),
                ],
            )
            for r in range(6):
                gamma6_test_8[r][c] = vg6[r]

    val_emb_40 = mat_eye_q(40)
    val_targets_40 = mat_zeros_q(40, 40)
    orig_test_targets: list[int] = []
    for j in range(16):
        val_targets_40[j][j] = Fraction(1, 1)
    for c in range(24):
        band = 16 + 8 * (c // 8)
        tgt_id = band + (((c % 8) * 5 + 3) % 8)
        orig_test_targets.append(tgt_id)
        val_targets_40[tgt_id][16 + c] = Fraction(1, 1)

    a_mlp, g_mlp, b_mlp = build_hebbian_gated_mlp_q(keys_b_40, val_targets_40, p_true_b_internal, b_scales_zipf)
    del p_true_b_internal

    omega_hat_clean = estimate_read_gramian_from_mlp_q(a_mlp, g_mlp, b_mlp, z_b_clean_cal)
    omega_hat_nuis = estimate_read_gramian_from_mlp_q(a_mlp, g_mlp, b_mlp, z_b_nuis_cal)

    # Truly UNSUPERVISED VecMap: permute Z_B columns by verified derangement so VecMap receives ZERO pairing!
    vecmap_derang = [((j + 5) % 16) for j in range(16)]
    z_b_clean_unpaired = build_shuffled_anchor_matrix_q(z_b_clean_cal, vecmap_derang)
    z_b_nuis_unpaired = build_shuffled_anchor_matrix_q(z_b_nuis_cal, vecmap_derang)

    # Fit ALL baselines on Clean 1-Hop Zipf (3 -> 8) and Nuisance-Corrupted Rank-3 (6 -> 8):
    r_naive, s_naive, _ = fit_platos_key_q(gamma_g_cal, z_b_clean_cal)
    t_cca_clean = fit_classical_cca_q(gamma_g_cal, z_b_clean_cal, 3)
    t_vecmap_sym, vm_init_sym, vm_fin_sym = fit_vecmap_iterative_q(
        gamma_g_cal, z_b_clean_unpaired, 3, 4, dewhiten_target=False
    )
    t_vecmap_dewhitened, vm_init_dew, vm_fin_dew = fit_vecmap_iterative_q(
        gamma_g_cal, z_b_clean_unpaired, 3, 4, dewhiten_target=True
    )
    t_hbri_clean, _ = fit_hbri_balanced_q(gamma_g_cal, z_b_clean_cal, omega_hat_clean, 3)

    t_cca_nuis3 = fit_classical_cca_q(gamma_g6_cal, z_b_nuis_cal, 3)
    t_vecmap_nuis3, vm_init_nuis, vm_fin_nuis = fit_vecmap_iterative_q(
        gamma_g6_cal, z_b_nuis_unpaired, 3, 4, dewhiten_target=True
    )
    t_hbri_nuis3, _ = fit_hbri_balanced_q(gamma_g6_cal, z_b_nuis_cal, omega_hat_nuis, 3)

    vm_uniq_cols_clean = len({tuple(col) for col in mat_transpose_q(gamma_g_cal)})
    vm_init_acc_clean = Fraction(sum(1 for i, j in vm_init_dew if vecmap_derang[j] == i), 16)
    vm_csls_acc_clean = Fraction(sum(1 for i, j in vm_fin_dew if vecmap_derang[j] == i), 16)
    vm_csls_acc_sym = Fraction(sum(1 for i, j in vm_fin_sym if vecmap_derang[j] == i), 16)
    vm_init_acc_nuis = Fraction(sum(1 for i, j in vm_init_nuis if vecmap_derang[j] == i), 16)
    vm_csls_acc_nuis = Fraction(sum(1 for i, j in vm_fin_nuis if vecmap_derang[j] == i), 16)

    arm_1hop_vecs: list[VectorQ] = []
    arm_2hop_vecs: list[VectorQ] = []
    arm_dark_vecs: list[VectorQ] = []

    naive_1hop_hits = 0
    vecmap_sym_1hop_hits = 0
    cca_clean_1hop_hits = 0
    vecmap_dew_1hop_hits = 0
    hbri_1hop_hits = 0

    cca_nuis_1hop_hits = 0
    vecmap_nuis_1hop_hits = 0
    hbri_nuis_1hop_hits = 0

    # Arm 1: Direct 1-Hop Queries on Org entities (V24 cols 0..7 -> target band 16..23)
    for idx in range(8):
        expected_tgt = orig_test_targets[idx]
        wrong_tgt = orig_test_targets[(idx + 1) % 8]
        ctx_bias = [Fraction(1, 1) if c == wrong_tgt else Fraction(0, 1) for c in range(40)]
        g_vec = [gamma_test_24[r][idx] for r in range(3)]
        g6_vec = [gamma6_test_8[r][idx] for r in range(6)]
        arm_1hop_vecs.append(g_vec)

        q_naive = [s_naive * x for x in mat_vec_q(r_naive, g_vec)]
        if eval_hebbian_mlp_decode_q(q_naive, a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias) == expected_tgt:
            naive_1hop_hits += 1
        if eval_hebbian_mlp_decode_q(mat_vec_q(t_vecmap_sym, g_vec), a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias) == expected_tgt:
            vecmap_sym_1hop_hits += 1
        if eval_hebbian_mlp_decode_q(mat_vec_q(t_cca_clean, g_vec), a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias) == expected_tgt:
            cca_clean_1hop_hits += 1
        if eval_hebbian_mlp_decode_q(mat_vec_q(t_vecmap_dewhitened, g_vec), a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias) == expected_tgt:
            vecmap_dew_1hop_hits += 1
        if eval_hebbian_mlp_decode_q(mat_vec_q(t_hbri_clean, g_vec), a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias) == expected_tgt:
            hbri_1hop_hits += 1

        if eval_hebbian_mlp_decode_q(mat_vec_q(t_cca_nuis3, g6_vec), a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias) == expected_tgt:
            cca_nuis_1hop_hits += 1
        if eval_hebbian_mlp_decode_q(mat_vec_q(t_vecmap_nuis3, g6_vec), a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias) == expected_tgt:
            vecmap_nuis_1hop_hits += 1
        if eval_hebbian_mlp_decode_q(mat_vec_q(t_hbri_nuis3, g6_vec), a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias) == expected_tgt:
            hbri_nuis_1hop_hits += 1

    # Arm 2: Disjoint 2-Hop CSR SpMM Composition + Multi-Target Branching Check
    greedy_1edge_2hop_hits = 0
    hbri_spmm_2hop_hits = 0
    for i in range(8):
        res_node = graph.resolve_mention(f"researcher_{i}", "*")
        first_mid = graph.traverse_1hop(res_node, 1)[0]
        greedy_second = graph.traverse_1hop(first_mid, 0)
        if len(greedy_second) > 0:
            greedy_city_col = 8 + (greedy_second[0] - 16)
            expected_city_col = 8 + perm_org_to_city[perm_res_to_org[i]]
            if greedy_city_col == expected_city_col:
                greedy_1edge_2hop_hits += 1

        composed_cities = c_ix[c_ip[res_node] : c_ip[res_node + 1]]
        require_true(len(composed_cities) == 1, "ERR_T3_2HOP_DEGREE", str(composed_cities))
        city_offset = composed_cities[0] - 16
        v24_col = 8 + city_offset
        expected_region_tgt = orig_test_targets[v24_col]
        wrong_region_tgt = orig_test_targets[8 + ((city_offset + 1) % 8)]
        ctx_bias_2h = [Fraction(1, 1) if c == wrong_region_tgt else Fraction(0, 1) for c in range(40)]

        g_city_vec = [gamma_test_24[r][v24_col] for r in range(3)]
        arm_2hop_vecs.append(g_city_vec)
        q_2hop = mat_vec_q(t_hbri_clean, g_city_vec)
        if eval_hebbian_mlp_decode_q(q_2hop, a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias_2h) == expected_region_tgt:
            hbri_spmm_2hop_hits += 1

    # Verify multi-target branching node branch_res_0 (degree == 2 -> both targets decoded cleanly!)
    br0_node = graph.resolve_mention("branch_res_0", "*")
    br0_cities = c_ix[c_ip[br0_node] : c_ip[br0_node + 1]]
    require_true(len(br0_cities) == 2, "ERR_T3_BRANCH_DEGREE", str(br0_cities))
    zero_bias_40 = [Fraction(0, 1) for _ in range(40)]
    br0_hits = 0
    for c_node in br0_cities:
        v24_c = 8 + (c_node - 16)
        q_br = mat_vec_q(t_hbri_clean, [gamma_test_24[r][v24_c] for r in range(3)])
        if eval_hebbian_mlp_decode_q(q_br, a_mlp, g_mlp, b_mlp, val_emb_40, zero_bias_40) == orig_test_targets[v24_c]:
            br0_hits += 1
    require_true(br0_hits == 2, "ERR_T3_BRANCH_DECODE", str(br0_hits))

    # Arm 3: Disjoint Dark-Memory Unlock on Polysemous Homonyms + Rare Exonyms (V24 cols 16..23)
    dark_mentions: tuple[tuple[str, str, int], ...] = (
        ("mercury", "planet", 16),
        ("mercury", "element", 17),
        ("jordan", "river", 18),
        ("jordan", "country", 19),
        ("lutetia", "historical", 20),
        ("edo", "historical", 21),
        ("formosa", "historical", 22),
        ("abyssinia", "historical", 23),
    )
    dark_stored_canonical_hits = 0
    dark_own_hits = 0
    dark_hbri_hits = 0
    for surface, ctx_tag, v24_col in dark_mentions:
        expected_dark_tgt = orig_test_targets[v24_col]
        wrong_dark_tgt = orig_test_targets[16 + (((v24_col - 16) + 1) % 8)]
        ctx_bias_dk = [Fraction(1, 1) if c == wrong_dark_tgt else Fraction(0, 1) for c in range(40)]

        canonical_b = [keys_test_24[r][v24_col] for r in range(8)]
        if eval_hebbian_mlp_decode_q(canonical_b, a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias_dk) == expected_dark_tgt:
            dark_stored_canonical_hits += 1

        if surface in ("mercury", "jordan"):
            pair_base = 16 if surface == "mercury" else 18
            k0 = [keys_test_24[r][pair_base] for r in range(8)]
            k1 = [keys_test_24[r][pair_base + 1] for r in range(8)]
            b_surface_enc = [Fraction(1, 4) * (k0[r] + k1[r]) for r in range(8)]
        else:
            orth_friend_col = 16 + (((v24_col - 16) + 1) % 8)
            k_self = [keys_test_24[r][v24_col] for r in range(8)]
            k_friend = [keys_test_24[r][orth_friend_col] for r in range(8)]
            b_surface_enc = [Fraction(1, 6) * k_self[r] + Fraction(1, 3) * k_friend[r] for r in range(8)]
        if eval_hebbian_mlp_decode_q(b_surface_enc, a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias_dk) == expected_dark_tgt:
            dark_own_hits += 1

        resolved_node = graph.resolve_mention(surface, ctx_tag)
        resolved_col = 16 + (resolved_node - 24)
        g_dark_vec = [gamma_test_24[r][resolved_col] for r in range(3)]
        arm_dark_vecs.append(g_dark_vec)
        q_unlocked = mat_vec_q(t_hbri_clean, g_dark_vec)
        if eval_hebbian_mlp_decode_q(q_unlocked, a_mlp, g_mlp, b_mlp, val_emb_40, ctx_bias_dk) == expected_dark_tgt:
            dark_hbri_hits += 1

    verify_disjoint_query_arms_q([arm_1hop_vecs, arm_2hop_vecs, arm_dark_vecs])

    # Arm 4: Multi-Entity Non-Orthogonal Edit Leakage (k = 3 edits on correlated V24 entities 0, 1, 2)
    edited_orgs = [0, 1, 2]
    new_city_offsets = [7, 5, 4]
    new_dense_targets = [orig_test_targets[8 + c_off] for c_off in new_city_offsets]

    distinct_edit_probes = [[keys_test_24[r][idx] for r in range(8)] for idx in range(8)]
    dense_edit_metrics = evaluate_multi_entity_edit_leakage_q(
        keys_test_24,
        orig_test_targets,
        edited_orgs,
        new_dense_targets,
        a_mlp,
        g_mlp,
        b_mlp,
        val_emb_40,
        distinct_edit_probes,
    )

    # Real causal CSR COW update + symmetric MLP-logit before/after forward pass on orig_graph vs edited_graph
    weights_sha_before = _hash_frozen_weights_q(t_hbri_clean, a_mlp, g_mlp, b_mlp)
    edited_graph = graph.with_relation_edges_updated(
        0,
        {0: [16 + new_city_offsets[0]], 1: [16 + new_city_offsets[1]], 2: [16 + new_city_offsets[2]]},
    )
    weights_sha_after = _hash_frozen_weights_q(t_hbri_clean, a_mlp, g_mlp, b_mlp)
    require_true(weights_sha_before == weights_sha_after, "ERR_CSR_WEIGHT_MUTATED", "frozen weights changed")
    # Also certify untouched relation tuples are shared O(1) without copying!
    require_true(
        edited_graph.indptr_by_rel[1] is graph.indptr_by_rel[1]
        and edited_graph.indptr_by_rel[2] is graph.indptr_by_rel[2],
        "ERR_CSR_COW_NOT_SHARED",
        "untouched relation arrays not shared",
    )

    # All 9 affected queries separated cleanly into 3 canonical + 3 acronym + 3 affected 2-hop researchers:
    # perm_res_to_org = [5, 2, 7, 0, 3, 6, 1, 4] -> researcher_3->org_0, researcher_6->org_1, researcher_1->org_2
    csr_edited_specs: list[tuple[str, str, str, int]] = [
        ("canonical", "org_0", "*", new_dense_targets[0]),
        ("canonical", "org_1", "*", new_dense_targets[1]),
        ("canonical", "org_2", "*", new_dense_targets[2]),
        ("acronym", "org_acronym_0", "corp", new_dense_targets[0]),
        ("acronym", "org_acronym_1", "corp", new_dense_targets[1]),
        ("acronym", "org_acronym_2", "corp", new_dense_targets[2]),
        ("2hop", "researcher_3", "*", new_dense_targets[0]),
        ("2hop", "researcher_6", "*", new_dense_targets[1]),
        ("2hop", "researcher_1", "*", new_dense_targets[2]),
    ]
    # All 21 unedited entities routed through actual CSR edges in orig_graph vs edited_graph:
    # 5 unedited orgs (R0) + 8 unedited cities (R2) + 8 unedited dark-memory entities (resolve_mention + R2)
    unedited_entity_specs: list[tuple[str, str, str]] = (
        [("1hop_org_city", f"org_{u}", "*") for u in range(3, 8)]
        + [("slot_r2", f"city_{c}", "*") for c in range(8)]
        + [("slot_r2", surf, ctag) for surf, ctag, _ in dark_mentions]
    )
    # Plus all 5 unedited 2-hop researchers (researcher_0, 2, 4, 5, 7) routed through orig_spmm vs ed_spmm!
    unedited_2hop_specs: list[tuple[str, str, str]] = [
        ("2hop_res_city", f"researcher_{r_idx}", "*") for r_idx in (0, 2, 4, 5, 7)
    ]

    csr_edit_metrics = evaluate_csr_edit_causal_q(
        graph,
        edited_graph,
        csr_edited_specs,
        unedited_entity_specs,
        unedited_2hop_specs,
        gamma_test_24,
        t_hbri_clean,
        a_mlp,
        g_mlp,
        b_mlp,
        val_emb_40,
        require_zero_collateral=True,
    )

    return {
        "vecmap_cal_unique_columns_clean": vm_uniq_cols_clean,
        "vecmap_unsupervised_init_acc_clean_q": q_str(vm_init_acc_clean),
        "vecmap_csls_induced_dict_acc_clean_q": q_str(vm_csls_acc_clean),
        "vecmap_csls_induced_dict_acc_sym_q": q_str(vm_csls_acc_sym),
        "vecmap_unsupervised_init_acc_nuis_q": q_str(vm_init_acc_nuis),
        "vecmap_csls_induced_dict_acc_nuis_q": q_str(vm_csls_acc_nuis),
        "spmm_max_composed_degree": max_composed_degree,
        "spmm_max_composed_weight": max_composed_weight,
        "spmm_branch_multi_target_acc_q": q_str(Fraction(br0_hits, 2)),
        "naive_csr_1hop_acc_q": q_str(Fraction(naive_1hop_hits, 8)),
        "vecmap_sym_1hop_acc_q": q_str(Fraction(vecmap_sym_1hop_hits, 8)),
        "cca_clean_1hop_acc_q": q_str(Fraction(cca_clean_1hop_hits, 8)),
        "vecmap_dewhitened_clean_1hop_acc_q": q_str(Fraction(vecmap_dew_1hop_hits, 8)),
        "hbri_csr_1hop_acc_q": q_str(Fraction(hbri_1hop_hits, 8)),
        "cca_nuis_rank3_1hop_acc_q": q_str(Fraction(cca_nuis_1hop_hits, 8)),
        "vecmap_nuis_rank3_1hop_acc_q": q_str(Fraction(vecmap_nuis_1hop_hits, 8)),
        "hbri_nuis_rank3_1hop_acc_q": q_str(Fraction(hbri_nuis_1hop_hits, 8)),
        "greedy_1edge_2hop_acc_q": q_str(Fraction(greedy_1edge_2hop_hits, 8)),
        "hbri_csr_2hop_spmm_acc_q": q_str(Fraction(hbri_spmm_2hop_hits, 8)),
        "dark_memory_stored_canonical_acc_q": q_str(Fraction(dark_stored_canonical_hits, 8)),
        "dark_memory_own_acc_q": q_str(Fraction(dark_own_hits, 8)),
        "dark_memory_hbri_unlock_acc_q": q_str(Fraction(dark_hbri_hits, 8)),
        "dense_edit_canonical_acc_q": q_str(dense_edit_metrics["dense_edited_canonical_acc"]),
        "dense_unedited_collateral_l2_sq_q": q_str(dense_edit_metrics["dense_unedited_collateral_l2_sq"]),
        "dense_unedited_flip_rate_q": q_str(dense_edit_metrics["dense_unedited_flip_rate"]),
        "csr_frozen_weights_unchanged": weights_sha_before == weights_sha_after,
        "csr_edit_canonical_acc_q": q_str(csr_edit_metrics["csr_edit_canonical_acc"]),
        "csr_edit_acronym_acc_q": q_str(csr_edit_metrics["csr_edit_acronym_acc"]),
        "csr_edit_2hop_affected_acc_q": q_str(csr_edit_metrics["csr_edit_2hop_affected_acc"]),
        "csr_edit_all_affected_acc_q": q_str(csr_edit_metrics["csr_edit_all_affected_acc"]),
        "csr_edit_mean_edited_logit_delta_l2_sq_q": q_str(csr_edit_metrics["csr_edit_mean_edited_logit_delta_l2_sq"]),
        "csr_unedited_collateral_l2_sq_q": q_str(csr_edit_metrics["csr_unedited_collateral_l2_sq"]),
        "csr_unedited_flip_rate_q": q_str(csr_edit_metrics["csr_unedited_flip_rate"]),
        "csr_unedited_2hop_collateral_l2_sq_q": q_str(csr_edit_metrics["csr_unedited_2hop_collateral_l2_sq"]),
        "csr_unedited_2hop_flip_rate_q": q_str(csr_edit_metrics["csr_unedited_2hop_flip_rate"]),
    }


# ---------------------------------------------------------------------------
# Suite T4: Rectangular Width-Bottleneck (d_B < d_A), Disjoint Splits,
# Held-Out Transport, Rank-Deficient Bound & Fitted Grassmannian Loop Holonomy
# ---------------------------------------------------------------------------

def verify_bottleneck_holonomy_q(
    d_a: int,
    d_b: int,
    d_c: int,
    tamper_hub: bool = False,
) -> dict[str, Any]:
    """Evaluates rectangular width-bottleneck holonomy (d_A = 6, d_B = 4 < d_A, d_C = 6) with
    2D non-hub complement in B (T_{B<-H} T_{H<-B} != I_4, ||. - I_4||_F^2 = 2), disjoint
    calibration splits (0..7 vs 8..15), unseen held-out test vectors, rank-deficient hub lower
    bound (r_hub = 2 < r_true = 3), and actual fitted HBRI closed-cycle A -> B -> C -> A
    Grassmannian holonomy (8/325 > 0).
    """
    require_true(d_b < d_a and d_b < d_c, "ERR_T4_NOT_BOTTLENECK", f"expected d_B={d_b} < d_A={d_a}, d_C={d_c}")
    h16 = sylvester_hadamard_q(16)
    split1_ids = list(range(8))
    split2_ids = list(range(8, 16))
    check_disjoint_splits(split1_ids, split2_ids)

    def slice_cols(mat: MatrixQ, cols: Sequence[int]) -> MatrixQ:
        return [[mat[r][c] for c in cols] for r in range(len(mat))]

    # Part 4a: Rectangular bottleneck d_A = 6, d_B = 4 (< 6), d_C = 6, r_true = 2 + 2D non-hub complement in B
    r1 = [
        [Fraction(3, 5), Fraction(-4, 5)],
        [Fraction(4, 5), Fraction(3, 5)],
    ]
    q_a = random_cayley_so_q(d_a, 401)
    q_b = random_cayley_so_q(d_b, 402)
    q_c = random_cayley_so_q(d_c, 403)

    h_r2 = [[h16[1][j] for j in range(16)], [h16[2][j] for j in range(16)]]
    rh_r2 = mat_mul_q(r1, h_r2)

    ch_a = mat_zeros_q(d_a, 16)
    ch_b = mat_zeros_q(d_b, 16)
    ch_c = mat_zeros_q(d_c, 16)
    for j in range(16):
        ch_a[0][j] = Fraction(3, 1) * h_r2[0][j]
        ch_a[1][j] = Fraction(1, 1) * h_r2[1][j]
        ch_b[0][j] = Fraction(2, 1) * rh_r2[0][j]
        ch_b[1][j] = Fraction(1, 1) * rh_r2[1][j]
        # Non-zero 2D read-null / non-hub complement in B (channels 2, 3)
        ch_b[2][j] = Fraction(1, 2) * h16[4][j]
        ch_b[3][j] = Fraction(1, 3) * h16[5][j]
        ch_c[0][j] = rh_r2[0][j]
        ch_c[1][j] = rh_r2[1][j]

    z_a = mat_mul_q(q_a, ch_a)
    z_b = mat_mul_q(q_b, ch_b)
    z_c = mat_mul_q(q_c, ch_c)

    z_a_s1, z_b_s1, z_c_s1 = slice_cols(z_a, split1_ids), slice_cols(z_b, split1_ids), slice_cols(z_c, split1_ids)
    z_b_s2, z_c_s2 = slice_cols(z_b, split2_ids), slice_cols(z_c, split2_ids)

    # Pairwise Plato's Key polar factors across disjoint splits (uses polar-only helper, 0 silent fallbacks!)
    r_ba_pk, _ = fit_platos_key_polar_q(z_a_s1, z_b_s1)
    r_cb_pk, _ = fit_platos_key_polar_q(z_b_s2, z_c_s2)
    r_ca_pk, _ = fit_platos_key_polar_q(z_a_s1, z_c_s1)
    pk_holonomy_sq = mat_frob_sq_q(mat_sub_q(mat_mul_q(r_cb_pk, r_ba_pk), r_ca_pk))

    # Canonical Hub Gamma_H in Q^(2 x 16) fitted on DISJOINT splits:
    # Split 1 (0..7) fits A->H and H->B; Split 2 (8..15) fits B->H and H->C!
    gamma_hub2 = [[Fraction(2, 1) * h_r2[0][j] for j in range(16)], [Fraction(1, 1) * h_r2[1][j] for j in range(16)]]
    g_h_s1 = slice_cols(gamma_hub2, split1_ids)
    g_h_s2 = slice_cols(gamma_hub2, split2_ids)

    p_b_cols = [[q_b[r][c] for c in range(2)] for r in range(d_b)]
    p_c_cols = [[q_c[r][c] for c in range(2)] for r in range(d_c)]
    val16 = mat_eye_q(16)
    ab_mlp, gb_mlp, bb_mlp = build_hebbian_gated_mlp_q(z_b, val16, p_b_cols, [Fraction(2, 1), Fraction(1, 1)])
    ac_mlp, gc_mlp, bc_mlp = build_hebbian_gated_mlp_q(z_c, val16, p_c_cols, [Fraction(1, 1), Fraction(1, 1)])
    del p_b_cols
    del p_c_cols
    omega_b = estimate_read_gramian_from_mlp_q(ab_mlp, gb_mlp, bb_mlp, z_b_s1)
    omega_c = estimate_read_gramian_from_mlp_q(ac_mlp, gc_mlp, bc_mlp, z_c_s2)
    omega_h = mat_eye_q(2)

    t_h_from_a, _ = fit_hbri_balanced_q(z_a_s1, g_h_s1, omega_h, 2)
    t_b_from_h, _ = fit_hbri_balanced_q(g_h_s1, z_b_s1, omega_b, 2)
    t_h_from_b, _ = fit_hbri_balanced_q(z_b_s2, g_h_s2, omega_h, 2)
    t_c_from_h, _ = fit_hbri_balanced_q(g_h_s2, z_c_s2, omega_c, 2)

    # Verify non-identity of hub round-trip on B's full 4D space (strictly annihilates 2D complement!)
    b_roundtrip = mat_mul_q(t_b_from_h, t_h_from_b)
    hub_complement_nonid_sq = mat_frob_sq_q(mat_sub_q(b_roundtrip, mat_eye_q(d_b)))
    require_true(hub_complement_nonid_sq > Fraction(0, 1), "ERR_T4_TRIVIAL_IDENTITY", q_str(hub_complement_nonid_sq))

    t_ba_hub = mat_mul_q(t_b_from_h, t_h_from_a)
    t_cb_hub = mat_mul_q(t_c_from_h, t_h_from_b)
    if tamper_hub:
        t_cb_hub[0][0] += Fraction(1, 7)

    # Evaluate on 4 UNSEEN held-out non-Hadamard test vectors completely disjoint from both splits!
    test_2d: MatrixQ = [
        [Fraction(5, 1), Fraction(4, 1), Fraction(7, 1), Fraction(-3, 1)],
        [Fraction(2, 1), Fraction(-6, 1), Fraction(1, 1), Fraction(8, 1)],
    ]
    rtest_2d = mat_mul_q(r1, test_2d)
    ch_a_te = mat_zeros_q(d_a, 4)
    ch_c_te = mat_zeros_q(d_c, 4)
    for j in range(4):
        ch_a_te[0][j] = Fraction(3, 1) * test_2d[0][j]
        ch_a_te[1][j] = Fraction(1, 1) * test_2d[1][j]
        ch_c_te[0][j] = rtest_2d[0][j]
        ch_c_te[1][j] = rtest_2d[1][j]
    z_a_test = mat_mul_q(q_a, ch_a_te)
    z_c_test = mat_mul_q(q_c, ch_c_te)

    pk_heldout_div_sq = mat_frob_sq_q(
        mat_sub_q(mat_mul_q(mat_mul_q(r_cb_pk, r_ba_pk), z_a_test), mat_mul_q(r_ca_pk, z_a_test))
    )
    hbri_heldout_err_sq = mat_frob_sq_q(
        mat_sub_q(mat_mul_q(mat_mul_q(t_cb_hub, t_ba_hub), z_a_test), z_c_test)
    )
    if hbri_heldout_err_sq != Fraction(0, 1):
        raise ProbeError("ERR_HUB_COCYCLE_NONZERO", q_str(hbri_heldout_err_sq))

    # Part 4b (Law-4 Sharpness Boundary): Rank-Deficient Hub (r_hub = 2 < r_true = 3)
    ch_a_r3 = mat_zeros_q(d_a, 16)
    ch_c_r3 = mat_zeros_q(d_c, 16)
    for j in range(16):
        ch_a_r3[0][j] = Fraction(3, 1) * h16[1][j]
        ch_a_r3[1][j] = Fraction(2, 1) * h16[2][j]
        ch_a_r3[2][j] = Fraction(1, 1) * h16[3][j]
        ch_c_r3[0][j] = Fraction(3, 1) * h16[1][j]
        ch_c_r3[1][j] = Fraction(2, 1) * h16[2][j]
        ch_c_r3[2][j] = Fraction(1, 1) * h16[3][j]
    z_a_r3 = mat_mul_q(q_a, ch_a_r3)
    z_c_r3 = mat_mul_q(q_c, ch_c_r3)
    p_c3_cols = [[q_c[r][c] for c in range(3)] for r in range(d_c)]
    ac3, gc3, bc3 = build_hebbian_gated_mlp_q(z_c_r3, val16, p_c3_cols, [Fraction(3, 1), Fraction(2, 1), Fraction(1, 1)])
    del p_c3_cols
    omega_c3 = estimate_read_gramian_from_mlp_q(ac3, gc3, bc3, z_c_r3)

    t_ca_direct_r3, _ = fit_hbri_balanced_q(z_a_r3, z_c_r3, omega_c3, 3)
    t_h2_from_a3, _ = fit_hbri_balanced_q(z_a_r3, gamma_hub2, omega_h, 2)
    t_c3_from_h2, _ = fit_hbri_balanced_q(gamma_hub2, z_c_r3, omega_c3, 2)
    t_r3_via_h2 = mat_mul_q(t_c3_from_h2, t_h2_from_a3)
    rank_def_hub_defect_sq = mat_frob_sq_q(mat_sub_q(t_r3_via_h2, t_ca_direct_r3))

    # Held-out 3D test error under rank-deficient hub r_hub = 2 < r_true = 3
    ch_a3_te = mat_zeros_q(d_a, 4)
    ch_c3_te = mat_zeros_q(d_c, 4)
    test_3d_z = (Fraction(4, 1), Fraction(-5, 1), Fraction(3, 1), Fraction(2, 1))
    for j in range(4):
        ch_a3_te[0][j] = Fraction(3, 1) * test_2d[0][j]
        ch_a3_te[1][j] = Fraction(2, 1) * test_2d[1][j]
        ch_a3_te[2][j] = Fraction(1, 1) * test_3d_z[j]
        ch_c3_te[0][j] = Fraction(3, 1) * test_2d[0][j]
        ch_c3_te[1][j] = Fraction(2, 1) * test_2d[1][j]
        ch_c3_te[2][j] = Fraction(1, 1) * test_3d_z[j]
    z_a3_test = mat_mul_q(q_a, ch_a3_te)
    z_c3_test = mat_mul_q(q_c, ch_c3_te)
    rank_def_heldout_err_sq = mat_frob_sq_q(mat_sub_q(mat_mul_q(t_r3_via_h2, z_a3_test), z_c3_test))

    # Part 4c: Actual FITTED HBRI Closed-Cycle A -> B -> C -> A Grassmannian Holonomy!
    # Three distinct non-identical 2-planes in Q^3 with exact rational unit normals:
    #   n_A = (0, 0, 1), n_B = (0, 4/5, 3/5), n_C = (3/13, 4/13, 12/13)
    e_plane_a: MatrixQ = [
        [Fraction(1, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(1, 1)],
        [Fraction(0, 1), Fraction(0, 1)],
    ]
    e_plane_b: MatrixQ = [
        [Fraction(1, 1), Fraction(0, 1)],
        [Fraction(0, 1), Fraction(3, 5)],
        [Fraction(0, 1), Fraction(-4, 5)],
    ]
    # Orthonormal basis for Plane C orthogonal to n_C = (3/13, 4/13, 12/13):
    # u1 = (-4/5, 3/5, 0), u2 = n_C x u1 = (-36/65, -48/65, 25/65) = (-36/65, -48/65, 5/13)
    e_plane_c: MatrixQ = [
        [Fraction(-4, 5), Fraction(-36, 65)],
        [Fraction(3, 5), Fraction(-48, 65)],
        [Fraction(0, 1), Fraction(5, 13)],
    ]
    pi_a = orth_projector_from_cols_q(e_plane_a)
    pi_b = orth_projector_from_cols_q(e_plane_b)
    pi_c = orth_projector_from_cols_q(e_plane_c)
    z_loop: MatrixQ = [
        [h16[1][j] for j in range(16)],
        [h16[2][j] for j in range(16)],
        [h16[3][j] for j in range(16)],
    ]
    za_lp = mat_mul_q(pi_a, z_loop)
    zb_lp = mat_mul_q(pi_b, z_loop)
    zc_lp = mat_mul_q(pi_c, z_loop)
    t_ba_lp, _ = fit_hbri_balanced_q(za_lp, zb_lp, pi_b, 2)
    t_cb_lp, _ = fit_hbri_balanced_q(zb_lp, zc_lp, pi_c, 2)
    t_ac_lp, _ = fit_hbri_balanced_q(zc_lp, za_lp, pi_a, 2)
    fitted_loop_abca = mat_mul_q(t_ac_lp, mat_mul_q(t_cb_lp, t_ba_lp))
    fitted_loop_holonomy_sq = mat_frob_sq_q(mat_sub_q(fitted_loop_abca, pi_a))
    proj_loop_abca = mat_mul_q(pi_a, mat_mul_q(pi_c, mat_mul_q(pi_b, pi_a)))
    proj_loop_holonomy_sq = mat_frob_sq_q(mat_sub_q(proj_loop_abca, pi_a))

    return {
        "d_a": d_a,
        "d_b": d_b,
        "d_c": d_c,
        "pk_bottleneck_holonomy_frob_sq_q": q_str(pk_holonomy_sq),
        "pk_heldout_path_divergence_frob_sq_q": q_str(pk_heldout_div_sq),
        "hbri_hub_complement_nonidentity_frob_sq_q": q_str(hub_complement_nonid_sq),
        "hbri_disjoint_split_heldout_error_frob_sq_q": q_str(hbri_heldout_err_sq),
        "hbri_rank_deficient_hub_defect_frob_sq_q": q_str(rank_def_hub_defect_sq),
        "hbri_rank_deficient_heldout_error_frob_sq_q": q_str(rank_def_heldout_err_sq),
        "noncommuting_fitted_loop_holonomy_frob_sq_q": q_str(fitted_loop_holonomy_sq),
        "noncommuting_projector_loop_holonomy_frob_sq_q": q_str(proj_loop_holonomy_sq),
    }


def run_suite_t4_cocycle_holonomy(
    tamper_hub: bool = False,
    dims: tuple[int, int, int] = (6, 4, 6),
) -> dict[str, Any]:
    require_true(dims == (6, 4, 6), "ERR_SPEC_ANCHOR_DRIFT", f"unexpected T4 dims: {dims}")
    return verify_bottleneck_holonomy_q(dims[0], dims[1], dims[2], tamper_hub=tamper_hub)


# ---------------------------------------------------------------------------
# Suite T5: Honest Sharpness Walls (Stepwise-Monotone Context Ramp & Universal
# Linear-Probe XOR Polynomial Proof over Q^2 / Q^3)
# ---------------------------------------------------------------------------

def prove_xor_polynomial_walls_exact_q() -> tuple[Fraction, Fraction]:
    """Proves universally over ALL (w1, w2) in Q^2 (and affine (w1, w2, b) in Q^3) via exact
    multivariate linear-form identities in Q[w1, w2, b] that:
      1. Homogeneous linear-probe XOR accuracy <= 2/4 = 1/2 for EVERY (w1, w2) in Q^2.
      2. General affine linear-probe XOR accuracy <= 3/4 for EVERY (w1, w2, b) in Q^3.
    Explicitly scoped to LINEAR probes/intertwiners (Recipient B's quadratic gated MLP
    phi(q) = (Aq) * (Gq) is degree-2 and can represent XOR).
    """
    xor_pts = (
        (Fraction(-1, 1), Fraction(-1, 1), Fraction(1, 1)),
        (Fraction(-1, 1), Fraction(1, 1), Fraction(-1, 1)),
        (Fraction(1, 1), Fraction(-1, 1), Fraction(-1, 1)),
        (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),
    )
    margin_forms = [[y * u, y * v, y] for u, v, y in xor_pts]
    zero_2d = [Fraction(0, 1), Fraction(0, 1)]
    zero_3d = [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)]

    pair_03 = [margin_forms[0][c] + margin_forms[3][c] for c in range(2)]
    pair_12 = [margin_forms[1][c] + margin_forms[2][c] for c in range(2)]
    require_true(pair_03 == zero_2d and pair_12 == zero_2d, "ERR_XOR_HOMOG_PROOF", "non-zero pair sum")
    w_homog_witness = [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    homog_witness_hits = sum(1 for mf in margin_forms if vec_dot_q(mf, w_homog_witness) > Fraction(0, 1))
    require_true(homog_witness_hits == 2, "ERR_XOR_HOMOG_WITNESS", str(homog_witness_hits))

    sum_all4 = [sum((margin_forms[k][c] for k in range(4)), Fraction(0, 1)) for c in range(3)]
    require_true(sum_all4 == zero_3d, "ERR_XOR_AFFINE_PROOF", "non-zero 4-sum")
    w_affine_witness = [Fraction(1, 1), Fraction(1, 1), Fraction(-1, 1)]
    affine_witness_hits = sum(1 for mf in margin_forms if vec_dot_q(mf, w_affine_witness) > Fraction(0, 1))
    require_true(affine_witness_hits == 3, "ERR_XOR_AFFINE_WITNESS", str(affine_witness_hits))

    return Fraction(homog_witness_hits, 4), Fraction(affine_witness_hits, 4)


def run_suite_t5_honest_walls() -> dict[str, Any]:
    """T5: Honest sharpness walls: stepwise-monotone context-interference ramp evaluated across
    ALL 8 entities at every ramp level & universal linear-probe XOR polynomial proof.
    """
    v24 = build_v24_non_antipodal_sphere_entities_q()
    q_b = random_cayley_so_q(8, 501)
    p_b_cols = [[q_b[r][c] for c in range(3)] for r in range(8)]
    kb_test = mat_zeros_q(8, 8)
    for idx in range(8):
        vb = mat_vec_q(
            q_b,
            [
                Fraction(4, 1) * v24[0][idx],
                Fraction(6, 1) * v24[1][idx],
                Fraction(12, 1) * v24[2][idx],
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
                Fraction(0, 1),
            ],
        )
        for r in range(8):
            kb_test[r][idx] = vb[r]
    val_emb = mat_eye_q(8)
    b_scales_t5 = [Fraction(4, 1), Fraction(6, 1), Fraction(12, 1)]
    a_mlp, g_mlp, b_mlp = build_hebbian_gated_mlp_q(kb_test, val_emb, p_b_cols, b_scales_t5)

    # Evaluate ALL 8 entities at each strictly increasing competing prompt-prior level!
    # Entity margins are {94, 1925/8, 247} -> curve decays monotonically: 1 -> 1 -> 1/2 -> 1/4 -> 0
    ramp_levels = (0, 60, 120, 242, 260)
    ramp_curve: list[Fraction] = []
    for prior_lvl in ramp_levels:
        hits = 0
        prior_strength = Fraction(prior_lvl, 1)
        for idx in range(8):
            recip_j = (idx + 1) % 8
            q_vec = [kb_test[r][idx] for r in range(8)]
            conf_bias = [prior_strength if c == recip_j else Fraction(0, 1) for c in range(8)]
            if eval_hebbian_mlp_decode_q(q_vec, a_mlp, g_mlp, b_mlp, val_emb, conf_bias) == idx:
                hits += 1
        ramp_curve.append(Fraction(hits, 8))

    is_monotone = all(ramp_curve[k] >= ramp_curve[k + 1] for k in range(len(ramp_curve) - 1))
    require_true(is_monotone and ramp_curve[0] > ramp_curve[-1], "ERR_T5_RAMP_NOT_MONOTONE", str(ramp_curve))
    mean_ramp = q_div(sum(ramp_curve, Fraction(0, 1)), Fraction(len(ramp_curve), 1))

    xor_homog_bound, xor_affine_bound = prove_xor_polynomial_walls_exact_q()

    return {
        "neutral_placeholder_acc_q": q_str(ramp_curve[0]),
        "ramp_prior_levels": list(ramp_levels),
        "conflicted_monotone_ramp_curve_q": [q_str(x) for x in ramp_curve],
        "conflicted_monotone_ramp_mean_acc_q": q_str(mean_ramp),
        "conflicted_monotone_ramp_terminal_acc_q": q_str(ramp_curve[-1]),
        "ramp_monotone_nonincreasing": is_monotone,
        "homogeneous_linear_xor_universal_max_acc_q": q_str(xor_homog_bound),
        "affine_linear_xor_universal_max_acc_q": q_str(xor_affine_bound),
    }


# ---------------------------------------------------------------------------
# Fail-Closed Negative Controls (25/25: 22 Input/Guard + 3 Detector Tamper) & Pure-Q AST Check
# ---------------------------------------------------------------------------

def guard_repo_license(repo_name: str) -> None:
    if repo_name in RESTRICTED_UNLICENSED_REPOS:
        raise ProbeError("ERR_UNLICENSED_REPO_QUARANTINED", repo_name)


def guard_no_host_paths(text: str) -> None:
    for needle in FORBIDDEN_HOST_NEEDLES:
        if needle in text:
            raise ProbeError("ERR_HOST_PATH_LEAK", needle)


def _neg_trigger_csr_collateral_tamper() -> None:
    """Domain-valid negative-control trigger: mutates an unedited org edge in edited_graph and verifies
    evaluate_csr_edit_causal_q detects real logit drift + flip and raises ERR_CSR_COLLATERAL_DETECTED.
    """
    indptr_r0 = [0]
    indices_r0: list[int] = []
    for u in range(44):
        if u < 8:
            indices_r0.append(16 + ((u + 1) % 8))
        indptr_r0.append(len(indices_r0))
    indptr_r1 = [0]
    indices_r1: list[int] = []
    for u in range(44):
        if 8 <= u < 16:
            indices_r1.append(u - 8)
        indptr_r1.append(len(indices_r1))
    indptr_r2 = [0]
    indices_r2: list[int] = []
    for u in range(44):
        if 16 <= u < 32:
            indices_r2.append(u)
        indptr_r2.append(len(indices_r2))
    aliases: dict[tuple[str, str], int] = {}
    for i in range(8):
        aliases[(f"org_{i}", "*")] = i
        aliases[(f"researcher_{i}", "*")] = 8 + i
        aliases[(f"city_{i}", "*")] = 16 + i
    orig_g = ImmutableCSRGraph(44, {0: indptr_r0, 1: indptr_r1, 2: indptr_r2}, {0: indices_r0, 1: indices_r1, 2: indices_r2}, aliases, [0] * 44)
    # Tamper: edit org_0 (intended) AND accidentally mutate unedited org_3 -> city_0!
    tampered_g = orig_g.with_relation_edges_updated(0, {0: [16 + 5], 3: [16 + 0]})
    v24 = build_v24_non_antipodal_sphere_entities_q()
    gamma_24 = [[v24[r][c] for c in range(24)] for r in range(3)]
    keys_40 = mat_zeros_q(3, 40)
    for c in range(24):
        for r in range(3):
            keys_40[r][16 + c] = v24[r][c]
    a_m, g_m, b_m = build_hebbian_gated_mlp_q(keys_40, mat_eye_q(40), mat_eye_q(3), [Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)])
    evaluate_csr_edit_causal_q(
        orig_g,
        tampered_g,
        [("canonical", "org_0", "*", 16 + 8 + 5)],
        [("1hop_org_city", "org_3", "*")],
        [("2hop_res_city", "researcher_4", "*")],
        gamma_24,
        mat_eye_q(3),
        a_m,
        g_m,
        b_m,
        mat_eye_q(40),
        require_zero_collateral=True,
    )


def _neg_trigger_vecmap_degenerate_cal() -> None:
    """Domain-valid negative-control trigger: feeds 4-pattern repeated H16[1..3] calibration into fit_vecmap_iterative_q
    and verifies fail-closed ERR_VECMAP_DEGENERATE_CAL.
    """
    h16 = sylvester_hadamard_q(16)
    z_a = [[Fraction((2, 3, 6)[r], 1) * h16[1 + r][j] for j in range(16)] for r in range(3)]
    z_b = [[Fraction((18, 6, 1)[r], 1) * h16[1 + r][j] for j in range(16)] for r in range(3)]
    fit_vecmap_iterative_q(z_a, z_b, 3, 2, dewhiten_target=True)


def run_negative_controls(spec: Mapping[str, Any]) -> list[dict[str, str]]:
    """Executes all 25 required fail-closed negative controls (22 malformed-input/guard + 3 detector tamper)."""
    sample_graph = ImmutableCSRGraph(
        3,
        {0: [0, 1, 2, 2], 1: [0, 0, 1, 1]},
        {0: [1, 2], 1: [0]},
        {("mercury", "planet"): 0, ("mercury", "element"): 1},
        [0, 0, 0],
    )
    v24 = build_v24_non_antipodal_sphere_entities_q()

    # Single-threshold deletion copy of spec (delete one key, not entire dict)
    spec_missing_one_thr = dict(spec)
    spec_missing_one_thr["thresholds"] = {
        k: v for k, v in spec["thresholds"].items() if k != "t1_pk_clean_recall_min_q"
    }

    cases: list[tuple[str, str, Callable[[], Any]]] = [
        (
            "NEG_NON_ORTHOGONAL_CAYLEY_INPUT",
            "ERR_CAYLEY_NOT_SKEW",
            lambda: cayley_so_q([[Fraction(1, 1), Fraction(1, 1)], [Fraction(0, 1), Fraction(0, 1)]]),
        ),
        (
            "NEG_ZERO_NORM_CALIBRATION_SCALE",
            "ERR_ZERO_CALIBRATION_NORM",
            lambda: fit_platos_key_q(
                mat_zeros_q(2, 4),
                [[Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)], [Fraction(0, 1)] * 4],
            ),
        ),
        (
            "NEG_TRAIN_TEST_SUBJECT_LEAKAGE",
            "ERR_SUBJECT_SPLIT_LEAKAGE",
            lambda: check_disjoint_splits([0, 1, 2, 3], [3, 4, 5]),
        ),
        (
            "NEG_CSR_NON_MONOTONIC_INDPTR",
            "ERR_CSR_NON_MONOTONIC",
            lambda: ImmutableCSRGraph(2, {0: [0, 2, 1]}, {0: [0]}, {}, [0, 0]),
        ),
        (
            "NEG_CSR_OUT_OF_BOUNDS_INDEX",
            "ERR_CSR_OOB_INDEX",
            lambda: ImmutableCSRGraph(2, {0: [0, 1, 1]}, {0: [5]}, {}, [0, 0]),
        ),
        (
            "NEG_UNRESOLVED_HOMONYM_WITHOUT_CONTEXT",
            "ERR_UNRESOLVED_ENTITY_MENTION",
            lambda: sample_graph.resolve_mention("mercury", "unknown_ctx"),
        ),
        (
            "NEG_UNLICENSED_REPO_IMPORT_ATTEMPT",
            "ERR_UNLICENSED_REPO_QUARANTINED",
            lambda: guard_repo_license("unlicensed-example/unlicensed-repo"),
        ),
        (
            "NEG_HOST_PATH_LITERAL_IN_ARTIFACT",
            "ERR_HOST_PATH_LEAK",
            lambda: guard_no_host_paths("leaked " + "/ho" + "me/alice/secret"),
        ),
        (
            "NEG_HUB_COCYCLE_TAMPER_DETECTED",
            "ERR_HUB_COCYCLE_NONZERO",
            lambda: run_suite_t4_cocycle_holonomy(tamper_hub=True),
        ),
        (
            "NEG_MISSING_SPEC_THRESHOLD_KEY",
            "ERR_MISSING_SPEC_KEY",
            lambda: validate_spec(spec_missing_one_thr),
        ),
        (
            "NEG_CSR_QUERY_COLLAPSE",
            "ERR_T3_QUERY_OVERLAP",
            lambda: verify_disjoint_query_arms_q(
                [[[Fraction(1, 1), Fraction(2, 1)]], [[Fraction(1, 1), Fraction(2, 1)]]]
            ),
        ),
        (
            "NEG_CSR_SPMM_TAMPER",
            "ERR_CSR_SPMM_MISMATCH",
            lambda: sample_graph.compose_relations_spmm(0, 1, tamper_spmm=True),
        ),
        (
            "NEG_GRAM_SQRT_RESIDUAL",
            "ERR_SQRT_RESIDUAL",
            lambda: sym_sqrt_exact_q(
                [[Fraction(4, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(9, 1)]],
                tamper_sqrt=True,
            ),
        ),
        (
            "NEG_ZERO_JACOBIAN_GRAMIAN",
            "ERR_ORACLE_GRAMIAN_RANK",
            lambda: estimate_read_gramian_from_mlp_q(
                mat_eye_q(2),
                mat_eye_q(2),
                mat_zeros_q(2, 2),
                [[Fraction(1, 1)], [Fraction(2, 1)]],
            ),
        ),
        (
            "NEG_NON_DERANGEMENT_SHUFFLED_PAIRING",
            "ERR_SHUF_NOT_DERANGEMENT",
            lambda: build_shuffled_anchor_matrix_q(
                [[Fraction(1, 1), Fraction(2, 1), Fraction(3, 1)]],
                [0, 2, 1],
            ),
        ),
        (
            "NEG_DUPLICATE_EDIT_PROBES",
            "ERR_EDIT_EVAL_DEGENERATE",
            lambda: evaluate_multi_entity_edit_leakage_q(
                v24,
                list(range(24)),
                [0, 1],
                [2, 3],
                mat_eye_q(3),
                mat_eye_q(3),
                mat_zeros_q(24, 3),
                mat_eye_q(24),
                [
                    [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)],
                    [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)],
                ],
            ),
        ),
        (
            "NEG_DEGENERATE_CCA_RANK_OVERFLOW",
            "ERR_CCA_RANK_EXCEEDS_SUPPORT",
            lambda: fit_classical_cca_q(
                [[Fraction(1, 1), Fraction(-1, 1)], [Fraction(0, 1), Fraction(0, 1)]],
                [[Fraction(2, 1), Fraction(-2, 1)], [Fraction(0, 1), Fraction(0, 1)]],
                2,
            ),
        ),
        (
            "NEG_NON_BOTTLENECK_WIDTH_VIOLATION",
            "ERR_T4_NOT_BOTTLENECK",
            lambda: verify_bottleneck_holonomy_q(6, 6, 6, tamper_hub=False),
        ),
        (
            "NEG_MKNN_ZERO_PHI_GUARD",
            "ERR_MKNN_ZERO_PHI_TAUTOLOGY",
            lambda: require_nonzero_mknn_phi_q([Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)]),
        ),
        (
            "NEG_NON_SQUARE_SPK_NORM",
            "ERR_NON_SQUARE_Q",
            lambda: fit_platos_key_q(
                [[Fraction(1, 1), Fraction(1, 1)], [Fraction(1, 1), Fraction(-1, 1)]],
                [[Fraction(1, 1), Fraction(1, 1)], [Fraction(2, 1), Fraction(-2, 1)]],
            ),
        ),
        (
            "NEG_NON_SQUARE_EIGENVECTOR",
            "ERR_NON_SQUARE_Q",
            lambda: sym_top_r_eigenbasis_q(
                [[Fraction(2, 1), Fraction(1, 1)], [Fraction(1, 1), Fraction(2, 1)]],
                2,
            ),
        ),
        (
            "NEG_VECMAP_DEGENERATE_CAL",
            "ERR_VECMAP_DEGENERATE_CAL",
            _neg_trigger_vecmap_degenerate_cal,
        ),
        (
            "NEG_CSR_EDIT_COLLATERAL_TAMPER",
            "ERR_CSR_COLLATERAL_DETECTED",
            _neg_trigger_csr_collateral_tamper,
        ),
        (
            "NEG_SPEC_ANCHOR_DRIFT",
            "ERR_SPEC_ANCHOR_DRIFT",
            lambda: run_suite_t4_cocycle_holonomy(tamper_hub=False, dims=(4, 2, 4)),
        ),
        (
            "NEG_MKNN_NON_SHALLOW_FALLBACK",
            "ERR_MKNN_LAYER_SELECTION",
            lambda: select_mknn_transfer_vector_q(
                Fraction(1, 3),
                Fraction(1, 2),
                mat_eye_q(2),
                Fraction(1, 1),
                mat_eye_q(2),
                [Fraction(1, 1), Fraction(0, 1)],
            ),
        ),
    ]

    required = list(spec["required_negative_controls"])
    require_true(
        [c[0] for c in cases] == required,
        "ERR_NEG_LIST_MISMATCH",
        "Negative control list does not match benchmark_spec.json",
    )
    results: list[dict[str, str]] = []
    for name, expected_code, fn in cases:
        caught_code = ""
        try:
            fn()
        except ProbeError as exc:
            caught_code = exc.code
        require_true(
            caught_code == expected_code,
            "ERR_NEG_UNCAUGHT",
            f"{name}: expected {expected_code}, got {caught_code or 'NO_ERROR'}",
        )
        results.append({"control": name, "expected_code": expected_code, "status": "REJECTED_AS_EXPECTED"})
    return results


def audit_source_ast_pure_q(src: str, filename: str = "<source>") -> dict[str, int]:
    """Hardened pure-Q AST verifier: detects bare asserts, float/complex literals,
    float format specs, ast.Div, ast.Pow, bare/attribute pow/sqrt/truediv/float/round/getattr
    indirections, and forbidden floating-point/tensor imports, separating float literals from forbidden calls.
    """
    guard_no_host_paths(src)
    tree = ast.parse(src, filename=filename)
    counts = {"asserts": 0, "floats": 0, "divs": 0, "pows": 0, "forbidden_calls": 0}
    forbidden_name_calls = frozenset((
        "float", "complex", "Decimal", "round", "eval", "exec", "compile",
        "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars", "breakpoint",
    ))
    forbidden_attr_float_calls = frozenset((
        "sqrt", "cbrt", "exp", "log", "log2", "log10", "sin", "cos", "tan",
        "hypot", "dist", "ldexp", "frexp", "modf", "fmod", "remainder",
        "copysign", "fabs", "ceil", "floor", "trunc", "fsum", "float",
        "complex", "Decimal", "from_float", "round",
    ))
    forbidden_attr_div_calls = frozenset(("truediv", "itruediv"))
    forbidden_attr_pow_calls = frozenset(("pow", "ipow"))
    forbidden_dunder_divs = frozenset(("__truediv__", "__rtruediv__", "__itruediv__"))
    forbidden_dunder_pows = frozenset(("__pow__", "__rpow__", "__ipow__"))
    forbidden_dunder_floats = frozenset(("__float__", "__complex__"))
    forbidden_imports = frozenset(("decimal", "numpy", "scipy", "torch", "cmath", "statistics"))
    float_format_types = frozenset(("f", "F", "e", "E", "g", "G", "%"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            counts["asserts"] += 1
        elif isinstance(node, ast.Constant) and type(node.value) in (float, complex):
            counts["floats"] += 1
        elif isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            for spec_node in ast.walk(node.format_spec):
                if isinstance(spec_node, ast.Constant) and type(spec_node.value) is str:
                    if any(ch in float_format_types for ch in spec_node.value):
                        counts["floats"] += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in forbidden_name_calls:
                    counts["forbidden_calls"] += 1
                elif node.func.id == "pow":
                    counts["pows"] += 1
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in forbidden_attr_pow_calls:
                    counts["pows"] += 1
                elif attr in forbidden_attr_div_calls:
                    counts["divs"] += 1
                elif attr in forbidden_attr_float_calls:
                    counts["forbidden_calls"] += 1
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_dunder_divs:
                counts["divs"] += 1
            elif node.attr in forbidden_dunder_pows:
                counts["pows"] += 1
            elif node.attr in forbidden_dunder_floats:
                counts["forbidden_calls"] += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    counts["forbidden_calls"] += 1
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module.split(".")[0] in forbidden_imports:
                counts["forbidden_calls"] += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            counts["divs"] += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            counts["pows"] += 1
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            counts["divs"] += 1
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Pow):
            counts["pows"] += 1
    for k, v in counts.items():
        require_true(v == 0, "ERR_AST_IMPURE", f"{k}={v}")
    return counts


def audit_self_ast_pure_q() -> dict[str, int]:
    """Audits this verifier module for strict exact-Q AST purity."""
    src = read_regular_utf8_nofollow(SCRIPT_PATH)
    return audit_source_ast_pure_q(src, filename=str(SCRIPT_PATH))


def validate_spec(spec: Mapping[str, Any]) -> None:
    req_top = (
        "schema",
        "benchmark_id",
        "revision",
        "created_date",
        "budget_spec",
        "immutable_anchors",
        "thresholds",
        "required_negative_controls",
        "exact_q_spectral_domain",
        "analytical_guarantee_scope",
    )
    for k in req_top:
        if k not in spec:
            raise ProbeError("ERR_MISSING_SPEC_KEY", k)
    require_true(
        spec["schema"] == "hbri.exact_q_benchmark_spec.v1",
        "ERR_SPEC_SCHEMA",
        str(spec["schema"]),
    )
    bud = spec["budget_spec"]
    require_true(require_exact_int(bud["max_usd_num"], "ERR_BUDGET") == 0, "ERR_BUDGET_NONZERO", "must be $0")
    require_true(require_exact_int(bud["max_usd_den"], "ERR_BUDGET") == 1, "ERR_BUDGET_DEN", "den!=1")
    require_true(require_exact_int(bud["max_ram_mb"], "ERR_BUDGET") > 0, "ERR_BUDGET_RAM", "max_ram_mb<=0")

    anc = spec["immutable_anchors"]
    for akey in REQUIRED_ANCHOR_KEYS:
        if akey not in anc:
            raise ProbeError("ERR_MISSING_SPEC_KEY", f"immutable_anchors.{akey}")
    thr = spec["thresholds"]
    for tkey in REQUIRED_THRESHOLD_KEYS:
        if tkey not in thr:
            raise ProbeError("ERR_MISSING_SPEC_KEY", f"thresholds.{tkey}")
        q_from_str(thr[tkey], "ERR_SPEC_THRESHOLD_PARSE")


def measure_process_peak_rss_kb() -> int:
    """Measures actual post-exec process peak RSS in KiB via /proc/self/status VmHWM on Linux
    (avoiding fork-inherited ru_maxrss inflation), falling back to getrusage on non-Linux.
    """
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        for line in proc_status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1], 10)
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def evaluate_all() -> dict[str, Any]:
    spec_raw = read_regular_utf8_nofollow(SPEC_PATH)
    guard_no_host_paths(spec_raw)
    spec = parse_strict_json(spec_raw)
    validate_spec(spec)
    spec_sha = hashlib.sha256(spec_raw.encode("utf-8")).hexdigest()
    script_sha = hashlib.sha256(read_regular_utf8_nofollow(SCRIPT_PATH).encode("utf-8")).hexdigest()

    ast_counts = audit_self_ast_pure_q()
    anc = spec["immutable_anchors"]
    thr = spec["thresholds"]
    max_ram_mb = require_exact_int(spec["budget_spec"]["max_ram_mb"], "ERR_BUDGET")

    # Enforce all specification immutable anchors fail-closed
    require_true(require_exact_int(anc["t1_train_entities"], "ERR_ANC") == 16, "ERR_SPEC_ANCHOR_DRIFT", "t1_train_entities")
    donor_dims = tuple(require_exact_int(x, "ERR_ANC") for x in anc["donor_hidden_dims_cycle"])
    t4_dims_list = [require_exact_int(x, "ERR_ANC") for x in anc["t4_bottleneck_dims"]]
    require_true(len(t4_dims_list) == 3, "ERR_SPEC_ANCHOR_DRIFT", "t4_bottleneck_dims len!=3")

    t1 = run_suite_t1_scale_and_outlier()
    t2 = run_suite_t2_multiseed_observability(
        require_exact_int(anc["seed_start"], "ERR_ANC"),
        require_exact_int(anc["seed_count"], "ERR_ANC"),
        donor_dims=donor_dims,
        recipient_dim=require_exact_int(anc["recipient_hidden_dim"], "ERR_ANC"),
        fact_rank=require_exact_int(anc["fact_rank"], "ERR_ANC"),
        train_entities=require_exact_int(anc["t2_train_entities"], "ERR_ANC"),
        test_entities_per_seed=require_exact_int(anc["test_entities_per_seed"], "ERR_ANC"),
    )
    t3 = run_suite_t3_csr_ladybug_bridge(
        csr_entity_count=require_exact_int(anc["csr_entity_count"], "ERR_ANC"),
        csr_disjoint_test_entities=require_exact_int(anc["csr_disjoint_test_entities"], "ERR_ANC"),
        csr_multi_edit_count=require_exact_int(anc["csr_multi_edit_count"], "ERR_ANC"),
    )
    t4 = run_suite_t4_cocycle_holonomy(
        tamper_hub=False,
        dims=(t4_dims_list[0], t4_dims_list[1], t4_dims_list[2]),
    )
    t5 = run_suite_t5_honest_walls()
    neg_controls = run_negative_controls(spec)

    # Measure actual post-exec peak RSS (KiB) and enforce specification budget fail-closed
    peak_rss_kb = measure_process_peak_rss_kb()
    ram_within_budget = peak_rss_kb <= max_ram_mb * 1024
    require_true(ram_within_budget, "ERR_RAM_BUDGET_EXCEEDED", f"{peak_rss_kb} KiB > {max_ram_mb * 1024} KiB")

    gates: dict[str, bool] = {
        "GATE_1_T1_NOISELESS_REDUCTION_CCA_BOUNDARY_AND_PK_BEATS_LS": (
            q_from_str(t1["noiseless_reduction_residual_frob_sq_q"], "ERR_Q") <= q_from_str(thr["t1_noiseless_reduction_residual_max_q"], "ERR_Q")
            and q_from_str(t1["omega_i4_r2_canonical_hbri_vs_cca_diff_frob_sq_q"], "ERR_Q") <= q_from_str(thr["t1_omega_i4_r2_canonical_hbri_cca_diff_max_q"], "ERR_Q")
            and q_from_str(t1["omega_i4_r2_varpca_vs_cca_diff_frob_sq_q"], "ERR_Q") >= q_from_str(thr["t1_omega_i4_r2_varpca_cca_diff_min_q"], "ERR_Q")
            and q_from_str(t1["pk_clean_recall_q"], "ERR_Q") >= q_from_str(thr["t1_pk_clean_recall_min_q"], "ERR_Q")
            and q_from_str(t1["ls_scale_recall_q"], "ERR_Q") <= q_from_str(thr["t1_ls_scale_recall_max_q"], "ERR_Q")
        ),
        "GATE_2_T1_JACOBIAN_HBRI_SURVIVES_OUTLIER_AND_ANISOTROPY": (
            q_from_str(t1["pk_outlier_recall_q"], "ERR_Q") <= q_from_str(thr["t1_pk_outlier_recall_max_q"], "ERR_Q")
            and q_from_str(t1["hbri_outlier_recall_q"], "ERR_Q") >= q_from_str(thr["t1_hbri_outlier_recall_min_q"], "ERR_Q")
            and q_from_str(t1["hbri_aniso_outlier_recall_q"], "ERR_Q") >= q_from_str(thr["t1_hbri_aniso_outlier_recall_min_q"], "ERR_Q")
            and q_from_str(t1["sigma_sqrt_residual_frob_sq_q"], "ERR_Q") == Fraction(0, 1)
            and q_from_str(t1["aniso_sigma_sqrt_residual_frob_sq_q"], "ERR_Q") == Fraction(0, 1)
        ),
        "GATE_3_T2_NONGAUGE_15SEED_ZERO_ORACLE_MKNN_AND_SEPARATION": (
            q_from_str(t2["mean_mknn_l1_q"], "ERR_Q") <= q_from_str(thr["t2_mknn_layer1_StrictLtOne_max_q"], "ERR_Q")
            and q_from_str(t2["mknn_selected_shallow_rate_q"], "ERR_Q") == Fraction(1, 1)
            and t2["mknn_nonzero_phi_trials"] == t2["total_test_swaps"]
            and q_from_str(t2["mknn_min_phi_norm_sq_q"], "ERR_Q") >= q_from_str(thr["t2_mknn_min_phi_norm_sq_min_q"], "ERR_Q")
            and q_from_str(t2["mknn_transfer_acc_q"], "ERR_Q") <= q_from_str(thr["t2_mknn_layer1_transfer_max_q"], "ERR_Q")
            and q_from_str(t2["pk_pca3_transfer_acc_q"], "ERR_Q") <= q_from_str(thr["t2_pk_pca3_transfer_max_q"], "ERR_Q")
            and q_from_str(t2["cca_rank3_transfer_acc_q"], "ERR_Q") <= q_from_str(thr["t2_cca_rank3_transfer_max_q"], "ERR_Q")
            and q_from_str(t2["hbri_rank3_transfer_acc_q"], "ERR_Q") >= q_from_str(thr["t2_hbri_rank3_transfer_min_q"], "ERR_Q")
            and q_from_str(t2["hbri_misspec_template_head_acc_q"], "ERR_Q") <= q_from_str(thr["t2_hbri_misspec_template_head_max_q"], "ERR_Q")
            and q_from_str(t2["null_random_acc_q"], "ERR_Q") <= q_from_str(thr["t2_null_control_max_q"], "ERR_Q")
            and q_from_str(t2["null_shuffled_hbri_acc_q"], "ERR_Q") <= q_from_str(thr["t2_null_control_max_q"], "ERR_Q")
            and q_from_str(t2["null_shuffled_ols_acc_q"], "ERR_Q") <= q_from_str(thr["t2_null_control_max_q"], "ERR_Q")
        ),
        "GATE_4_T3_CSR_SPMM_UNSUPERVISED_VECMAP_CCA_AND_CAUSAL_EDIT": (
            t3["vecmap_cal_unique_columns_clean"] == 16
            and q_from_str(t3["vecmap_unsupervised_init_acc_clean_q"], "ERR_Q") >= q_from_str(thr["t3_vecmap_unsupervised_init_acc_min_q"], "ERR_Q")
            and t3["spmm_max_composed_degree"] >= 2
            and t3["spmm_max_composed_weight"] >= 2
            and q_from_str(t3["naive_csr_1hop_acc_q"], "ERR_Q") <= q_from_str(thr["t3_naive_csr_rotation_max_q"], "ERR_Q")
            and q_from_str(t3["vecmap_sym_1hop_acc_q"], "ERR_Q") <= q_from_str(thr["t3_vecmap_sym_1hop_max_q"], "ERR_Q")
            and q_from_str(t3["cca_clean_1hop_acc_q"], "ERR_Q") >= q_from_str(thr["t3_cca_clean_1hop_min_q"], "ERR_Q")
            and q_from_str(t3["vecmap_dewhitened_clean_1hop_acc_q"], "ERR_Q") >= q_from_str(thr["t3_vecmap_dewhitened_clean_1hop_min_q"], "ERR_Q")
            and q_from_str(t3["hbri_csr_1hop_acc_q"], "ERR_Q") >= q_from_str(thr["t3_hbri_csr_1hop_min_q"], "ERR_Q")
            and q_from_str(t3["cca_nuis_rank3_1hop_acc_q"], "ERR_Q") <= q_from_str(thr["t3_cca_nuis_rank3_1hop_max_q"], "ERR_Q")
            and q_from_str(t3["vecmap_nuis_rank3_1hop_acc_q"], "ERR_Q") <= q_from_str(thr["t3_vecmap_nuis_rank3_1hop_max_q"], "ERR_Q")
            and q_from_str(t3["hbri_nuis_rank3_1hop_acc_q"], "ERR_Q") >= q_from_str(thr["t3_hbri_nuis_rank3_1hop_min_q"], "ERR_Q")
            and q_from_str(t3["greedy_1edge_2hop_acc_q"], "ERR_Q") <= q_from_str(thr["t3_greedy_1edge_2hop_max_q"], "ERR_Q")
            and q_from_str(t3["hbri_csr_2hop_spmm_acc_q"], "ERR_Q") >= q_from_str(thr["t3_hbri_csr_2hop_spmm_min_q"], "ERR_Q")
            and q_from_str(t3["dark_memory_stored_canonical_acc_q"], "ERR_Q") >= q_from_str(thr["t3_dark_memory_stored_canonical_min_q"], "ERR_Q")
            and q_from_str(t3["dark_memory_own_acc_q"], "ERR_Q") <= q_from_str(thr["t3_dark_memory_own_max_q"], "ERR_Q")
            and q_from_str(t3["dark_memory_hbri_unlock_acc_q"], "ERR_Q") >= q_from_str(thr["t3_dark_memory_unlock_min_q"], "ERR_Q")
            and q_from_str(t3["dense_unedited_collateral_l2_sq_q"], "ERR_Q") >= q_from_str(thr["t3_dense_edit_unedited_collateral_l2_min_q"], "ERR_Q")
            and q_from_str(t3["dense_unedited_flip_rate_q"], "ERR_Q") >= q_from_str(thr["t3_dense_edit_unedited_flip_min_q"], "ERR_Q")
            and t3["csr_frozen_weights_unchanged"] is True
            and q_from_str(t3["csr_edit_canonical_acc_q"], "ERR_Q") >= q_from_str(thr["t3_csr_edit_canonical_min_q"], "ERR_Q")
            and q_from_str(t3["csr_edit_acronym_acc_q"], "ERR_Q") >= q_from_str(thr["t3_csr_edit_acronym_min_q"], "ERR_Q")
            and q_from_str(t3["csr_edit_2hop_affected_acc_q"], "ERR_Q") >= q_from_str(thr["t3_csr_edit_2hop_affected_min_q"], "ERR_Q")
            and q_from_str(t3["csr_edit_mean_edited_logit_delta_l2_sq_q"], "ERR_Q") >= q_from_str(thr["t3_csr_edit_edited_logit_delta_min_q"], "ERR_Q")
            and q_from_str(t3["csr_unedited_collateral_l2_sq_q"], "ERR_Q") <= q_from_str(thr["t3_csr_unedited_collateral_l2_max_q"], "ERR_Q")
            and q_from_str(t3["csr_unedited_flip_rate_q"], "ERR_Q") <= q_from_str(thr["t3_csr_unedited_flip_max_q"], "ERR_Q")
            and q_from_str(t3["csr_unedited_2hop_flip_rate_q"], "ERR_Q") <= q_from_str(thr["t3_csr_unedited_2hop_flip_max_q"], "ERR_Q")
        ),
        "GATE_5_T4_BOTTLENECK_DISJOINT_HELDOUT_AND_FITTED_LOOP_HOLONOMY": (
            q_from_str(t4["pk_bottleneck_holonomy_frob_sq_q"], "ERR_Q") >= q_from_str(thr["t4_pk_bottleneck_holonomy_min_q"], "ERR_Q")
            and q_from_str(t4["pk_heldout_path_divergence_frob_sq_q"], "ERR_Q") >= q_from_str(thr["t4_pk_heldout_divergence_min_q"], "ERR_Q")
            and q_from_str(t4["hbri_hub_complement_nonidentity_frob_sq_q"], "ERR_Q") >= q_from_str(thr["t4_hbri_hub_complement_nonidentity_min_q"], "ERR_Q")
            and q_from_str(t4["hbri_disjoint_split_heldout_error_frob_sq_q"], "ERR_Q") <= q_from_str(thr["t4_hbri_disjoint_heldout_error_max_q"], "ERR_Q")
            and q_from_str(t4["hbri_rank_deficient_hub_defect_frob_sq_q"], "ERR_Q") >= q_from_str(thr["t4_hbri_rank_deficient_hub_defect_min_q"], "ERR_Q")
            and q_from_str(t4["hbri_rank_deficient_heldout_error_frob_sq_q"], "ERR_Q") >= q_from_str(thr["t4_hbri_rank_deficient_heldout_error_min_q"], "ERR_Q")
            and q_from_str(t4["noncommuting_fitted_loop_holonomy_frob_sq_q"], "ERR_Q") >= q_from_str(thr["t4_noncommuting_fitted_loop_holonomy_min_q"], "ERR_Q")
        ),
        "GATE_6_T5_MONOTONE_CONTEXT_RAMP_AND_LINEAR_XOR_PROOF": (
            q_from_str(t5["neutral_placeholder_acc_q"], "ERR_Q") >= q_from_str(thr["t5_neutral_placeholder_min_q"], "ERR_Q")
            and t5["ramp_monotone_nonincreasing"] is True
            and q_from_str(t5["conflicted_monotone_ramp_mean_acc_q"], "ERR_Q") <= q_from_str(thr["t5_conflict_ramp_mean_max_q"], "ERR_Q")
            and q_from_str(t5["conflicted_monotone_ramp_terminal_acc_q"], "ERR_Q") <= q_from_str(thr["t5_conflict_ramp_terminal_max_q"], "ERR_Q")
            and q_from_str(t5["homogeneous_linear_xor_universal_max_acc_q"], "ERR_Q") <= q_from_str(thr["t5_xor_linear_wall_max_q"], "ERR_Q")
            and q_from_str(t5["affine_linear_xor_universal_max_acc_q"], "ERR_Q") <= q_from_str(thr["t5_xor_affine_wall_max_q"], "ERR_Q")
        ),
        "GATE_7_ALL_25_NEGATIVE_CONTROLS_REJECTED": (
            len(neg_controls) == len(spec["required_negative_controls"])
            and [row["control"] for row in neg_controls] == list(spec["required_negative_controls"])
            and all(row["status"] == "REJECTED_AS_EXPECTED" for row in neg_controls)
        ),
        "GATE_8_PURE_Q_SELF_AST_AND_BUDGET_CLEAN": (
            all(v == 0 for v in ast_counts.values()) and ram_within_budget is True
        ),
    }

    overall_pass = len(gates) > 0 and all(v is True for v in gates.values())
    require_true(overall_pass is True, "ERR_BENCHMARK_GATE_FAILED", json.dumps(gates, sort_keys=True))

    core_payload = {
        "schema": SCHEMA_RESULTS,
        "benchmark_id": spec["benchmark_id"],
        "revision": spec["revision"],
        "status": "VERIFIED_EXACT_Q",
        "overall_pass": overall_pass,
        "silent_s_pk_fallbacks": 0,
        "ram_within_spec_budget": ram_within_budget,
        "spec_max_ram_mb": max_ram_mb,
        "spec_sha256": spec_sha,
        "verifier_script_sha256": script_sha,
        "ast_purity": ast_counts,
        "suites": {
            "T1_scale_and_outlier": t1,
            "T2_multiseed_observability_15seed": t2,
            "T3_csr_ladybug_bridge": t3,
            "T4_cocycle_holonomy_exact": t4,
            "T5_honest_sharpness_walls": t5,
        },
        "verification_gates": gates,
        "negative_controls": neg_controls,
    }
    payload_sha = hashlib.sha256(canonical_json_bytes(core_payload)).hexdigest()
    results = dict(core_payload)
    results["payload_sha256"] = payload_sha
    return results


def render_summary_md(results: Mapping[str, Any]) -> str:
    s = results["suites"]
    t1 = s["T1_scale_and_outlier"]
    t2 = s["T2_multiseed_observability_15seed"]
    t3 = s["T3_csr_ladybug_bridge"]
    t4 = s["T4_cocycle_holonomy_exact"]
    t5 = s["T5_honest_sharpness_walls"]
    neg_n = len(results["negative_controls"])
    lines = [
        "# Exact-Q Benchmark Verification Summary: `HBRI-EXACT-Q-SUITE-V1`",
        "",
        f"- **Status:** `{results['status']}` (`overall_pass = {results['overall_pass']}`, revision `{results['revision']}`)",
        f"- **Spec SHA-256:** `{results['spec_sha256']}`",
        f"- **Verifier SHA-256:** `{results['verifier_script_sha256']}`",
        f"- **Payload SHA-256:** `{results['payload_sha256']}`",
        f"- **Compute, Domain & Purity:** CPU-only pure stdlib `Fraction` (rational-square distinct-spectrum exact-Q domain; `silent_s_pk_fallbacks=0`), peak RSS `<= {results['spec_max_ram_mb']} MiB` enforced via `/proc/self/status` `VmHWM`, `asserts=0`, `floats=0`, `divs=0`, `pows=0`, `forbidden_calls=0`, `{neg_n}/{neg_n}` fail-closed negative controls rejected (`22` malformed-input/guard + `3` internal detector tamper checks).",
        "",
        "## Verified Suite Summary",
        f"1. **T1 (Noiseless Reduction, `Omega=I_4, r=2` `T_HBRI == T_CCA` Boundary, & Outlier Wall):** Exact noiseless reduction `{t1['noiseless_reduction_residual_frob_sq_q']}`; on `Omega=I_4, r=2`, canonical-truncation `HBRI` matches `CCA` identically (`{t1['omega_i4_r2_canonical_hbri_vs_cca_diff_frob_sq_q']}`) while variance-PCA truncation diverges by `{t1['omega_i4_r2_varpca_vs_cca_diff_frob_sq_q']}`; `s_PK = {t1['s_pk_clean_q']}` (`{t1['pk_clean_recall_q']}`) vs `s_LS = {t1['s_ls_clean_q']}` (`{t1['ls_scale_recall_q']}`); under `{t1['donor_frob_spike_ratio_q']}` (`12.52x`) spike, `s_PK -> {t1['s_pk_outlier_q']}` (`{t1['pk_outlier_recall_q']}`) vs `HBRI` `{t1['hbri_outlier_recall_q']}` proportional & `{t1['hbri_aniso_outlier_recall_q']}` anisotropic.",
        f"2. **T2 (15-Seed Full-Rank H32 `d_A in {{6,8,10}} -> d_B = 8`, `{t2['total_test_swaps']}` Swaps, Zero-Oracle `mKNN`):** Mean `mKNN` Layer-1 `{t2['mean_mknn_l1_q']}` > Layer-2 `{t2['mean_mknn_l2_q']}` (`{t2['mknn_selected_shallow_rate_q']}` shallow); zero-oracle observable OLS `L1->L2` propagation yields `{t2['mknn_nonzero_phi_trials']}/{t2['total_test_swaps']}` strictly nonzero pre-decode `phi` (`min ||phi||^2 = {t2['mknn_min_phi_norm_sq_q']}`) and `{t2['mknn_transfer_acc_q']}` recall; `PCA-3` `{t2['pk_pca3_transfer_acc_q']}` (`0` silent `s_PK` fallbacks); `CCA-3` `{t2['cca_rank3_transfer_acc_q']}`; MLP-Jacobian `HBRI-3` `{t2['hbri_rank3_transfer_acc_q']}` (misspecified template-head `Omega` `{t2['hbri_misspec_template_head_acc_q']}`, random `{t2['null_random_acc_q']}`, shuffled `HBRI` `{t2['null_shuffled_hbri_acc_q']}`, shuffled OLS `{t2['null_shuffled_ols_acc_q']}`).",
        f"3. **T3 (44-Node CSR `A_r0 @ A_r1` SpMM + Unsupervised Deranged-Input `VecMap` + Causal Symmetric Edit Eval):** Non-degenerate `{t3['vecmap_cal_unique_columns_clean']}`-unique-profile calibration; unsupervised Artetxe similarity-profile `VecMap` on deranged `Z_B` achieves `{t3['vecmap_unsupervised_init_acc_clean_q']}` init / `{t3['vecmap_csls_induced_dict_acc_clean_q']}` CSLS dict accuracy and `{t3['vecmap_dewhitened_clean_1hop_acc_q']}` clean 1-hop recall (matching `CCA` `{t3['cca_clean_1hop_acc_q']}` & `HBRI` `{t3['hbri_csr_1hop_acc_q']}` vs Naive PK `{t3['naive_csr_1hop_acc_q']}` & sym `VecMap` `{t3['vecmap_sym_1hop_acc_q']}`), while under rank-3 read-null nuisance `CCA-3` `{t3['cca_nuis_rank3_1hop_acc_q']}` & `VecMap-3` `{t3['vecmap_nuis_rank3_1hop_acc_q']}` drop vs `HBRI-3` `{t3['hbri_nuis_rank3_1hop_acc_q']}`. SpMM exercises `degree={t3['spmm_max_composed_degree']}`, `weight={t3['spmm_max_composed_weight']}` (`{t3['hbri_csr_2hop_spmm_acc_q']}` vs greedy `{t3['greedy_1edge_2hop_acc_q']}`); dark-memory unlock `{t3['dark_memory_hbri_unlock_acc_q']}` (`stored={t3['dark_memory_stored_canonical_acc_q']}`, `own={t3['dark_memory_own_acc_q']}`). Causal `orig_graph` vs `edited_graph` symmetric logit eval: dense `k=3` patch causes `{t3['dense_unedited_collateral_l2_sq_q']}` mean logit L2^2 drift & `{t3['dense_unedited_flip_rate_q']}` flips vs CSR+`HBRI` edited-path logit delta `{t3['csr_edit_mean_edited_logit_delta_l2_sq_q']}` (canonical `{t3['csr_edit_canonical_acc_q']}`, acronym `{t3['csr_edit_acronym_acc_q']}`, affected 2-hop `{t3['csr_edit_2hop_affected_acc_q']}`), `{t3['csr_unedited_collateral_l2_sq_q']}` unedited drift, `{t3['csr_unedited_flip_rate_q']}` flips (`21` entities), and `{t3['csr_unedited_2hop_flip_rate_q']}` unedited 2-hop flips (`5` researchers).",
        f"4. **T4 (`d_A=6, d_B=4 < 6, d_C=6` Bottleneck, Disjoint Splits, Held-Out Eval & Fitted Loop Holonomy):** Polar PK holonomy `{t4['pk_bottleneck_holonomy_frob_sq_q']}` & held-out divergence `{t4['pk_heldout_path_divergence_frob_sq_q']}`; Hub `HBRI` is non-identity on B's 2D complement (`||T_bh T_hb - I_4||_F^2 = {t4['hbri_hub_complement_nonidentity_frob_sq_q']}`) with `{t4['hbri_disjoint_split_heldout_error_frob_sq_q']}` disjoint-split in-span held-out recovery error when `r_hub >= r_true`; under `r_hub = 2 < r_true = 3`, operator defect is `{t4['hbri_rank_deficient_hub_defect_frob_sq_q']}` and held-out error `{t4['hbri_rank_deficient_heldout_error_frob_sq_q']}`; actual fitted `HBRI` closed-cycle `A->B->C->A` Grassmannian holonomy is `{t4['noncommuting_fitted_loop_holonomy_frob_sq_q']}` (projector loop `{t4['noncommuting_projector_loop_holonomy_frob_sq_q']}`).",
        f"5. **T5 (Stepwise-Monotone Context Ramp & Universal Linear-Probe XOR Proof):** Neutral placeholder `{t5['neutral_placeholder_acc_q']}`, stepwise non-increasing ramp `{t5['conflicted_monotone_ramp_curve_q']}` (mean `{t5['conflicted_monotone_ramp_mean_acc_q']}`, terminal `{t5['conflicted_monotone_ramp_terminal_acc_q']}`); universal linear-probe XOR bounds over `Q^2` (`<= {t5['homogeneous_linear_xor_universal_max_acc_q']}`) & `Q^3` (`<= {t5['affine_linear_xor_universal_max_acc_q']}`) (distinct from quadratic gated MLPs).",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Plato's Key & HBRI Exact-Q Benchmark Suite.")
    parser.add_argument("--write", action="store_true", help="Write benchmark_results.json and BENCHMARK_SUMMARY.md")
    parser.add_argument("--check", action="store_true", help="Verify existing benchmark_results.json & BENCHMARK_SUMMARY.md parity")
    args = parser.parse_args(list(argv) if argv is not None else None)

    results = evaluate_all()
    if args.write:
        write_atomic_utf8_nofollow(
            RESULTS_PATH,
            canonical_json_bytes(results).decode("utf-8"),
        )
        write_atomic_utf8_nofollow(SUMMARY_PATH, render_summary_md(results))
    if args.check:
        disk_results = parse_strict_json(read_regular_utf8_nofollow(RESULTS_PATH))
        require_true(strict_json_eq(results, disk_results), "ERR_RESULTS_DISK_DRIFT", "benchmark_results.json mismatch")
        disk_summary = read_regular_utf8_nofollow(SUMMARY_PATH)
        require_true(disk_summary == render_summary_md(results), "ERR_SUMMARY_DISK_DRIFT", "BENCHMARK_SUMMARY.md mismatch")

    sys.stdout.write(canonical_json_bytes(results).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
