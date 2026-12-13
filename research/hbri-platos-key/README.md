# `hbri-platos-key`

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)

**Read-Observability Intertwiners, Bottleneck Holonomy, and Zero-Spillover Sparse Memory Buses for Frozen Language Models**

**Ahraz Arifuddin** · Independent Research / Foundation-0

---

Linear cross-model alignment — popularised by *Plato's Key* and extended to transmodal localisation by *ROSETTA* — works between balanced frozen models not because independent networks share an isotropic Euclidean coordinate system, but because downstream associative circuits read only a low-rank, anisotropically scaled, causally observable slice of the residual stream. Once models diverge in spectral conditioning, carry shared high-variance nuisance inside the recipient's readout kernel, or route across narrower hubs, unweighted Procrustes, variance-ranked PCA, classical CCA, unsupervised iterative Procrustes (`VecMap`), and neighbourhood-overlap depth selectors (`mKNN`) break for exact algebraic reasons.

This repository packages the technical paper ([`PAPER.md`](./PAPER.md) and [`paper/main.tex`](./paper/main.tex)), a standalone Pure-`Init` Lean `4.36.0` formal kernel ([`lean/HBRIIntertwiner.lean`](./lean/HBRIIntertwiner.lean), **`353/353` zero-axiom `[]` theorems**: `132` domain theorems across `HBRI`/`CSR`/holonomy + `221` constructive `HBRICore` lemmas, zero Mathlib, zero external packages), and a zero-float pure-stdlib Python exact-$\mathbb{Q}$ benchmark suite ([`python/verify_hbri_exact_q.py`](./python/verify_hbri_exact_q.py), `25/25` fail-closed negative controls [`22` malformed-input/guard + `3` internal detector tamper checks], `10/10` unit tests).

---

## Core Results & Honest Novelty Separation

| Tier | Claim / Result | Primary Artefact | Status & Explicit Boundaries |
| :--- | :--- | :--- | :--- |
| **Tier 0** *(Prior Art)* | Orthogonal Procrustes $s_{\text{PK}} R$, Cauchy–Schwarz shrinkage $s_{\text{LS}} = \rho s_{\text{PK}}$, von Neumann ceiling $\cos^2(\sigma_X,\sigma_Y)$, whitened/ZCA Procrustes / CCA / regularised CCA / reduced-rank regression / `VecMap` polar factor, Kalman–Moore realization framing, linear-probe XOR bounds (`<= 1/2` on $\mathbb{Q}^2$, `<= 3/4` on $\mathbb{Q}^3$; Minsky & Papert, 1969) | [`PAPER.md`](./PAPER.md) §2, §6 | Classical / contemporary prior art; zero novelty claimed over prior operators. |
| **Tier 1** *(Live 3-Arch Diagnostic)* | Across `Qwen2.5-1.5B` ($\kappa_{64} = 9.51 \times 10^5$, `92.02%` Top-1 share) $\leftrightarrow$ `Gemma-4-E2B` ($\kappa_{64} = 83.0$) $\leftrightarrow$ `Inkling-2-Mini` ($\kappa_{64} = 137.9$), whitened Procrustes closes `69.8%–99.4%` (`mean 90.2%` from unrounded per-pair closures) of the Ridge NMSE gap and cuts live full-prefix causal grafting KL by **`+17.8%..+78.8%`** (all `6/6` Holm $p = 0.0030$; best Top-1 `90.6%–100.0%` into `Gemma-4-E2B` / `Inkling-2-Mini` and `28.1%–32.3%` into `Qwen2.5-1.5B`) | [`PAPER.md`](./PAPER.md) §2.2, [`paper/main.tex`](./paper/main.tex) | **Honest negative results:** failed held-out transfer criteria 1 (`4/6` `Qwen` pairs fail `LayerPermW` null: `0.9014–0.9037` null recovery with CI straddling `0` on `Qwen`-recipient pairs, and wide HAC SE on `Qwen`-donor pairs; `Gemma4 <-> Inkling` `< 80%` closure) and 3 (`0` bridge-free `mKNN`/`CKA`/pullback/Fisher metrics clear causal depth prediction). |
| **Tier 1** *(Read-Observability `HBRI`)* | Exact equivalence $T_{\text{HBRI}} = T_{\text{CCA}}$ under full read support (`0` vs `4` for variance-PCA truncation on $\Omega = I_4, r = 2$) contrasted with **`120/120` vs `<= 2/120`** separation (`mKNN` `2/120`, `PCA-3` `0/120`, `CCA-3` `0/120`, misspecified-$\Omega$ `0/120`) under read-null nuisance ($\rho_{\text{nuis}} > \rho_{\text{fact}}$); resolves `ROSETTA` Thm. 1 $\mathrm{SO}(K-r)$ null gauge freedom & Thm. 2 $\|\boldsymbol{z}_\perp\|$ wall | [`lean/HBRIIntertwiner.lean`](./lean/HBRIIntertwiner.lean) (`59` thms), [`python/verify_hbri_exact_q.py`](./python/verify_hbri_exact_q.py) (`T1`–`T3`) | Operator laws certified in Lean `4.36.0` (`[]`) for an abstract read Gramian $\Omega_B$ via `IsReadProjectorOf`; MLP-Jacobian estimation (`estimate_read_gramian_from_mlp_q`) and `120`-swap separation verified in exact $\mathbb{Q}$; requires white-box readout Jacobian access (`misspecified Omega -> 0`). |
| **Tier 1** *(Bottleneck Holonomy)* | Constructive fraction-free Gaussian elimination (`findIntKernel`/`findRatKernel`) proves universal kernel obstruction $\|(T_{B\leftarrow H} T_{H\leftarrow B} - I)v\|_2^2 = \|v\|_2^2 > 0$ for **all** $d_{\text{hub}} < d_{\text{true}}$, plus `6->4->6` dichotomy (`8/145`, `3984/145`, defect `1`, error `54`) and 3-plane Grassmannian closed-cycle holonomy **`8/325 > 0`** (projector loop `1,081,517/3,570,125`) | [`lean/HBRIIntertwiner.lean`](./lean/HBRIIntertwiner.lean) (`30` thms), [`python/verify_hbri_exact_q.py`](./python/verify_hbri_exact_q.py) (`T4`) | Certified in Lean `4.36.0` (`[]`) and exact $\mathbb{Q}$; complements `ROSETTA` trajectory curvature $\boldsymbol{\Omega}(t)$. |
| **Tier 1** *(CSR Zero-Spillover)* | Parametric copy-on-write CSR 1-hop & 2-hop zero-spillover and Gustavson SpMM soundness vs inevitable dense rank-1/ridge MLP spillover: **`0/21`** CSR vs **`19/21`** linear / **`21/21`** quadratic gated-MLP spillover on matched $V_{24}$ (and in causal `T3`, `0/21` CSR-routed unedited entities + `0/5` 2-hop researchers vs `16/21` dense $k=3$ flips on $V_{24}$ `3..23`); explains `Ladybug` locality, `By Their Own Making` shared-entity LoRA overlap, and `RSInfer` `r1`/`r4` state-unit serving compatibility | [`lean/HBRIIntertwiner.lean`](./lean/HBRIIntertwiner.lean) (`43` thms), [`python/verify_hbri_exact_q.py`](./python/verify_hbri_exact_q.py) (`T3`) | Certified in Lean `4.36.0` (`[]`) and exact $\mathbb{Q}$; zero-collateral holds strictly for facts externalised in CSR. |
| **Tier 2** *(Conditional Hypothesis)* | **Zero-Donor CSR $\to$ `HBRI` $\to$ 1-Slot Neutral Placeholder Memory Bus** atop frozen weights and CUDA decode graphs | [`PAPER.md`](./PAPER.md) §6 | **Untested at production LLM scale.** Pre-registered kill thresholds: `+5 pp` over `PCA-32`/`CCA-32`/`VecMap-32`, `+10 pp` over unwhitened CSR Procrustes on Zipf tail, `+20 pp` over implicit 2-hop recall. |

---

## Repository Layout

```text
hbri-platos-key/
├── LICENSE                         # Apache-2.0
├── README.md                       # Overview, scope ledger & reproduction guide
├── PAPER.md                        # Full readable technical paper (Markdown)
├── SHA256SUMS                      # Sorted SHA-256 checksums for all other tracked files (17 entries)
├── paper/
│   ├── main.tex                    # Publication-ready LaTeX manuscript
│   └── references.bib              # Complete BibTeX bibliography
├── lean/                           # Standalone Pure-Init Lean 4.36.0 package (0 external deps)
│   ├── lean-toolchain              # leanprover/lean4:v4.36.0
│   ├── lakefile.toml               # Zero external Lake packages
│   ├── lake-manifest.json          # "packages": []
│   ├── HBRIIntertwiner.lean        # 353/353 literal []-axiom theorems (132 domain [59 + 43 + 30] + 221 HBRICore)
│   ├── VerifyAxioms.lean           # 1-to-1 ordered #print axioms manifest (353/353)
│   └── check_axioms_strict.py      # Fail-closed coverage, []-axiom & leanchecker verifier
└── python/                         # Pure Python 3 stdlib exact-Q benchmark suite (0 floats)
    ├── benchmark_spec.json         # 12 anchors, 51 exact-Q thresholds, 25 negative controls (22 input/guard + 3 tamper)
    ├── verify_hbri_exact_q.py      # Exact-Q verifier (T1..T5 + 25 fail-closed controls + AST check)
    ├── test_hbri_exact_q.py        # 10 isolated unit tests (0 bare asserts)
    ├── benchmark_results.json      # Canonical verified exact-Q output JSON
    └── BENCHMARK_SUMMARY.md        # Rendered verification summary
```

---

## Reproducing All Proofs & Benchmarks (`< 2 min`, CPU-Only)

### 1. Lean `4.36.0` Formal Proofs (`353/353 []` Axioms + `leanchecker --fresh`)

Run the fail-closed verifier (executes an isolated `lake build` in a temporary directory, checks 1-to-1 `#print axioms` output for literal `[]`, and runs `lake env leanchecker --fresh` on both modules without leaving `.lake/` behind):

```bash
python3 -I -B lean/check_axioms_strict.py lean
```

Or build and check directly with Lake:

```bash
cd lean
lake build
lake env lean VerifyAxioms.lean
lake env leanchecker --fresh HBRIIntertwiner
lake env leanchecker --fresh VerifyAxioms
```

Expected outcome: `0` warnings, `353/353` lines printing `does not depend on any axioms`, and `leanchecker --fresh` exiting `0` on both `HBRIIntertwiner` and `VerifyAxioms`.

### 2. Exact-$\mathbb{Q}$ Python Benchmark Suite & Unit Tests (`3x` Isolated Modes)

```bash
python3 -I -B python/verify_hbri_exact_q.py --check > /dev/null
python3 -I -O -B python/verify_hbri_exact_q.py --check > /dev/null
python3 -I -B -W error python/verify_hbri_exact_q.py --check > /dev/null

python3 -I -B python/test_hbri_exact_q.py -v
python3 -I -O -B python/test_hbri_exact_q.py -v
python3 -I -B -W error python/test_hbri_exact_q.py -v
```

All three isolated execution modes must exit `0`, pass all `8/8` benchmark gates, reject all `25/25` fail-closed negative controls (`22` malformed-input/guard + `3` internal detector tamper checks), pass `10/10` unit tests, and emit bit-identical canonical JSON digests matching `python/benchmark_results.json`.

### 3. Checksum Integrity

```bash
sha256sum -c SHA256SUMS
```

### 4. Building the LaTeX Paper (Optional, requires a TeX toolchain such as `pdflatex` + `bibtex` or `tectonic`)

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Citation

```bibtex
@misc{arifuddin2026hbri,
  author       = {Ahraz Arifuddin},
  title        = {Read-Observability Intertwiners, Bottleneck Holonomy, and Zero-Spillover Sparse Memory Buses for Frozen Language Models},
  year         = {2026},
  month        = dec,
  howpublished = {Technical Paper and Lean 4.36.0 Formalisation},
  url          = {https://github.com/Foundation-0/hbri-platos-key}
}
```
