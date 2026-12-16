# Welch coherence and sparse autoencoder recovery

An equal-norm dictionary with $M>d$ atoms has squared coherence at least
$(M-d)/(d(M-1))$. Tightness minimises the **average** squared correlation.
Attaining the same bound for the **maximum** also requires equiangularity.

These certificates measure what that constraint permits in a sparse
autoencoder (SAE) with linear decoder $W$, noiseless activation $x=Wz$ and tied
encoder scores $W^\top x$. A signed tetrahedron already gives two disjoint
nonnegative two-feature codes with exactly the same activation. Every score
is 2. No threshold separates either support.

## Reproduce

On Linux, use Python 3.10+ with its standard library, `make`, `sha256sum`,
`cmp` and a C11 compiler with target attributes, address and undefined
behaviour sanitizers. The x86 build detects AVX2 and AVX-512F at runtime.
The scalar path runs on every build.

```sh
make check
```

The check sets `OMP_NUM_THREADS=1`, verifies [SHA256SUMS](SHA256SUMS),
regenerates both JSONL files in `build/` and compares them byte for byte.
It runs the exact verifier and native cross-check with `-I -B`, `-I -O -B`
and `-I -B -W error`, then runs the sanitized engine, source mutations and
benchmark. No downloads or package installation occur during verification.

| Check | Coverage |
| --- | --- |
| [Frame data](data/frames.jsonl) | 13 rational arrays, 1 algebraic conference certificate, 5 rational-coordinate obstructions, 5 projector dependencies |
| [Recovery data](data/recovery.jsonl) | 9 OMP and basis pursuit certificates, including 6 threshold recoveries, plus 2 collisions, 3 threshold failures, 2 shrinkage examples and 2 binary32 flips |
| Restricted Grams | 5,288 support checks over the 9 recovery records |
| Native arithmetic | 40 fixtures cross-checked with Python integers, plus 12,160 dictionaries across all 1,520 supported shapes |
| Fault detection | 616 Python record corruptions, 75 invalid native inputs, 440 output bit flips per path, 11 Python and up to 5 C source mutations |

## What the certificates establish

* **Welch equality.** The verifier computes the exact frame-operator defect
  and the gap between peak and average squared coherence. The data exercise
  all four combinations of tightness and equiangularity.
* **Rational coordinates.** Regular simplices in 3, 7 and 15 rows, the
  $6\times16$ Steiner frame, its $10\times16$ complement and a
  $25\times50$ conference frame attain equality with rational entries.
  The 2-, 4- and 5-dimensional simplices and the 5-dimensional grid use
  rational subspace coordinates. The 3-dimensional Paley example uses a
  symbolic Gram over $\mathbb Q(\sqrt 5)$.
* **Recovery.** With coherence $\mu$, $(2k-1)\mu<1$ suffices for orthogonal
  matching pursuit (OMP) and unique minimum-$\ell_1$ recovery. For a
  nonnegative code, $(2k-1)\mu z_{\max}<z_{\min}$ gives a separating
  JumpReLU threshold. The weaker factor $k-1$ only guarantees positive
  active scores. In one example OMP succeeds but an inactive atom scores
  6 against the weaker active score of 2. Given the correct support,
  an exact least-squares refit recovers amplitudes.
* **Bias and drift.** Two strict KKT witnesses quantify shrinkage on
  orthogonal active atoms. Two binary32 dot products cross the threshold
  despite exactly representable inputs. The reduction order matters.

See [Proofs and constructions](PROOFS.md) for the algebra, coordinate
obstructions, Gerzon ceiling and the conditions behind each example.
The results concern noiseless dictionaries and specified codes. They make
no statistical claim about trained features.

## Inspect or extend

`generate.py` writes each rational as a reduced string, with integer counts
and zero-based indices. Matrices are row lists, and atoms are columns.
[frames.py](frames.py) and [recovery.py](recovery.py) each expose
`verify(row)`, which raises `ValueError` on failure. Neither imports the
generator. The generator uses orthogonalisation for OMP and the dual,
while the verifier solves principal Gram systems independently.

```sh
python3 -I -B verify.py          # exact records and corruption tests
make regenerate                 # rewrite data and its checksum manifest
make sanitize                   # ASan and UBSan
make bench                      # optimized self-test and timings
./build/verify --dump           # 40 native input/output records as JSONL
```

The [native engine](native/engine.c) packs eight dictionaries per call.
`make bench` times the Gram and encoder workloads separately on
$16\times32$ dictionaries. It reports medians over seven trials after
warm-up, rotating path order and checking results outside the timed region.
Speedups use the scalar median with compiler auto-vectorisation disabled.
Numbers depend on the processor, compiler and load.

[Apache License 2.0](LICENSE)
