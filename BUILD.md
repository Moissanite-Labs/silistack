# Reproducing the results

The full run needs an x86-64 Linux system with AVX2 and AVX-512F enabled,
a C11 compiler with the corresponding intrinsics, address and undefined
behaviour sanitiser runtimes, GNU Make, `sha256sum` and Python 3.10 or
later with its standard library. The supplied flags work with GCC. There
are no downloads, calibration files or package installation steps.

From the repository root, run

```sh
OMP_NUM_THREADS=1 make check
```

The processor check runs before any vector kernel is called. If either
instruction set is missing, full verification fails explicitly. For the
mathematical checks alone, run `make certificates-check` on any architecture.

## Certificates

For each of the three modes `-I -B`, `-I -O -B` and `-I -B -W error`,
[the generator](proofs/generate.py) reconstructs the three JSON files
and `SHA256SUMS` in memory and compares every byte with the stored files.
[The verifier](proofs/verify.py) runs independently in each mode. It
checks normal equations, median endpoints, objective values, dual
subgradients, descent identities and binary16 rounding intervals. Checks
remain active under optimisation. A separate checksum pass reads the files
from disc. Only `make regenerate` rewrites the canonical artefacts.

The JSON leaves are integers or strings of the form `"a/b"` in lowest
terms with positive denominator greater than one. Decimal numbers, duplicate
keys, missing cases and non-canonical fractions fail verification.
[Boundary tests](tests/boundaries.py) cover every non-negative finite
binary16 value and adjacent midpoint, plus 6,384 inlier and replacement
multisets of up to nine entries. The general arguments are in
[the proofs](THEORY.md).

## Integer interface

Each [group](native/hqq.h) contains 64 codes in 32 bytes. Bits 0–3
hold the even index, bits 4–7 the odd index. Choose a common denominator
$D>0$ and store integers $S,B,W_i,T$ for $s=S/D$, $z=B/S$,
$w_i=W_i/D$ and $\lambda=T/D$. The activations $x_i$ are integers.
The caller supplies disjoint input and output storage and respects these
bounds.

| Field | Inclusive range |
| --- | --- |
| `scale` ($S$) | 1 to 4,096 |
| `bias` ($B$) | −65,536 to 65,536 |
| `x` | −127 to 127 |
| `weight` ($W_i$) | $-2^{20}$ to $2^{20}$ |
| `threshold` ($T$) | 0 to $2^{20}$ |

Zero threshold tests the limiting identity map. A finite positive penalty
uses $T>0$. Write $A_i=S q_i-B$. The dot kernel returns $\sum_i x_i A_i$,
which must be divided by $D$. The step kernel writes

$$
R_i=W_i-A_i,\qquad C_i=\min(T,\max(-T,R_i)),\qquad E_i=R_i-C_i.
$$

Divide both output arrays $R,E$ by $D$ to recover the residual and the
auxiliary update. The return value is $64B-\sum_i C_i$. Dividing by
$64S$ gives the next zero-point exactly. This preserves fractions even
when the next bias cannot be represented with the original denominator.

The bound $|A_i|\le126976$ limits every partial dot sum to
$64\cdot127\cdot126976<2^{31}$. Moreover $|E_i|\le |R_i|\le1175552$
and the update numerator has magnitude at most $64(65536+2^{20})$.
All intermediate sums therefore fit in signed 32 bits. The vector
paths interleave each packed byte with a shifted copy and mask the low
four bits after widening. The AVX-512F implementation uses baseline
128-bit byte operations and needs no AVX-512 byte extensions.

## What the build runs

* `make native-check` compiles separate scalar (`-fno-tree-vectorize`),
  AVX2 and AVX-512F translation units with strict C11 diagnostics. It
  runs both the optimised executable and a second build with ASan and
  UBSan. The [reference](native/verify.c) uses unpacked codes and 64-bit
  arithmetic. Four extremal groups, 256 groups covering every packed byte
  at threshold boundaries and 16,124 seeded groups each produce 130
  signed 32-bit outputs per path. The runner counts differing bits by
  XOR and population count.
* `make crosscheck` also calls all three implementations through a shared
  library. An [independent rational calculation](tests/crosscheck.py)
  checks all outputs on 128 groups, including fractional zero-points.
* `make mutations` first checks unchanged sources. It then edits one
  expression at a time in temporary copies. Each altered generator must
  finish successfully and its output must fail semantic verification.
  Each altered kernel must compile, link and report a numerical mismatch.
  [The suite](tests/mutations.py) gives no credit for build failures or
  crashes. Its score refers only to the listed 16 Python and 12 C changes.
* `make benchmark` measures process CPU time for each operation on each
  path. Each of seven trials processes a batch of 1,024 seeded groups
  512 times. The order rotates, outputs contribute to checked sums and
  the fourth sorted duration is the median. The displayed ratio divides
  the scalar median by the corresponding median for that operation.
  Absolute times and speed-ups depend on the processor and build.
* `make clean` removes the build directory. The verification targets leave
  all tracked files untouched.
