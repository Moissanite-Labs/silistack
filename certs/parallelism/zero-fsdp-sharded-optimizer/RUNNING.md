# Reproducing the checks

From the repository root, run

```sh
OMP_NUM_THREADS=1 make check
```

The reference environment is Linux with Python 3.10 or later, its standard
library, GNU Make, a C11 compiler supporting the target attributes and
intrinsics used here, address and undefined behaviour sanitisers, and
`sha256sum`. No downloads, model weights or cluster are needed.

| Target | Work |
| --- | --- |
| `make verify` | Regenerate, independently verify and mutate the tables in each of the three modes |
| `make native` | Compile, compare every result word and test injected defects |
| `make sanitize` | Repeat the native checks with ASan and UBSan, stopping at the first violation |
| `make bench` | Verify the batch before measuring process CPU time |
| `make regen` | Replace the checked-in tables and manifest after verifying the new evidence |
| `make clean` | Remove the compiled executables and the joined input table |

## Evidence and fault injection

[The driver](verify.py) runs under `python3 -I -B`, `python3 -I -O -B` and
`python3 -I -B -W error`. Each generator runs in a fresh interpreter
with the same settings. The verifiers read the committed evidence and
share no arithmetic code with the generators. Only integer literals and
exact rational arithmetic enter the proofs. A source check rejects
removable assertions, inexact literals, direct floating-point conversions
and ordinary division in the generators and verifiers.

The driver compares the complete byte strings, the set of file names
and a newly constructed SHA-256 manifest. The native fixture is split
across [part one](data/native-0.txt) and [part two](data/native-1.txt)
in row order. Both parts are covered by the manifest.

The [Python fault tests](proofs/mutations.py) change every scalar value in
the three JSON files individually, plus one bit in each output column of
a timing tie. Those 907 changes go straight to the semantic verifiers.
Another 25 tests edit arithmetic or schedules in temporary copies of the
generators. A generation error, unchanged output or verifier crash fails
the test. Each verifier must explicitly reject the altered evidence.

The native tests first require an unmodified run to pass. They then
substitute one wrong expression per output and per available path. All
15 expressions must be detected on each path. A separate [input
suite](proofs/native_inputs.py) expects a specific diagnostic for each
of 15 malformed or incorrect files. Both the optimised and sanitised
builds run these same tests.

## Reading the native batch

Each row contains 27 space-separated decimal integers. The first 12 are
inputs. The other 15 are expected outputs. The [rational verifier](proofs/native_verify.py)
divides out the scale before checking each identity.

| Input | Domain and unit |
| --- | --- |
| $P,N,K$ | 1 to $2^{36}-1$ parameters, 1 to 65,536 ranks and 1 to 256 microbatches |
| $C,W$ | 1 to $2^{32}-1$ ns of computation per step and 1 to 4,096 bytes/ns |
| $B,L,F$ | 1 to 65,536 samples, 1 to 65,536 positions and 1 to $2^{32}-1$ operations/ns |
| $a,b,c,d$ | Four independent signed fixed-point contributions, each of magnitude at most $2^{60}$ |

The reduction always has four contributors. The topology in the same
row controls the memory and communication calculations.

Write $p=P(N-1)$. The output columns, in order, are

1. Four state sizes in bytes multiplied by $N$.
2. Four volumes in **elements** multiplied by $N$, namely $2p$, $3p$,
   $3Kp$ and $(2K+1)p$.
3. The numerator $NCW+4p$ and denominator $6p$ of the excess-traffic
   crossover, then the strict comparison of $6Kp$ with the numerator.
   A zero denominator means that the ring has one rank and never crosses.
4. The scale $3LW$ and the truth value of $3BLW\geq F$.
5. The left fold $((a+b)+c)+d$ and the paired sum $(a+c)+(b+d)$.

The [reader](native/engine.c) checks domain bounds before dispatch.
For example, $PN<2^{52}$, $6Kp<2^{63}$, $NCW+4p<2^{61}$ and
$3BLW<2^{46}$. Thus signed comparisons have the intended order.
All partial sums have magnitude at most $2^{62}$. Unsigned additions
produce the unique 64-bit residue of the exact signed result.

## Execution and timing

Automatic vectorisation is disabled with `-fno-tree-vectorize`. The
[explicit implementations](native/kernels.c) use one, four or eight
64-bit lanes. The two vector paths multiply a wide operand by a
32-bit factor using its low and high halves. This keeps the wider path
within AVX-512F. The last block has three live rows and zero-filled
unused lanes. The verifier compares only live rows. Runtime feature
checks report skipped paths on unsupported processors.

The [benchmark](native/bench.c) rotates the order of the available paths.
Each of seven trials per path evaluates 512 passes over 8,195 rows,
or 4,195,840 rows in total. The timed loop calls the kernel and consumes
a result per block. It excludes file reading, verification and fault
injection. The fourth sorted process CPU time is the median. Speedup is
the scalar median divided by the median for the path in question.
