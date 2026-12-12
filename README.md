# Exact gradients and binomial checkpointing

At 128 steps, one checkpoint costs 8,128 extra forward evaluations.
Eight checkpoints cut that to 329. The reverse gradients agree exactly
with a full tape in all 1,024 tested length and memory combinations.

This repository checks rational automatic differentiation, offline Revolve
schedules and a separate fixed-point C11 implementation. All inputs are
generated locally. The Python code uses only the standard library.

## Reproduce

Use Python 3.10 or later. The native suite also needs a C11 compiler,
Make and a Unix-like system with shared libraries. The full check uses
`sha256sum`, address sanitization and undefined-behavior sanitization.

```sh
python3 -I -B verify.py           # recompute and check the certificate file
python3 -I -B verify.py --trace 8 3
make test                         # native self-test and Python tests
make check                        # hashes, tests, three Python modes, sanitizers
make bench                        # throughput by available instruction set
make clean
```

The build sets `OMP_NUM_THREADS=1` and `WEIGHTS=0`. The kernels run on one
thread. The compiler flags are `-std=c11 -O3 -Wall -Wextra -Werror`.
`make parity` runs each Python file with `-I -B`, `-I -O -B` and
`-I -B -W error`, checks the exit codes and compares standard output.

## What is certified

[The corpus](data/certificates.jsonl) has 1,331 records. Each has a
unique `(kind, id)`. Rationals use reduced fraction strings. Integer
counts and fixed-point words are JSON integers.

| Records | Count | Check |
|---|---:|---|
| Adjoint duality | 80 | Five maps, 16 input and seed triples each, residual 0 |
| Micro-batches | 64 | Every contiguous partition of seven examples, sum and mean residuals 0 |
| Revolve | 1,024 | Lengths 1–128, slots 1–8, both costs optimal, full-tape gradients equal |
| Fixed point | 128 | One exact input and output vector per length |
| Finite differences | 32 | Two formats, 16 step sizes, two slopes and both absolute errors |
| Other counterexamples | 3 | Uniform checkpoints, stale activation, incorrect averaging |

`verify.py` recomputes the expected rows without reading any stored answers.
It compares bounded lines byte for byte, including field order and the final
newline. This rejects duplicate keys, alternate encodings, inserted or
reordered records and trailing bytes. To check another copy, use
`python3 -I -B verify.py --file copy.jsonl`. To regenerate the tracked file,
run `make data`. The file is a reproducible test corpus. The executable
checks and the [checkpointing proof](docs/optimality.md) explain the scope
of each claim.

## Exact differentiation

For a map from $\mathbb{Q}^n$ to $\mathbb{Q}^m$, the two derivative
products generally have different dimensions. [The AD engine](src/ad.py)
compares each product to an independently constructed Jacobian, then checks

$$
\langle v,J(x)u\rangle=\langle J(x)^\top v,u\rangle.
$$

The forward sweep uses dual numbers. The reverse sweep adds contributions
from every use of a node. A third calculation evaluates unreduced numerator
and denominator polynomials along each coordinate axis. Exact Newton
interpolation recovers their linear terms. This check targets small degrees,
since degrees can grow exponentially with graph depth. Division by zero at
the evaluation point is an error.

```python
from fractions import Fraction
from src import ad

graph = ad.families()["rational"]
x = (Fraction(2, 3), 3, -2)
certificate = ad.certify(graph, x, (1, 7, 5), (7, -3))
print(certificate["jvp"], certificate["vjp"], certificate["residual"])
```

Inputs occupy the first indices, followed by `const`, `add`, `mul` or `div`
nodes in dependency order. The examples cover polynomial and bilinear maps,
residuals, rational normalization and an eight-step recurrence.

`ad.batch_gradient` ties the leading parameter inputs of a scalar loss
across examples and seeds one pullback for each reduction. `ad.accumulate`
accepts disjoint groups in any order. With fixed parameters and independent
examples, addition over the groups gives the same gradient sum. For the
mean, group $G$ contributes its mean times $|G|/B$. This requires the loss
of each sample to stay unchanged when the batch is split.

## Checkpoint cost

A slot holds one boundary state. The initial state uses a slot. The working
state, adjoints and one transient step tape are separate. Each reverse step
requires a fresh forward evaluation. Subtracting one mandatory evaluation
per step gives the extra work. For equal-cost steps and known length,
let $t$ be the least nonnegative integer with $L\le\beta(s,t)$. Then

$$
\beta(s,t)=\binom{s+t}{s},\qquad R^*(L,s)=tL-\binom{s+t}{s+1}.
$$

| Slots at length 128 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Maximum extras on one step | 127 | 15 | 8 | 6 | 5 | 4 | 4 | 3 |
| Total extra evaluations | 8,128 | 1,240 | 694 | 516 | 430 | 392 | 347 | 329 |

[The planner](src/revolve.py) emits save, advance, turn, restore and drop
actions. The interpreter counts visits and live slots while differentiating
$x_{i+1}=a_i(x_i^2-p)$ at $x_0=2$, $p=7$, with signs $+,-,+$ repeated.
It checks both input and shared-parameter gradients. Independent dynamic
programs try every split for both cost measures. A shortest-path search
also checks small instances with arbitrary checkpoint sets.

## Four ways to get the wrong result or cost

* **Cancellation.** For $f(x)=16+(x+x^2)$ at $x=1/16$, exact AD gives
  $9/8$. Both forward and central slopes become zero at $h=10^{-8}$
  in binary32 and $h=10^{-15}$ in binary64. The three inputs remain
  distinct, yet all three function values round to $4113/256$. The
  absolute error is $9/8$. [The sweep](src/differences.py) rounds each
  operation to nearest with ties to even for $h=10^{-1}$ through
  $10^{-16}$. It covers zero and normal values in this experiment.
* **Uniform spacing.** Saving all eight block starts on a 64-step chain
  costs 150 extra evaluations even with optimal replay inside each block.
  Binomial placement costs 137 with the same peak of eight.
* **Stale activation.** For $(x^2)^2$ at $x=2$, replacing the saved 4 by
  5 changes the reverse pairing from 32 to 40 with unit seeds.
* **Unequal groups.** For half-squared affine loss on the seven examples,
  the gradient sum is $(56/3,-49/2)$. The mean is $(8/3,-7/2)$.
  Averaging means of groups of sizes 1 and 6 gives $(1057/72,-77/12)$.

## Native fixed-point replay

The [C interface](csrc/replay.h) accepts six rows of signed 64-bit words
for $(x,y,u_x,u_y,v_x,v_y)$, scaled by $2^{16}$. It returns the final state,
JVP and VJP in the same layout. Each lane follows

$$
x' = x + a_i y^2 + ((i\bmod 5)-2)/65536,\qquad
y'=((i\bmod 7)-3)/256-y,
$$

where $i$ starts at zero and $a_i$ repeats $+1,-1,+1$. Length is 1–128,
batch size is 1–4,096 and slots are 1–8. Zero slots selects the full-tape
baseline. Input word magnitudes must be at most $2^{24}$ and the words for
$y,u_y,v_x$ must be divisible by 256. The kernel rejects inputs outside
this domain.

The three aligned fields use eight fractional bits internally. The largest
possible magnitude of the stored $y$ is bounded by $65536+3\cdot128=65920$.
Doubled factors fit signed 32-bit lanes. Widening multiplication gives exact
products, and all accumulators stay below $2^{41}$ in magnitude. No rounding
or saturation is needed.

The C implementation chooses splits by dynamic programming. The independent
[Python oracle](src/fixed.py) composes the chain into a quadratic in the
initial $y$ and differentiates its coefficients. The integration tests
compare every output byte against that oracle, including vector tails,
boundary inputs and automatic dispatch. The native self-test compared 3,456
cases across all three paths with zero differing bits. Machines without a
given instruction set skip that path.

| Mode | Scalar | AVX2 | AVX-512F |
|---|---:|---:|---:|
| Full tape | 349.22 | 708.69 (2.03×) | 839.84 (2.40×) |
| Four checkpoints | 164.86 | 527.00 (3.20×) | 466.06 (2.83×) |

Rates are millions of original lane-steps per second on one x86-64 host,
length 128 and batch size 1,024. Each entry is the median of seven process
CPU-time samples. Timing includes allocation, planning, JVP, replay and
VJP. Speedups use the scalar implementation of the same mode and vary with
hardware and compiler.

## Adversarial checks and integrity

The 34 Python tests include 136 distinct arithmetic operator mutations of
the source. All 136 changed a probe result or triggered an arithmetic
failure. Six corruptions of each record gave 7,986 rejections, plus nine
malformed streams. These counts describe the tested faults.

[SHA256SUMS](SHA256SUMS) covers every tracked file except itself.
Run `make manifest` after staging any intended source or data changes.
Distributed under [Apache-2.0](LICENSE).
