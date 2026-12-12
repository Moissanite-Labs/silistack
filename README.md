# AdamW weight decay and schedule certificates

Exact examples show how coupling an L2 penalty to Adam changes coordinate
shrinkage, why Adam can move toward the worse endpoint of a convex problem,
and when low-precision updates stop changing a weight.

## Run

```sh
make check
```

Use Python 3.10 or newer, Make and a C11 compiler with function target
attributes and address and undefined-behavior sanitizers. The reference
build uses `cc` on Linux. Python uses only the standard library.
The check sets `OMP_NUM_THREADS=1` and requires no network access.

Each Python run regenerates all four datasets in memory, checks their
[SHA-256 manifest](SHA256SUMS) and runs independent verifiers. The three
modes are `-I -B`, `-I -O -B` and `-I -B -W error`. Producers and
verifiers import no project code. They use integers and reduced rational
numbers. When a root is irrational, the checker uses squared bounds or a
symbolic positive radical.

| Dataset | Rows | What the verifier checks |
| --- | ---: | --- |
| [Core](data/core.jsonl) | 160 | Moments, shrinkage, fixed weights, schedule products and clipping |
| [Periodic losses](data/period.jsonl) | 36 | All-period drift bounds and 6,528 pairs of projected updates |
| [Precision](data/precision.jsonl) | 132 | 12 trajectories and 120 rounding probes |
| [Native batch](data/native.jsonl) | 37 | Scaled integer equations and rounding flags across three implementations |

## Results and scope

**Decoupled decay.** AdamW multiplies each weight by $1-\eta\lambda$
before adding the adaptive gradient step. At zero epsilon a positive
rescaling of the gradient history preserves that step wherever it is
defined. Coupled L2 changes both moments. For two constant gradient
histories in ratio $\alpha>1$, one rational family gives an actual
shrinkage ratio between $104\alpha/335$ and $\alpha$ after two steps.
A second family keeps the corrected second moment identical with and
without L2, isolating the inverse denominator. [Derivations](proofs/core.md)

**Bias correction and equilibria.** On a constant stream $c$, correction
recovers $c$ and $c^2$ at every positive time. For $c\ne0$ and $\lambda>0$
the AdamW fixed weight at zero epsilon is $-\mathrm{sign}(c)/\lambda$.
The coupled stationary weight is $-c/\lambda$. At its zero regularized
gradient the coupled calculation uses positive epsilon to avoid $0/0$.
The [quadratic cases](proofs/core.md#stationary-weights) specify the
gradient signs needed for the same argument.

**Periodic losses.** A period of slopes $C,-1,\ldots,-1$ on $[-1,1]$
has positive mean $\mu=(C-k+1)/k$. On the certified parameters, Adam's
attempted drift is strictly positive every period and AMSGrad's is strictly
negative. Projection can truncate motion. The iterates converge to $+1$
and $-1$ respectively, with limiting average regrets $2\mu$ and zero.
The [proof](proofs/period.md) covers the Reddi–Kale–Kumar three-step
construction, longer periods, raw and corrected moments, and two schedules.

**Schedules and clipping.** Scaling a warmup, stable and decay schedule
by $k>0$ scales its area by $k$. Dividing $\lambda$ by $k$ then preserves
every decay factor. Two schedules of equal area can have different
products. Global L2 clipping leaves vectors inside the closed ball
unchanged and preserves direction outside it. [Identities and examples](proofs/core.md#warmup-stable-phase-and-decay)

**Rounding.** All 49,152 direct BF16 and binary16 updates stall.
Each binary32 master update exactly matches the rational trajectory in
these runs. The [rounding proof](proofs/precision.md) uses the neighbor
in the update direction and distinguishes loss in subtraction from
underflow of the update itself.

## Native checks and fault injection

The [C11 engine](native/README.md) checks scalar results and every
available SIMD path against an independent integer oracle. Runtime
feature detection selects AVX2 and AVX-512F where available. Tests cover
lengths 0 through 1,024 and 2,154,174 BF16 cases per path. The integer
weight kernel takes an already preconditioned direction. The Python
certificates verify the adaptive denominator.

`make check` runs release and sanitized builds, tests altered records and
arithmetic faults, then benchmarks the kernels. The [fault driver](proofs/faults.py)
also runs 13 edited producers and feeds 10 damaged files to the native
loader. Those tests bypass the manifest and require specific rejections.

Use `make bench` for median CPU time per coordinate and speedups relative
to scalar execution. Timings depend on the machine. `make regen` rewrites
the datasets and manifest after independent verification. `make clean`
removes generated binaries.

[Apache License 2.0](LICENSE)
