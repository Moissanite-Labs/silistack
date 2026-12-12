# Exact certificates for gated MLPs

A bias-free gated MLP of hidden width $8d/3$ matches the projection budget
of a dense MLP of hidden width $4d$. The up and down projections admit
an exact change of scale. For SwiGLU, halving an up column and doubling
its down row can prevent a binary16 overflow while preserving the real
function. Scaling the SiLU gate itself changes the function in general.

## Verify

```sh
make check
```

Use Python 3.10 or newer with its standard library, Make, `cmp` and a C11
compiler with address and undefined-behaviour sanitisers on Linux.
The engine selects scalar, AVX2 or AVX-512F code at runtime. Per-function
target attributes keep the baseline binary portable across x86 CPUs.
Every available path runs against an independent reference. Benchmarks
use one thread.

`make check` reproduces the four datasets and [SHA256SUMS](SHA256SUMS)
in memory, verifies the records and injects faults. It compares the output
of `python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error` byte for
byte. It also runs the native tests with and without sanitisation and
prints median timings and speedups for each supported path.

| Dataset | Records | Independent checks |
|---|---:|---|
| [Widths](data/width.jsonl) | 72 | Exact budgets, projection FLOPs and three rounding policies |
| [Networks](data/network.jsonl) | 24 | Diagonals, permutations, gradients, JVPs and smooth gate obstructions |
| [Activations](data/activation.jsonl) | 76 | Slopes, batch gradients, optimiser state and polynomial bounds |
| [Precision](data/precision.jsonl) | 18 | FP16 and BF16 range, invalid sums and INT8 error |

The generators and verifiers share no implementation code. Each JSON line
is a complete record. Rational values use reduced strings. Integers also
encode dimensions, discrete choices and integer matrices. The verifiers
check the records directly, including mutations that bypass the digest
check. The proofs establish which identities hold for every input.

Use `python3 -I -B verify.py` for the standalone certificates and
`make bench` for timings. `make regenerate` intentionally rewrites the
datasets and manifest. `make clean` removes build products.

## Parameter and FLOP parity

Let $d>0$ denote the input and output dimension, $n$ the dense hidden
width and $h$ the gated width. The dense matrices have shapes $d\times n$
and $n\times d$, giving $2dn$ weights. The gate, up and down projections
have $3dh$ weights. Cancelling $d$ gives

$$
3dh=2dn\quad\Longleftrightarrow\quad h=2n/3.
$$

For $n=4d$, the exact width is $8d/3$. Counting a multiply-accumulate
as two FLOPs gives $4dn=6dh$ per token at parity. This counts the
matrix products only. Biases, activation evaluation and the elementwise
gate product have separate costs.

For alignment $a$, exact parity is attainable iff $3a$ divides $2n$.
Otherwise adjacent multiples of $a$ bracket the ideal width. The nearest
policy rounds ties up. For a realised width $h'$ the signed parameter
error is $\Delta=3dh'-2dn$, and the projection FLOP error is $2\Delta$.
The verifier checks these errors against the interval for each policy.

| $d$ | Ideal width | Nearest multiple of 64 | 128 | 256 |
|---:|---:|---:|---:|---:|
| 768 | 2048 | 2048 | 2048 | 2048 |
| 4096 | 32768/3 | 10944 | 10880 | 11008 |
| 8192 | 65536/3 | 21824 | 21888 | 21760 |

The dataset covers 21 dimensions at $n=4d$ and three additional dense
widths that exercise midpoint ties. At $d=4096$, rounding to 11008 adds
$1/128$ of the original parameter budget.

## Results and scope

- [Network identities](NETWORK.md) prove that positive gate and up
  diagonals cancel against the down matrix for Bilinear and ReGLU.
  Up-only scaling and hidden permutations also work for SwiGLU and GEGLU.
  Formal activation coefficients preserve exactness for the smooth gates.
  Within a fixed ReLU sign region, coordinate interpolation reconstructs
  the Jacobian exactly.
- [Dead units and negative lobes](ACTIVATIONS.md) give a fixed-batch
  trap, a counterexample with retained Adam state and strict SiLU and
  GELU slope bounds on the same examples. HardSwish attains $-3/8$ at
  $-3/2$. The specified rational sigmoid proxy has an unattained infimum
  of $-1/2$. A second rational proxy attains its minimum.
- [Precision and balancing](PRECISION.md) show why $260^2=67600$
  overflows FP16 and stays finite in BF16. Opposite infinite terms in
  the down projection produce NaN. The rescaled FP16 witness returns
  16896. Six INT8 examples reduce up-projection squared error by more than
  a factor of 256 or eliminate it.
- [Native verification](native/README.md) covers bounded signed 64-bit
  Bilinear, ReGLU and HardSwish gates, including down projection and
  denominator clearing. A separate rational calculation checks the
  dispatched kernel on three batches. Timings depend on the host.

Licensed under [Apache-2.0](LICENSE).
