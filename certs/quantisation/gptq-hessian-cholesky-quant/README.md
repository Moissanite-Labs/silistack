# Exact GPTQ and OBQ certificates

This repository checks when Hessian compensation is optimal, when a single
factorization replaces repeated inverse updates, and how the column order
changes the final integer vector. All inputs are synthetic. The reference
grid is the integers with ties rounded to even.

## Run

```sh
make check
```

Use Python 3.10+ with its standard library, Make, a C11 compiler with target
attributes and sanitizer support, IEEE binary32, a POSIX clock, `sha256sum`
and `cmp`.
The default build uses `cc`. The checks run on one thread. On x86 the
executable checks CPU and OS support before using AVX2 or AVX-512F. Other
hosts run the scalar path.

- `make python-check` validates [SHA256SUMS](SHA256SUMS), regenerates both
  datasets in `build/`, compares every byte and verifies every record under
  `-I -B`, `-I -O -B` and `-I -B -W error`.
- `make sanitize` runs the C checks with address and undefined-behavior
  sanitizers. `make native-check` runs the optimized checks. `make bench`
  also reports timings relative to scalar. See the [native design](native/README.md).
- `make check` runs the Python suite, sanitizers and checked benchmark.
  `make regen` deliberately replaces the tracked data and manifest.
  `make clean` removes build products.

## What is certified

For a positive definite Hessian $H$, let $G=H^{-1}$. Rounding coordinate
$q$ with residual $\delta=w_q-\hat w_q$ has a unique minimum-cost
continuous compensation

$$
\Delta^*=-\delta\, G_{:,q}/G_{qq},\qquad
\tfrac12 (\Delta^*)^\top H\Delta^*=\delta^2/(2G_{qq}).
$$

The gain over changing just that coordinate is strictly positive exactly
when $\delta\ne0$ and $H$ couples it to at least one other coordinate.
Successive eliminations read the rows of $G=U^\top D U$ in order. Unit
upper $U$ and positive diagonal $D$ are rational. Delaying each block's
suffix update preserves all rounding decisions and every block boundary.
[Derivations and scope](PROOFS.md) give the argument and the exact error sum.

[The main dataset](data/systems.jsonl) covers dimensions 1 through 12,
with one dense, low-sample, diagonal and ill-conditioned system per dimension.
Each has three rows of initial weights. [The generator](generate.py) uses
rational Gauss–Jordan inversion. [The verifier](verify.py) shares no
implementation with it. It uses integer fraction-free elimination, checks
the defining equations and compares complete state sequences.

| Exact check | Coverage |
| --- | ---: |
| Single-column KKT systems and independently inverted deletions | 312 |
| Strict improvements / equal costs | 195 / 117 |
| Sequential row steps / final quadratic identities | 936 / 144 |
| Batched block runs, including partial last blocks | 312 |
| Runs with block width dividing the dimension | 140 |

The verifier mutates every scalar field of a small dense record, checks
malformed inputs, and corrupts both the panel and deferred updates.
[Obstruction checks](verify_obstructions.py) and the native kernels also
test rejection of corrupted results.

## Reading a certificate

Each line of `systems.jsonl` stores `x`, `ridge`, `w`, the Hessian `h`,
its `inverse` and the factors `u` and `d`. Rational values are reduced
strings such as `"-1/4"` or `"2"`. Dimensions and indices are integers.
`singles[q]` pins coordinate `q` of the original first row and includes
the reduced inverse. `states[k]` contains all three rows after `k` steps
in natural order. `losses` stores the final half squared errors.

| Family | Samples at dimension $n$ | Ridge |
| --- | ---: | ---: |
| Dense | $n+1$ | $3/8$ |
| Thin | $\max(1,\lfloor n/2\rfloor)$ | $1/16$ |
| Diagonal | $n$ | $1/2$ |
| Stiff | $n$ | $2^{-24}$ |

The stiff design uses an all-halves matrix plus $2^{-14}I$ with alternating
row signs. For $n>1$, the smallest Hessian eigenvalue is exactly
$2^{-27}+2^{-24}$.

## A local optimum can miss the nearest lattice point

For the same damped three-column system, these are the full squared errors
$(w-z)^\top H(w-z)$, without the factor of one half.

| Rule | Column order | Final integer row | Error |
| --- | --- | --- | ---: |
| Left to right | 0, 1, 2 | (1, 1, 0) | 441/100 |
| Descending Hessian diagonal | 1, 2, 0 | (2, 1, 1) | 301/100 |
| Minimum incremental OBQ loss | 0, 2, 1 | (1, 1, 1) | 501/100 |
| Exhaustive lattice minimum | — | (0, 0, 1) | 281/100 |

[The witnesses](data/obstructions.jsonl) include all six permutations,
two singular Gram matrices, an indefinite quadratic and a positive definite
matrix whose second binary32 Cholesky pivot rounds to $-1/128$.
The [proofs](PROOFS.md) explain the finite search bound and the rounding
sequence.

Licensed under [Apache-2.0](LICENSE).
