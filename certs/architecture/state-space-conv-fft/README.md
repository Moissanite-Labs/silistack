# State-space convolution and prefix certificates

This repository checks when state updates, convolution and prefix trees agree exactly.
It also supplies counterexamples for circular convolution and floating-point reassociation.
All inputs are synthetic. The systems have scalar input and output.

```sh
make check
make bench
```

Use Python 3.10+ with the standard library, Make and a Linux C11 compiler with
target attributes, CPU feature detection, AddressSanitizer and UndefinedBehaviorSanitizer.
The default build uses `cc`. On x86 the executable runs every supported path among
scalar, AVX2 and AVX-512F. Other architectures use scalar code. All runs use one thread.

`make check` checks all 124 records, regenerates them in memory, checks `SHA256SUMS`,
runs the native suite with and without sanitizers, and feeds both executables
60 convolution and 19 scan vectors from Python. Python runs with `-I -B`,
`-I -O -B` and `-I -B -W error`. To rewrite the six JSONL files and manifest, run
`make generate`. Each rational is a reduced integer or fraction in a JSON string.

## Recurrence and kernel

Index the first input by zero and take the state **before** it to be zero
($h_{-1}=0$, or $h_0=0$ with one-based inputs). For a time-invariant system,

$$
h_t=A h_{t-1}+B x_t,\qquad y_t=C h_t+D x_t.
$$

Unrolling gives $h_t=\sum_{j=0}^t A^j B x_{t-j}$. Thus with $K_j=CA^jB$,

$$
y_t=D x_t+\sum_{j=0}^t K_j x_{t-j}.
$$

`data/lti.jsonl` covers dimensions 2–5, diagonal, companion and dense transitions,
and lengths 1, 8, 13, 32 and 33. The 60 cases give 1,044 causal samples per domain.
`certs/rational.py` advances the state with fractions and forms the kernel from
successive rows $CA^j$. Independently, `certs/field.py` propagates columns $A^jB$
modulo $p=998244353$ and compares a radix-2 number-theoretic transform (NTT)
with direct convolution and the state update. Every denominator is invertible modulo
$p$. The verifier checks primality, the order of $g=3$ and the roots for
$N=2^k$, $0\le k\le23$, using $p-1=2^{23}\cdot7\cdot17$.

### Similarity and transfer

`data/similarity.jsonl` contains eight changes of basis. For each nonsingular $P$,
both domains check $AP=PA'$, $PB'=B$, $CP=C'$ and $D'=D$. Hence
$C'(A')^jB'=CA^jB$ for all $j$. Distinct rational poles $r_i$ give the companion
basis $P=V^{-1}$ with $V_{ki}=r_i^k$ for $k=0,\ldots,d-1$.

$$
H(z)=D+C(zI-A)^{-1}B
=\frac{\det\begin{pmatrix}zI-A&-B\\ C&D\end{pmatrix}}{\det(zI-A)}.
$$

Similarity preserves both determinants by conjugation with $P$ or
$\operatorname{diag}(P,1)$. The rational verifier expands their coefficients
(lowest degree first). The field verifier uses elimination at $d+1$ distinct
arguments for polynomials of degree at most $d$. This also works at poles.
For $K(w)=\sum_{j\ge0}K_jw^j$, the resolvent convention gives
$H(1/w)=D+wK(w)$. The output above reads the updated state, so its generating
function multiplier is $D+K(w)$.

## Wraparound

Let $u$ be the length-$2L-1$ linear convolution of the length-$L$ kernel and input.
Only its first $L$ entries, with feedthrough added, represent the requested time horizon.
For $L\le N<2L-1$, reduction modulo $z^N-1$ folds at most one tail entry into each bin.
With $u_s=0$ beyond its support, the circular residual is $c_t-u_t=u_{t+N}$.

`data/wrap.jsonl` takes $A=r$, $B=C=1$, $D=0$ and $x_j=K_j=r^j$.
Counting index pairs gives, for $0\le t<N$,

$$
c_t-u_t=\max(2L-1-N-t,0)\,r^{t+N}.
$$

For $r\in\{1,-3/5,2/3\}$ and the tested lengths, every indicated term is
nonzero in both domains. The 14 cases have 242 affected bins. Other inputs can
cancel. Padding to $2^{\lceil\log_2(2L-1)\rceil}$ gives zero residual throughout.

## Selective scans

For $h\mapsto ah+b$, a later step composes on the left.

$$
(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,a_2b_1+b_2).
$$

The identity is $(1,0)$. Either grouping of three steps gives
$(a_3a_2a_1,a_3a_2b_1+a_3b_2+b_3)$ by distributivity. Induction gives
the same result for every order-preserving binary tree. Swapping steps can change it.

`certs/scan.py` checks both affine coefficients at 508 prefixes from 19 sequences
in `data/scan.jsonl`. It compares sequential evaluation with an in-place, padded
Blelloch tree over the rationals and a separate level-by-level tree over the field.
It evaluates all parenthesizations through eight leaves and three further tree
shapes per longer prefix, 17,930 evaluations across the two domains.

`data/drift.jsonl` records eight witnesses with exact inputs, rational endpoints
and every output bit pattern. Each multiply and add rounds separately to nearest,
ties to even. The verifier checks each operation against exact dyadic arithmetic.
For precision $q=24$ or $53$, set $\epsilon=2^{1-q}$ and let $m$ be the least
positive subnormal. Both formats yield these final states.

| Case | Exact | Sequential | Blelloch | Final binary32 words, sequential / tree |
|---|---:|---:|---:|---|
| Large-offset cancellation | 1 | 0 | 1 | `00000000` / `3f800000` |
| Alternating $1\pm\epsilon$ | $-\epsilon-\epsilon^2$ | $-2\epsilon$ | $-\epsilon$ | `b4800000` / `b4000000` |
| Halve and double $m$ | $m$ | 0 | $m$ | `00000000` / `00000001` |
| Gain 2, then 64 more doublings | $2^{66}$ | 0 | $2^{66}$ | `00000000` / `60800000` |

## Discretization

For an eigenvalue $\lambda=x+iy$, $x<0$, and step $h>0$, the matrix
$(I-hA/2)^{-1}(I+hA/2)$ acts on its eigenvector by $(1+h\lambda/2)/(1-h\lambda/2)$.
The denominator matrix is invertible for a left-half-plane spectrum. The gap

$$
|1-h\lambda/2|^2-|1+h\lambda/2|^2=-2hx>0
$$

puts the image strictly inside the unit disk. Forward Euler gives

$$
|1+h\lambda|^2-1=h(x^2+y^2)(h-h_*),\qquad h_*=-2x/(x^2+y^2).
$$

It is unstable for $h>h_*$. At $\lambda=-1$, $h=4$, the squared magnitudes
are $1/9$ and $9$. `certs/stability.py` checks both polynomial identities
coefficientwise and 15 real matrix blocks in `data/stability.jsonl` below,
at and above the Euler threshold. This is a spectral statement. It gives
no bound on transient growth for nonnormal matrices.

## Native checks and timing

`native/engine.c` and `native/kernels.inc` implement iterative radix-2 butterflies
and a time-major Blelloch scan. Montgomery products use $R=2^{32}$ with
$-p^{-1}=p-2\pmod R$. External residues are ordinary 32-bit words.
Packed multiplication widens even and odd lanes separately. The 8- and 16-lane
kernels use register permutations for the first butterfly stages, with scalar
fallback for transforms shorter than a vector and for leftover scan lanes.
The tree exposes independent operations per level. Parallel execution here is SIMD.

Per available path, `native/verify.c` checks 17 transform sizes through 65,536,
28 direct convolutions and 504 length/batch pairs against independent references.
It compares every forward word with the scalar spectrum, checks all direct frequency
bins through 256 and five bins above that, and checks every inverse word.
The suite requires detection of 75 Python mutations, 10 native faults per path
and 10 invalid input streams per build. Faults include reversed composition,
flushed subnormals, wrong roots, damaged permutations and corrupt certificates.

`make bench` reports median wall time per call over seven rounds of eight calls
after warm-up. It rotates path order and checks outputs after each round.
Convolution includes input copies, zero padding, two forward transforms,
pointwise multiplication and the inverse for $L=16384$. The scan returns both
coefficients at 2,048 times for 64 lanes. Allocation and plan construction are
outside the timer. Speedups compare with the scalar implementation on the same run.

Licensed under [Apache-2.0](LICENSE).
