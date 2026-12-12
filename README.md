# KV compression certificates

This repository checks which attention transformations preserve a result exactly,
how much energy a low-rank cache loses, and where finite precision changes the
answer. It includes a C11 kernel for scoring packed latent rows with an already
absorbed query.

The 27 [certificates](data/certificates.jsonl) contain synthetic inputs and
exact claims. A standard-library Python oracle uses integers and reduced
fractions. Independent C implementations replay the arithmetic and reject
overflow. No downloads, learned parameters or numerical packages are needed.

## Reproduce

Use Linux, Python 3.10 or later, Make, a C11 compiler with strict binary32
arithmetic, `cmp` and `sha256sum`. The build uses one thread and exports
`OMP_NUM_THREADS=1` and `WEIGHTS=0`.

```sh
make check
make sanitize
make bench
```

`make check` verifies the manifest, builds the native code, runs the native
tests with and without SIMD, and runs every Python module and entry point
in all three modes below. It also regenerates the corpus in memory and compares
the bytes in each mode. To verify just the records, run `make` followed by
any of these commands.

```sh
python3 -I -B certify.py
python3 -I -O -B certify.py
python3 -I -B -W error certify.py
```

| Check | Result per run |
|---|---:|
| MLA / RoPE / spectrum / quantization / drift / packed records | 4 / 2 / 6 / 4 / 2 / 9 |
| Python regression tests | 25 passed |
| C checks with runtime dispatch / scalar-only build | 6,361 / 6,362 passed |
| Numeric claim mutations killed separately by Python and C | 1,277 / 1,277 each |
| Distinct corrupt records rejected | 918 / 918 |
| Score grid | 45 batches, 211,203 tokens, 0 differing bits |

[Adversarial tests](tests/adversarial.py) add one to each numeric claim in
turn, bypassing fixture matching and serialization. Both verifiers must reject
each edit. A separate suite attacks the wire format and input identity with
34 changes per record, including duplicate keys, invalid numbers, altered
fields and truncation. [Regression tests](tests/run.py) include a false
equality in the logit bound and a rescaled pair of singular vectors that
preserves the product while violating orthonormality.

## Exact attention

Vectors are rows. Each head has its own projections, distribution $\alpha$
and output block $W_O$. The token cache $C$ is shared across heads.
[The verifier](src/mla.py) compares expanded keys and values against the two
precomputed products below.

$$
(h W_Q)(c_t W_{UK})^\top = h(W_Q W_{UK}^\top)c_t^\top
$$

$$
\left(\sum_t \alpha_t c_t W_{UV}\right)W_O =
\left(\sum_t \alpha_t c_t\right)(W_{UV} W_O)
$$

The expanded value path concatenates heads. The fused path sums their output
contributions. All 66 content scores across 18 heads and all six output
vectors agree over the rationals. Attention probabilities are supplied
nonnegative rationals summing to one. These identities do not require a
rational implementation of softmax.

For $H$ heads of width $d_h$, the retained content footprint is
$r/(2 H d_h)$ at equal precision. The rank-one example retains $1/32$ and
saves $31/32$. A shared positional key of width $p$ changes the retained
fraction to $(r+p)/(2 H d_h+p)$ when both layouts carry that key. These
counts exclude weights, scales and metadata.

### The RoPE boundary

Let $q=hW_Q$ and $D=R_mR_t^\top$. Moving the relative rotation past a square
key projection incurs the score difference

$$
q(DW_{UK}^\top-W_{UK}^\top D)c_t^\top .
$$

In `diagonal-obstruction`, $W_{UK}=\operatorname{diag}(1,2)$,
$q=(1,0)$, $c_t=(0,1)$, and the relative rotation has cosine $3/5$ and
sine $4/5$. The coupled score is $-8/5$, the swapped score is $-4/5$ and
the gap is $-4/5$. For unequal widths, even the proposed swap may have
incompatible dimensions. The tests also check a commuting identity projection.

Decoupled RoPE keeps the content projection position independent and adds
$(q^R R_m)(k_t^R R_t)^\top$ separately. All 16 scores agree with direct
concatenation in this design. The coupled swap fails on 11 of those
head-token pairs. Decoupling changes the parameterization and does not
recover arbitrary coupled scores.

## Low-rank error and logit bounds

For a supplied thin rational SVD $K=U\Sigma V^\top$, the
[Python verifier](src/spectrum.py) checks orthonormal columns, descending
nonnegative singular values, reconstruction, Gram eigenpairs and projection
onto the first $r$ right singular vectors. The [C verifier](csrc/spectrum.c)
checks the entire right Gram matrix. The examples compose plane rotations
with rational cosine and sine from the Cayley parameterization.

| Fixture | Shape | Rank kept | Squared error | Energy retained |
|---|---:|---:|---:|---:|
| tall | 4 × 3 | 1 | 10 | 5/7 |
| wide | 3 × 5 | 2 | 1/4 | 73/74 |
| tied | 4 × 4 | 2 | 4 | 13/17 |
| thin | 5 × 4 | 1 | 1 | 49/58 |
| rank-zero | 3 × 2 | 0 | 10 | 0 |
| full-rank | 2 × 3 | 2 | 0 | 1 |

For any competitor of rank at most $r$, projection onto its row space can
only reduce its error. With that projector $P$, captured energy is
$\sum_i \sigma_i^2 \lVert P v_i\rVert^2$. Each coefficient is in $[0,1]$
and their sum is at most $r$. The first $r$ singular directions therefore
maximize captured energy. The checked truncation attains the Eckart–Young
minimum $\lVert K-K_r\rVert_F^2=\sum_{i>r}\sigma_i^2$.
Capture requires positive total energy. The verifier takes a factorization
as input, since a rational matrix need not have a rational SVD.

For a row error $e$, Python verifies the nonnegative slack in
$|\langle q,e\rangle|^2 \le \lVert q\rVert^2 \lVert e\rVert^2$
by a perpendicular residual. C sums squared two-coordinate minors. Each
nonzero-tail example has a nonzero equality case and a strict control.

## When centering helps

[Grouped-query examples](src/quant.py) share keys and values across query
heads. For each channel, apply an orthogonal rotation $R$, divide by a
positive step, round ties to even, add the integer zero point and saturate.
Let $\mu$ be the exact mean row and $z_t$ the decoded approximation to
$x_t-\mu$ after inverse rotation. The reconstruction is $\mu+z_t$.
Orthogonality preserves squared error. Moving the rotation to the query
and adding the mean contribution gives the same logit as reconstruction.
Pooling decoded values before the inverse rotation also gives the same output.

Write $e_t=x_t-\mu-z_t$. Holding the residual codes fixed gives

$$
\sum_t\|x_t-z_t\|^2-\sum_t\|e_t\|^2
=L\|\mu\|^2+2\left\langle\mu,\sum_t e_t\right\rangle .
$$

Freshly rounding the original rows can change the codes. The recorded
`code_change` adds the raw squared error minus the error with the mean
omitted. Only when the extra terms cancel is the per-token gain exactly
$\|\mu\|^2$.

| Key example | Raw squared error | Centered squared error | Gain per token |
|---|---:|---:|---:|
| offset, unchanged codes and zero cross term | 8,194 | 2 | 4,096 |
| ties, raw integers already representable | 0 | 1 | −1/2 |
| rotated, first group | 629/18 | 871/135 | 7693/810 |

In `outlier` the first exact logit is $1/1024$. Relative error is
2,048 for raw INT4, including a separately fitted grid without clipping,
and 522,240 for raw bf16. Centered INT4 and bf16 both give zero error there.
Only stored keys are rounded in this comparison. Means, queries and dot
products stay exact. Relative error at a zero logit is marked undefined.

### Floating-point reassociation

[Two rank witnesses](src/drift.py) use $W_Q$ with rows $(M,1)$ and $(-M,1)$.
Rounding each product and sum separately loses the unit terms when
precomputing the absorbed weights. The determinants below are computed
exactly on the resulting two-by-two score matrices.

| Arithmetic | M | Exact determinant | Expanded | Absorbed |
|---|---:|---:|---:|---:|
| binary32 | 33,554,432 | 67,108,864 | 67,108,864 | 0 |
| bf16 | 512 | 1,024 | 1,024 | 0 |

In both cases the first score changes from 2 to 0 and rank drops from two
to one. These are constructed failure cases. They give no estimate of
failure frequency on other inputs.

## Packed score kernel

[The public C API](csrc/kv.h) takes one signed INT8 absorbed query and a
contiguous cache of signed INT2, INT4 or INT8 rows. Each row starts on a byte
boundary. Two's-complement fields start at the low bits. Unused high bits
must be zero. For token $t$ and each consecutive block $b$ of up to 64
coordinates, supply one signed INT32 multiplier $a_{tb}$ in row-major order.

$$
s_t=\sum_b a_{tb}\sum_{j\in b}\tilde q_j c_{tj}.
$$

A block sum fits in INT32 because its magnitude is at most $2^{20}$.
Rank is capped at 65,536, so at most 1,024 products contribute to an INT64
result of magnitude at most $2^{61}$. A common positive denominator can
convert these numerators to rational logits. The kernel performs unpacking,
dot products and scaling. Projection, softmax and value pooling are outside
the timed score operation.

The runtime selects AVX-512F, AVX2 or scalar, in that order, on supported
x86-64 builds. The vector paths widen signed fields and handle tails with
scalar arithmetic. The AVX-512F implementation needs no byte extension
beyond the foundation instructions. To force the portable build, use
`make clean && make CPPFLAGS=-DKV_SCALAR_ONLY test`. The kernel allocates
no memory. Inputs and output must satisfy the lengths and aliasing contract
in the header.

The [grid](tests/run.py) spans lengths 128 to 16,384 and ranks 1 to 257.
Each forced path and automatic dispatch must write every score correctly.
Additional tests cover rank 65,536, malformed padding, extreme scales and
absorbed queries built from explicit projections with rational block scales.
The [integer oracle](src/oracle.py) decodes bytes by repeated division.
The C implementations share no arithmetic code with Python.

### Recorded throughput

One single-thread run at length 16,384 and rank 128, using Python 3.14.8,
a 64-bit x86 CPU and `-O3 -std=c11 -Wall -Wextra -Werror`, produced the
following medians. The [60-row CSV](data/benchmark.csv) includes all shapes
and Python timings. Peak benchmark RSS was 34,552 KiB.

| Bits | Path | Mtokens/s | Cache GB/s | × Python | × scalar |
|---:|---|---:|---:|---:|---:|
| 2 | scalar | 16.41 | 0.53 | 201.95 | 1.00 |
| 2 | AVX2 | 57.76 | 1.85 | 710.93 | 3.52 |
| 2 | AVX-512F | 51.33 | 1.64 | 631.79 | 3.13 |
| 4 | scalar | 13.50 | 0.86 | 198.07 | 1.00 |
| 4 | AVX2 | 61.13 | 3.91 | 896.82 | 4.53 |
| 4 | AVX-512F | 57.57 | 3.68 | 844.54 | 4.26 |
| 8 | scalar | 10.08 | 1.29 | 187.21 | 1.00 |
| 8 | AVX2 | 74.27 | 9.51 | 1378.99 | 7.37 |
| 8 | AVX-512F | 58.26 | 7.46 | 1081.67 | 5.78 |

[The benchmark](bench.py) times warm buffers, with seven native trials
and three Python trials per shape. Native times include one foreign-function
call per batch with preallocated buffers. Python times include validation,
decode-table construction and result allocation. Cache GB/s counts packed
row bytes including padding, excluding scale and output traffic. This
measures effective throughput and can exceed main-memory bandwidth. The
widest ISA can be slower, particularly on short rows. Timings vary by host.

`python3 -I -B bench.py` checks the arithmetic in the saved snapshot.
`python3 -I -B bench.py --run` prints fresh CSV and reports peak RSS on
standard error. Neither command changes the snapshot.

## Certificate format and limits

`certify.py` takes an optional file path. It requires the complete ordered
fixture set with exact input identities. Each line is canonical ASCII JSON
with sorted keys, no extra whitespace, an LF terminator and at most 65,536
bytes. Fractions are reduced strings with positive denominators. Both
verifiers recompute the claims from the supplied inputs. The CLI rejects
duplicates, omissions, extra data and noncanonical encodings.

For other small problems, use the `certify(inputs)` functions in `src/`.
Python supports arbitrary-precision rational arithmetic. C replays the
small matrix witnesses with dimensions up to 32, rejecting any intermediate
outside its checked signed 64-bit range. The native obstruction and drift
checks specialize to two-dimensional witnesses. The score kernel has
separate limits in `csrc/kv.h`.

`make regenerate` replaces the synthetic corpus. After staging new files,
`make manifest` hashes all tracked files except `SHA256SUMS` itself.

[Apache License 2.0](LICENSE)
