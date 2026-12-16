# FP4 block-scale certificates

This repository checks exact E2M1 rounding, scale selection and reconstruction for
MXFP4 blocks of 32 and NVFP4 blocks of 16. It includes counterexamples for clipping,
scale underflow, floating-point ties and rotation. All inputs are synthetic.
Python uses integers and `fractions.Fraction`. The native kernels use integers.
Only benchmark reporting uses floating-point arithmetic.

## Run

```sh
make check
```

Use Linux, Python 3.10 or newer, Make, `sha256sum`, `cmp` and a C11 compiler with
address and undefined-behavior sanitizers. The build uses per-function targets
on x86 and a portable scalar fallback. No downloads or Python packages are needed.

`make check` sets `OMP_NUM_THREADS=1`. It checks [SHA-256 sums](data/SHA256SUMS),
regenerates all records in memory and runs the independent verifier under
`-I -B`, `-I -O -B` and `-I -B -W error`. The three integer exports must agree
byte for byte. It then runs the native checks, benchmarks, sanitizers and mutation
tests. `make bench` runs the optimized path. `make regenerate` rewrites the data.
`make clean` removes local build products.

## E2M1 rounding

The [MX format tables](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/)
define 16 finite encodings. The sign bit negates one of eight magnitudes.
Codes `0000` and `1000` distinguish the two zeros, giving 15 distinct rational
values. The [lattice](data/lattice.jsonl) preserves the sign as text.

| Magnitude bits | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Value | 0 | 1/2 | 1 | 3/2 | 2 | 3 | 4 | 6 |

| Midpoint | 1/4 | 3/4 | 5/4 | 7/4 | 5/2 | 7/2 | 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nearest even value | 0 | 1 | 1 | 2 | 2 | 4 | 4 |
| Magnitude bits | 000 | 010 | 010 | 100 | 100 | 110 | 110 |

For adjacent values $a,b$ at positive scale $s$, compare $2|x|$ with $s(a+b)$.
Equality selects the code with low bit zero. In particular **5 rounds to 4**
because `110` is even and `111` is odd. The sign survives rounding to zero.
All 14 signed ties are even. [Probes](data/ties.jsonl) also check both sides of
every tie at distance $2^{-80}$ and saturation beyond magnitude 6.

Spacing is $1/2$ through 2, then 1 through 4, then 2 through 6. At 1 the
representation becomes normal with no change in spacing. On $[0,1]$ the
maximum absolute error is $1/4$. For $1\le a<b\le6$ adjacent, relative error
increases as $1-a/x$ up to the midpoint and decreases as $b/x-1$ thereafter.
The five maxima $(b-a)/(a+b)$ are $1/5,1/7,1/5,1/7,1/5$. Thus $1/5$ is sharp
on both $[1,3/2]$ and $[1,6]$.

## Block scales

Let $P$ be the tensor peak magnitude, $p$ a block peak and $d=p/6$ the ideal
effective scale. A tensor factor $g$ gives a block target $t=d/g$. Store a
block scale $u$ and reconstruct with $s=gu$ and $\hat x=sQ(x/s)$.
$Q$ rounds to nearest even and saturates. If $s=0$, emit all-zero codes.

| Policy in [blocks.jsonl](data/blocks.jsonl) | Width | Tensor factor | Block rule |
|---|---:|---|---|
| `exact16`, `exact32` | 16, 32 | 1 | Keep $t$ exactly |
| `mx32` | 32 | 1 | Least finite E8M0 value at least $t$ |
| `near16`, `ceil16` | 16 | 1 | Nearest even or upward E4M3 |
| `nv16` | 16 | $P/(6\cdot448)$ | Nearest even E4M3 |

For an all-zero tensor take $g=1$. The [two-level equations](https://arxiv.org/pdf/2512.02010#page=3)
normally store $g$ in binary32. Here $g$ stays rational to isolate scale and
element rounding. Upward rounding for MXFP4 is a choice to avoid peak clipping.

* E8M0 code $i=0,\ldots,254$ represents $2^{i-127}$. Code 255 is NaN.
  There is no zero. Within the finite range $1\le u/t<2$, with supremum 2.
  A smaller target uses the minimum scale.
* UE4M3 uses the nonnegative E4M3 codes. Zero is code 0, the subnormal step
  is $2^{-9}$, the first normal is $2^{-6}$, code 126 is 448 and 127 is NaN.
  A full normal octave has eight intervals. For adjacent normal values $a,b$,
  $b/a\le9/8$. Upward rounding has supremum $9/8$. Nearest rounding has
  sharp relative error $(b-a)/(b+a)\le1/17<1/16$, attained at $17/16$.
  Rounding down can clip the peak.
* If $P>0$, then $t=448p/P\le448$. The target is normal exactly when
  $p/P\ge1/28672$. The stored scale is normal for $t\ge15/1024$ and zero
  for $t\le1/1024$. Both thresholds include even ties.

### Error from the two rounding steps

Let $e_s(x)$ be distance to the scaled E2M1 grid, with the zero-scale grid
equal to $\{0\}$. Moving the best code from one grid to the other changes
its reconstruction by at most $6|s-d|$. Applying this in both directions gives

$$
|e_s(x)-e_d(x)|\le6|s-d|,\qquad
e_s(x)\le\max\{s,6(d-s)\}.
$$

The second bound follows from the largest half-gap $s$ and the exact clipping
loss $|x|-6s$ outside the grid. For a normal nearest-rounded E4M3 target,
$16d/17\le s\le18d/17$. A peak can use magnitude 6 with error at most $6d/17$.
Every other error is at most $18d/17$. Hence for a block of size $B$,

$$
\mathrm{MSE}\le\frac{36+324(B-1)}{289B}\,d^2.
$$

The verifier checks pointwise envelopes and recomputes block and tensor MSE
and maximum absolute error in the original units.

### Scale resolution and outlier isolation

The `resolution` input repeats $(3075/512,1/2,\ldots,1/2)$ twice, each half
having 16 entries. Both halves have $d=1025/1024$. The upward E4M3 scale
exceeds $17d/16$ here. The nearest scale clips the peak by $3/512$.

| Policy | Effective scale | MSE | Maximum error |
|---|---:|---:|---:|
| `mx32` | 2 | 983049/4194304 | 1/2 |
| `ceil16` | 9/8 | 160521/4194304 | 381/512 |
| `near16` | 1 | 9/4194304 | 3/512 |
| `nv16` | 1025/1024 | 15/67108864 | 1/2048 |

For $(48,1,\ldots,1)$ of length 16, $s=8$ sends every unit to $1/8$ before
rounding. All 15 vanish. MSE is $15/16$. Retaining any unit requires $s<4$,
since $1/4$ ties to zero. Then $6s<24$ and the peak alone forces MSE above 36.

For the same peak followed by **31** units, a single exact block and `mx32`
both give MSE $31/32$. Splitting into two exact blocks gives $15/32$.
With `nv16`, the second block has $g=1/56$, $u=9$ and unit error $1/28$.
Total MSE is $23/49$. Maximum error is 1 in all four cases.

### Range failures

The `range` tensor has peak 5376. Its unscaled target 896 exceeds 448.
With $g=2$, its six stored scales are $448,1/64,1/512,0,0,0$. The fourth
target ties at $1/1024$. Even without the tensor factor, the fifth block
$(3/1024,0,\ldots,0)$ has target $1/2048$ and rounds to zero.
Naïve division on its zero entries gives $0/0$, an invalid operation with
a NaN result under default IEEE arithmetic. The verifier certifies the
operands and takes the guard before division. This erases the tiny nonzero
entry and reconstructs the sixth, all-zero block exactly.

## Orthogonal rotation

For indices 0 through 15 set $H_{ij}=(-1)^{\mathrm{popcount}(i\ \&\ j)}$.
The checker evaluates every entry of $H^\top H=16I$ and verifies
$R=H/4$ is its own inverse on each [witness](data/rotations.jsonl).
Each row uses one block and recomputes the exact peak scale after rotation.
After quantization, the checker applies $R$ again and measures error against
the original input. Orthogonality preserves both energy and squared error.

| Input with 15 equal trailing entries | Peak after $R$ | MSE before | MSE after inverse |
|---|---:|---:|---:|
| $(48,0,\ldots,0)$ | 12 | 0 | 0 |
| $(33,1,\ldots,1)$ | 12 | 15/16 | 0 |
| $(48,-1,\ldots,-1)$ | 49/4 | 15/16 | 1/2304 |
| $(48,1,\ldots,1)$ | 63/4 | 15/16 | 375/256 |

RMS stays fixed. The pure spike gets a fourfold crest reduction. Any second
nonzero entry gives $\|x\|_2>\|x\|_\infty$, so the rotated peak is at least
$\|x\|_2/4>\|x\|_\infty/4$. The last row shows why a smaller peak alone
cannot guarantee lower MSE.

## Binary32 tie flips

[Fourteen signed examples](data/binary32.jsonl) compare $Q(x/s)$ with
$Q(\mathrm{RN}_{32}(\mathrm{RN}_{32}(x)/\mathrm{RN}_{32}(s)))$.
Each scale is non-dyadic. For $x=9/20$ and $s=3/5$, the exact ratio $3/4$
rounds to 1. Rounding both operands first gives quotient word `3f3fffff`,
one binary32 step below $3/4$, so E2M1 returns $1/2$. An exact midpoint
is itself representable in binary32. The initial operand rounding matters.
The $1/4$ examples use a subnormal numerator with gradual underflow.

The generator rounds via integer quotient and remainder. The checker decodes
each claimed word and verifies its interval against both neighbors. It then
checks adjacency to the exact midpoint and the change in the E2M1 code.

## Independent checks and benchmarks

[generate.py](generate.py) minimizes rational distances and uses butterfly
stages. [verify.py](verify.py) uses integer midpoint comparisons, neighboring
scale cells and a dense sign matrix. Neither imports the other. Five JSONL
files hold 547 records, including 82 tensors with 352 blocks and 6,736
coordinates. Rational strings use reduced fractions. The scale tie tensor
covers all 126 finite E4M3 boundaries.

The [native verifier](native/check.c) checks the [kernels](native/engine.c)
against a separate bit-field decoder, integer distance search and direct
matrix products. Runtime dispatch checks processor features before calling
AVX2 or AVX-512F. The 512-bit path also uses the AVX2 packing helper.

* Each engine checks 262,144 values across both widths, including every pair
  in $[-512,511]\times[1,64]$ of integer input and scale for each width.
  All 256 packed bytes are decoded for each width. Even indices occupy low
  nibbles. Decoding returns twice the exact reconstruction.
* Python clears common denominators and divides out the common integer factor
  for each block, including eight blocks from the rotations. The native reader
  checks all 360 packed answers. The input and scale magnitudes are bounded by
  $2^{20}$, so even $20s$ fits in signed 32 bits.
* The unnormalized 64-bit transform processes 4,096 columns. Each output
  magnitude is at most $2^{24}$, so the sum of 16 squares fits in 64 bits.
  Each column must match the dense product and multiply energy by 16.
* The tests reject 30 certificate mutations, 10,880 bit or transform faults
  per engine, 11 corrupt vector streams and [nine source mutations](mutate.py).
  Source mutations run in temporary copies.
* [Benchmarks](native/bench.c) report median nanoseconds per value and speedup
  against scalar for packed encode plus decode and for the transform alone.
  Each engine warms up, then runs nine samples of 128 passes over 16,512
  values in rotating engine order. Output comparisons run outside the timed
  region. Scale selection and file input are excluded.

Licensed under [Apache-2.0](LICENSE).
