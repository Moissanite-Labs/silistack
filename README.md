# RoPE context certificates

This repository checks which rotary position identities survive a change of
position, frequency schedule or arithmetic. A rational reference preserves
norms and relative scores exactly. A C11 kernel computes a separate, precisely
specified rounded score. The two answer different questions.

All inputs are synthetic. `WEIGHTS=0`. The Python code uses only the standard
library. No downloads, fitting or network access are required.

## Reproduce

Use Python 3.10 or newer, a C11 compiler, Make and `sha256sum` on Linux.
The build uses one thread and sets `OMP_NUM_THREADS=1`.

```sh
make check         # hashes, native tests, regenerated data and all Python tests
make drift         # all floating measurements and exact controls as JSON
make bench         # timings, speedups and peak resident memory
make sanitize      # optional address and undefined-behavior checks
```

To check the published data independently, run `python3 -I -B src/verify.py`.
This checker imports neither the producer nor the kernel. It checks each
identity, validates the case counts and binds the full file to a SHA-256
digest. `make verify` also regenerates the data and compares every byte.
`SHA256SUMS` covers all tracked files except the manifest itself.

## Verified results

The 91 lines of [records.jsonl](data/records.jsonl) contain integers and
reduced fractions such as `"3/5"`. Every line is a complete case.

| Cases | Count | What the checker found |
|---|---:|---|
| Two heads, three bands per head | 24 | Zero orthogonality, determinant, norm, relative-score and affine residuals |
| Two batches of 3 × 3 scores per length | 4 | All 72 scores unchanged, all 8 squared Frobenius norms unchanged |
| Nine-band rational schedules | 8 | Both schedules strictly ordered, all ramp weights in range |
| Obstructions | 5 | Two collisions, a norm defect, a shift defect and an inverted band pair |
| Q14 kernel rows, ten position pairs per width | 50 | Zero differing bits in both output vectors and the score on all tested paths |

The exact cases include negative positions, signed offsets, integer projection
codes, rational row scales and nonzero biases. The batch cases translate
positions 0, 3 and 11 so the final position is 8,191, 16,383, 32,767 or
65,535. The producer computes the product of the absolute rotation blocks
before applying it to a key. The checker rotates each vector separately
using integer powers and clears denominators in the score comparison.
These are small matrices at long offsets. They do not allocate dense
65,536 × 65,536 attention.

## What is exact

For rational $t$, take $c=(1-t^2)/(1+t^2)$ and $s=2t/(1+t^2)$.
The columns $(c,s)$ and $(-s,c)$ have unit length, zero inner product and
determinant $+1$ because $(1-t^2)^2+4t^2=(1+t^2)^2$. Each head uses one
block per adjacent pair. [The reference](src/rope.py) computes signed powers
by doubling the two consecutive Chebyshev values $T_j(c),T_{j+1}(c)$.
[The checker](src/verify.py) instead squares Gaussian integers. Integer
sizes grow with the position even though the number of doubling steps is
logarithmic.

For a fixed schedule, $R_m^T R_n=R_{n-m}$. Hence each head satisfies

$$
\langle R_m q,R_n k\rangle
=\langle q,R_{n-m} k\rangle
=\langle R_{m+\Delta} q,R_{n+\Delta} k\rangle.
$$

Summing heads gives each entry of the tested score matrix. A common shift
therefore preserves its squared Frobenius norm. Rotating tokens by different
amounts can change that norm compared with an unrotated matrix.

For integer codes $C$ and positive rational row scales $a$, set
$W=\operatorname{diag}(a)C$. Linearity gives
$R_m(Wh+b)=R_m(Wh)+R_m b$. The joint form uses one rotation of the existing
affine output. Appending $b$ as a column and 1 to the input gives the same
result. No separate bias rotation is necessary. This algebra makes no
latency claim and does not justify moving rounding or clipping through a sum.

### Frequency schedules and counterexamples

The angle of a block is $2\arctan t$. Scaling acts on positive decreasing
$t_i$ with rational wavelength proxy $1/t_i$. These schedules model the band
ordering and interpolation of NTK and YaRN. They need not match a particular
real-valued angular spectrum.

* Geometric scaling takes $t_i/\rho^i$ with $\rho\ge1$ and zero-based $i$.
* For endpoints $l<h$, take $r_i=\mathrm{clip}((1/t_i-l)/(h-l),0,1)$.
  The interpolated parameter is $t_i(1-r_i+r_i/S)$ for $S\ge1$.
  The highest bands retain their original values and the lowest divide by
  $S$ when the schedule spans both endpoints. The multipliers are positive
  and nonincreasing, so the scaled parameters stay strictly decreasing.

Monotonicity alone does not guarantee unique positions. The collision
examples fix the query $(1,2)$ at position zero and use key $(2,-1)$.

| Witness | Exact outcome |
|---|---|
| Quarter turn $t=1$ | Positions 7 and 32,775 have identical rotations and score −5 |
| Naive stretch $t=2\to1$ | Positions 1 and 8,193 both score 5 after scaling. Before scaling the scores have residues 4 and 0 modulo 11, proving they differ |
| Counterfeit $(c,s)=(3/5,3/5)$ | Squared length of a unit input changes by −7/25 |
| Replace position $m$ by $m^2$ at $t=1/2$ | Shifting $(0,1)$ to $(1,2)$ changes the score from 4 to 44/25 |
| Ramp $(0,3/4,1/4,1)$ at stretch 4 | Middle bands $3/4,2/3$ become $21/64,13/24$ in reverse order |

### Phase drift

[The experiment](src/drift.py) starts with $(c,s)=(4/5,3/5)$, query
$(2,-3)$ and key $(5,1)$. Incremental updates round each multiply and add
separately. Direct evaluation rounds the angle, position product and system
trigonometric results to the target precision. The table reports absolute
errors at 65,536 steps. The shift compares positions $(0,17)$ with
$(L-17,L)$. The norm column measures squared query length. The defect is
the largest absolute entry of $R_L^T R_L-I$. Phase is the principal angular
error against the exact power.

| Arithmetic | Norm | Defect | Shifted score | Phase (rad) |
|---|---:|---:|---:|---:|
| binary32 incremental | 0.043209 | 0.0033238 | 0.055099 | 0.00073171 |
| binary32 direct | 7.1411e−7 | 3.6598e−8 | 0.014959 | 0.00038463 |
| binary64 incremental | 3.9967e−11 | 3.0743e−12 | 5.0953e−11 | 3.0279e−12 |
| binary64 direct | 3.6187e−16 | 2.0108e−17 | 2.5977e−11 | 1.0378e−12 |
| Rational power | 0 | 0 | 0 | 0 |
| Integer quarter-turn table | 0 | 0 | 0 | 0 |

Both exact controls have zero residual at all four lengths. The quarter-turn
table has its own periodic phase. The system math library can affect the
floating results.

## Fixed-point kernel

[The C API](csrc/rope.h) accepts disjoint row-major buffers. Every two
coordinates have one signed Q14 pair $(C,S)$ per input. For each pair
$(x,y)$ the kernel divides $(Cx-Sy,Sx+Cy)$ by 16,384, rounding to nearest
with ties away from zero. It writes both rotated vectors and accumulates
their signed 64-bit dot product in the same pass.

* Inputs have magnitude at most 32,767 and coefficients at most 16,384.
  Widths are even from 2 through 4,096. Numerators fit in signed 32 bits,
  rotated magnitudes are at most 65,534 and the score magnitude is below
  $2^{44}$. The entire batch is range-checked before output writes.
* The tables round exact absolute powers once. Each row cycles through
  $t=1/2,1/3,1/4,1/5,1,0$. The independent C verifier recomputes coordinates
  with wide signed division and remainder. Python uses unbounded integers.
* Runtime dispatch tests AVX2 and AVX-512F availability, with scalar tails.
  A portable scalar build is available with `-DROPE_SCALAR_ONLY`.
  `make check` builds it alongside the dispatched kernel.

Bit equality applies to the specified rounded operation. For example,
at $t=1/2$ and position 1 the Q14 kernel sends $(1,0)$ to $(1,1)$.
This changes the squared norm from 1 to 2 and breaks common-shift invariance
for equal unit inputs.

### Measured cost

One x86-64 run used Python 3.14.8 and `cc -O3 -std=c11 -Wall -Wextra -Werror`.
Times are median nanoseconds per query/key pair over seven samples. Each
batch contains 200 hot rows. The Python path allocates tuples. C reuses
buffers and includes the call boundary and range checks. Both exclude
table construction, packing and verification. Each C sample repeats the
batch 512 times and each Python sample runs it once.

| Width | Python | Scalar | AVX2 | AVX-512F | AVX-512F / scalar speedup | AVX-512F / Python speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 58,398 | 165.1 | 57.2 | 45.6 | 3.62× | 1,281× |
| 70 | 60,927 | 189.6 | 72.8 | 64.9 | 2.92× | 939× |
| 96 | 77,698 | 229.8 | 75.1 | 64.8 | 3.55× | 1,199× |
| 128 | 99,597 | 289.4 | 92.1 | 84.7 | 3.42× | 1,176× |
| 134 | 110,934 | 321.0 | 105.0 | 83.7 | 3.84× | 1,326× |

Peak benchmark process RSS was 21,836 KiB. These timings describe this
microbenchmark only. Run `make bench` to measure locally.

## Test coverage

`make check` runs 35 Python tests in each mode, regenerates identical records
and compares the drift output across modes. The native tests sweep 69 widths
per supported path and exercise boundary values, unsupported dispatch,
invalid buffers and tampered outputs.

```sh
python3 -I -B -m unittest discover -s tests
python3 -I -O -B -m unittest discover -s tests
python3 -I -B -W error -m unittest discover -s tests
make adversarial
```

The mutation suite replaces one arithmetic operator at a time in the
reference source and compiles each variant in memory. Numerical probes killed
128 of 128 variants. Of these, 73 changed outputs and 55 failed on valid
inputs. The record suite rejected 1,024 of 1,024 distinct corruptions before
the corpus digest check. A separate test confirms that the digest detects
mathematically valid changes to the selected inputs.

Licensed under [Apache-2.0](LICENSE).
