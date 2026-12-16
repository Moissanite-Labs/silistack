# Reading the certificates

All three files are deterministic. They use ASCII, LF terminators and no
header. The two TSV streams have canonical decimal integers with no padding.
Both readers reconstruct the expected stream before accepting a record.
The C verifier derives the codes and packed bytes independently, without
importing a table from the oracle. It accepts an optional second file.

```sh
make build/verify
build/verify data/lattice.tsv data/blocks.tsv
python3 -I -B src/certify.py
```

The C program exits with 0 on success, 1 on a mismatch and 2 on a usage
or system error. An early EOF, a duplicate, an embedded NUL, a reordered row
or a trailing byte invalidates the stream. The Python command also regenerates
the JSON lines and checks them byte for byte.

## Scalar lattice

`data/lattice.tsv` visits E2M1, E2M3, E3M2, E4M3, E5M2 and E8M0 in order.
Each group starts with all codes in increasing unsigned order. Its rounding
intervals follow, first positive and then negative, in increasing magnitude.

| Tag | Remaining fields in order | Rows |
|---|---|---:|
| C | format, code, class, signed significand, exponent | 912 |
| T | format, near code, far code, odd midpoint coefficient, midpoint exponent, even code, SR numerator, SR denominator | 890 |

A nonzero finite row encodes the significand times two raised to the exponent.
For a signed format with *m* fraction bits, exponent field *f*, bias *b* and
fraction field *t*, a normal magnitude is
`(2**m + t) * 2**(f - b - m)`. A subnormal magnitude is
`t * 2**(1 - b - m)`. Biases in file order are 1, 1, 3, 7, 15 and 127.
E8M0 has only an exponent and uses significand 1. Zero, infinity and NaN
rows use placeholder integers (0, 0). The code retains any sign bit.

For consecutive endpoints *a* and *b* ordered by magnitude, the exact midpoint
is (*a* + *b*)/2. The code on each side differs by one, so precisely one
has even parity. For an input *x* between the endpoints, put
`p = (x - a)/(b - a)`. This ratio is in [0, 1] even on the negative side.
The law that selects *b* with probability *p* has expectation

```text
(1 - p) a + p b = a + p (b - a) = x.
```

This identity covers all rational inputs in the finite hull. Exactly
representable inputs use a point mass. For p = u/v in lowest terms, exactly
u of the v uniform integer draws select the farther code. Each T row checks
the law at `x = (5*a + 2*b)/7`. The tests also probe either side of every
midpoint at a fractional distance of `1/(10**70 + 33)` of the local gap.

## Packed blocks

Each `data/blocks.tsv` row contains the tag B, layout, scale code, lowercase
packet hex and integer squared error. The layout order is MXFP4, MXFP6-E2M3,
MXFP6-E3M2, MXFP8-E4M3, MXFP8-E5M2 and NVFP4. The first five groups each
use E8M0 bytes 0 through 254. The last uses E4M3 bytes 1 through 126.
There are 1,401 records.

The first byte gives the scale. Element *i* begins at bit `width * i`
of the remaining payload, starting at the least significant bit of byte
zero. A pair of FP4 elements shares a byte, earlier element in the low
nibble. Payloads occupy 16, 24, 24, 32, 32 and 8 bytes respectively.

Let *s* be the decoded scale, *c* its code, *k* the block size and
`v[0..L]` the nonnegative element lattice. Lane 0 is `s * v[L]`. No
smaller scale can cover this extremum. For each remaining lane use

```text
j = (c * (k - 1) + i - 1) mod L
u = (7, 6, 8)[i mod 3]
x[i] = s * ((14 - u) * v[j] + u * v[j + 1]) / 14
```

Negate the result when *i* is odd and *j* is nonzero. These inputs rotate
through midpoint and off-midpoint probes. If *D* is the last integer in
the record, the physical sum of squared errors is exactly
`D * (s * v[1] / 14)**2`. The C verifier searches all finite magnitudes
for the nearest code in these integral units, packs one bit at a time and
uses two decimal parts for the sum. The largest E5M2 sum needs 66 bits.

For MX the optional OCP scale exponent, before clamping, is
`floor(log2(peak)) - floor(log2(v[L]))`. Integer bit lengths and one
rational comparison determine both floors. The covering rule instead
selects the first scale at least `peak / v[L]`. In both cases the
mathematical output is a rational, including outside the range of binary32.

## Bounds and counterexamples

`data/witnesses.jsonl` holds ten bounds, three transform examples and
eight rounding or encoding hazards. Rational fields use reduced strings
such as `"1/5"` or `"3"`. Byte codes and counts are JSON integers.

Take the scale to be one. On an interval with endpoints 0 ≤ *a* < *b*,
the distance to the nearest endpoint increases up to the midpoint and
then decreases. The maximum is (*b* − *a*)/2. Relative error for *x* > 0
is `1 - a/x` on the left and `b/x - 1` on the right. Their maximum is
`(b - a)/(b + a)`, attained at the midpoint. For *a* = 0 it is also
attained throughout the positive left half. Reflection gives the negative
side. Multiplication by a positive scale multiplies absolute error by
that scale and leaves relative error unchanged.

| Element | Below minimum normal, absolute | Below minimum normal, relative | Normal, absolute | Normal, relative |
|---|---:|---:|---:|---:|
| E2M1 | 1/4 | 1 | 1 | 1/5 |
| E2M3 | 1/16 | 1 | 1/4 | 1/17 |
| E3M2 | 1/32 | 1 | 2 | 1/9 |
| E4M3 | 1/1024 | 1 | 16 | 1/17 |
| E5M2 | 1/131072 | 1 | 4096 | 1/9 |

The word *normal* describes the magnitude of the input after division
by the scale, from the minimum normal through the maximum finite value.
Clipping beyond that range can exceed these bounds.

For overflow-mode conversion, extend the last binade by one step and
round before classifying the result. E4M3 code 126 is even, so 464
still rounds to 448 and larger positive inputs map to NaN. E5M2 code
123 is odd, so 61440 already rounds up to infinity. Saturation instead
clamps to the greatest finite magnitude in each format.

### Hadamard calculation

The butterfly recursion uses the symmetric Sylvester matrix with
`H H = 32 I`. Therefore `||H x||² = 32 ||x||²`. The energy variance
in each row is the population variance of the 32 coordinate energies,
using `x[i]²` before the transform and `(H x)[i]²/32` after it. This
normalization is exact over the rationals. It excludes the optional gain.

For a pure first-coordinate spike *M*, every transformed coordinate
is *M*. Its block maximum and its scalar quantization are unchanged.
The inverse maps the constant reconstruction to the same quantized
spike. A separate gain *g* changes the effective grid and requires the
inverse `H/(32*g)`. With *M* = 5 and *g* = 3/16, 15/16 rounds to 1
at scale 1/4 and the recovered peak is 16/3.

For the vector (6, 2/31, …, 2/31), raw scale 1 loses all 31 small
terms and incurs `31 * (2/31)² = 4/31`. The transform gives
(8, 184/31, …, 184/31), which rounds at scale 2 to (8, 6, …, 6).
The transformed residual has squared norm 4/31. The inverse divides
its squared norm by 32, giving 1/248. The coordinate energy variance
falls from 1168561/29791 to 729/29791.

## Native accumulator

The kernel consumes two packed payload arrays with their scale bytes
in separate arrays. It returns one signed coefficient and one exponent
per group of up to 32 elements. Unused high nibbles are ignored. An
invalid scale or E4M3 NaN invalidates the call. Discard all partial
outputs in that case.

E2M1 integers count halves. E4M3 integers count units of 1/512. For
scale bytes *a*, *b*, the result exponent is `a + b - 254 - d` with
*d* = 2 or 18 respectively. The largest possible unscaled sum is
`32 * (448 * 512)**2 < 2**41`. Narrower intermediate lanes in the
FP4 paths are bounded by 288 for a pair and 4,608 for a full block.

The exponent range is [−272, 252]. At a common unit of 2⁻²⁷² the
largest alignment shift is 524. Fewer than 2⁶⁴ terms, each of magnitude
below 2⁴¹ before alignment, give a total magnitude below 2⁶²⁹.
Ten unsigned 64-bit limbs suffice for the signed two's complement sum.
The least significant limb comes first. Carry and borrow use unsigned
arithmetic. This representation preserves cancellations across the
entire exponent range.
