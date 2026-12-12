# Exact MXFP6 block quantisation

One outlier can reverse the advantage of an extra significand bit. In a block
containing 16 and thirty-one copies of 1/8, E3M2 preserves every entry and
E2M3 loses all thirty-one small values. On a flat block obtained by a
Hadamard transform, E2M3 cuts the mean squared error by a factor of four.
Both blocks cost **25 bytes for 32 values**.

The [certificate](certificate.json) contains ten theorems and five
counterexamples for the two six-bit formats in the
[OCP Microscaling Formats specification, version 1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).
It records every element code, normal rounding interval, finite E8M0 scale
and witness value as an integer or a reduced rational.

## Where the error is largest

| Format | Bias | Least positive | Least normal | Greatest normal | Normal binades | Sharp relative error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E3M2 | 3 | 1/16 | 1/4 | 28 | 7 | 1/9 |
| E2M3 | 1 | 1/8 | 1 | 15/2 | 3 | 1/17 |

All 64 patterns in each format are finite. Two encode zero, one for each
sign. With $m$ fraction bits, the spacing in the binade starting at $2^e$
is $2^{e-m}$. It doubles at each successive binade. Subnormals share the
spacing of the first normal binade.

Consider adjacent positive normals $a,b$ and a magnitude $x$ between them.
Up to the midpoint the relative error $1-a/x$ increases. Beyond it
$b/x-1$ decreases. Both give $(b-a)/(b+a)$ at the tie, whichever endpoint
is even. Since the gap is constant within a binade, its first interval
alone attains the bound

$$
\frac{2^{e-m}}{2^{e+1}+2^{e-m}}=\frac{1}{2^{m+1}+1}.
$$

The unique maximising **normalised significands** are 9/8 and 17/16.
The maximum recurs at each power-of-two multiple in the normal range and
at its negative. The certificate checks all 27 E3M2 and 23 E2M3 intervals.
The bound applies from the least normal through the greatest finite
magnitude. Underflow and saturation have separate error behaviour.

The ratio of the error ceilings is $17/9$. At equal scale E3M2 reaches
$56/15$ times as high. Measuring the span from the least positive value to
the greatest gives $448$ against $60$, a ratio of $112/15$.

## What the shared scale guarantees

For a non-zero block let $M$ be its greatest absolute entry. The largest
representable power of two is $2^{e_{\max}}$, with $e_{\max}=4$ for E3M2
and $2$ for E2M3. The conversion in section 6.3 uses

$$
s=2^{\lfloor\log_2 M\rfloor-e_{\max}}.
$$

A finite scale byte $c$ denotes exactly $2^{c-127}$ for $0\leq c\leq254$.
Byte 255 denotes NaN. This implementation clips scale exponents to
$[-127,127]$ and uses unit scale for an all-zero block. Within those limits
the selected power of two incurs no rounding loss. The choice of scale
still determines which elements survive.

When the exponent fits, division by $s$ puts $M/s$ in
$[2^{e_{\max}},2^{e_{\max}+1})$. The top of this interval extends past the
last code. At unit scale **31 saturates to 28** in E3M2 and **63/8 saturates
to 15/2** in E2M3. In both examples scale 2 would cover the input. In
general the smallest covering scale is the first finite power of two at
least $M/F_{\max}$, if one exists. The kernels use the floor rule with
sign-preserving saturation and round to nearest with ties to even.

## Two blocks and a rounding obstruction

| Block | E3M2 scale | E3M2 MSE | E2M3 scale | E2M3 MSE |
| --- | ---: | ---: | ---: | ---: |
| One outlier | 1 | 0 | 4 | 31/2048 |
| Two rotated halves | 1/16 | 1/256 | 1/4 | 1/1024 |

With the outlier, the magnitudes differ by a factor of 128. After division
by four each small entry is 1/32, below the E2M3 zero threshold of 1/16.
Its relative error is 100%.

For the second block, pad $(77,0,0,1,2,-1,-1,0)/16$ with eight zeros and
apply the orthogonal Sylvester transform $H_{16}/4$. Repeat the result
twice. The 32 entries lie between 37/32 and 41/32. Each has absolute error
1/32 in E2M3. Twelve have error 3/32 in E3M2 and the rest have error 1/32.
These examples establish strict dominance in opposite directions for
specific inputs.

At unit scale $4353/4096$ lies just above the E2M3 midpoint $17/16$.
Direct rounding selects 9/8 (code 9), with absolute error $255/4096$.
Rounding to binary16 first lands exactly on the midpoint. The even code 8
then gives 1, increasing the error to $257/4096$.

## Packed arithmetic

The [C11 interface](native/mx.h) stores the scale first. Each group of four
codes occupies three bytes, least significant byte first, with the codes
starting at bits 0, 6, 12 and 18. This layout uses 24 payload bytes and
one scale byte, or $6+8/32=25/4=6.25$ bits per element.

* `quantise` accepts 32 signed integers in units of 1/4096 after scale
  removal. `encode` takes integers $x_i$ and a common exponent $k$ for
  values $x_i2^k$, selects the scale and packs the result. A sticky bit
  preserves which side of each midpoint a shifted input occupies.
* `decode` returns integers in units of $2^{-d}$, where $d=4$ for E3M2 and
  $d=3$ for E2M3. `pack` and `unpack` preserve both zero signs.
* `dot` takes two packed blocks of the same format. For scale bytes $a,b$
  it returns an integer coefficient and exponent $a+b-254-2d$. Their
  value is the coefficient times two raised to that exponent. The absolute
  coefficient is at most $32\cdot448^2=6\,422\,528$, so a signed 32-bit
  accumulator suffices. Either NaN scale makes the call return false.

For example, the following computes an exact E3M2 inner product after
quantising two integer arrays in units of 1/256.

```c
#include "mx.h"

bool inner(const int32_t x[32], const int32_t y[32], mx_product *result)
{
    mx_block a, b;
    mx_scalar.encode(MX_E3M2, x, -8, &a);
    mx_scalar.encode(MX_E3M2, y, -8, &b);
    return mx_scalar.dot(MX_E3M2, &a, &b, result);
}
```

## Reproduction

Run the default `check` target in the [Makefile](Makefile). It needs
Python 3.10 or later with its standard library, SHA-256 file utilities
and an x86-64 C11 toolchain with address and undefined behaviour sanitisers.
Full coverage requires AVX2 and AVX-512F. The harness reports partial
coverage on processors lacking either extension.

1. The [generator](generate.py) decodes bit fields. The independent
   [verifier](verify.py) builds each lattice by adding successive gaps
   and searches it by exact distance. Three isolated interpreter runs
   cover ordinary execution, optimisation and warnings treated as errors.
   Each regeneration must match the checked-in bytes. [SHA256SUMS](SHA256SUMS)
   also covers the source, documentation and licence.
2. The native tests compare scalar, AVX2 and AVX-512F results with the
   rational oracle, then repeat under both sanitisers. Each path checks
   8,192 quantised blocks and 16,384 packed dot products, including all
   4,096 ordered code pairs in each format. A separate sweep checks all
   $2^{24}$ four-code groups. For each format it checks every integer
   from $-131072$ to $131071$ in units of 1/4096, covering 262,144 inputs.
3. The mutation tests require a specific numerical or structural
   discrepancy for each of 18 generator faults, 23 native faults and
   12 alterations to the certificate. A build failure or a crash cannot
   count as a detection.
4. The benchmark reports the median process CPU time over seven trials
   per format and path. It rotates the order, checks the results and uses
   one thread over 2,048 block pairs. Speed-ups compare packed dot products
   with a scalar build whose automatic vectorisation is disabled.

[Apache-2.0 licence](LICENSE) · `WEIGHTS=0`
