# NF4 quantisation and frozen low-rank updates

NF4 represents zero exactly and places more levels near the centre of the
range. On the two bell curves below it more than halves the mean squared
error of uniform INT4. On a uniform interval the ordering reverses.
Sharing a second scale can also carry an outlier's effect across a block
boundary.

[The certificates](data/certificates.json) contain nine theorems and nine
counterexamples. All proof arithmetic uses integers and rational numbers.
The C11 kernels exercise the corresponding binary32 computations.

**WEIGHTS=0** · All inputs are synthetic. The checks run offline.

## Reproduction

Use the `check` target in the [Makefile](Makefile) on x86-64 Linux with
Python 3.10 or later, its standard library, a C11 compiler supporting x86
intrinsics and function target attributes, and the address and undefined
behaviour sanitisers. The build also needs byte comparison and SHA-256
utilities. Full coverage requires AVX2 and AVX-512F. On other processors
the harness reports each unavailable path and counts skipped mutations.

The target validates `SHA256SUMS`, regenerates the data byte for byte and
runs the verifier in isolated, optimised and warnings-as-errors modes.
It also runs the mutation tests, a rational replay of native results, both
native builds and a single-thread benchmark. The `bench` target repeats the
timings and `clean` removes build products.

## From normal quantiles to four bits

[The stored table](formats.py) consists of 16 binary32 values interpreted
as exact dyadic rationals. Its anchors are `q[0] = −1`, `q[7] = 0` and
`q[15] = 1`. Seven entries are negative and eight are positive.

To check the link with the normal distribution, reflect the negative side
and use probabilities

$$
p_j = \tfrac12 + \left(\tfrac{9677083}{10000000}-\tfrac12\right)j/d,
\qquad j=1,\ldots,d.
$$

Use $d=7$ on the negative side and $d=8$ on the positive side.
[The quantile verifier](quantiles.py) brackets each positive normal
quantile in a cell of width $2^{-32}$. Alternating sums bound the
integral of the unnormalised density and Machin's identity bounds π.
Squaring positive quantities avoids evaluating a square root. After
division by the outer quantile, every stored magnitude is within
$2^{-23}$ of its ideal value. This bound distinguishes the finite table
from the underlying real quantiles.

Every gap is positive. The exact decision boundary is
$m_k=(q_k+q_{k+1})/2$. Ordered levels make every other level farther
away at that boundary. Ties go to the lower index throughout.

For uniform INT4 the levels are $(2k-15)/15$ for $0\leq k<16$.
They give zero a signed error of $-1/15$ under this tie rule. More
generally, negation pairs all non-zero members of a symmetric set.
Including zero gives $2p+1$ distinct levels for $p$ pairs. A
four-bit code therefore has to give up a distinct level or symmetry to
represent zero exactly.

## When the ordering reverses

The scale is fixed at one for both tables. Values outside the interval
clip to its endpoints. The table shows mean squared errors truncated to
nine decimal places. The verifier compares the full fractions, finding
the nearest level by distance for each mass point.

| Distribution | NF4 | Uniform INT4 |
| --- | ---: | ---: |
| Discrete Gaussian | 0.000627488 | 0.001767100 |
| Centred binomial | 0.000593890 | 0.001533608 |
| Uniform grid | 0.002896175 | 0.001470176 |
| Uniform interval | 0.002912134 | 0.001481481 |
| Two equal masses at ±4/5 | 0.008355791 | 0.004444444 |
| Truncated inverse square | 0.000611717 | 0.000115500 |
| Infinite power-law mixture | 1.250305858 | 1.250057750 |

* The Gaussian assigns mass proportional to $(15/16)^{j^2}$ at
  $j/16$ for $-16\leq j\leq16$. The binomial uses
  $(j-32)/32$ with mass $\binom{64}{j}/2^{64}$.
* The uniform grid has 129 points from −1 to 1. On the continuous
  interval each gap of length $h$ contributes $h^3/24$ after
  integrating both half-cells with density one half.
* The inverse-square law uses odd $j$ from −15 to 15, locations
  $j/16$ and masses proportional to $1/j^2$. The final mixture
  gives this law half the probability. The other half takes a fair sign
  and integer magnitude $n\geq1$ with probability
  $18/[n(n+1)(n+2)(n+3)]$. Both grids incur loss $(n-1)^2$ there.
  The remaining probability and loss from $n$ onwards have common
  denominator $n(n+1)(n+2)$ and respective numerators 6 and
  $18n^2-9n+6$. Subtracting consecutive terms verifies the two sums
  by telescoping. Their totals are 1 and 5/2.

These comparisons depend on the distribution and the fixed range.
Rescaling a block containing only ±4/5 by its own maximum would instead
give both tables zero error.

## Scale storage and isolation

A full group holds 256 blocks of 64 weights. The
[double quantisation budget](https://arxiv.org/abs/2305.14314) counts
only the packed codes and scales, excluding padding, headers and offsets.

| Bits per weight | One scale per block | Two levels |
| --- | ---: | ---: |
| Packed weights | 4 | 4 |
| Block scale | 32/64 | 8/64 |
| Group scale | 0 | 32/16384 |
| Metadata | 1/2 | 65/512 |
| Total | 9/2 | 2113/512 |

The saving is **191/512 = 0.373046875 bits per weight**. This removes
191/256 of the metadata, or about 74.6%.

For independent absolute maxima, changing entry $p$ can affect only
outputs in its block. Every other block reads exactly the same values,
so its maximum, codes and reconstruction stay fixed. Even a short final
block contains at most 64 entries. An all-zero block decodes to zero.

Replace entry 83 of 193 ones by 64. With block scaling, 64 outputs change.
With a single tensor scale, all 193 change. The outlier itself is exact
in both cases, leaving 63 and 192 inexact neighbours respectively.

The native layout uses an uncentred, non-negative finite
[E4M3 scale](https://arxiv.org/abs/2209.05433) multiplied by a binary32
group factor. Codes 0 through 126 span zero to 448, including subnormals.
If the factor is the group maximum divided by 448, raising one block's
maximum from 7/8 to 458752 changes the factor from 1/512 to 1024.
An untouched block's scale of 7/8 then rounds to zero. Independent
first-level isolation does not extend to a recomputed shared factor.

For a true scale $s$, normalised weight $q$ and their rounded values,

$$
\hat s\hat q-sq=s(\hat q-q)+\hat q(\hat s-s).
$$

The verifier checks all four bilinear coefficients. The triangle inequality
gives $|\hat s\hat q-sq|\leq |s|\epsilon_q+|\hat q|\epsilon_s$
whenever the individual errors are bounded by the corresponding epsilons.
One witness attains equality with both errors non-zero. This bound covers
the exact product of rounded inputs. The native replay also rounds the
product itself.

## Low-rank updates

Write $W$ for the decoded frozen base. Distributing the product and
exchanging the two finite sums gives

$$
(W + (\alpha/r)BA)x = Wx + (\alpha/r)B(Ax).
$$

[The adapter check](adapter.py) uses three packed rows of length 64,
rank two and gain 3/2. It checks every coordinate vector and a dense input.
Merging the update and quantising afresh changes entry (0, 0) from
−97/128 to −1576823895/2147483648. The dense output changes too.

## Binary32 decisions and native checks

Two exact rational inputs lie on boundaries 0 and 12. Converting the
weight to binary32 and dividing by the block maximum moves each decision
up one bin. Three further cases isolate division with already representable
operands. For instance, dividing 12016223/33554432 by 9 gives an exact
ratio just above boundary 7. Binary32 lands exactly on that boundary,
changing index 8 to 7. The other two divisions cross their boundaries
strictly. All five results are checked in C.

The distinction matters. If a quotient of two finite binary32 operands
is dyadic, the odd part of the denominator must divide the odd part of
the numerator. At most 24 significant bits remain. An exact quotient
equal to one of these midpoints is therefore representable whenever
both operands were already binary32.

[The kernels](native/nf4.h) unpack the low nibble first, reconstruct the
block scale and apply a 16-entry lookup table. Each block produces 64
indices, a scale, 64 weights and a dot product. Every multiplication and
addition rounds to nearest with ties to even. Sum strides are 32, 16, 8,
4, 2 and 1. The scalar baseline disables automatic vectorisation and
all paths disable contraction.

* Each available path is compared bit for bit with an independent
  recursive reference over 8,192 blocks, or 524,288 weights. The harness
  checks every packed byte value and rejects all 129 invalid scale codes.
* [Rational replay](crosscheck.py) checks 512 blocks across two groups,
  including intermediate rounding and both signs of zero.
* Sixteen algorithm changes and twenty corrupted certificates must each
  fail for the intended reason. The sanitised build injects twelve native
  faults and checks the affected output fields.
* Seven CPU-time trials rotate the order of the paths with
  `OMP_NUM_THREADS=1`. Each trial runs 512 passes over 1,024 blocks.
  Speedups divide the scalar median by each path's median. Timings depend
  on the processor and compiler.

## Licence

[Apache-2.0](LICENSE)
