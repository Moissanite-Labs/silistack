# Exact microscaling certificates

This repository checks low-precision floating-point encodings, rounding decisions
and packed dot products with integer and rational arithmetic. A Python oracle
generates 3,224 records. An independent C11 verifier reconstructs the 3,203
lattice and block records. The other 21 records give error bounds and numerical
witnesses that Python recomputes exactly.

## Run the checks

Use Python 3.10 or later, GNU Make, a C11 compiler with address and undefined
behavior sanitizers, and the usual Linux build tools. No packages, network access
or input tensors are needed. The build sets `OMP_NUM_THREADS=1` and `WEIGHTS=0`.

```sh
make check       # integrity, all Python modes, C verification and sanitizers
make bench       # single-threaded block dot products
make verify      # replay just the certificate files
```

`make test` runs every Python file under `-I -B`, `-I -O -B` and `-I -B -W error`
and compares standard output byte for byte. The suite includes 21 unit tests,
125 distinct source mutations and 730 corruptions of the two tabular files.
All mutants must change a checked result. Both readers must reject every
corruption. A compiler error or a crash fails the suite.

## Encodings and rounding

| Format | Codes | Finite codes | Distinct finite values | Least positive | Maximum | Nonfinite codes |
|---|---:|---:|---:|---:|---:|---|
| E2M1 | 16 | 16 | 15 | 1/2 | 6 | none |
| E2M3 | 64 | 64 | 63 | 1/8 | 15/2 | none |
| E3M2 | 64 | 64 | 63 | 1/16 | 28 | none |
| E4M3 | 256 | 254 | 253 | 1/512 | 448 | 2 NaNs |
| E5M2 | 256 | 248 | 247 | 1/65536 | 57344 | 2 infinities, 6 NaNs |
| E8M0 | 256 | 255 | 255 | 2⁻¹²⁷ | 2¹²⁷ | 1 NaN |

E2M1 represents both signs of 0, 1/2, 1, 3/2, 2, 3, 4 and 6. The two zero
encodings map to the same rational. E4M3 reserves `0x7f` and `0xff` for NaN
and has no infinity. E8M0 byte `e` means `2**(e - 127)` for 0 through 254,
with `0xff` reserved. Finite decoding rejects every special code.

The oracle checks all 890 adjacent finite intervals. Round-to-nearest-even
(RNE) selects the endpoint with an even low bit at an exact midpoint. For
E8M0 we define parity on the stored exponent byte. Stochastic rounding (SR)
returns an exact two-point distribution for **any rational inside the finite
range**. A finite-valued distribution cannot be unbiased outside that range.
`sample` accepts a uniform integer draw function such as `Random.randrange`.

```sh
python3 -I -B - <<'PY'
import sys
from fractions import Fraction
sys.path.insert(0, "src")
from microscale import E2M1, E4M3, MXFP4
x = Fraction(81, 64)
y = E4M3.decode(E4M3.rne(x))
print(E2M1.decode(E2M1.rne(x)), y, E2M1.decode(E2M1.rne(y)))  # 3/2 5/4 1
print(E2M1.sr(x))  # codes 2 and 3, probability 17/32 for code 3
packet = MXFP4.encode([6] + [Fraction(2, 31)] * 31)
print(packet.hex(), MXFP4.decode(packet))
PY
```

## Block policies and sharp error bounds

MXFP4, both MXFP6 layouts and both MXFP8 layouts use 32 elements per E8M0
scale. NVFP4 here uses 16 E2M1 elements, a positive finite E4M3 scale and a
tensor multiplier fixed at one. The tests cover every positive scale code
in every layout. The packed records round-trip byte for byte because a full
scale extremum fixes the scale and the probes avoid negative zero. In general
re-encoding decoded rationals can change a scale or the sign of zero.

The default `cover` policy chooses the smallest positive scale that fits the
peak without clipping. An all-zero block uses scale one. Excessive peaks
raise an error. For MX, `policy="ocp"` implements the power-of-two rule in
[OCP MX v1.0, §6.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/).
It clamps the scale exponent to the available range and saturates the elements.
The two policies can disagree.

For either FP4 layout with scale *s*, these are the exact maxima under RNE
for inputs within the covered range.

| Input magnitude | Absolute error | Relative error | One input attaining both |
|---|---:|---:|---:|
| 0 < `abs(x)` < *s* | *s*/4 | 1 | *s*/4 |
| *s* ≤ `abs(x)` ≤ 6*s* | *s* | 1/5 | 5*s* |

The first row includes underflow to zero. At zero the absolute error is zero
and relative error is undefined. [Certificate details](CERTIFICATES.md) give
the proof, all other element bounds, and the exact file formats.

## What the witnesses show

- **Double rounding.** Direct E2M1 rounding sends 81/64 to 3/2. E4M3 first
  sends it to 5/4, a tie that E2M1 resolves to 1.
- **Headroom and order reversal.** Increasing a peak from 6 to 49/8 changes
  the covering E8M0 scale from 1 to 2. The minimum step doubles for all 32
  lanes. A different lane increases from 3/8 to 7/16 while its reconstruction
  falls from 1/2 to 0. A covering E4M3 scale of 9/8 reconstructs 7/16 as 9/16.
  Fixed-scale rounding remains monotone. The OCP rule keeps scale 1 here.
- **Overflow.** At 61440, saturating E4M3 returns 448. E5M2 in overflow mode
  returns positive infinity, while saturating E5M2 returns 57344.
- **Invalid claims.** The verifiers reject an odd endpoint at a tie and all
  attempts to treat a reserved encoding as finite.

### When a Hadamard transform helps

For the unnormalized Walsh–Hadamard matrix *H* of order 32 the inverse is
*H*/32. All errors below are sums of squares after reconstruction in the
original coordinates.

| Input | Forward transform | Nonzero lanes lost to raw rounding | Raw error | Transformed error | Ratio |
|---|---|---:|---:|---:|---:|
| (5, 0, …, 0) | *H* | 0 | 1 | 1 | 1 |
| (5, 0, …, 0) | (3/16)*H* | 0 | 1 | 1/9 | 9 |
| (6, 2/31, …, 2/31) | *H* | 31 | 4/31 | 1/248 | 32 |

A single spike already has 31 zeros. Its transformed magnitudes are uniform,
so *H* alone preserves the squared reconstruction error. The extra gain in
the second row changes the quantization grid. In the third row, 31 genuine
nonzero values disappear under raw scaling. The **32×** improvement is
specific to this input. There is no general guarantee of improvement.

## Native dot products

[The C interface](csrc/dot.h) takes separate scale and payload arrays and
supports partial final blocks. `mx_dot` dispatches to scalar, AVX2 or
AVX-512F code for packed E2M1 and byte E4M3. `mx_reduce` sums the resulting
dyadics exactly across blocks. Invalid encodings produce an error. The
kernel never rounds to a hardware floating-point type.

The Python comparison covers 488 vectors and 66,748 blocks per supported
path, including every ordered pair of finite element encodings. It checks
both integer fields and the full reduced result, plus 1,050 cancellation
cases. Scalar, AVX2, AVX-512F and automatic dispatch all gave zero mismatches
on the reference run. Unsupported paths are skipped.

| Format | Scalar Gproducts/s | AVX2 Gproducts/s | AVX-512F Gproducts/s | Speedups over scalar |
|---|---:|---:|---:|---:|
| MXFP4 | 1.644 | 6.999 | 7.085 | 4.26× / 4.31× |
| MXFP8 E4M3 | 0.324 | 2.741 | 3.686 | 8.46× / 11.37× |

These are local measurements with a C11 optimizing build at `-O3` on x86-64.
Each entry is the median CPU time of seven trials converted to throughput.
A trial calls `mx_dot` 128 times on 131,072 elements in memory. Timing
excludes allocation, input generation and cross-block reduction. Results
depend on processor, compiler and system load.

## Reproduction and license

`make regenerate` rewrites the three data files. `make integrity` checks
SHA-256 digests and, in a checkout, confirms coverage of every tracked
file except the manifest itself. After reviewing and staging intentional
changes, run `make hashes` to refresh the manifest. `make clean` removes
the local build directory.

Released under [Apache-2.0](LICENSE).
