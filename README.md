# Exact FP8 certificates for E4M3FN and E5M2

Every byte has a row in the [E4M3FN](data/e4m3fn.jsonl) and [E5M2](data/e5m2.jsonl) tables.
Finite rows give the signed integer significand, binary exponent and reduced rational value.
The two zero encodings remain distinct. The bit layouts and conversion modes follow
[OFP8 revision 1.0, tables 2 and 3](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1#page=13).
Here E4M3FN denotes the finite-only E4M3 variant.

| Format | Zeros | Subnormals | Normals | Infinities | NaNs | Min positive | Min normal | Max finite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E4M3FN | 2 | 14 | 238 | 0 | 2 | 1/512 | 1/64 | 448 |
| E5M2 | 2 | 6 | 240 | 2 | 6 | 1/65536 | 1/16384 | 57344 |

## Reproduce

Use Linux, Python 3.10 or newer, Make, `sha256sum` and a C11 compiler with address and undefined behavior sanitizers. Python uses only the standard library.

```sh
make check
make bench
```

`make check` sets `OMP_NUM_THREADS=1`, verifies [SHA256SUMS](SHA256SUMS), regenerates all five files in memory and runs the Python checks under `-I -B`, `-I -O -B` and `-I -B -W error`.
It builds strict C11, a forced scalar binary and an ASan/UBSan binary.
The native tests run each available backend. Unsupported SIMD paths report a skip.
`make regen` rewrites the data and manifest. `make clean` removes local build outputs.

## Results

- **Rounding.** All 502 finite codes round-trip under both policies. All 249 adjacent nonnegative midpoints choose the even code. The tests also check both signs, offsets of ±2⁻³⁰ and the two overflow thresholds.
- **Precision and range.** On shared normal inputs through 448, the usual relative error bounds are 1/16 and 1/8. The sharp maxima are 1/17 and 1/9. The E5M2 normal span is 32,768 times larger.
- **Casts and products.** In each format, 136 finite codes cast exactly to the other format, counting both zero signs. Four ordered 256 × 256 product grids cover every byte pair. Every finite product is exact in binary32.
- **Accumulation.** An E4M3FN dot of length 256 needs up to 45 signed bits on the 2⁻¹⁸ grid. A signed 64-bit accumulator guarantees exactness through 175,304,787 terms. Python uses unbounded integers.
- **Swamping.** After 16 sequential additions of 1/8, E4M3FN reaches 2 and stays there. The exact sum of 256 terms is 32. With 32 copies of 1, sequential addition stalls at 16.
- **Scaling.** One shared scale loses eight nonzero inputs to underflow in E4M3FN and four in E5M2 on the supplied tensor. With blocks of four, no nonzero input rounds to zero.

[Proofs and counterexamples](PROOFS.md) give the domains, bit patterns, overflow rules, scaling policy and accumulator limits.

## Python interface

```python
from fractions import Fraction
from fp8 import E4M3FN, decode_e4m3fn, encode_e4m3fn, encode_e5m2

encode_e4m3fn(decode_e4m3fn(0x80))           # 0x80
encode_e4m3fn(Fraction(4863, 4096))          # 0x39
encode_e4m3fn(465, saturate=False)           # 0x7f
encode_e5m2(61440, saturate=False)           # 0x7c
E4M3FN.dot([0x20] * 256, [0x38] * 256)      # Fraction(32, 1)
E4M3FN.quantize_blocks([1, Fraction(1, 3)], size=2)
```

The encoders accept `int`, `Fraction` or a decoded record and default to saturation.
Pass the record to preserve a zero sign. Its `value` field holds a `Fraction` for finite values and `None` for specials.
`dot` takes equal-length finite byte sequences and accepts an optional second format as `other`.
Each quantized block returns its power-of-two scale, bytes and reconstructed rational values.

## Independent checks

| Component | Method |
|---|---|
| [Producer](fp8.py) and [generator](generate.py) | Walk successive spacings, bisect the lattice and compare exact distances. Multiply rational pairs for the product records. |
| [Table oracle](verify_tables.py) | Extract bit fields, divide the scaled significand and test the remainder and parity. |
| [Algebra oracle](verify_algebra.py) | Build integer grids, recompute every product and dot, search all rounding candidates and verify scales. |
| [Witnesses](verify_witnesses.py) | Check binary16 and binary32 bit patterns, exact error extrema, underflow and sequential sums. |
| [Native engine](native/engine.h) and [verifier](native/check.c) | Compare scalar, AVX2 and AVX-512F kernels against a separate integer reference. [Compare native output](tests/cross.py) with the JSONL records. |

The three Python oracles import no project code. The native verifier builds its own reference without reading the datasets.

[The C interface](native/engine.h) uses signed 64-bit integers in units of the minimum subnormal for decode and half that unit for encode. The half-unit grid represents every midpoint exactly. A hint byte carries the sign of an input zero.
On x86, per-function target attributes and runtime CPU feature checks select AVX-512F, AVX2 or scalar. The dot kernels widen products before reduction and use scalar tails.
The suite injects 25 data corruptions, five Python source changes, six C source changes on a fully supported CPU and 17 C output faults per backend. It requires the expected diagnostic for each source mutation.

`make bench` measures packed decode, encode and exact E4M3FN dot products.
Each batch has 16,384 elements. The harness doubles repetitions until a warm-up takes at least 4 ms and reports the median of seven trials in ns per element and speedup over scalar.
Only timing calculations use floating point. Results depend on the processor, compiler and load.

[Apache License 2.0](LICENSE)
