# Reproducing the results

The full run requires a 64-bit x86 system with AVX2 and AVX-512F enabled,
a C11 compiler with the corresponding intrinsics and address and undefined
behaviour sanitisers, Python 3.10 or later, GNU Make and the usual comparison
and SHA-256 utilities. The reference build uses GCC on Linux. No downloads,
installed Python packages or network access are needed.

```sh
OMP_NUM_THREADS=1 make check
make clean
```

The default target runs the following stages in order. Each is also a
separate build target. An unsupported processor stops the native tests
before any vector code runs.

| Target | Checks |
| --- | --- |
| `exact` | Generate and verify the certificates in three isolated modes. Compare every byte and the SHA-256 manifest. |
| `native-check` | Run the optimised and sanitised executables against the same deterministic corpus and boundary cases. |
| `mutations` | Compile and run nine faulty kernels in each build configuration. |
| `benchmark` | Measure the optimised implementations using a single thread. |

## Certificates

On machines without the vector extensions, `make exact` runs the complete
rational suite. The three invocations use `python3 -I -B`, `python3 -I -O -B`
and `python3 -I -B -W error`. Regeneration goes into separate build directories
and leaves the tracked files untouched. To verify just the stored bundle
or write a new copy, use

```sh
python3 -I -B certify.py
python3 -I -B certify.py --generate build/copy
python3 -I -B certify.py --verify build/copy
```

A rational number is a pair of coprime integers with positive denominator.
Each binary32 word is a hexadecimal string. The verifier checks the
mathematics before comparing the canonical serialisation and hashes.
The 19 quantisation, 31 packing and 10 binary32 mutations go through
the mathematical checks alone. They include each of the 13 illegal bytes.

## Native checks

The [interface](native/ternary.h) takes contiguous packed rows and a
symmetric signed eight-bit activation vector. The result of either
matrix operation is a signed 32-bit sum per row. The caller supplies
disjoint buffers and applies the outer scale. Discard the output if a
function returns false.

The scalar translation unit disables automatic vectorisation. The other
two are compiled separately, with the BW, DQ and VL extensions explicitly
disabled for the AVX-512F unit. The direct vector kernels transpose
activations in blocks of 256 packed positions and select signs for eight
or sixteen packed bytes at a time within a single matrix row.
The lookup kernels share 64 tables at a time across the matrix rows.

The independent fixture generator computes products before packing. It
covers every valid byte in every position of a 32-byte row, the rational
example, both binary32 witnesses, partial bytes, block boundaries and
mixed and extreme activations. The harness compares 2,012,906 unpacked
trits and both matrix products per implementation. A separate test reaches
both signed extremes of the safe dot product at maximum width. It checks
that the next width is rejected before reading the input buffers.

Each illegal byte is injected at two positions. Four corrupt padding
cases and one activation of −128 bring the total to 31 input mutations.
A mutation counts only when every applicable path rejects it. The nine
source mutations cover unpacking, the direct sum and lookup accumulation
in each implementation. Each must compile and cause a numerical mismatch
in the intended implementation. A crash or compilation failure fails
the suite. Repeating a case under the sanitisers counts it only once.

## Timing

Each operation has a warm-up followed by seven trials of twelve complete
512 × 2,560 matrices using the same synthetic data. The implementation
order rotates between trials. Process CPU time includes input validation,
activation layout and table construction. Fixture generation and output
comparison fall outside the timed interval. Each speedup divides the
scalar median by the corresponding vector median for the same operation.
Results depend on the processor, compiler and system load.
