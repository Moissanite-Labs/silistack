# Reproducing the results

Run the complete suite from the repository root.

```sh
OMP_NUM_THREADS=1 make check
```

The full run needs an x86-64 host with AVX2 and AVX-512F enabled,
a C11 compiler with the corresponding intrinsics, CPU feature detection
and address and undefined behaviour sanitisers, Python 3.10 or later,
GNU Make, `cmp` and `sha256sum`. The reference build uses GCC on Linux.
The tests require no network access, third-party Python packages,
external data or trained weights. A missing instruction set fails the
native check. The exact proofs can run separately on other architectures.

| Command | Work performed |
| --- | --- |
| `make proofs` | Rebuild and verify every certificate in three isolated modes, check the digests, rounding grids and integer ranges |
| `make native` | Build and test the optimised and sanitised kernels against both references |
| `make mutations` | Run the Python, certificate and compiled kernel mutations |
| `make bench` | Check the optimised kernels and measure their CPU times |
| `make regenerate` | Intentionally replace the checked-in certificates and manifest |
| `make clean` | Remove local build products |

## Rebuilding the evidence

The proof target runs [the generator](proofs/generate.py) and
[the verifier](proofs/verify.py) with each of `python3 -I -B`,
`python3 -I -O -B` and `python3 -I -B -W error`. This keeps the
environment isolated and checks that optimisation cannot remove the
proof conditions. The last run treats warnings as errors.

The default generator destination is `build/regenerated`. The verifier
checks the committed data mathematically and compares the complete
inventory, certificate bytes and [SHA-256 manifest](SHA256SUMS) with
the regenerated files. Integers are JSON integers. Reduced fractions
are strings of the form `p/q` with a positive denominator. Decoding
followed by canonical encoding must recover the original bytes.

[Additional checks](tests/exactness.py) test rounding at the midpoint
between every adjacent pair of finite non-negative binary16 numbers,
reflect the midpoints through zero and sample the ends of every finite
binary32 exponent range. The proof code uses exact arithmetic. Only
the timing report converts clock ticks to floating-point values.

## Native comparisons

[The batch interface](native/kernels.h) takes a multiple of 16 cases.
Each row-major component occupies a contiguous run of cases, so a
vector holds independent tiles or matrices. Inputs lie in $[-127,127]$.
Output storage must be disjoint from the inputs. The C11 build compiles
[the same kernel definitions](native/kernels.c) three times. The scalar
build disables automatic vectorisation with `-fno-tree-vectorize`.
The vector builds use `-mavx2` and `-mavx512f`, respectively.

For $d$ spatial dimensions the maps $B^\top$ and $2G$ have maximum
absolute row sums 2 and 3. At the transformed product the magnitude is
at most $6^d\cdot127^2$. Each application of $A^\top$ contributes
another factor of at most 3. The resulting $18^d\cdot127^2$ fits in a
signed 32-bit lane for $d\le2$. The polynomial identity guarantees an
exact final division by $2^d$, including for negative outputs. The vector
code uses arithmetic shifts. For Strassen, each linear form has magnitude
at most 254. A 2 × 2 block product entry has magnitude at most
$2\cdot254^2$, with at most four such terms in a recombination.

[The corpus generator](tests/corpus.py) applies the certificate matrices
in integer arithmetic. It covers all input basis pairs, constant extremes,
alternating signs and deterministic dense inputs, totalling 8,192 cases
per operation. [The native driver](native/check.c) independently evaluates
the direct sums in 64-bit integers. For each implementation it counts
the differing bits against each reference across all outputs. Equality
to the same two references also checks agreement between implementations.
Both the optimised and sanitised builds must report zero differences.
These finite implementation tests supplement the universal algebraic
proofs.

## Faults and timing

The [Python tests](tests/python_mutations.py) start with pristine controls.
They change 16 pieces of source individually, including four changes
tested by targeted arithmetic probes, and corrupt 12 certificate values.
Each must fail for its expected mathematical reason. The
[native tests](tests/native_mutations.py) apply eight source changes
to each of three implementations separately. One reverses an entire
block product. The symbolic counterexample in the proof changes a
single expanded term. A native mutant must build successfully, run to
completion and cause numerical disagreement in exactly the affected
kernels. A crash or compilation failure fails the suite. The reported
kill rates apply to these 52 injected faults.

The benchmark uses one thread and process CPU time. Each trial warms
the kernel, then times calls on the same 1,024 dense cases. The three
operations use 8,192, 2,048 and 1,024 calls per trial respectively.
The order of the three implementations rotates. After every trial the
driver checks the outputs against the oracle outside the timed region.
It divides the median of seven trial times by the number of cases and
reports nanoseconds per case and speedup over the scalar version of
that algorithm. These are repeated in-memory batches. They exclude data
packing, test generation, compilation and storage costs.
