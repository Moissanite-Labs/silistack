# Reproducing the checks

Use an x86-64 Linux system with AVX2 and AVX-512F, a C11 compiler with
the corresponding intrinsics and sanitiser runtimes, Python 3.10 or later,
GNU Make and sha256sum. There are no package downloads or third-party
Python dependencies. From the repository root run

```sh
OMP_NUM_THREADS=1 make check
```

The build enforces one thread and fails if either instruction set is
unavailable. The compiler must support the flags in the [Makefile](Makefile)
and run-time CPU feature detection. To repeat one part of the suite,
choose its target below.

| Target | Work |
| --- | --- |
| `make python` | Verify the manifest, regenerate and compare all eleven files and the manifest byte for byte, check the proofs and inject Python faults in three modes |
| `make native` | Build all three kernels with strict C11 diagnostics and replay the oracle |
| `make sanitize` | Repeat the replay and boundary tests with AddressSanitizer and UndefinedBehaviorSanitizer |
| `make mutations` | Compile and test each faulty kernel separately |
| `make bench` | Run the seven-trial decoder benchmark |
| `make generate` | Intentionally rewrite the ten frames, the certificate and their manifest |
| `make clean` | Remove compiled objects, executables and the generated replay corpus |

## Checking the evidence

The committed frames use hexadecimal text, with 32 bytes per full line.
The generator counts the original binary frames. The verifier reads
their bytes back from the text and recounts them. The full check writes
all ten raw files to `build/frames/` for direct inspection.

The three invocations use `python3 -I -B`, `python3 -I -O -B` and
`python3 -I -B -W error`. Checks raise explicit errors in all modes.
[Generation](generate.py) uses the [reference codec](rans.py).
[Verification](verify.py) reconstructs the source by inverting the index
permutation, then reads each lane separately by scanning cumulative
boundaries. It imports no codec code. The [entropy and interval
checks](bounds.py) compare integer products and endpoint bit patterns
independently of the routines that produced them.

For each 65,536-symbol source, position $i$ has rank
$(40503i+2333)\bmod 65536$. Ranks below 2,048 carry the rare symbol
for the (31, 1) source. The ternary source splits them equally, assigning
symbol 2 to ranks below 1,024. For (15, 1) the threshold is 4,096. Odd
multiplication makes the map a permutation. The separate collapse test
uses only symbol 1. See the [frame layout and proofs](PROOFS.md).

The [Python fault tests](tests/python_mutations.py) check 18 changes to
the source, 11 corrupt certificates and 14 damaged frames. They bypass
the manifest and require the expected error for each fault. The
[native tests](tests/native_mutations.py) compile six single changes
for each instruction path in both optimised and sanitised builds.
A successful build and an explicit replay
mismatch are required. A crash or a failed build fails the test suite.
The totals describe the injected faults only.

## Native replay

[The vector generator](tests/vectors.py) writes a temporary little-endian
corpus and the build checks its [digest](tests/corpus.sha256). The corpus
starts with eight bytes `RANS16V1` and a 32-bit frame count. Each record
contains the table exponent, digit width, alphabet size, frequencies, a
complete sixteen-lane frame, source symbols and a pair of states per
symbol. Each pair holds the reduced input and encoded output of the raw
state map. All fields outside the frame are unsigned 32-bit words.
The trace is test evidence and contributes no bits to the coded stream.

[Replay](native/replay.c) constructs the slot table and expands each
digit to a 32-bit element for indexed loads. A full decode must match
the source, end at 65,536 in every lane and consume every digit. A
second pass compares the state, cursor and symbol after each row and
replays the encode step on the reduced states. Separate tests cover
the largest 32-bit state and invalid inputs, including exhaustion of a
single lane. The reference codec also handles incomplete final rounds.

The scalar object disables tree vectorisation. Both vector decoders
use indexed slot loads and masked refills. With up to 256 slots, one
32-bit entry holds the symbol, residue and frequency minus one. Larger
tables use a second load for the residue. Restoring division in the
vector encode checks gives exact quotients and remainders for different
frequencies within one vector. No floating-point reciprocal is involved.

## What the timings measure

The first frame is a deterministic shuffle of 65,536 symbols whose
counts are 256 times (97, 61, 44, 27, 13, 9, 4, 1). It uses byte digits.
Each trial makes 128 complete calls on the same input, resetting the lane
states and cursors each time. This gives 8,388,608 decoded symbols per
trial. The timed section includes the decoder's input checks, compact
table preparation where used and symbol stores. File reading, digit
expansion and oracle comparisons occur outside it.

The paths rotate through the starting position over seven trials.
The program prints every process CPU time in clock ticks, the clock
frequency, the fourth sorted time and the ratio of the scalar median
to each median. Results depend on the processor and workload.
