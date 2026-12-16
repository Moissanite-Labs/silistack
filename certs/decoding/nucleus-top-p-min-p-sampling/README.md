# Exact certificates for Top-k, Top-p and Min-p sampling

With token probabilities $(1/2,3/10,1/5)$, applying Top-k with $k=2$ raises the first token's probability to $5/8$. A subsequent Top-p filter at $p=3/5$ therefore keeps just that token. Applying the filters in reverse order keeps both leading tokens, with probabilities $5/8$ and $3/8$.

This repository gives [proofs of 11 results and nine counterexamples](PROOFS.md) about decoding filters, renormalisation and sampling. The certificates use integers and reduced fractions throughout. They cover the order of filters, vocabulary permutations, temperature, entropy, typical sampling and the precise position of the first cumulative crossing.

## Where a boundary matters

* **Splitting the tail.** Divide each of the last two masses in $(12,8,4,4)$ into equal halves. At a relative threshold of $1/2$, Min-p keeps the first two tokens in both cases. At a cumulative threshold of $13/14$, Top-p changes the leading token's conditional probability from $3/7$ to $6/13$. Splitting a token that already qualifies for Min-p can also change its support.
* **Equal probabilities.** A fixed count can separate tokens with equal mass. Including the whole boundary group gives the same labelled law under every vocabulary permutation, at the possible cost of exceeding the requested count.
* **Rounding.** On a single six-token distribution, sequential binary32 addition changes the nucleus length from three to two at one threshold and from five to six at another. Every input and both thresholds are exactly representable.
* **Drawing a token.** Half-open intervals assign each cumulative boundary to the next positive interval. The frequencies are exact on a uniform grid when its size is a multiple of every reduced probability denominator.

## Reproduce the checks

Run the [`check` target](Makefile) from the repository root. The full run requires an x86-64 processor with AVX2 and AVX-512F, Python 3.10 or later, a C11 compiler with per-function instruction targets, address and undefined behaviour sanitisers, and a SHA-256 checksum utility. The scripts use only the standard library. All inputs are local. `WEIGHTS=0`.

The [generator](generate.py) reconstructs each file and [SHA256SUMS](SHA256SUMS) byte for byte. The [verifier](verify.py) checks the mathematical conditions independently. Both run in isolated, optimised and warnings-as-errors modes with bytecode generation disabled. The `regenerate` target rewrites the corpus explicitly.

| Certificate file | Records | Coverage |
| --- | ---: | --- |
| [Filters](data/filters.jsonl) | 1,104 | All 69 sorted distributions of eight units over one to six positions, each at 16 paired threshold settings |
| [Uniform laws](data/uniform.jsonl) | 45 | Five levels for each of nine vocabulary sizes up to 65,537 |
| [Temperature](data/temperature.jsonl) | 8 | Three inverse temperatures per family, with exact entropy comparisons and typical sets |
| [Counterexamples](data/obstructions.jsonl) | 7 | Composition, two tail refinements, two tie boundaries, typical order and an unaligned grid |
| [Binary32](data/rounding.jsonl) | 1 | An early and a late crossing with every rounded prefix recorded |

## Native verification

The [C11 kernels](native/kernels.h) accept sorted non-negative integer masses with a positive total of at most $2^{32}-1$. They return the nucleus length, the Min-p count, the retained mass and a zero-based sample index. The scalar build disables automatic vectorisation. Both vector paths use explicit intrinsics. The full check requires all three paths to run.

* The [native tests](native/check.c) compare 2,116,788 results with a wider integer reference on 8,192 distinct generated distributions and 771 boundary cases. Any differing bit fails the run.
* The [rational cross-check](cross.py) compares 128,112 results across the three implementations, including every aligned draw in the filter corpus. It also checks rejection of 16 malformed inputs. The native tests and cross-check run again under both sanitisers.
* The [certificate tests](mutate.py) inject 2,160 field changes and 18 executable source edits. The [native tests for faulty kernels](native/mutate.py) compile 18 further edits. Every mutation must be detected.

The `bench` target reports median CPU time over seven trials with `OMP_NUM_THREADS=1`. Each trial times 1,024 queries per operation on 32,768 sorted masses. The order of the three implementations rotates. The combined figure is the median of the four timings added within each trial. Speedups are relative to scalar execution on the same machine.

Licensed under [Apache-2.0](LICENSE).
