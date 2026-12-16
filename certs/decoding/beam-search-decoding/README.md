# Exact decoding certificates

A wider beam can return a lower score. In one binary tree, width one
finds a leaf of probability $139/1000$. Width two explores a second branch
whose children displace the winning prefix, then split. Its best surviving
leaf has probability $130/1000$. Every leaf has the same length.

The [beam certificates](docs/beam.md) distinguish this loss from a second
failure caused by comparing completed paths with live prefixes under a
length penalty. The [sampling certificates](docs/sampling.md) give exact
counterexamples for truncation order, tie policies, repetition penalties
and rounded cumulative sums. The [C11 engine](docs/native.md) checks
integer decoding operations across scalar, AVX2 and AVX-512F implementations.

## Verify

Run from the repository root on Linux with Python 3.10 or later, Make,
`sha256sum`, `cmp` and a C11 compiler supporting the target attributes,
AddressSanitizer and UndefinedBehaviorSanitizer.

```sh
make check
```

The tests run serially and need no downloads. The build checks [SHA256SUMS](SHA256SUMS),
regenerates each dataset under `build/`, compares bytes, verifies the
certificates and tests deliberate faults. Python runs with `-I -B`,
`-I -O -B` and `-I -B -W error`. The native tests run both optimised and
sanitised. Runtime dispatch reports unsupported vector paths as skipped.

| Dataset | Records | Independent checks |
| --- | ---: | --- |
| [Beam](data/beam.jsonl) | 8 | 89 prefix products, 72 search traces, seven stopping decisions |
| [Sampling](data/sampling.jsonl) | 461 | 450 truncations, two ties, two compositions, three sign cases, four rounding flips |
| [Native](data/native.jsonl) | 32 | 1,756 lanes, then 2,048 additional deterministic stress cases |

`make bench` reports median CPU time and speedups against scalar for the
filtering and beam kernels. `make regenerate` rewrites the tracked datasets
and their hashes. `make clean` removes generated build products.

## What the certificates establish

- **Search.** Greedy misses a unique maximum-probability sequence on a
  binary depth-two tree. Width two fails at binary depth three and at
  ternary depth two. Width three recovers both optima.
- **Length.** Dividing log probability by $((5+|y|)/6)^\alpha$ can reverse
  prefix rankings after a common suffix. Separating finished hypotheses
  prevents one form of eviction. It gives no general guarantee that
  increasing beam width improves the result. Safe stopping uses an upper
  bound on every surviving completion.
- **Truncation.** Conditioning on a retained mass $M$ costs exactly $1-M$
  in total variation. Permuting tied scores can change token identity but
  preserves $M$. Keeping an entire boundary tie can increase $M$.
  Min-$p$ decisions survive positive uniform rescaling.
- **Ordering and precision.** Swapping nucleus with top-$k$ or temperature
  changes the example distributions by total variation $2/5$ or $4/13$,
  respectively. Dividing a negative repeated logit raises its probability
  when competitors stay fixed. Sequential binary32 and bfloat16 addition
  can each retain one token too many or too few.

The generators and verifiers share no implementation code. The search
checker compares rational products by integer powers. The sampling
checker counts outranking tokens or mass. Only the rounding tests use
floating point to reproduce a specified arithmetic format. The native
oracle recomputes each integer result independently of the kernels.
Finite tests establish agreement on the checked inputs. The linked proofs
state which properties extend beyond them.

[Apache-2.0](LICENSE)
