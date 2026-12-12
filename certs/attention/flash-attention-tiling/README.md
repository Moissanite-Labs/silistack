# FlashAttention tiling certificates

Dense attention, streamed FlashAttention and split-KV FlashDecoding give
the same output for integer logits and exact rational powers $b^{s_{ij}}$.
The verifier compares the maximum, mass, weighted value sums and output
with zero tolerance. Separate witnesses show where low precision breaks
these identities.

## Run

Use Python 3.10 or newer, Make and a C11 compiler with AddressSanitizer
and UndefinedBehaviorSanitizer on Linux. Python needs only the standard
library. The native engine always runs scalar code and checks AVX2 and
AVX-512F when the processor and operating system support them.

```sh
make check
```

This command sets `OMP_NUM_THREADS=1`, builds the optimized and sanitized
engines, runs isolated Python in normal, optimized and warnings-as-errors
modes, and prints single-thread timings. A mismatch exits nonzero.
`make bench` repeats the benchmark. `make generate` rewrites the four
JSONL files and `SHA256SUMS`. Verification checks both the hashes and
byte-for-byte regeneration without rewriting the inputs.

## Results to reproduce

| Check | Coverage per run |
| --- | --- |
| [Online and split-KV proofs](docs/attention.md) | 1,408 tile grids, 26,504 tree reductions, 172 dense and affine row checks each |
| [Causal ring schedules](docs/ring.md) | 80 simulations, 43,336 valid pairs, exact per-hop counts and dense outputs |
| [Precision obstructions](docs/precision.md) | 6 witnesses, 64,384 rounding intervals checked in both signs |
| [Native integer kernels](docs/native.md) | 493 cases per available backend, 341,236 active pairs, 2,026 skipped blocks |
| Python to C comparison | 462 requests, 5,082 rows, 189,252 integers |
| Fault injection and rejection | 74 Python checks including the stream interface, 10 C mutations per backend |

## Scope

- The rational tests use bases $2$, $3/2$ and $5/4$. They check row
  shifts, convex bounds, affine value maps, non-dividing tiles and
  reordered merge trees. The C engine uses base two and an active score
  span of at most 32 per row. Its scaled state fits in signed 64-bit lanes.
- Causal work counts include the diagonal. For $m=L/P$ consecutive queries
  per rank, peak work divided by mean work is $((2P-1)m+1)/(Pm+1)$.
  The limit at fixed $P$ is $(2P-1)/P$. Pairing chunks $r$ and $2P-1-r$
  gives exactly $L(L+1)/(2P)$ pairs per rank when $2P$ divides $L$.
  This measures arithmetic work, independent of communication time.
- The overflow proofs bound the natural exponential at 12 in binary16
  and 89 in bfloat16. Max subtraction fixes both examples. A fully masked
  row still has zero mass. Other traces show a late maximum erasing a
  contribution and signed cancellation changing the result across trees.

Licensed under [Apache-2.0](LICENSE).
