# Prefix sharing in a radix KV cache

A causal prefill can reuse a prefix if each row depends only on the tokens and positions through that row. A lower triangular mask alone leaves open how the nonzero weights were computed.

This repository gives exact rational certificates for automatic prefix caching and RadixAttention, an independent integer verifier and counterexamples at the boundaries of the reuse rule. The unit of work is a token whose prefill state must be computed. The counts exclude decoding, memory traffic and the cost of attending to earlier keys.

## Reproduce

Run on Linux with Python 3.10 or later, Make, `sha256sum` and a C11 compiler with address and undefined behaviour sanitizers. The Python code uses the standard library.

```sh
make check
```

The command checks [SHA256SUMS](SHA256SUMS), reconstructs all 3,651 JSONL records in memory, runs the native tests and benchmarks, then checks the certificates in isolated, optimised and warnings-as-errors modes. It sets `OMP_NUM_THREADS=1`. The warnings-as-errors run uses the sanitized binary for the cross-check. A failed invariant, surviving mutation or byte mismatch fails the command.

| Corpus | Rows | Independent check |
| --- | ---: | --- |
| [attention](data/attention.jsonl) | 24 | Dense rational weights against accumulated feature sums, rotary recurrence and binary32 bit patterns |
| [sharing](data/sharing.jsonl) | 95 | Token trie and chained block hashes against pairwise and sorted-neighbour common prefixes |
| [cache](data/cache.jsonl) | 9 | Pinned nodes against a flat replay of complete prefixes and exact scheduled outputs |
| [cross](data/cross.jsonl) | 3,523 | 30,044 integers from native code against prefix lengths, a matrix power and a recency list |

`make generate` rewrites the data and checksums. `make bench` repeats the native measurements. `make sanitize` runs the sanitized self-tests. `make mutations` compiles five faulty implementations in a temporary directory and requires each to fail at the intended comparison. The suite also injects 75 Python corruptions and 76 faults per native implementation, then tests 15 invalid native inputs.

## Results

* For a common prefix of length $L$, exact hidden states, keys and values have zero residual in every causal layer. Complete blocks of width $B$ save $B\lfloor L/B\rfloor$ tokens and leave $L\bmod B$ shared tokens to recompute. The suite covers $B\in\{1,4,8,16,32\}$.
* A 32-turn transcript growing by 32 tokens per turn costs 16,896 tokens with repeated prefill and 1,024 with a resident prefix tree. A private 32-token branch at each turn changes those totals to 17,920 and 2,048.
* Moving a distinct request token from after a 64-token prompt to the front changes every warm match from 64 tokens to zero. Sixteen requests then compute 1,024 prompt tokens plus 16 headers.
* Changing one suffix token under full attention changes all three prefix keys in the second layer. A three-token window can still carry information from four positions back into third-layer keys. Moving a rotary key by one position without correcting its phase changes the example score from $1$ to $3/5$.
* Two reduction orders give different binary32 keys and values for the same prefix. The exact rational results agree.

### Scheduling

Each of two disjoint stems fills a cache of four blocks of four tokens. Requests arrive in alternating order. Longest-prefix match (LPM) scores the pending requests again after every completion and breaks ties by arrival order. Both schedules return identical rational outputs by request ID.

| Requests per stem | FIFO hit rate | LPM hit rate on complete blocks | LPM token hit rate with one private tail token |
| ---: | ---: | ---: | ---: |
| 4 | 0 | 3/4 | 12/17 |
| 8 | 0 | 7/8 | 14/17 |
| 16 | 0 | 15/16 | 15/17 |

Without tails the complete-block rate is also the all-token rate. Exceeding half the capacity does **not** by itself imply zero FIFO hits. With three-block stems in four slots, one block survives each switch after the two cold starts.

[Proofs and counterexamples](PROOFS.md) give the assumptions, eviction argument, exact distortions and numerical bounds. The finite examples test the implementations. The general identities follow from induction and counting.

## Native verification

The C11 build uses `-std=c11 -Wall -Wextra -Werror -Wpedantic`. Runtime CPU checks enable AVX2 and AVX-512F on supported x86 hosts. The scalar path always runs. Each available path checks 22,110 packed 32-bit and 64-bit token pairs, 264 causal prefix pairs and 16,384 serial cache requests. The native kernels operate on bounded integers. The Python cache also covers concurrent admission, rejection and release.

Benchmarks report the median nanoseconds per batch over seven trials of at least 8 ms apiece. Trial order rotates across implementations. Each trial checks its output against scalar. LCP batches contain 128 pairs of 512 IDs with the first mismatch in the second half. Prefill batches contain eight sequences of 32 tokens. Cache batches contain eight streams of 64 requests at capacity 32. Speedups describe these kernels on the machine running the test.

Licensed under [Apache-2.0](LICENSE).
