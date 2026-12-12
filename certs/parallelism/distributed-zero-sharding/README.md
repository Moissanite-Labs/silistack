# ZeRO and FSDP sharding certificates

This repository checks memory conservation, collective traffic and optimizer parity for distributed data parallel training. It also gives reproducible counterexamples for floating-point reduction order, missing synchronization and incorrect averaging.

## Run

Use Python 3.10 or newer, Make and a C11 compiler with address and undefined-behavior sanitizers. The Python code uses only the standard library.

```sh
make check
```

`make check` sets `OMP_NUM_THREADS=1`, regenerates the corpus in memory, verifies [SHA256SUMS](SHA256SUMS), runs the Python checks under `-I -B`, `-I -O -B` and `-I -B -W error`, then runs optimized and sanitized native builds and the benchmark. Use `make regenerate` to replace the JSONL files and manifest. Use `make clean` to remove native builds.

## State and communication

Let $N$ be the rank count, $\Psi$ the parameter count and $M$ the byte size of one full communication payload. Let $B=(N-1)M/N$. The table assumes balanced shards and counts bytes sent per rank. Receive volume equals send volume.

| Stage | Sharded state | Mean live bytes per rank | Global live bytes | Sent per step |
| --- | --- | --- | --- | --- |
| ZeRO-0 (DDP) | None | $16\Psi$ | $16N\Psi$ | $2B$ |
| ZeRO-1 | Optimizer | $4\Psi+12\Psi/N$ | $(4N+12)\Psi$ | $2B$ |
| ZeRO-2 | Optimizer and gradients | $2\Psi+14\Psi/N$ | $(2N+14)\Psi$ | $2B$ |
| ZeRO-3 / FSDP | All three | $16\Psi/N$ | $16\Psi$ | $3B$ |

Parameters and gradients each use two bytes per element. The master copy and both Adam moments each use four. Full sharding adds a transient $2\Psi_{\max}$ bytes for one compact, unsharded layer at a time. The calculation excludes activations, prefetch, allocator overhead and collective workspaces.

For uneven tensors the certificates track each rank's live count and padded allocation separately. Padding costs at most $N-1$ elements per tensor. For equal-width wire packets, use the padded payload for $M$.

A ring sends $B$ in each of ReduceScatter and AllGather over $N-1$ rounds per phase. Rabenseifner's recursive halving and doubling sends the same volume in $\log_2 N$ rounds per phase for power-of-two groups. Each attains the independent-item bandwidth bound for evenly divisible payloads. Full sharding with release after forward needs a second parameter gather. With equal positive parameter and gradient payloads its traffic ratio is exactly $3/2$ for every $N\ge2$.

[Proofs and scope](PROOFS.md) gives the general identities, the lower bound, the replay invariants and the conditions on optimizer arithmetic.

## Evidence

The producers in `generate_*.py` and verifiers in [certs](certs) share no implementation code. The verifier reads the committed records directly. It uses integers and reduced fractions throughout.

| Corpus | Rows | Independent check |
| --- | ---: | --- |
| [Memory](data/memory.jsonl) | 105 | Rank intervals, inverse ownership, live and padded bytes, layer peak |
| [Collectives](data/collectives.jsonl) | 57 | Synchronous packet replay, source sets, dense sums, send counts, lower bounds |
| [Optimizer](data/optimizer.jsonl) | 36 | Five updates per trajectory across four stages, with byte comparisons of parameters and moments |
| [Obstructions](data/obstructions.jsonl) | 6 | Rounded sums and weight bits in two formats, stale reads, partial reductions and scaling errors |

The Python suite rejects 397 mutations, including malformed records, valid routes carrying corrupted data, and injected optimizer faults. It checks 720 stage steps and 2,760 post-update rank vectors. Adam cases use bias-corrected second moments with rational square roots.

### A four-rank counterexample

Every topology receives the same gradients $[2,2^{24},1,-2^{24}]/8$ for coordinate zero. Starting from 1, take an SGD step of size $1/2$ on the rank mean. The table gives the updated weight in hexadecimal.

| Format | Ring | Recursive | Rank order | Fixed-point reduction |
| --- | --- | --- | --- | --- |
| binary32 | `3f780000` | `3f740000` | `3f700000` | `3f740000` |
| bfloat16 | `3f78` | `3f74` | `3f80` | `3f74` |

Each completed collective agrees internally. Replicas diverge if they apply results computed in different orders. Summing integer ticks before scaling gives identical bits across all three schedules. The corpus also covers eight ranks.

## Native verification and timing

The [C11 engine](native) dispatches at runtime to scalar, AVX2 or AVX-512F kernels. It tests every supported path against an independent elementwise dense sum. It checks the owned shards before AllGather, then compares every rank's output bytes, padding and checksum. Input bounds keep every partial sum inside signed 64-bit range.

The 252 cases cover ring reduction and batched owner accumulation, including empty owners and vector tails. With all three paths enabled the checker compares 5,292 rank vectors and rejects 57 injected faults. The aggregate checksum is `e14ea08904a72505`.

`make bench` reports median process CPU time and speedup over scalar for eight simulated ranks with 2,048 elements each. Each of seven trials runs 1,024 iterations. Ring timing includes the input reset. Bucket timing includes four batches. Both include AllGather. These are single-process kernel measurements and do not estimate network latency.

[Apache-2.0 license](LICENSE)
