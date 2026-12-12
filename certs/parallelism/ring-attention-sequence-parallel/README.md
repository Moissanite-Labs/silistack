# Ring attention and sequence parallelism

Each of $P$ devices holds $B$ query rows and circulates blocks of keys and values.
These certificates check which blocks arrive, how the normalized output changes
with order, and how many causal scores each device evaluates.

## Reproduce

Run `make check` from a clean checkout on Linux with Python 3.10+, Make,
`sha256sum`, and a C11 compiler with address and undefined-behavior sanitizers.
The checks run offline on one thread using only the Python standard library
and native build tools.
Supported x86 processors run the AVX2 and AVX-512F kernels alongside scalar C.

- `make check` checks all hashes and byte-for-byte regeneration, runs four Python
  programs under `-I -B`, `-I -O -B` and `-I -B -W error`, then runs optimized
  and sanitized native builds. Each verifier injects faults and requires rejection.
- `make bench` times the local [integer kernels](native/README.md) against scalar
  C and checks their output checksums. It measures process CPU time.
- `make regenerate` rewrites the four [datasets](data/) and [SHA256SUMS](SHA256SUMS).

## Results

| Certificate | Checked instances | Result |
| --- | --- | --- |
| [Ring and dense attention](python/check_ring.py) | 374 device/block pairs, 114 query rows, 1,122 row rotations | No duplicates or misses. Both normalized reductions have zero rational residual. |
| [Causal work](python/check_systems.py) | 35 layouts, 350 device loads, 189 stripe layouts | Mirrored chunks give zero load variance in every round. |
| [Overlap](python/check_systems.py) | 40 cases below threshold, 8 equal, 40 above | Every positive integer block below the threshold is communication-bound in the model. |
| [Binary32](docs/binary32.md) | 3 rotations of the same weighted mean | Exact output $11/2$. Rounded outputs span 2 ULPs, a relative spread of $1/5767168$. |
| [Native](native/) | 23,450 row rotations and 3,150 plans per engine | Zero differing bits against independent integer references. |

The [proofs](docs/proofs.md) cover arbitrary admissible sizes. The finite tests
use positive rational weights as surrogates for exponentials. The generator,
Python checkers and native engine share no implementation code. The checkers
replay the ring, count keys by token owner and derive the threshold from
round times. The C engine constructs a separate fixed-point corpus. Each
Python run rejects 47 injected faults. Each native engine rejects 12.

The ring needs two KV buffers per device, one for compute and one for
receive. Their combined size is $4Bdb_e$ bytes for head dimension $d$ and
$b_e$ bytes per element. Full KV replication takes $P/2$ times as much.

### Causal work and ideal speedup

Contiguous blocks give device $p$ exactly $pB^2+B(B+1)/2$ valid scores.
For even $B$, pairing chunk $p$ with $2P-1-p$ gives every device
$B(PB+1)/2$ scores, for a peak-to-mean ratio of exactly 1. The table
shows the ideal compute speedup at $B=256$.

| Devices | Contiguous peak | Mirrored peak | Peak ratio | Limit as $B$ grows |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 98,432 | 65,664 | 1.499025 | 1.5 |
| 4 | 229,504 | 131,200 | 1.749268 | 1.75 |
| 8 | 491,648 | 262,272 | 1.874573 | 1.875 |
| 16 | 1,015,936 | 524,416 | 1.937271 | 1.9375 |
| 32 | 2,064,512 | 1,048,704 | 1.968632 | 1.96875 |

These ratios assume equal time per valid score and negligible other costs.
Communication, synchronization and the cost of masked tiles affect wall time.

Three distinctions matter when predicting performance.

- Token $i$ assigned to $i\bmod P$ gives an absolute load range of $B(P-1)$.
  With $P=3$ and $B=2$ the loads are 5, 7 and 9. The relative range vanishes
  at fixed $P$ as the sequence grows.
- Fully masked tiles account for exactly half the **remote** visits and
  $(P-1)/(2P)$ of **all** visits. Every global round still has a live tile.
- A full dense tile can hide a concurrent KV transfer when
  $B\ge b_e F/(2\beta)$ under the stated bandwidth model. A masked tile has
  less useful compute available for overlap.

Licensed under [Apache-2.0](LICENSE).
