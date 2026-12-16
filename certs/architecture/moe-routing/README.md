# Sparse MoE routing certificates

A pure Python exact solver and a C11 routing library for sparse mixtures of
experts. Check a capacity cut, recover optimal expert prices, or measure
bias addition, top-k selection and capacity dispatch on a single CPU thread.
The reference solver uses integers and rational arithmetic. A separate
integer oracle models binary32 rounding.

## One batch, three outcomes

Sixteen tokens request one expert each. Eight experts have two slots each.
The input scores stay fixed.

| Policy | Expert loads after admission | Uncovered tokens | What the certificate proves |
|---|---|---:|---|
| Token choice | 2, 2, 2, 2, 0, 0, 0, 0 | 8 | Ten tokens can reach just two slots. The cut is tight. |
| Token choice with bias $b_0=-3/200$ | 2 at every expert | 0 | Primal and dual both equal $3488/25$. |
| Expert choice | 2 at every expert | 14 | All columns choose tokens 0 and 1. Each hub gets eight experts. |

The auxiliary score on the original requests is **159/200**. Only when
the frequency and probability vectors coincide does the sum-of-squares
argument apply. A separate rational-logit example with softmax gives a
strict upper bound of **709/920** with the same eight dropped tokens.

[Why these results hold](WHY_ANALYSIS.md) derives the cut, the loss
identity, the price update and the failure of independent decisions at
a tie. [The exact report](evidence/report.json) includes all sixteen
combinations of $E\in\{8,16,64,128\}$ and $k\in\{1,2,4,8\}$.

## Run locally

Use Linux, Python 3.11 or newer, Make, a C11 compiler with `__int128`,
and the address and undefined-behavior sanitizer runtimes. The Python
commands need only the standard library. No downloads, accelerator,
data files or trained parameters are needed.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 WEIGHTS=0
python3 -I -B run.py report
python3 -I -B run.py emit | python3 -I -O -B run.py verify
python3 -I -B -W error run.py verify < evidence/certificate.txt
make
build/bench --check
build/bench --bench
make check
make replay
```

`make` builds `build/libmoe_routing.a` and `build/bench`. `make check`
rebuilds and tests in a fresh directory. `make replay` repeats that
process three times, compares the deterministic outputs byte for byte
and checks the file manifest. Regenerating the source mutants takes
most of the build time.

### Solve a different batch

```sh
printf '%s\n' '{"scores":[["1/3",0],[2,1]],"k":1,"gamma":1}' |
    python3 -I -B run.py solve
```

Both tokens ask for expert 0. The optimum gives token 0 its second
choice and keeps expert 0 for token 1, reaching a score of 2. See
[the full result](evidence/example.json). The JSON interface accepts
integers and reduced fraction strings. Optionally add a matrix of gate
`probabilities` to evaluate the auxiliary score.

For custom eligibility graphs use the library directly from the repository.

```python
from moe_certs.routing import hall, solve, verify

cut = hall([(0, 1), (0,)], E=2, k=1, C=1)
scores = [[1, 0], [3, 0]]
plan = solve(scores, k=1, C=1)
proof = verify(scores, 1, 1, plan.assignment, plan.bias)
```

Use the returned assignment on tied faces. A valid dual price vector
can support more than one row maximizer. Independent lowest-ID decisions
can exceed capacity. [Interfaces and formats](FORMAT.md) gives the
precise acceptance rules and the native buffer layout.

## Native measurements

The fused router selects the AVX-512F path after checking the CPU and
operating system. Its scalar path uses the same tie and admission rules.
Both paths returned byte-identical indices for **132,416 tokens** and
**655,280 assignments** across 340 batches. The following rows show the
median speedup trial at each endpoint of the batch range.

| T | E | k | Scalar µs/batch | AVX-512F µs/batch | AVX-512F Mtokens/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 64 | 2 | 157.431 | 20.204 | 50.684 | 7.79× |
| 16,384 | 64 | 2 | 4949.594 | 2484.530 | 6.594 | 1.99× |
| 1,024 | 64 | 8 | 648.648 | 217.503 | 4.708 | 2.98× |
| 16,384 | 64 | 8 | 9808.542 | 4641.723 | 3.530 | 2.11× |
| 1,024 | 128 | 2 | 334.073 | 40.564 | 25.244 | 8.24× |
| 16,384 | 128 | 2 | 7795.331 | 4883.321 | 3.355 | 1.60× |
| 1,024 | 128 | 8 | 748.882 | 242.421 | 4.224 | 3.09× |
| 16,384 | 128 | 8 | 16096.335 | 7373.356 | 2.222 | 2.18× |

All [20 shapes](evidence/medians.tsv) use powers of two from 1,024
through 16,384. The shared host was busy. Timing includes the full index
construction and excludes expert computation. [Verification and timing
methods](VERIFICATION.md) explains the samples, mutation experiment
and reproducibility limits.

## License

[Apache License 2.0](LICENSE).
