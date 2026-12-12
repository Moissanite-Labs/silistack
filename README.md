# Multi-token prediction (MTP) certificates

How many tokens does a verification pass emit, and when does another draft head slow it down? These self-speculative decoding certificates give exact answers under a linear latency model. Each draft adds a prediction head and extra key-value (KV) verification work. The repository also checks when speculative sampling preserves the target distribution, how correlated acceptance changes throughput and how to accumulate training gradients with one live logit tensor.

For uniform acceptance $\alpha=4/5$ and overhead $c=1/10$ per draft, **six drafts maximize modeled throughput**. The seventh lowers speedup by $46561/2125000$. These ratios compare emitted tokens per unit time with one target token per base pass.

| Acceptance | Head + KV cost per draft | Optimal depth | Exact speedup | Approximate |
|---|---|---|---|---|
| $4/5$ | $1/20+1/20$ | 6 | $61741/25000$ | 2.46964× |
| $4/5$ | $3/20+1/20$ | 4 | $2101/1125$ | 1.86756× |
| $9/10$ | $1/20+1/20$ | 10 | $68618940391/20000000000$ | 3.43095× |
| $1/2$ | $3/20+1/20$ | 1 and 2 | $5/4$ | 1.25× |

## Run

Use Python 3.10 or later, Make, `sha256sum` and a C11 compiler with the sanitizer runtimes on Linux. The Python code uses only the standard library. No downloads, accelerators or trained parameters are required.

```sh
make check
make bench
```

`make check` sets `OMP_NUM_THREADS=1`. It checks the data hashes, reproduces the corpus, runs the independent verifier, injects faults, compares Python with C and runs AddressSanitizer and UndefinedBehaviorSanitizer. It runs every Python test with `-I -B`, `-I -O -B` and `-I -B -W error`. The rounding probe uses binary32 and tests the NaN result on implementations declaring IEC 60559 support.

`make bench` reports the median CPU time per case over five samples of 1,024 batches. Its speedups measure certificate evaluation relative to the scalar kernel. The table above gives analytical decoding speedups. `make regenerate` rewrites the four data files and their manifest. `make clean` removes the build directory.

## Results and limits

- A pass emits one corrected or bonus token plus the accepted prefix. With independent step probabilities $\alpha_i$, its mean is $1+\sum_{j=1}^{k}\prod_{i=1}^{j}\alpha_i$. At a uniform rate this is $(1-\alpha^{k+1})/(1-\alpha)$ for $\alpha<1$, and $k+1$ at $\alpha=1$.
- The next head improves throughput exactly when $\alpha^{k+1}>cS(k)$. A tie gives equal speeds. The search includes zero drafts and handles perfect acceptance, including cases with no finite maximizer.
- Accepting the overlap of proposal and target, then sampling the positive residual on rejection, gives zero total variation (TV) distance from the target. Direct target resampling changes 648 of 756 unequal pairs. **It can be exact on sparse targets.** The other 108 pairs are counterexamples to universal distortion.
- Two chains with both marginal rates $1/2$ give means $15/8$ and $13/8$. Independence predicts $7/4$ for both. The two biases are exactly the acceptance covariances.
- Sequential training reduces peak live logit elements from $kBSV$ to $BSV$. All 1,277 gradient components agree in 15 cases. This ratio only covers logits.
- A positive $10^{-8}$ difference can vanish in binary32. Independent normalizations can reverse its sign. An overlap sum can also exceed one.

[Derivations and explicit witnesses](DERIVATIONS.md) give the assumptions, boundary cases and proofs.

## Reproducible grids

[generate.py](generate.py) and [verify.py](verify.py) share no implementation. The producer writes canonical JSON Lines. The verifier reconstructs each record from its own grid and checks the exact bytes. Rationals use reduced strings. Counts and depths are integers. The [manifest](data/SHA256SUMS) uses paths relative to `data/`.

| File | Rows | Exhaustive domain |
|---|---:|---|
| [prefix](data/prefix.jsonl) | 781 | Depths 0–4, every rate in $\{0,1/4,1/2,3/4,1\}$ |
| [depth](data/depth.jsonl) | 637 | Seven rates × seven cost splits × depths 0–12, with global optima |
| [rejection](data/rejection.jsonl) | 784 | Every ordered pair of three-token distributions with denominator 6 |
| [markov](data/markov.jsonl) | 125 | Initial and two transition rates on the quarter grid |

The verifier mutates each scalar and vector entry. [Source mutation tests](tests/mutations.py) also replace eight formulas, regenerate matching checksums and require rejection in the affected table. [Training tests](training.py) corrupt gradients and allocation counts.

## Native checks

The [C11 engine](native/engine.c) dispatches at runtime to scalar, AVX2 or AVX-512F and checks every available path against a separate [integer oracle](native/verify.c). The vector kernels process four or eight cases per iteration and finish short tails with scalar code. The build uses per-function targets and disables automatic vectorization. Unsupported vector paths are skipped.

The fixed batch has 4,099 cases, six drafts, four tokens and denominator 16. Tests compare 21 signed 64-bit outputs per case, exercise lengths 0–16, inject invalid inputs, flip every bit of each field in two rows and corrupt eight mathematical results per path. [The differential test](tests/differential.py) checks all 86,079 output values from `build/mtp --dump` with exact fractions. This batch has its own deterministic input stream.

Licensed under [Apache-2.0](LICENSE).
