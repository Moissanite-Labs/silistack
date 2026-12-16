# Knowledge distillation with exact KL certificates

This repository checks how KL direction, temperature and student capacity affect distillation. The proofs cover arbitrary class counts under their stated hypotheses. The executable certificates check concrete inputs with integers and rational arithmetic.

For example, [row 45](data/pairs.jsonl#L45) uses $p=(2,2,1,2,1)/8$ and $q=(1,1,1,1,4)/8$. Forward KL is $1/2$ bit. Reversing the arguments gives $5/8$ bit. Every log ratio is an integer.

## Run

Use Linux, Python 3.10 or later with the standard library and a visible C `expf`, a C11 compiler with address and undefined-behavior sanitizers, GNU Make, `diff` and `sha256sum`. The tested build uses GCC. No downloads are needed.

```sh
make check
make bench
```

`make check` sets `OMP_NUM_THREADS=1`, validates [SHA256SUMS](SHA256SUMS), regenerates all data in a temporary directory and compares every byte. It runs both producers and all three independent checkers in each Python mode below.

```text
-I -B
-I -O -B
-I -B -W error
```

Each Python mode must reject 14,562 altered records across the six files. The build then runs optimized and ASan/UBSan C11 verifiers. Runtime CPU detection enables AVX2 and AVX-512F on supported machines. The C verifier injects 98 input faults, then 23,621 result faults per enabled backend. Every computed word must match the fixture before injection. `make bench` reports median CPU time per row and speedup against scalar for each kernel. `make regenerate` replaces the tracked data and checksum manifest.

## Results

- **KL bounds.** Write $D$ for nats and $D_2=D/\ln 2$ for bits. The verified sandwich is $\lVert p-q\rVert_1^2/2\le D\le\chi^2(p\Vert q)$. The checker proves strict positivity whenever $p\ne q$.
- **High temperature.** For $Cz=z-\bar z\mathbf 1$, the limit of $T^2 D(p_t\Vert p_s)$ is $\lVert Cs-Ct\rVert^2/(2K)$. Its student gradient tends to $(Cs-Ct)/K$. Raw logit matching adds $K(\bar s-\bar t)^2$ to the squared error.
- **Dark knowledge.** Entropy increases strictly with temperature for nonconstant logits. The variance splits into variation among non-targets and a term for their mean gap from the target. Two teachers with reversed runner-up rankings and a common unique winner yield the same hard loss and distinct soft gradients.
- **Capacity.** With teacher $(1/2,0,1/2)$, a monotone student puts $1/4$ in the valley at the forward optimum. A symmetric unimodal curve puts $1/3$ there. Its reverse optima each lose half the teacher mass and cost one bit. A convex symmetric family containing both endpoints also contains the teacher, so it cannot exhibit this pair of optima.
- **Calibration.** For nonconstant logits at unequal temperatures the optimum is $s=(T_s/T_t)t+c\mathbf 1$. Equal logits give a nonzero gradient. Six binary32 experiments show overflow and loss of support, including underflow after maximum subtraction.

## Certificates

| Data | Rows | Verified quantities |
| --- | ---: | --- |
| [pairs](data/pairs.jsonl) | 256 | Integer log ratios, both KLs in bits, absolute defect and bounds |
| [rational](data/rational.jsonl) | 64 | Certified floors of both KLs in nats scaled by $2^{64}$ |
| [taylor](data/taylor.jsonl) | 256 | Two softmax expansions, gradient coefficients, loss and gauge |
| [temperature](data/temperature.jsonl) | 256 | Partitions, probability laws, moments, entropy slopes and strict changes |
| [witnesses](data/witnesses.jsonl) | 80 | Missing support, mode selection, hard labels, mismatch and binary32 |
| [native](data/native.jsonl) | 1,027 | Eight-class integer vectors for all three kernels |

Producers and checkers share only the file formats. Rational fields use reduced strings such as `"2/3"` or `"0"`. A geometric softmax can have rational probabilities while a cross-distribution log ratio is irrational. The checker distinguishes exact bit values from certified intervals.

See [proofs and arithmetic](PROOFS.md), [obstructions](OBSTRUCTIONS.md) and [native layout and benchmarks](native/README.md). Licensed under [Apache-2.0](LICENSE).
