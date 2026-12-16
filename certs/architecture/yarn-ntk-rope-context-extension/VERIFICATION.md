# Reproduction and native interface

Use a Linux x86-64 system with Python 3.10 or later, GNU Make, `sha256sum`, `cmp` and a C11 compiler supporting per-function x86 targets, CPU feature detection, ASan and UBSan. Only the Python standard library is needed. Run from the repository root.

```sh
OMP_NUM_THREADS=1 make check
```

To exercise all three engines the processor and operating system must support AVX2 and AVX-512F. On other x86-64 systems the harness lists the available engines and reports skipped compiled mutations. Look for `engines=scalar,avx2,avx512f`, `differing_bits=0` and `skipped=0` for full coverage. The scalar build disables automatic vectorisation with `-fno-tree-vectorize`. The vector functions use explicit intrinsics with separate compiler targets.

| Target | Work |
| --- | --- |
| `make proofs` | Regenerate both JSON files in memory and check each byte. Verify the mathematics independently. Compare the regenerated manifest byte for byte and check its digests. |
| `make mutations` | Reject 109 altered geometry files, 242 altered bounds files and 15 faults in generator arithmetic. |
| `make native-check` | Check the grid, powers, tails and dispatch. Compare native results to both certificates and enclose an entire large head. |
| `make native-mutations` | Compile 21 separate faulty kernels on a fully capable system. Require the expected engine and field to report an actual mismatch. Test two forced dispatch fallbacks. |
| `make sanitize` | Repeat native verification with both sanitisers and fail on the first diagnostic. |
| `make bench` | Report process CPU time and ratios to scalar. |
| `make clean` | Remove the two executables. |
| `make regenerate` | Intentionally rewrite the two data files and [SHA256SUMS](SHA256SUMS). |

The generators, verifiers and Python comparisons with the native engine each run with `python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error`. A verifier accepts an optional replacement certificate path. The independent checks do not import generator code. Mutation tests run with warnings treated as errors, bypass the digests and require rejection by the relevant check. A compilation failure or a crash does not count as detecting a compiled arithmetic fault.

## Rate and position fields

The public [header](native/kernels.h) declares `evaluate` for validated dispatch and `engines` for selecting an individual kernel after validation. Input and output use disjoint arrays of columns, each holding up to 256 signed 64-bit integers. For $L=4096$ the inputs are $x\in[1,32768]$, integer $s\in[2,64]$ and positions $m,n\in[0,262144]$. The original rate is $\theta=x/32768$. All output fractions share explicit, positive denominators and need no reduction.

Let $\tau=2\pi$. Then $r=x/(8\tau)$. The exact rational bounds on $\pi$ prove $50<8\tau<51$ and $1608<256\tau<1609$. Both inequalities also hold for the auxiliary projections $710/113$ and $333/53$. All three choices therefore give exactly the same band on the integer grid. The rate at the true $\tau$ has the symbolic form

$$
f=\frac{C+D/\tau}{32768\cdot248s}.
$$

| `BAND` | Range of $x$ | `COEFF_C` | `COEFF_D` |
| --- | ---: | ---: | ---: |
| 0, low | 1 to 50 | $248x$ | 0 |
| 1, ramp | 51 to 1608 | $8x(32-s)$ | $(s-1)x^2$ |
| 2, high | 1609 to 32768 | $248sx$ | 0 |

The numeric `NUM` and `DEN` fields evaluate this formula at the fixed rational projection $710/113$. With $P=\min(176080,\max(0,113x-5680))$ the kernel computes

$$
\mathrm{NUM}=x(176080+(s-1)P),\qquad
\mathrm{DEN}=32768\cdot176080s.
$$

`M_NUM` and `N_NUM` multiply this numerator by the positions. The phase products stay below $2^{57}$ since the numerator stays below $2^{39}$. Each vector path multiplies the two 32-bit limbs separately and recombines them. On ramp lanes $x\le1608$, so $D\le63\cdot1608^2$.

The C reference uses two separate linear interpolations. Their numerators are $710C+113D$ and $333C+53D$. The determinant $710\cdot53-333\cdot113=1$ recovers both integral coefficients uniquely. The [rational comparison](tests/crosscheck.py) evaluates the symbolic form at both auxiliary projections, both endpoints of the $\tau$ enclosure and its midpoint. It also checks the six low pairs against the exact phase collision inputs.

## Rotation and dot product fields

The two input pairs $(u,v)$ and $(a,b)$ must be non-zero with components of magnitude at most 1,024. They encode the rotations to apply at the two positions. The caller supplies these pairs separately from the frequency and position columns. This permits testing the rational matrix arithmetic independently of exponentiation. Query and key components have magnitude at most 255.

The kernel returns the rotated vectors as `(RX,RY)/RD` and `(SX,SY)/SD`, together with `DOT_NUM/DOT_DEN`. Each rotation denominator is at most $2^{21}$. The absolute component numerators are at most $2\cdot255\cdot2^{21}<2^{30}$. Two signed widening products therefore sum to a dot numerator of magnitude below $2^{61}$. No 64-bit vector multiplication extension beyond AVX-512F is required.

The reference applies two Gaussian integer multiplications per vector, checks the squared norms and moves the conjugate key rotation onto the query. It compares all 15 fields, including the symbolic coefficients, with every available engine and checked dispatch. It also checks untouched output past the active length and rejection of invalid inputs.

| Native inputs | Lanes per engine |
| --- | ---: |
| All 32,768 grid points at all 63 integer scales, covering every position from 0 through 262,144 | 2,064,384 |
| Every batch length from 0 through 256 | 32,896 |
| Actual powers for the five high pairs, with maximum positions 8, 4, 3, 2 and 1 respectively | 135 |
| Total | 2,097,415 |

The 135 power cases use $(2^{i+1}+\mathrm{i})^m$ as the integer pair, with $\mathrm{i}^2=-1$. The other native rotation inputs are bounded test vectors. Arbitrary powers can exceed the fixed lane width. The [proof](PROOFS.md) and unbounded integer oracle cover that distinction.

## An entire head

For the additional test $b=4096$, $d=8192$ and $s=32$, every pair satisfies $(32768\theta_i)^{1024}=2^{15360-3i}$. The [head check](tests/head.py) finds adjacent integer grid bounds by comparing powers and uses monotonicity to enclose each extended rate. It also compares the exact powers to the bounded cut-offs independently of the rounded grid indices. The resulting counts are 1,485 high, 1,706 ramp and 905 low pairs.

For inspection, `build/verify --dump` prints 256 tab-separated rows in header enumeration order, inputs first. `build/verify --grid` prints $x$, band, numerator, denominator, $C$ and $D$ for every grid point at scale 32. Each grid batch goes through every supported engine before output.

## Timing

Each of seven trials per engine makes 32,768 calls on a resident batch of 128 lanes. The harness rotates engine order, warms each kernel, measures process CPU time with `clock()` and verifies the output outside the timed region. The median covers 4,194,304 lanes of the combined rate, phase, rotation and dot product kernel. Speedup divides the scalar median by the corresponding vector median. These timings exclude input validation, dispatch and construction of rotation powers. They depend on the host and compiler.
