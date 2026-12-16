# Muon polar-factor certificates

These exact certificates check when odd Newton–Schulz steps preserve
singular directions, reduce the orthogonality defect and approach the
polar factor that maximizes the gradient inner product on the spectral
unit ball.

For a signed mode $s$, the classical cubic $p_3(s)=(3s-s^3)/2$ satisfies

$$
1-p_3(s)^2=(1-s^2)^2(1-s^2/4).
$$

The sign matters. At $s=2$ the output is $-1$ and the defect vanishes, even
though the update points in the wrong direction. At $s=5/2$ the next value
is $-65/16$ and the magnitude diverges. Frobenius normalization puts every
positive mode in $(0,1]$. Zero modes stay zero.

The steep Muon quintic with coefficients $(3.4445,-4.7750,2.0315)$
amplifies small modes faster than the classical cubic and quintic. On
$[0.1,0.75]$ it reduces $|1-s^2|$ by a factor below $0.9$ in one
step. Starting at 1, it approaches an attracting
**period-four orbit**. Rational interval bounds prove both statements.

[Proofs and counterexamples](PROOFS.md) cover the polynomial identities,
spectral–nuclear duality, normalization, convergence rates, cycle bounds
and rounding model. [Native format](native/README.md) gives the integer
scales, input bounds and benchmark protocol.

## Run

Use Python 3.10 or newer, a C11 compiler with address and undefined-behavior
sanitizers, GNU Make, sha256sum and diffutils. All checks run offline.
Use a POSIX system with support for the compiler flags in the Makefile.
SIMD runs only on supported x86 CPUs.

~~~sh
make check
make bench
make clean
~~~

`make check` sets `OMP_NUM_THREADS=1`. It regenerates the bundle under
`build/replay`, compares all bytes and hashes, runs the three isolated
Python checks below, then tests the native kernels, sanitizers and
fault injections. A successful check leaves tracked files unchanged.

~~~sh
python3 -I -B verify.py
python3 -I -O -B verify.py
python3 -I -B -W error verify.py
~~~

`make bench` times scalar, AVX2 and AVX-512F evaluation of preloaded
$2\times3$ matrices. It reports median nanoseconds per matrix and speedup
against the scalar kernel on the current machine. Parsing, proof checks
and disk I/O are outside the timer.

## What the checks cover

| File in `data/` | Rows | Independent checks |
| --- | ---: | --- |
| `matrices.jsonl` | 48 | Rational orthogonal bases, Gram matrices, polar completions, partial isometries, norm gaps and 192 polynomial updates |
| `dynamics.jsonl` | 18 | Residual identities, signed orbits, certified enclosures and seven flat spectra |
| `precision.jsonl` | 38 | Exact, bfloat16 and binary32 arithmetic for a condition-number 10,000 example |
| `native.jsonl` | 4,099 | 256 optimal polar pairs and 3,843 general pairs, 25 integer results each |

The producers and verifiers share no arithmetic code. The matrix producer
uses the left Gram matrix. The verifier uses right-Gram Horner evaluation
and a full change of basis. Every tested pullback residual is exactly zero.
The precision verifier rounds by integer division and measures the defect
of stored values exactly. In this example bfloat16 loses rank in one step.
Binary32 eventually reports an identity Gram while a positive defect remains.

The Python suite changes individual fields after the digest check.
The native suite perturbs inputs, flips every output bit position and
rejects malformed files. Temporary source edits test whether both
implementations detect arithmetic errors. Each enabled kernel must match
the independent C reference in all 102,475 output words.

Licensed under [Apache-2.0](LICENSE).
