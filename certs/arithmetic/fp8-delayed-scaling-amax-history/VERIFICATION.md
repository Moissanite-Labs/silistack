# Reproducing the certificates

Run from the repository root on little-endian x86-64 with AVX2 and AVX-512F enabled, binary32 arithmetic in the default rounding mode, Python 3.10 or later, a C11 compiler supporting the supplied target attributes and flags, both sanitiser runtimes, Make and a SHA-256 file checker. No network access or additional Python packages are needed.

```sh
OMP_NUM_THREADS=1 make check
```

The `oracle` target needs only the interpreter and the checksum utility. It regenerates all the evidence in memory three times, using `-I -B`, `-I -O -B` and `-I -B -W error`. Each run compares the canonical JSON and [SHA256SUMS](SHA256SUMS) byte for byte. [The stream certificate](certificates/streams.json) pins the lengths and hashes of the two binary tables. The `fixtures` target checks the evidence before writing those tables under `build`. Only `make regenerate` replaces the public certificates.

| Target | Work performed |
| --- | --- |
| `make native` | Verify all three implementations in optimised and combined address and undefined behaviour sanitiser builds |
| `make invalid` | Accept a small positive control and reject each of 62 corruptions per build |
| `make mutations` | Inject 19 oracle edits, 16 rehashed certificate changes, one manifest change and 24 C edits per build |
| `make bench` | Verify, warm up and measure only the conversion loops |
| `make clean` | Remove the two generated tables and two executables |

The mutation tests require the expected diagnostic for each edit. Compilation failures, crashes, timeouts and sanitiser reports fail the run. The counts describe the enumerated edits in [the oracle tests](tests/mutate_oracle.py) and [the native tests](tests/mutate_native.py). A full score establishes detection of those faults.

## Conversion and the last tie

The format and conversion rules follow [OFP8 revision 1.1, sections 5.1 and 5.2 and appendix A](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-1-final-pdf/). Sign occupies the high bit. For fraction width $p$, bias $b$, exponent field $e$ and fraction field $f$, the magnitude of a finite normal is $(2^p+f)2^{e-b-p}$. At $e=0$ the magnitude is $f2^{1-b-p}$, including signed zero.

| Format | $p$ | $b$ | Least positive | Least normal | Maximum | Infinity magnitudes | NaN magnitudes |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| E4M3 | 3 | 7 | $2^{-9}$ | $2^{-6}$ | 448 | none | `7f` |
| E5M2 | 2 | 15 | $2^{-16}$ | $2^{-14}$ | 57,344 | `7c` | `7d`, `7e`, `7f` |

The last two columns use hexadecimal codes before applying the sign bit. The [decode arrays](certificates/lattice.json) are indexed by the complete unsigned byte. For each positive pair of neighbours, including zero at the left edge, the oracle compares exact rational distances. Equal distances select the even code. The transition rows repeat the comparison for each sign and record both conversion modes at the preceding binary32 magnitude, the tie itself and the following magnitude.

Extending the last binade by one point gives 480 in E4M3 and 65,536 in E5M2. These are hypothetical rounding candidates. The E4M3 midpoint of 464 favours 448, whose low bit is even. The E5M2 midpoint of 61,440 favours 65,536, so the tie already overflows. Saturating conversion takes an overflow or infinity to the signed maximum. Non-saturating conversion gives E4M3 NaN or E5M2 infinity. Here all NaN results use magnitude code `7f` and preserve the source sign.

Every result word contains the FP8 byte and three event bits. Bit 8 means the input magnitude exceeded the finite maximum. Bit 9 means the rounded value would overflow before applying the saturation policy. Infinity sets both bits and NaN sets neither. Bit 10 marks a finite non-zero input rounded to zero. All remaining bits are clear.

## The history invariant

Let $A_t$ denote the current maximum absolute value and initialise a ring of length $H \ge 1$ with a positive seed repeated $H$ times. Before writing $A_{t+1}$, the ring contains $A_{t-H+1},\ldots,A_t$ in cyclic order, with seed values standing in for missing observations. Replacing the oldest value advances this invariant by one step. The oracle compares its ring with a direct slice of the history at each update.

For $P_t=\max_{0\le i<H} A_{t-i}>0$, $m$ a non-negative integer and $M$ the maximum finite magnitude, the multiplier is positive. Every entry $x$ in the next tensor obeys

$$
|x|\,s_{t+1} \le A_{t+1}\frac{M}{2^mP_t} \le M
\qquad\text{if } A_{t+1} \le 2^m P_t.
$$

Since $M$ itself is representable, there can be no overflow. Exceeding the sufficient bound alone does not imply overflow, as the last rounding cell shows. A zero history has no finite quotient under this law. Both implementations explicitly choose the identity multiplier there.

Suppose the ring initially holds a constant $A>0$, one observation is $2^k A$ with integer $k>0$, and all subsequent observations equal $A$. The spike belongs to exactly the next $H$ lookbacks. Relative to a fresh baseline scale, the multiplier is $2^{-k}$ times as large on those steps. Thus the input spacing $\Delta/s$ at the origin, for least subnormal $\Delta$, increases by $2^k$. This costs exactly $k$ bits of fixed absolute resolution. Within the normal range the exponent can absorb the shift, so the significand width stays the same. The example with $H=5$ and $k=6$ chooses $x=16\Delta/s_{\rm fresh}$. Its scaled magnitude falls to $\Delta/4$ for five conversions and returns to $16\Delta$ on the sixth.

## Which blocks retain their gradients

For this experiment the observed maxima are steady across steps, so the previous maximum equals the current maximum in each scaling group. With $M=448$, $P=4096$ and $m=0$, $s=7/64$. Nearest-even therefore gives zero exactly when $|x|\le 2^{-9}/(2s)=1/112$. At $3/224$ the scaled magnitude is $3/4$ of the first step and rounds to code 1.

In block $j$ for $0\le j<4$, repeat the magnitudes

$$
(448,272,320,240,384,400,128,192)\,2^{-(16+j)}
$$

sixteen times with alternating signs and replace the first entry of block zero by 4,096. Every other magnitude is below $1/112$. In each of blocks 1 to 3 the local scale is $2^{16+j}$, so the scaled magnitudes run from 128 to 448. All are normal. A block containing values of more widely separated magnitudes can still lose its smallest entries.

For adjacent normal values $a<b$, the relative error of rounding $y$ in $[a,b]$ is $1-a/y$ on the lower half and $b/y-1$ on the upper half. The maximum is $(b-a)/(a+b)$ at the midpoint. In E4M3, $a$ is at least eight times the gap, even when $b$ starts the next binade. Hence the maximum is at most $1/17$. The pair 256 and 288 attains it at 272. Dividing both the rounded and exact values by the same scale leaves the relative error unchanged.

## A rounded reciprocal can move a tie

Write $d$ for a scale used as a divisor, so its exact reciprocal is the delayed multiplier. The examples use $d=7$ with history maxima 3,136 and 401,408 respectively. Binary32 rounds $1/7$ to $9586981/2^{26}$. Division lands on an exact tie, whereas multiplying by this reciprocal and rounding to binary32 moves the result upwards by $2^{-23}$.

| Format | Input | Division | Binary32 words, divide then multiply paths | FP8 codes |
| --- | ---: | ---: | --- | --- |
| E4M3 | 175/16 | 25/16 | `3fc80000`, `3fc80001` | `3c`, `3d` |
| E5M2 | 91/8 | 13/8 | `3fd00000`, `3fd00001` | `3e`, `3f` |

The oracle rounds an exact rational to an integer significand at each binary32 operation. The C driver independently materialises each intermediate as a binary32 value and checks its raw bits. These are the only floating-point operations needed for the arithmetic witnesses.

## Native inputs and independence

The oracle uses rational lattice neighbours. The C conversion kernels work on bit fields and shifted significands. Neither implementation imports arithmetic or lookup tables from the other. Both input streams consist of little-endian unsigned 32-bit words.

* **Batch.** Magic `46503831` in hexadecimal and row count, then one binary32 word and four expected words per row, in E4M3 non-saturating, E4M3 saturating, E5M2 non-saturating and E5M2 saturating order. Two reciprocal records follow, one per format. Their fields are input, divisor, rounded reciprocal, quotient, product and the two FP8 codes. Samples cover the lattice probes, every binary32 high half-word with zero low half, special values and deterministic full-width and exponent-stratified inputs.
* **History.** Magic `48535431` in hexadecimal and trace count. Each trace begins with format index, margin, ring length, observation count and seed. Each observation gives the current maximum, a sample magnitude, its sign bit, the previous peak, the reduced multiplier numerator and denominator, then the saturating and non-saturating words. The reader accepts format indices 0 and 1, margins 0 to 12, rings of 1 to 256 entries, 1 to 65,536 observations and magnitudes up to $2^{20}$.

The native history verifier recomputes the ring and checks rational rounding by cross-multiplying integer grid coordinates. It also passes each exact scaled ratio through the three batch kernels. To prevent a spurious midpoint from double rounding, the bridge truncates the ratio to binary32 precision and sets the low significand bit if any remainder exists. Every FP8 decision boundary has an even binary32 significand. An inexact ratio between adjacent binary32 values is therefore sent to the odd endpoint, preserving its strict ordering against every boundary. Exact ties are unchanged. The permitted non-zero ratios are within the binary32 normal range.

## Timing

The full test compares 786,452 result words per implementation, 21 history traces containing 10,383 observations, both reciprocal witnesses and separate and in-place buffers of every length from 0 through 257. The SIMD kernels process complete groups of eight or sixteen and pass the remainder to scalar C. The driver refuses to claim full verification on machines missing either instruction set.

Each of seven single-thread trials converts 196,613 inputs under four policies, 24 times each, for 18,874,848 conversions per implementation. The order rotates between trials. The driver measures process CPU time with `clock()` and checks the output after each timed policy. It prints the sorted samples, median and ratio of scalar to vector medians. Automatic vectorisation is disabled in all builds. File access, ring updates, certificate generation and output comparisons are outside the timed regions. The ratios describe this input distribution and machine.
