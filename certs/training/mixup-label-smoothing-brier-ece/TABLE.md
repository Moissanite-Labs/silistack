# Reproducing the checks

From a fresh checkout, run

```sh
OMP_NUM_THREADS=1 make check
```

Use a 64-bit Linux system with Python 3.10 or newer, Make and a C11 compiler supporting the target attributes, vector extensions and sanitiser flags in the [Makefile](Makefile). The native driver always runs scalar code. On x86 it also runs each supported SIMD implementation. The output lists the engines actually tested. Reproducing all three paths requires both AVX2 and AVX-512F.

| Target | Work |
| --- | --- |
| `python` | Recreate both certificates, the binary table and the manifest in isolated runs, compare bytes and inject proof faults |
| `native` | Check the optimised kernels, damaged tables and modified source files |
| `sanitize` | Repeat native verification and fault injection under ASan and UBSan |
| `bench` | Check the complete results, then measure both batch sizes |
| `regenerate` | Rewrite both certificates and `SHA256SUMS` after all three modes agree |
| `check` | Run the verification targets in order and remove the generated table and executables |

The generators run under `python3 -I -B`, `python3 -I -O -B` and `python3 -I -B -W error`. The proof generator enumerates outcomes. The checker reconstructs risks from moments, checks temperature through odds ratios and checks binary32 by decoding the word and bounding its rounding interval. Neither file imports the other. The native program only receives integers. It recomputes the bounded batch problems below, while the independent rational checker verifies the full multiclass examples in [proofs.json](certs/proofs.json).

## Wire format

The first eight bytes are `BRIER001`, followed by a little-endian 32-bit count from 1 to 1,048,576. Each row holds eight inputs followed by 26 answers, all little-endian signed 32-bit integers. The driver rejects out-of-domain inputs, incomplete records and trailing bytes. It transposes the records into contiguous columns of exactly the requested length.

The [table certificate](certs/table.json) pins the generated 35,684,100 bytes. All 105,625 combinations of two forecasts and two hit counts occur in the 262,383 rows. The smoothing, interpolation and rank inputs vary deterministically. The complete joint space of all eight inputs is larger.

Write $D=128$. The first two columns $p,u$ range from 64 to 128 and represent forecasts divided by $D$. Columns $q,r$ are each 32 times the number of correct predictions out of four, so $q/D,r/D$ are group accuracies. Inputs $s$ and $l$ are integers from zero to 64 and 128 respectively. The last two inputs $x,y$ are signed integers from $-32$ to $32$.

## Reading the answers

Column numbers start at zero. A scale of $D^2$ means the stored integer is the mathematical result multiplied by $D^2$.

| Columns | Scale | Quantity |
| --- | --- | --- |
| 0–3 | $D^2$ | Mean two-class Brier score, reliability, resolution and uncertainty over eight trials. Equal forecasts form one group. |
| 4–5 | 1 | The two confidence bins using eight equal intervals, with 1 included in the last interval. |
| 6 | $2D$ | ECE for the two equally frequent groups, allowing cancellation within a bin. |
| 7–8 | $D^4$ | Likelihood of the first group's four outcomes at the reported and empirical probabilities. The larger likelihood has the lower log loss. Zero denotes infinite loss and an empty product is one. |
| 9 | $D$ | First coordinate of the smoothed binary target $t=(D-s,s)/D$, so $\varepsilon=2s/D$. |
| 10–11 | $D^2$ | Squared distance from the first forecast to $t$ and squared distance from $t$ to the hard target. |
| 12 | $D^2$ | Accuracy minus confidence after applying the smoothing map to the first forecast. |
| 13–14 | $D^2$ | Squared norm of a mixed label at $\lambda=l/D$ and its decrease from one. |
| 15 | $D$ | Affine score $3X-2Y+5$ at the mixture of $(x,y)$ and $(-x,-y)$. |
| 16 | 1 | Midpoint indicator. The midpoint coincides with a third class at the origin. |
| 17–18 | 1 | Pairwise comparisons of $(x,y,0)$ before and after scaling by $l+1$. Bits 0–2 encode $x>y,x>0,y>0$. Bits 3–5 encode the corresponding equalities. |
| 19 | $D^2$ | First group's Brier excess risk. |
| 20 | $D^2$ | Squared norm of $t$. Subtract it from one after rescaling to obtain the randomised target's Brier floor. |
| 21–23 | 1 | Four-bin index of $3/4+x/2^{26}$, its nearest binary32 word with ties to even and the rounded bin index. |
| 24 | $2M$ | Four-bin ECE of a wrong prediction at $5/8$ and a correct one at $3/4+y/M$, with $M=20\,000\,000$. |
| 25 | $M^2$ | Change in the pair's mean Brier score relative to $y=0$. |

The last column uses the expanded difference $y(y-10\,000\,000)$, whose magnitude is at most 320,001,024. No kernel squares $M$. Likelihood products are bounded by $128^4=2^{28}$ and the rounded word lies within eight units of `0x3f400000`. All arithmetic fits the signed lanes. Only timing uses floating point.

## Fault detection

Each kernel starts with the bitwise complement of the expected output, so a missed store cannot inherit a correct answer. A byte comparison covers every column. The driver also repacks prefixes of lengths 0 through 65, covering every remainder modulo 8 and 16, unaligned columns and calls shorter than a single vector. The scalar tail retains the full column stride.

The tests change 23 proof source expressions, six batch expressions, every one of the 200 proof leaves and all six table certificate fields. They also reject 18 malformed proof fixtures. Each native build rejects 29 malformed tables and 52 single-bit changes, one in a complete vector and one in the tail for every answer column. The eight scalar and twelve vector source mutations must compile successfully and yield numerical mismatches. Each vector mutation must fail on every available vector width. Compilation errors, crashes and sanitiser failures fail the test suite. These counts describe the injected faults, with no claim about untested changes.

## Single-thread CPU time

The benchmark warms each implementation, rotates their order over seven trials and checks the output after every timed trial. The compiler's automatic vectorisation is disabled for the optimised build. Explicit vector operations process eight or sixteen signed lanes at once. The table below gives the median CPU time per pass in the first run, excluding file access, transposition and comparison. Speedups divide the scalar median by the corresponding vector median.

| Rows | Passes per trial | Scalar | AVX2 | AVX-512F |
| ---: | ---: | ---: | ---: | ---: |
| 16,397 | 192 | 275.0 µs | 67.1 µs (4.100×) | 64.4 µs (4.271×) |
| 262,383 | 12 | 4,732.8 µs | 2,763.3 µs (1.713×) | 2,493.7 µs (1.898×) |

The [trial data](timings.csv) record seconds per pass for two runs. On the second run the smaller batch gave 5.418× and 5.748×, and the full batch gave 1.032× and 1.104×, respectively.

Each row reads 32 bytes of inputs and writes 104 bytes of answers. Reusing the smaller prefix puts less pressure on memory. Timings vary with cache capacity, clock frequency and competing work. The checks place no lower bound on speedup.
