# Integer decoding kernels

[The interface](../native/engine.h) exposes six operations. On x86-64 the
compiler's CPU feature checks select AVX-512F, AVX2 or scalar in that order.
The vector functions use per-function target attributes. The baseline build
has no host-specific instruction flag. Other architectures use scalar.
The verifier requests each backend explicitly and checks automatic dispatch.

## Arithmetic contract

Arrays are disjoint and naturally aligned. Scores and masses use signed
64-bit integers. The caller must meet the bounds in the header. The C
verifier checks the certificate inputs before passing them to any kernel.

| Function | Result |
| --- | --- |
| `mask` | Keep the logit for flag 1, write `INT64_MIN` for flag 0. |
| `penalty` | Return $\theta$ times the penalised logit, with integer $2\le\theta\le3037000499$. |
| `min_p` | Write 1 exactly when the mass times the denominator reaches the row maximum times the numerator. |
| `scan` | Write all inclusive prefix sums and return the first count reaching the target, or $n+1$ on a miss. |
| `expand` | Form every $s_b+\ell_{b,v}$ in a row-major matrix. |
| `topk` | Select the best $k$ flat indices by descending score and then ascending index. |

For a repeated token the scaled result is $z$ when $z\ge0$ and
$\theta^2z$ otherwise. An unseen token yields $\theta z$. The common
scale avoids integer division. Each selected product must fit. Vector
multiplication combines three 32-bit partial products for the low 64 bits.
The fourth term is a multiple of $2^{64}$. The signed fit condition makes
these low bits the exact result. For $\theta=2$ shifts suffice.

Min-$p$ uses $\lceil m_{\max}a/b\rceil$, computed with quotient and
remainder. The verifier checks $0\le a\le b$, $b>0$ and
$m_{\max} b\le 2^{63}-1$. For nucleus on descending masses of positive
total $W$, pass $\lceil rW\rceil$ to `scan`. The nonnegative sums must fit.
A vector scan doubles the distance of the partial sums at each stage, then
adds the previous block total. It records the first crossing and continues
writing the full trace.

The top-$k$ heap stores the worst retained item at its root. Every later
candidate loses a tie with that root. A vector block can discard all scores
at or below the root score, since the threshold never decreases. The
remaining lanes enter in index order and face the updated root. Heap
extraction yields canonical order. The heap occupies the output array.
A score of `INT64_MIN` participates in selection, so callers that need to
exclude masked items must also respect the mask and the eligible count.

## Independent checks

[The Python generator](../generate_native.py) writes one compact JSON
object per line. The [C reader](../native/cases.c) requires the fixed field
order, decimal integer syntax, array lengths and consecutive IDs. Each
`shape` is rows, columns and $k$. Each `filter` is $\theta,a,b$ and the
scan target. Rows are independent for filtering and scanning. Top-$k$
spans the complete expansion matrix.

The oracle cross-multiplies the cutoff, subtracts remaining mass from
the row total and sorts all score/index pairs. It shares no kernel code.
The [test driver](../native/verify.c) compares both the stored results
and each implementation with this oracle. It poisons output words before
each call and checks untouched space beyond the logical arrays.

- Records 6 and 12 encode integer log probabilities in bits. The driver
  verifies unit probability for the beam, every conditional row and the
  expanded joint distribution. Other score matrices stress integer limits
  and need not be normalised distributions.
- Records 28–31 embed the four [rounding examples](sampling.md#strict-cumulative-rounding-flips)
  in their first rows, padded with zeroes. Exact integer scans must recover
  the rational count and the strict gap at rank four.
- The stress test spans one to eight rows, one to 128 columns and both
  extreme and intermediate values of $k$. Unordered masses exercise the
  generic scan and maximum reduction. The test uses a fixed unsigned
  xorshift sequence.

Every single bit of every active stored-vector output is flipped separately
for each available backend. The comparison must detect each flip.
[Source mutation tests](../test_faults.py) also alter ten Python generator
expressions and compile six single-fault C kernels. Each must trigger the
intended verifier diagnostic. The sanitised reader rejects 38 altered
inputs, including invalid syntax, damaged results and arithmetic overflow.
A crash or failed compilation fails the test.

## Timing

[The benchmark](../native/bench.c) measures two batches over eight rows
of 4,096 entries. Filtering evaluates the sign-aware penalty at $\theta=2$,
min-$p$ at $1/4$, an independent prefix scan at $9/10$ and masking. The
beam batch expands the matrix and selects 32 global indices. The scalar
baseline and vector paths use the same optimised build with automatic
vectorisation disabled. Explicit intrinsics remain enabled.

After warm-up, each sample times 128 passes with the process CPU clock.
The order rotates over seven rounds. Outputs are checked against scalar
outside the timed interval. The reported speedup divides the median
scalar time by the median backend time. These measurements cover the
listed kernels on synthetic arrays. They exclude model evaluation,
probability computation, sorting the nucleus input and token sampling.
