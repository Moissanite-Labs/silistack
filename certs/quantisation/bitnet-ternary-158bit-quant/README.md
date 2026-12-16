# Exact ternary quantisation

Five ternary weights fit in one byte. Given integer activations, a row of
these weights needs only additions and subtractions before the final scale
factor. The [certificates](certificates) establish the arithmetic and show
where quantisation, limited accumulator width and premature rounding lose
information.

The [build guide](BUILDING.md) explains how to reproduce the checks and
timings. All examples are synthetic. **WEIGHTS=0**.

## From a matrix to an integer sum

For a non-empty rational matrix $W$ of shape $m \times n$, define

$$
\gamma = \frac{1}{mn}\sum_{i,j}|W_{ij}|,\qquad
Q_{ij} = \operatorname{clip}_{[-1,1]}\bigl(\operatorname{round}(W_{ij}/\gamma)\bigr).
$$

Rounding chooses the nearest integer, with ties going to even. For a
non-zero activation vector $v$, take $s=\max_j|v_j|/127$ and round $v_j/s$
to obtain $x_j \in [-127,127]$. An all-zero matrix or vector has zero
scale and zero codes.

For one row $q$ of $Q$, partition the columns by sign. The zero terms
vanish and each remaining column contributes exactly once.

$$
\langle \gamma q,x\rangle =
\gamma \left(\sum_{q_j=1}x_j-\sum_{q_j=-1}x_j\right).
$$

For reconstructed activations use the single outer factor $\gamma s$.
The worked example gives integer sums $384$ and $-253$. Multiplying by
$15/88$ gives $720/11$ and $-345/8$. This identity is exact for the
quantised operands. Quantisation itself can discard information.

Every partial sum of length $K$ has magnitude at most $127K$, attained
by all positive unit weights and activations of 127. The largest safe
width for a signed 32-bit accumulator is therefore **16,909,320**.

## Five counterexamples

* **One outlier.** Start with a 128 × 128 matrix of ones with −1 on the
  diagonal. Change the first diagonal entry to −32,768. The mean magnitude
  rises from 1 to $49151/16384>2$, more than twice every other magnitude.
  Only the outlier survives. The quantised rank falls from 128 to 1 and
  16,383 of 16,384 entries become zero.
* **Halfway ties.** The row $(-1/3,1/3,-1,1)$ has scale $2/3$. The first
  pair becomes $(0,0)$ under ties to even and $(-1,1)$ under ties away
  from zero.
* **Accumulator overflow.** A signed 16-bit sum holds 258 terms of 127.
  The next term takes the sum from 32,766 to 32,893, beyond 32,767.
* **Scale underflow.** At scale $2^{-150}$, rounding each positive unit
  weight to binary32 gives zero. The integer sum of activations 127 and 1
  is 128. Scaling once gives $2^{-143}$, exactly representable.
* **Order dependence.** With scale $1/10$, trits $(1,1,-1)$ and activations
  $(127,1,127)$, rounding each weight, product and addition to binary32
  gives `0x3dcccd00` in row order. Cancelling the outer terms
  first gives `0x3dcccccd`. Both integer sums are 1.

The two matrices in the outlier example have full rank before quantisation.
Write each as $J-D$,
where $J$ is all ones and $D$ has diagonal $(1-d,2,\ldots,2)$ for first
entry $d$. A null vector with sum $u$ satisfies $x_i=u/D_{ii}$. Summing
again forces $u=0$ because $1/(1-d)+127/2\ne1$ for either value of $d$.

## What fits in a byte

Store $q_j+1$ as the digit of weight $3^j$, starting at $j=0$. Repeated
division by three recovers the digits uniquely. All $3^5=243$ words occur.
The decoder rejects bytes 243 to 255 and requires zero trits in unused
positions at the end of a row. A change to another valid word can pass
this check.

Full groups cost **1.60 bits per weight**, a 20% saving over 2.00 bits,
excluding scales and row padding. The information limit for equiprobable
trits is $\log_2 3$ bits per weight, approximately 1.58496. The integer
inequality $2^{1584}<3^{1000}<2^{1585}$ places it strictly between
$1584/1000$ and $1585/1000$.

To extend a lookup table by one digit, concatenate three copies with
the next activation subtracted, unchanged and added. Induction gives the
signed sum for every word. The verifier checks every four- and five-trit
entry on each basis vector and a mixed vector. The native four-trit
method looks up the low four digits and applies the fifth sign separately.

## Verification

Seven theorems cover the two quantisers, the signed sum, the accumulator
limit, the byte bijection, the storage bound and the lookup identity.
The proofs use integers and reduced fractions throughout. Each binary32
step is checked against its adjacent representable values.

The scalar, AVX2 and AVX-512F implementations must agree bit for bit with
an independent reference across 8,049 packed rows. The tests also require
rejection of 60 certificate mutations and 40 native mutations. These
counts describe the supplied test cases.

[Apache-2.0 licence](LICENSE)
