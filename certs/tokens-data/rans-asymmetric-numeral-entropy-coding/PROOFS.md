# Exact rANS laws

All intervals below contain integers and exclude their right endpoint.
The alphabet is ordered. Each symbol $s$ has a positive frequency $f_s$,
its first slot is $c_s=\sum_{j<s}f_j$, and $M=\sum_s f_s$.

## The state map is a bijection

Take any non-negative state $x$. Euclidean division gives $x=qf_s+u$
with $0\le u<f_s$. Encoding produces

$$
C(x,s)=Mq+c_s+u.
$$

For any non-negative $y$, write $y=Mv+r$ with $0\le r<M$.
The intervals $[c_s,c_s+f_s)$ partition $[0,M)$, so exactly one contains $r$.
Decoding returns the symbol first,

$$
D(y)=(s,f_s v+(r-c_s)).
$$

For $y=C(x,s)$ the quotient is $q$ and the residue is $c_s+u$.
Thus $D(C(x,s))=(s,x)$. Conversely, if $D(y)=(s,z)$, division of $z$
by $f_s$ recovers $v$ and $r-c_s$. Hence $C(z,s)=y$.
Neither argument needs a bound on the state.

Positivity matters. With frequencies $(2,0)$ the interval for symbol 1
is empty and encoding it requires division by zero. No state decodes
to that symbol.

## The unique renormalisation window

Let $L=2^{16}$, $b=2^d$ with $d=8$ or $16$, and $M=2^m$ with
$0\le m\le16$. A normalised state belongs to $I=[L,bL)$.
Write $h=L/M$, $a=hf_s$ and $t=ba$ for the current symbol.
Since $h$ is integral and the slot offset lies in $[0,M)$,

$$
C(z,s)\in I
\quad\Longleftrightarrow\quad
h\le\lfloor z/f_s\rfloor<bh
\quad\Longleftrightarrow\quad
a\le z<t.
$$

Thus the largest admissible input to the state map is $t-1$.
Starting from $x\in I$, emit the least significant digit and divide
by $b$, rounding down, while the current state is at least $t$.
This terminates. With no emissions the state is at least $L\ge a$.
Otherwise the last division started at or above $ba$ and left at least
$a$. The resulting $z$ lies in $[a,t)$, so encoding restores $I$.
Any earlier stop leaves at least $t$, and one more division would give
less than $a$. Exactly one number of digits works.

Decoding first recovers $s$ and $z$. After any positive number of
divisions of $x<bL$ the quotient is below $L$. Thus the decoder's rule
to append a digit while the state is below $L$ reverses precisely those
divisions, taking the digits in reverse emission order. It first reaches
$I$ at the original $x$. Conversely, when decoding from $I$ with enough
digits available, $z\in[a,t)$ and the first appended digit, if any,
raises the state to at least $ba$. Re-encoding therefore emits exactly
the digits just consumed in reverse order.

Initialise in $I$ and encode symbols from last to first. Induction keeps
the state in $I$ at each symbol boundary. Reversing one step restores
the preceding state and digit stack, so induction on the number of
steps recovers the entire source, the initial state and an empty stack.
The decoder needs the symbol count to know when to stop.

At most two byte digits or one word digit can be emitted per symbol.
Dividing by $L$ amounts to dropping that many digits and leaves a
quotient below $b\le t$. Every refill is bounded by
$b(L-1)+(b-1)=bL-1$. The products and partial sums in the two state
maps have non-negative terms bounded by the respective result.
All states therefore fit in 32 unsigned bits, including the word case
$bL-1=2^{32}-1$. The exclusive limit $t$ itself can equal $2^{32}$,
so one can compute $t-1$ in wider arithmetic before narrowing it.

The bound on $M$ is essential for this general streaming guarantee.
Take $M=2L$ and frequencies $(1,2L-1)$. For symbol 0 the map
$C(z,0)=2Lz$ requires $1\le z<b/2$ to land in $I$. Start at
$x=bL/2\in I$. For either radix, $L$ is a power of $b$, so dropping
digits from $x$ leaves either a value at least $b/2$ or zero. No
number of emissions works.

## Emitting one digit too late or too early

Use frequencies $(1,1)$, giving $C(z,s)=2z+s$, $a=L/2$ and $t=ba$.
Decoding reads the parity and halves the state, rounding down.

**Late.** Starting at $L$, encoding $d-1$ zeros reaches $t$.
If the encoder allows $t$ as input for symbol 1, the result is $bL+1$,
outside $I$. With word digits it wraps to 1 in 32 bits. Even with
unbounded integers the next symbol 0 emits digit 1, leaves $L$ and
codes to $2L$. Decoding returns 0 and reaches $L$, skipping the refill.
The next symbol is 0 where the source had 1.

**Early.** Start at $t-1\in I$. If the encoder emits here for symbol 0,
the digit is $b-1$, the quotient is $a-1$ and the coded state is $L-2$.
Encoding symbol 1 next gives $2L-3$. Decoding reads 1 and reaches
$L-2$, so it consumes the digit too soon. The state becomes
$b(L-2)+(b-1)=b(L-1)-1$, an odd number. The next symbol is 1 where
the source had 0.

## Sixteen independent lanes

For a source of length $N$, lane $i$ takes positions $16j+i<N$ for
$0\le i<16$ and $j\ge0$. Each lane has its own state, digit stack and
cursor. It encodes in decreasing $j$ and decodes in increasing $j$.
The table is read-only. An update in one lane leaves every other
lane's inputs and outputs untouched, so updates in different lanes
commute. Each full round admits sixteen simultaneous updates. For a
partial final round only the lanes with a remaining symbol advance.

The single-lane inverse restores every subsequence. Division with
remainder by 16 assigns every source position to exactly one such
subsequence, hence interleaving those outputs restores every bit of
the source. The same lane order, initial states and packing give the
same encoded bits under any schedule that respects each lane's order.
The proof gives parallelism without a timing guarantee.

The frame stores a 32-bit symbol count, then a 32-bit terminal state
and a 32-bit digit count for each lane. The counts must fit in their
fields. The payloads follow in lane order, each in refill order.
All multi-byte values use little-endian order. If lane $i$ emits
$k_i$ digits and there are $n$ lanes, the
complete frame occupies exactly $32+64n+d\sum_i k_i$ bits, including
1,056 header bits for sixteen lanes. The frequency table, radix and
lane count are agreed in advance.

## The binary Huffman bound

For two positive probabilities a binary prefix code assigning one
codeword per symbol has lengths $\ell_0,\ell_1$ satisfying
$2^{-\ell_0}+2^{-\ell_1}\le1$. Both terms are positive, so both
integer lengths are at least one. A single Huffman merge gives lengths
$(1,1)$, attaining the minimum average of exactly one bit. This costs
exactly $N$ coded bits for any block of $N$ symbols. Grouping symbols
into larger codewords changes the comparison.

For an actual rANS block of $B>0$ bits the strict inequality $4B<N$
certifies both a rate below a quarter of a bit per symbol and a
compression factor above four relative to that prefix code. Entropy
describes an ideal average. The finite comparison uses the stored
bit count.

For frequencies $(62,1,1)$ the two singleton leaves merge first.
The root joins their parent to the remaining leaf. This gives lengths
$(1,2,2)$ and mean $66/64=33/32$. Optimality also follows directly
from Kraft's inequality. At most one leaf can have length one, and
assigning that length to the most frequent symbol minimises cost.

## A rate bound independent of symbol order

Consider a single encoding step on a lane, starting from $x$.
Suppose it emits $k$ digits and uses $z=\lfloor x/b^k\rfloor$.
Writing $u=z\bmod f_s$ gives

$$
C(z,s)=\frac{M}{f_s}z+c_s-\left(\frac{M}{f_s}-1\right)u
\le \frac{M}{f_s}z+c_s.
$$

Since $z\ge L f_s/M$, the leading term is at least $L$. It follows that

$$
b^k C(z,s)\le x R_s,\qquad
R_s=\frac{M(L+c_s)}{f_s L}.
$$

Multiply along each lane. The intermediate states cancel, the starting
state is $L$ and the final state is at least $L$. Multiply over lanes.
If $T$ is the total payload length in bits, then
$2^T\le\prod_s R_s^{n_s}$ where $n_s$ counts occurrences of $s$.
This uses no independence assumption about the source.

Set $D=65\,536$ and require $n_s=N f_s/M$ exactly. Define
$P=\prod_s R_s^{D f_s/M}$. All exponents here are integers.
The [rate certificates](data/certificates.json) give the following
strict upper bounds, checked by clearing denominators.

| Frequencies | Exponent $U$ with $2^{U-1}\le P<2^U$ | $U+1\,056$ |
| --- | ---: | ---: |
| $(31,1)$ | 13,150 | 14,206 |
| $(62,1,1)$ | 15,199 | 16,255 |

Raising the payload inequality to power $D$ gives
$2^{DT}\le P^N<2^{UN}$. For every such block with $N\ge D$, a frame with
at most sixteen lanes therefore has length $B$ satisfying

$$
\frac{B}{N}\le \frac{T+1056}{N}
<\frac{U+1056}{D}<\frac14.
$$

This applies to either radix and any assignment of symbols to the lanes.
The rate bound counts every header field, with a table agreed at both
ends. In the concrete file format the symbol and per-lane digit counts
must fit their 32-bit fields. With multiple frames the bound applies
separately to each frame that meets its hypotheses.

## Entropy without numerical logarithms

For binary frequencies $f$ of total $M$ and $A=100\,000$, Shannon's
formula for the entropy $H$ gives

$$
2^{AH}=\frac{M^A}{\prod_s f_s^{A f_s/M}}.
$$

Both totals 32 and 16 divide $A$. Comparing the numerator with the
denominator shifted by successive integer exponents gives

$$
20062/100000 < H(31/32,1/32) < 20063/100000,
$$

$$
33729/100000 < H(15/16,1/16) < 33730/100000.
$$

The first payload bound $13150/65536$ is within $1/10000$ bit per
symbol of the first entropy. Header cost per symbol falls with block
length. These inequalities do not imply convergence to exact entropy
at fixed state precision.

## Collapsing a binary32 interval

Start with $[0,1)$ and repeatedly select its upper $1/32$ without
rescaling. Write $R$ for binary32 rounding to nearest with ties to even.
The upper endpoint stays at one. The lower endpoint becomes

$$
l_{i+1}=R\left(l_i + R\left(R(1-l_i)\cdot 31/32\right)\right).
$$

Through the fifth step the widths before narrowing are $2^{-5i}$ for
$i=0,\ldots,4$. These powers and their products with $31/32$ are exactly
representable. The first four additions produce $1-2^{-5j}$ for
$j=1,\ldots,4$, all below one on the grid of spacing $2^{-24}$.
The fifth gives the exact midpoint $1-2^{-25}$. The predecessor of one
has an odd significand, so rounding selects one. The half-open interval
is empty after five symbols. The two rare-symbol frames test 4,096
copies of that same upper symbol with integer rANS. This witness concerns
the specified unrescaled floating-point update only.
