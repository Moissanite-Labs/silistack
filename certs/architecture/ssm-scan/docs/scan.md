# Rational scans and SSD

An event sends a column vector $h$ to $Ah+b$. Composition places the later
event on the left. Both parenthesizations of three events give

$$
(A_3 A_2 A_1,\ A_3 A_2 b_1 + A_3 b_2 + b_3).
$$

This follows by distributivity and matrix associativity, including when
$A_t=a_t I$. The two-sided identity is $(I,0)$. Consequently any partition
into contiguous nonempty blocks gives the same prefixes if local prefixes
compose **after** all complete blocks to their left. This argument holds
for arbitrary rational maps and arbitrary positive block widths.

The replay checks the two identity laws on each event and both orders of
parenthesization on every adjacent triple. Python uses Kogge–Stone doubling
with distinct input and output rounds. C computes exclusive Blelloch prefixes
with identity padding, then appends the event at each index. Each language
compares the full state history against a direct recurrence. Each also scans
the block summaries and checks the **entire affine prefix** at every token
against the tree, including its linear part.

## Affine fixtures

Indices start at zero. Let $q=t+\mathrm{seed}$, with seed 17 in the corpus.
The initial state is $h_{-1}=(2/3,-1/7)^\top$ and the shifts are

$$
b_t=\left(\frac{(7q\bmod 17)-8}{3},
          \frac{((3q+5)\bmod 19)-9}{5}\right)^\top.
$$

The scalar gates cycle through $(1/2,-2/3,0,1,1/3,-1/2,3/2)$ indexed by
$q\bmod 7$. The dense fixture uses the following noncommuting matrices
indexed by $q\bmod 3$.

$$
\frac{1}{2}\begin{pmatrix}1&1\\-1&1\end{pmatrix},
\quad\frac{1}{2}\begin{pmatrix}1&-1\\-1&-1\end{pmatrix},
\quad\frac{1}{2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}.
$$

Each record checks two partitions. One repeats the chosen block size $B$.
The other begins with a singleton and cycles through $(3,4,7,8,16)$
starting at $B$. Both clip the last block to the remaining tokens.
The stored witness is $\sum_t (t+1)(h_{t,0}+2h_{t,1})$.

## SSD fixtures and basis changes

Use $h_{-1}=0$ and $a_t$ from $(1/2,2/3,1/3)$ indexed by $q\bmod 3$.
The projections and input are

$$
\begin{aligned}
B_t &= \left(\frac{((7q+1)\bmod 13)-6}{2},
              \frac{((5q+2)\bmod 11)-5}{3}\right)^\top,\\
C_t &= \left(\frac{((3q+2)\bmod 7)-3}{5},
              \frac{((q+6)\bmod 13)-6}{2}\right)^\top,\\
x_t &= \frac{((11q+4)\bmod 17)-8}{7}.
\end{aligned}
$$

Write $p(i,j)=\prod_{k=j+1}^i a_k$ for $i\ge j$, including $p(i,i)=1$.
Unrolling $h_t=a_t h_{t-1}+B_t x_t$ and applying $C_i^\top$ gives the
lower triangular operator $M_{ij}=p(i,j) C_i^\top B_j$ with zero upper
triangle. Across a cut after index $r$, $p(i,j)=p(i,r)p(r,j)$ for every
$i>r\ge j$. Thus the **decay mask** is 1-semiseparable. The projected
operator has off-diagonal rank at most the state dimension $N$.
Both verifiers check a rank-two minor of the projected operator at seed 17.

$$
\det M_{(2,3),(0,1)}
= \det\begin{pmatrix}5/3&-2/3\\-59/90&22/45\end{pmatrix}
= 17/45.
$$

For a chunk $[s,e]$ the summary has scalar linear part $p(e,s-1)$ and
offset $\sum_{j=s}^e p(e,j) B_j x_j$. The exclusive prefix of these
summaries evaluated at zero gives $h_{s-1}$. For each token inside this
chunk, the quadratic local term and incoming projection satisfy

$$
y_i=\sum_{j=s}^i p(i,j) C_i^\top B_j x_j
     + p(i,s-1) C_i^\top h_{s-1}.
$$

Every output agrees with the full matrix product and the sequential
recurrence. The stored witness is $\sum_t(t+1)y_t$. Scalar witness
sums are compact replay results. All elementwise checks happen before
the verifier accepts the record.

Under $A'_t=S A_t S^{-1}$ and $B'_t=S B_t$, induction gives $h'_t=S h_t$.
Then $C'_t=S^{-\top} C_t$ preserves the readout. The corpus uses both a
rational orthogonal rotation and a general invertible matrix.

$$
S_1=\frac{1}{5}\begin{pmatrix}3&-4\\4&3\end{pmatrix},
\qquad
S_2=\begin{pmatrix}2&1\\-1&1\end{pmatrix}.
$$

Python recomputes the entire causal matrix in each basis. C propagates
each unit impulse through the transformed dynamics. Both check the
inverse, the conjugated transition at every token and every entry of the
resulting input-output map.

## Other rational sequences

The C replay fixes the state dimension at two for these records.
In `python/scan.py`, `check_affine(events, initial, partitions)` accepts
a list of scalar or square-matrix events, a nonempty initial vector,
and lists of positive widths that each sum to the sequence length.
Use the same representation for all gates in one call.
`check_ssd(decay, inputs, outputs, x, width, bases=())` accepts lists of
strictly contractive positive gates, input and output projection vectors,
input samples and an equal chunk width dividing the length. Each optional
basis entry is a pair of a matrix and its inverse. Use lists or tuples
of integers and `Fraction` values. Both routines support arbitrary positive
state dimension and return the verified history or output sequence.
