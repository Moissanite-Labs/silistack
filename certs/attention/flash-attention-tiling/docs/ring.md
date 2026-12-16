# Causal work on a ring

A valid pair satisfies $0 \le j \le i < L$. Work counts valid pairs, including the
diagonal. It excludes communication, padding, synchronization and idle time.
The full triangle has $T=L(L+1)/2$ pairs. Rank $r$ holds its queries fixed
and sees KV owner $(r-h)\bmod P$ at hop $h=0,\ldots,P-1$. Each owner visits
each rank exactly once.

## Consecutive queries

Let $L=Pm$, with $P,m$ positive integers. Rank $r$ owns the half-open interval
$[rm,(r+1)m)$. Query $i$ has $i+1$ valid keys, so

$$
W_r=\sum_{i=rm}^{(r+1)m-1}(i+1)=m\left(rm+\frac{m+1}{2}\right).
$$

The same sum counts one lower triangular block at hop zero, $r$ earlier
full blocks of $m^2$ pairs each and $P-1-r$ skipped blocks. Successive ranks
differ by $m^2$, so the endpoints attain both extremes. Dividing by $T/P$
and $W_0$ gives the exact ratios

$$
\frac{W_{P-1}}{T/P}=\frac{(2P-1)m+1}{Pm+1},
\qquad
\frac{W_{P-1}}{W_0}=\frac{(2P-1)m+1}{m+1}.
$$

At fixed $P$, the limits as $m$ grows are $(2P-1)/P$ and $2P-1$.
The former tends to two as $P$ grows. For $P>1$, both limits strictly
exceed the corresponding finite ratios because each diagonal contributes
an extra half pair per query relative to a continuous triangle. For example,
$P=3,m=4$ gives work $(10,26,42)$, peak/mean $21/13$ and peak/min $21/5$.

## Reflected chunks

Assume $L=2Pc$ with positive integer $c$. Divide the sequence into $2P$
consecutive chunks of $c$ tokens. Rank $r$ holds chunks $r$ and $2P-1-r$.
The first chunk's indices pair one-to-one with the second's via $i\mapsto L-1-i$.
Each pair contributes $(i+1)+(L-i)=L+1$ valid keys. Every rank therefore
executes $c(L+1)=T/P$ pairs. Both work ratios equal one.

This proof of total work holds for any permutation of KV visits. With the
same folded placement for Q and KV and a synchronized rotation, it also
balances ranks within each hop.

- A local visit has two diagonal blocks, one full block and one skipped
  block. The cost is $2c(c+1)/2+c^2=2c^2+c$.
- For a remote owner $s<r$, both query chunks attend to its early chunk
  and neither attends to its late chunk. For $s>r$, only the later query
  chunk attends, to both chunks of $s$. Each remote visit costs $2c^2$.

These equalities assume equal chunk lengths. A partial last chunk needs a
separate count. The totals also give no guarantee of equal elapsed time.

## Exact output check

The reference materializes a square table of rational powers with zeros
above the diagonal. The ring simulation skips a KV block if its first
index exceeds the last query index. It processes a strictly earlier block
in full and clips diagonal blocks at each query. For $B$ equal aligned
chunks the grid contains $B$ diagonal blocks and $B(B-1)/2$ blocks each
strictly above and below the diagonal. Here $B=P$ or $2P$.

For every query, the simulator marks bit $j$ as it consumes key $j$.
A repeated bit fails immediately. The final mask must equal $2^{i+1}-1$.
After a visit the running maximum is $M$, and the mass and two value
sums contain exactly the consumed terms weighted by $b^{s_{ij}-M}$.
When $M$ increases from $M_0$, multiplication by $b^{M_0-M}$ restores
that invariant for all prior terms. The final common power cancels in
the quotient, proving equality for any visit order. All causal rows
include the diagonal, so the mass is positive.

Each record includes Q, K, V, the base, every normalized output component,
rank-by-hop counts, rank totals, both ratios and global block counts.
The verifier repeats both schedules for every stride $1\le d\le P$ coprime
to $P$. Multiplication by $d$ permutes hop indices modulo $P$, so hop $h$
must match the original count at $(dh)\bmod P$. All 80 runs must match the
dense outputs, rank totals and block counts. Rational strings use reduced
fractions with positive denominators, with the denominator omitted for integers.
