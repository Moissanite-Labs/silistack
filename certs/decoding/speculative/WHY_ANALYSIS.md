# Why can a speculative decoder be lossless?

Suppose verification were free and proposals were unlimited. Even then,
a single token drawn from the wrong distribution could only be reused so
often. Which part of that limit survives a perfect implementation?

## 1. Why does a decoding problem become a transport problem?

Fix the entire prefix, including any state on which the decoding rules
depend. Write $X$ for the output token with required law $p$ and $Y$ for
the candidate with law $q$. Both laws are normalized on the same finite
alphabet. Randomness internal to the verifier disappears once we write

$$
M_{ij}=\Pr(X=i,Y=j),\qquad M\mathbf 1=p,\quad M^T\mathbf 1=q,\quad M\ge 0.
$$

Every lossless rule determines such a matrix. Conversely, for $q_j>0$,
the column $M_{\cdot j}/q_j$ specifies a conditional sampler. Zero columns
are unreachable. The operational question is how much of the joint law can
sit on its diagonal. Counting an acceptance requires actually keeping the
candidate, so its probability cannot exceed the diagonal mass.

Let $m_i=\min(p_i,q_i)$, $r_i=(p_i-q_i)_+$, $s_i=(q_i-p_i)_+$.
The two excesses have disjoint support. Their common total is

$$
z=\sum_i r_i=\sum_i s_i=\tfrac12\sum_i |p_i-q_i|
=\mathrm{TV}(p,q)=1-\sum_i m_i .
$$

For $z>0$ set

$$
M_{ij}=m_i\mathbf 1_{i=j}+r_i s_j/z .
$$

Summing rows gives $m+r=p$ and summing columns gives $m+s=q$.
The product contributes zero on the diagonal. For $z=0$, keep the diagonal
alone. This factorization supports constant-time access to a cell with
linear storage. It is the primal witness in [coupling.py](speculative_certs/coupling.py).

## 2. Why is the overlap an absolute bound?

The dual of maximum diagonal reward chooses row prices $u_i$ and column
prices $v_j$ with $u_i+v_j\ge\mathbf 1_{i=j}$. Take

$$
u_i=\mathbf 1_{p_i\le q_i},\qquad v_j=\mathbf 1_{p_j>q_j}.
$$

These prices are nonnegative and cover every diagonal exactly once.
Multiplying their constraints by any feasible joint masses and summing gives

$$
\Pr(X=Y)\le \langle u,p\rangle+\langle v,q\rangle
=\sum_i m_i=\alpha .
$$

The constructed matrix attains equality. Weak duality alone suffices.
Equivalently the event $A=\{i:p_i>q_i\}$ has probability gap $z$.
At least $z$ mass must cross its boundary in any coupling, since
$p(A)-q(A)\le\Pr(X\in A,Y\notin A)$. This is the finite equality-event
form of the maximal-coupling bound.

The transport cost here is the mismatch indicator. Its minimum is TV.
The shorthand “Wasserstein-0” sometimes describes this count of changes.
Under the usual metric convention this is $W_1$ on the discrete metric.
There is no need to take a zeroth root or define a new metric.
The same event test gives optimal success $(1+z)/2$ for distinguishing
one sample from two equally likely sources. This observable gap imposes
the limit regardless of code generation, precision or available compute.

## 3. Why subtract before resampling?

Keeping candidate $i$ with conditional probability $m_i/q_i$ consumes
exactly $m_i$ of the required output mass. For $q_i=0$ set that conditional
value to zero. The proposal can never supply this token. On rejection,
the remaining unconditional mass for token $i$ is $p_i-m_i=r_i$. Thus
the aggregate conditional recovery law must be $r/z$ whenever $z>0$.
An implementation may correlate recovery with the rejected candidate
if it preserves this aggregate law. Independent recovery gives the
product construction above.

$$
\Pr(X=i)=q_i\Pr(\text{keep}\mid Y=i)+z\Pr(X=i\mid\text{reject})
=m_i+r_i=p_i .
$$

Equality of the inputs makes rejection impossible. Disjoint supports
force rejection and make $r/z=p$. A **bonus** after all candidates
succeed is a fresh draw from the target conditional at the longer prefix.
It has no previously consumed mass. The subtracted law applies only on
rejection.

### Three ways to lose mass or move it

Take $p=(1/2,1/3,1/6)$ and $q=(1/4,3/4,0)$. Here $m=(1/4,1/3,0)$,
$z=5/12$ and $r/z=(3/5,0,2/5)$. The dual prices $(0,1,0)$ and
$(1,0,1)$ certify the diagonal $7/12$.

1. **Redraw from the target.** The error vector is $zp-r$. Its TV is
   $z\,\mathrm{TV}(p,r/z)=5/36$ here. This bug can be silent on a
   degenerate test, for example when the supports are disjoint.
2. **Use the clamped vector as a unit CDF.** The purported output $m+zr$
   has total $1-z+z^2$. The missing $z(1-z)=35/144$ is a probability
   of failure. Adding a distinct failure token to the alphabet gives TV
   $35/144$. Assigning the hole to the final token gives TV $7/48$.
   A sampler that scales its uniform ticket by the actual residual total
   already normalizes implicitly and avoids this failure.
3. **Lose a denominator.** Binary16 has minimum positive normal
   $2^{-14}$ and minimum positive subnormal $2^{-24}$. The inputs
   $p=(9,23,32736)/32768$ and $q=(1,15,32752)/32768$ are representable.
   Flushing the first proposal denominator $2^{-15}$ to zero and rejecting
   on division by zero destroys its entire accepted mass. Holding all
   other operations exact, the original residual returns only half that
   mass to its owner. TV is $1/65536$. The result depends on the specified
   handling of division by zero. A saturating decision to keep this
   positive-target token would preserve its correct acceptance.

   A second control uses $p=(1/4,1/4,1/2)$ and
   $q=(t,1/8,7/8-t)$ with $t=2^{-26}$. The first denominator lies below
   the midpoint $2^{-25}$ and rounds to zero even with gradual underflow.
   Rounding only this denominator and rejecting on zero gives TV
   $t(1/8)/(3/8-t)=1/201326584$. Neither experiment simulates an entire
   low-precision pipeline.

## 4. Why can several drafts share one target?

Let $w_j$ be the probability of reaching attempt $j$ and $p^{(j)}$ the
normalized target still owed there. Start with $w_1=1$, $p^{(1)}=p$.
Attempt $j$ contributes unconditional accepted token masses

$$
b_{ji}=w_j\min(p^{(j)}_i,q^{(j)}_i),\qquad
w_{j+1}p^{(j+1)}_i=w_j(p^{(j)}_i-q^{(j)}_i)_+ .
$$

Summing the right-hand side determines $w_{j+1}$. Normalize only when it is
positive. Telescoping yields $\sum_{j\le k} b_{ji}+w_{k+1}p^{(k+1)}_i=p_i$,
with zero final term if nobody reaches recovery. The first worked draft
above followed by $(1,1,3)/5$ and $(1,1,2)/4$ accepts masses $7/12,1/4,1/24$.
The remaining $1/8$ goes to the first token.

Each $q^{(j)}$ must describe the proposal **conditional on reaching that
attempt**. Independent parallel proposals suffice. Repeated copies of a
single random draw generally violate the assumption if scored as fresh
draws. The proof gives losslessness for this ordered procedure. It makes
no claim of optimality over arbitrary joint sets of proposals.

## 5. Why does the length formula have an extra token?

Let $S_d$ be the probability of taking at least $d$ proposed edges,
$S_0=1$. A verification cycle emits the accepted prefix plus one recovery
or bonus token. Ignoring external stopping rules, its length $L$ obeys

$$
\mathbb E[L]=\sum_{d=0}^{\gamma} S_d,
\qquad \mathbb E[\text{accepted proposals}]=\mathbb E[L]-1 .
$$

For constant independent acceptance $S_d=\alpha^d$. This gives
$(1-\alpha^{\gamma+1})/(1-\alpha)$, with value $\gamma+1$ at $\alpha=1$.
For an inhomogeneous chain, propagate live state masses $f_0$ from a point
mass at the root. At level $d$, send $f_d(s)b_{ji}(d,s)$ to child
$T(d,s,j,i)$. Sum contributions landing in the same sufficient state.
For one Markov draft this multiplies the live row vector by the entrywise
minimum of the two transition matrices. Then $S_d=\sum_s f_d(s)$.
The equivalent backward recursion is

$$
E_d(s)=1+\sum_{j,i} b_{ji}(d,s) E_{d+1}(T(d,s,j,i)),\qquad E_\gamma=1 .
$$

States may encode branch-specific future drafts. Target conditionals must
agree with the emitted prefix, and future proposals must have the specified
laws given the path taken. Applying the one-token identity at each such
prefix and restarting after a stop gives the target stream law by the
chain rule. Conditioning on a particular accepted length can itself bias
tokens. The length distribution alone would be insufficient evidence of
losslessness.

## 6. Why does a finite search prove a global optimum here?

One verification costs 1. A full regular tree has
$N_{k,d}=\sum_{i=1}^d k^i$ proposed edges, each charged $c$. For fixed
width and consistent prefix policies the score is
$G_d=(\sum_{i=0}^d S_i)/(1+cN_{k,d})$. Extending it improves the score
exactly when $S_{d+1}>G_d c k^{d+1}$. For positive cost, the ratio
$S_j/(c k^j)$ decreases weakly with $j$. At the first non-improvement
all further levels have marginal ratios at most the current average,
so no longer tree can win. The bounded search also handles zero cost
by monotonicity of survival.

For repeated independent drafts $p=(1/4,3/4)$ and $q=(3/4,1/4)$,
the first rejection leaves the second token as the entire residual.
Thus $\alpha_k=1-(1/2)(3/4)^{k-1}$. At $c=1/64$ the exact depth winners are

| Width | Depth | Score |
|---:|---:|---:|
| 1 | 5 | 42/23 |
| 2 | 3 | 89/48 |
| 3 | 2 | **2289/1216** |
| 4 | 2 | 13171/7168 |
| 5 | 2 | 668577/385024 |

Every width $k\ge6$ is bounded at every depth by granting perfect
acceptance at width 6, since this raises survival and weakly lowers cost.
The bound peaks at depth 1 with $64/35<2289/1216$. The no-draft score
is 1. This proves the winner over **all finite regular widths and depths**
for the given laws and cost. The general search terminates for unequal
laws and positive cost because the width-one gain tends to zero and
$c k\ge1$ precludes improvement. Perfect width-one drafts at $0<c<1$
have supremum $1/c$ without a finite maximizer. The implementation reports
this case explicitly.

The time-varying example has a separate finite search over widths 1–4
and depths 1–3. Independent path enumeration checks each candidate.
Real verification cost can grow with tree size. A different cost function,
adaptive pruning, proposal correlations or a changed target can change
the winner.

## 7. Why can wider arithmetic only help so far?

A single-draft chain with conditional overlaps bounded by $a<1$ satisfies
$S_d\le a^d$ even without independence. The expected output is at most
$\min(\gamma+1,1/(1-a))$ before charging for draft work. Perfectly fast
verification cannot transfer additional mass across the separating event
in section 2. More independent drafts change the experiment and its cost.

For a scan that reads two dense 32-bit laws and materializes both the
residual and its inclusive CDF, the logical traffic is $16V$ bytes.
At sustained bandwidth $B$ for those transfers and rate $F$ for $I$
relevant operations, the idealized roof gives

$$
t_{\rm scan}\ \ge\ \max(16V/B,\ I/F).
$$

This bound requires consistent definitions of operations and memory level.
Warm cache traffic can differ greatly from external memory traffic.
Prefix sums also have a carry dependence between vectors, and a draw
adds dependent probes. Parallel lane arithmetic leaves the data volume
and that dependence in place. A sampler that avoids materializing an
array changes the traffic premise. The measured rates are logical rates
for this particular interface. They cannot identify which roof is active
or predict end-to-end token throughput.

The probability limit follows from observable event mass. The engineering
limit follows from the data that this interface must move. A tighter
hardware conclusion would require independent measurements of bandwidth,
instruction throughput and the rest of the decoding pipeline.

**Scope.** N0 covers the coupling, transport dual, survival recursion,
cost comparison and scan algorithm. N1 describes the local, reproducible
failure witnesses, worked optimization certificates and implementation
checks. No priority claim follows from these computations.
