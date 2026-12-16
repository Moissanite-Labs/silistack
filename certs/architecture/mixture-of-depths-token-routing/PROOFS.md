# Proofs and conventions

## Selection, workspace and bypass

For $r\in\mathbb Q^T$ and $1\le C\le T$, compare $(r_i,-i)$ in descending
lexicographic order. Let $S$ contain the first $C$ indices and $S^c$ the
remaining positions. The keys are distinct, so each rank from 1 to $T$
occurs once. Equivalently, a certificate supplies $C$ distinct indices and
every key inside the set beats every key outside. This cut uniquely identifies
$S$, implies weak score separation and handles $C=T$ by an empty comparison.
The score cutoff is $\tau_C=\min_{i\in S}r_i$.

Gather $S$ in **original sequence order**. With $P$ the corresponding
$C\times T$ row selector, $PP^\top=I_C$ and $P^\top P$ is the diagonal
membership mask. Scatter the block contribution by

$$
Y=X+P^\top\operatorname{diag}(Pr) f(PX).
$$

The row at $i\in S$ is $x_i+r_i f_i$. At every $i\in S^c$ the scatter row
vanishes, hence $y_i=x_i$ and $\lVert y_i-x_i\rVert=0$ in every norm.
Exactly $C$ tokens visit the block, even when a selected gate is zero.

The packed input, attention matrix, FFN hidden state and packed output have
shapes $(C,d),(C,C),(C,d_{\rm ff}),(C,d)$. At four bytes per element these
four buffers occupy $4C(2d+C+d_{\rm ff})$ bytes for **every** score vector.
The external residual stream remains $T\times d$ and the index list has
length $C$. This workspace accounting excludes allocator overhead, routing
scratch, parameters and storage for arbitrary-precision arithmetic.

### Exact attention witnesses and derivatives

For scalar examples, use a positive rational attention kernel on the selected
prefix $J_i=\{j\in S:j\le i\}$. Set $K_{ij}=1+(x_i-x_j)^2$ on $J_i$, zero
elsewhere, and let $A$ be its row normalization. The block returns
$f_i=1+\sum_j A_{ij}x_j$. This kernel isolates the routing effect without
approximating exponentials. With $v=x_i$, $n=|J_i|$ and
$p_k=\sum_{j\in J_i} x_j^k$, expansion gives

$$
Z_i=n(1+v^2)-2vp_1+p_2>0,\qquad
f_i=1+\frac{(1+v^2)p_1-2vp_2+p_3}{Z_i}.
$$

The verifier checks these moments independently of direct matrix generation.
An empty threshold selection simply bypasses all rows.

Hold $X$ fixed and assume the block receives scores only through membership
and the output gate. On a region with fixed $S$, an upstream adjoint $u_i$
gives $\partial\mathcal L/\partial r_i=\langle u_i,f_i\rangle$ on $S$ and
zero elsewhere. Removing the gate leaves no direct score derivative. The
gated derivative can also vanish for particular adjoints or block values.
For the linear loss $\sum_i u_i y_i$, an exact score step of one third of
the positive cutoff gap preserves $S$. The verifier checks the loss increment
in every coordinate, using a unit reference gap for $C=T$. At a boundary
tie only the fixed-branch derivative is certified. The hard selector may be
discontinuous there. Other losses on the scores can provide separate gradients.

## FLOPs and depth budget

Use positive widths and coefficients. Write $F=\alpha T d d_{\rm ff}$,
$A=\beta T^2d$ and $\rho=C/T$. The two-term cost counts the linear FFN and
quadratic attention work. It omits routing, data movement and projections.
Substitution gives

$$
\Phi(T)=F+A,\qquad \Phi(C)=\rho F+\rho^2 A,\qquad
R=\frac{\Phi(C)}{\Phi(T)}.
$$

Thus $R$ is a positive weighted average of $\rho$ and $\rho^2$.
For $C<T$, $\rho^2<R<\rho$. For $C=T$ all three equal one.
At $\rho=1/8$ the attention term falls by a factor of 64 and the FFN term
by a factor of 8.

The exact depth multiplier is $1/R$. Divide $L\Phi(T)=N\Phi(C)+s$ with
$0\le s<\Phi(C)$. Exactly $N=\lfloor L/R\rfloor$ routed layers fit, an
increase of $N-L$. The strict slack bound rules out one more layer.
For $(T,C,d,d_{\rm ff},\alpha,\beta,L)=(1024,128,128,512,4,4,12)$,
$R=5/96$. The budget fits 230 layers, 218 extra, with 16,777,216 FLOPs left.

## Future-token obstruction

Fix any $C<T$ and $t<T$. Permute the first $T-1$ scores
$1/(T+1),\ldots,(T-1)/(T+1)$ so that $r_t=(T-C)/(T+1)$.
Start with $r_T=-1/(T+1)$. There are exactly $C-1$ scores above $r_t$.
Raise only $r_T$ to $T/(T+1)$. The cutoff increases by $1/(T+1)$ and
position $T$ displaces precisely $t$. With $X=r$ from the initial sequence,
every initially selected feature is positive. Consequently $r_t f_t>0$
before the change and the entire increment disappears afterward.

In `leakage.jsonl`, `score_out` keeps all features fixed. `changed_out`
also changes the final feature so the router can be the identity in both
runs. Both interventions agree on all outputs before $T$ with each other.
The original and intervened prefixes differ at $t$. Any deterministic
prefix predictor receives identical information at $t$ for the two inputs,
so it cannot reproduce both global labels. Full capacity has no such flip.

### Causal policies and calibration

Assume each feature and score at $i$ depends only on the prefix through $i$.
Use $m_i=\mathbf 1[g(x_i)>\theta]$ with a fixed threshold, and a causal block.
Two sequences equal through $t$ have identical decisions and selected pasts
at each $i\le t$. The kernel and gated residual then give identical prefix
outputs for **every** suffix. The same induction applies to stacked causal
blocks. The rational examples use $g(x)=x$.

All $T+1$ counts from zero through $T$ are possible. Even exact rate
calibration cannot ensure per-sequence capacity. For independent decisions
with success probability $\rho$, the count $B$ has $\mathbb E B=C$ and
$\operatorname{Var} B=C(1-\rho)$. A rate loss
$(\mathbb E[B]/T-\rho)^2$ is zero here. The variance is positive for $C<T$.
The exhaustive check sums the probabilities of all binary score sequences
for every length and capacity through six.

A cap admits only the first $C$ successes and yields $\min(B,C)$. To fill
exactly when $T$ is known, track remaining slots $s$ and positions $q$,
including the current one. Reject if $s=0$, accept if $s=q$, otherwise use
the threshold. Every step preserves $0\le s\le q$ after both counters update,
so the final $s$ is zero. Both policies use prefix information and the fixed
horizon. Their accepted sets can differ from global top-$C$.

## Ties, starvation and binary32

**Boundary ties.** If $m$ scores equal $\tau_C$ and $k$ slots remain after
taking the strictly larger scores, exactly $\binom{m}{k}$ subsets maximize
total score. Each optimum includes every larger score by exchange.
For $r=(2/3,2/3,4/3)$, $C=2$ and $X=(1/4,1/2,3/4)$, sets $\{1,3\}$ and
$\{2,3\}$ give different final query rows $(5/9,4/9)$ and $(17/33,16/33)$.
Index order chooses the first set.

**Starvation.** Effective depth counts visits. With the same $S$ across $L$
layers, every omitted token stays equal to its input by induction and has
depth zero. Replacing even-numbered layers by dense layers gives every token
at least $D=\lfloor L/2\rfloor$ visits, even if the other masks vary.
The depth fixtures take $f(v)=1+v$ and dense gate one. Each visit with gate
$a$ multiplies $1+v$ by $1+a$. For a static routed score $r_i$ and $h_i$
total visits, the final value is
$(1+x_i)2^D(1+r_i)^{h_i-D}-1$, using $D=0$ for the all-routed stack.

**Binary32.** Nearest-even rounding is monotone. A strict numeric reversal
is impossible, but a collision can reverse the total order after tie-breaking.
For $C=2$ take
$r=(1/2,1+2^{-26},1+2^{-25},9/8)$ and $x_i=i/8$.
The middle gap is $1/8$ of the local ULP $2^{-23}$. Both round to one.
The selected set changes from $\{3,4\}$ to $\{2,4\}$. Keep the original gates
to isolate the selection effect. The common last query changes even with
causal masking. With all selected keys visible, **every** normalized entry
changes from the first matrix to the second.

$$
\frac{1}{129}\begin{pmatrix}64&65\\65&64\end{pmatrix}
\quad\longrightarrow\quad
\frac{1}{33}\begin{pmatrix}16&17\\17&16\end{pmatrix}
$$

For positive normal witnesses, the verifier decodes each candidate bit pattern
and its two neighbors as rationals. The original score must lie between their
midpoints with the candidate. Endpoints belong to the even significand.
The 108 witnesses include exact midpoints. All 1,368 unmasked coefficients
change. Causal matrices retain structural zeros.

## Native domain

The C batches cover every $1\le C\le T\le65$, with 263 lanes per length.
The block is $1+\sum_{j\in S,\,j\le i}x_j$. The causal comparison uses
$r_i>0$. Each pair changes only the final score. The independent exhaustive
ternary test uses $r_i=x_i$ and sums selected squares instead.

For extreme signed scores, all features are zero and the block equals one.
Otherwise $|r_i|<2^{35}$, $0\le x_i\le4$ and the block is at most 261.
Native costs use $\alpha=\beta=4$, $d\le65536$ and $d_{\rm ff}\le262144$.
Claims outside $[1,2^{48}]$ are rejected and masked before multiplication.
The largest comparison product is bounded by $2^{48}65^2<2^{63}$.
SIMD multiplies the two 32-bit halves of the left operand by a nonnegative
32-bit right operand and recombines the low 64 bits. The bounds make this
exact for the signed results. Timing is the only floating-point computation.
