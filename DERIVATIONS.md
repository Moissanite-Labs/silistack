# Exact identities and counterexamples

## Emissions per pass

Consider a window with room for all $k+1$ outputs, without an early stop token. The pass emits the accepted draft prefix and then one target token. This last token corrects the first rejection or follows a fully accepted prefix. Even immediate rejection emits one token.

Write $M$ for prefix length, $\tau=M+1$ for the emitted count, $L_0=1$, $L_j=P(M\geq j)$ for $1\leq j\leq k$, and $L_{k+1}=0$. The distribution of $M$ is $L_m-L_{m+1}$. The weighted sum telescopes.

$$
E_k=\mathbb E[\tau]=\sum_{m=0}^k(m+1)(L_m-L_{m+1})=\sum_{j=0}^k L_j.
$$

Independence gives $L_j=\prod_{i=1}^j\alpha_i$ for marginal rates $\alpha_i$. The chain rule gives the same formula without independence when each rate is conditional on reaching its position. A zero prefix probability makes all later terms zero. In the uniform case $L_j=\alpha^j$. Multiplying the sum by $1-\alpha$ leaves $1-\alpha^{k+1}$. At $\alpha=1$ every term is one. At $k=0$ the sum has just the guaranteed token.

The producer enumerates first failures and complete survival. The verifier counts surviving strings over a four-symbol alphabet, subtracts adjacent counts and checks both means. All 781 differences are zero.

## Correlated outcomes

Let $A_i$ mean agreement at position $i$, with the second outcome defined even on a failed first step. Put $f=P(A_1)$, $b=P(A_2\mid A_1)$ and $d=P(A_2\mid A_1^c)$. Transition rows are defined even when unreachable. Then $s=P(A_2)=fb+(1-f)d$ and $P(A_1\cap A_2)=fb$.

$$
E_{\mathrm{true}}-E_{\mathrm{indep}}=(1+f+fb)-(1+f+fs)
= f(1-f)(b-d)=\operatorname{Cov}(\mathbf 1_{A_1},\mathbf 1_{A_2}).
$$

For $f=1/2$ the following chains have the same second marginal $s=1/2$.

| $b$ | $d$ | Joint survival | True mean | Independent mean | Bias |
|---:|---:|---:|---:|---:|---:|
| $3/4$ | $1/4$ | $3/8$ | $15/8$ | $7/4$ | $+1/8$ |
| $1/4$ | $3/4$ | $1/8$ | $13/8$ | $7/4$ | $-1/8$ |

At fixed two-head latency the speedup error is the bias divided by $1+2c$. The grid contains 30 positive, 30 negative and 65 zero biases.

## Exact sampling

For any finite target $p$ and proposal $q$, define $a_x=\min(1,p_x/q_x)$ where $q_x>0$. Set $a_x=0$ on unreachable proposals. The retained mass $m_x=q_xa_x=\min(p_x,q_x)$ obeys

$$
A=\sum_x m_x=\frac12\sum_x(p_x+q_x-|p_x-q_x|)=1-\mathrm{TV}(p,q).
$$

The missing mass is $e_x=p_x-m_x=(p_x-q_x)_+$, with $Z=\sum_x e_x=1-A$. When $Z>0$, sample $r_x=e_x/Z$ after rejection. For each output token,

$$
P_{\mathrm{out}}(x)=m_x+\sum_y q_y(1-a_y)r_x=m_x+Zr_x=p_x.
$$

When $Z=0$, $p=q$ and the residual is unused (`null` in the data). Apply the identity at each reached history using the actual conditional proposal and target for that history. Discard the draft suffix on rejection and draw the bonus from the conditional target after full acceptance. The chain rule then preserves the target sequence law. The argument requires the correct conditional proposal even when draft heads are correlated.

### Direct target resampling

Replacing $r$ by $p$ gives $u=m+(1-A)p$, hence $u-p=m-Ap$. For $p\ne q$ we have $A<1$. Equality $u=p$ holds exactly when $q_x=A p_x$ for every $x$ with $p_x>0$. Indeed $m_x=A p_x<p_x$ forces $m_x=q_x$ on this support, and the converse follows by substitution. The remaining proposal mass lies outside that support.

- A full-support target forces distortion for every unequal proposal, since otherwise summing $q_x=A p_x$ would give $A=1$.
- For $p=(2/3,1/3)$ and $q=(1/3,2/3)$, naive resampling gives $(5/9,4/9)$ with TV $1/9$.
- For $p=(2/3,1/3,0,0)$ and $q=(1/3,1/6,1/4,1/4)$, the overlap is $1/2$ and direct resampling is exact. Disjoint supports also give equality because every proposal is rejected.

### Greedy rules

Always emitting the first maximizer $j$ of $q$ has TV $1-p_j$ from $p$. This is $2/3$ in the two-token example. A different rule keeps a proposed target argmax $g$ and draws from $p$ otherwise. Its output is $q_g\delta_g+(1-q_g)p$ with TV $q_g(1-p_g)=1/9$ in the same example. Matching a greedy decoding policy and reproducing a sampling law are distinct requirements.

## Latency and the optimal depth

Normalize the cost of one ordinary target token to $T_0>0$. Let $c=c_{\mathrm{head}}+c_{\mathrm{kv}}$ with $c_{\mathrm{head}}>0$ and $c_{\mathrm{kv}}\geq0$. The model assumes constant additive overhead and the same acceptance law at each compared depth.

$$
T_k=T_0(1+ck),\qquad S_k=\frac{E_k/T_k}{1/T_0}=\frac{E_k}{1+ck}.
$$

For uniform acceptance, $E_{k+1}=E_k+\alpha^{k+1}$. Cross-multiplying positive denominators gives

$$
S_{k+1}-S_k=\frac{M_k}{(1+ck)(1+c(k+1))},\qquad
M_k=\alpha^{k+1}(1+ck)-cE_k.
$$

Thus the next draft strictly hurts throughput when $\alpha^{k+1}<cS_k$, helps above the threshold and ties at equality. Moreover,

$$
M_k-M_{k+1}=(1-\alpha)\alpha^{k+1}(1+c(k+1)).
$$

For $0<\alpha<1$ the margins strictly decrease to $-c/(1-\alpha)$. The first nonpositive margin gives the smallest global maximizer. A zero margin ties the next depth. For $\alpha=0$ all margins are $-c$ and depth zero wins. The producer scans adjacent speeds. The verifier brackets the sign change by doubling, then bisects. The search extends beyond the displayed rows, for example to depth 24 at $(\alpha,c)=(9/10,1/100)$.

At $\alpha=1$ the margin is $1-c$. For $c<1$ speeds increase toward $1/c$ with no finite maximum (`best=null`). For $c=1$ all depths tie. For $c>1$ zero drafts wins. On a finite budget, stop at the budget if the speed is still increasing.

### Two roofline examples

[The roofline check](tests/roofline.py) assigns a stage with $B$ bytes and $F$ operations time $\max(B/4,F/8)$ on a synthetic machine. It serializes the base, head and KV stages. The numbers are in consistent arbitrary time units.

| Base limit | Base $(B,F)$ | Head $(B,F)$ | KV $(B,F)$ | Times $(T_0,T_h,T_v)$ | $c$ |
|---|---|---|---|---|---|
| Bandwidth | $(80,48)$ | $(4,4)$ | $(2,8)$ | $(20,1,1)$ | $1/10$ |
| Compute | $(40,160)$ | $(4,24)$ | $(4,4)$ | $(20,3,1)$ | $1/5$ |

The test computes $E_k/[T_0+k(T_h+T_v)]$ relative to $1/T_0$. Overlap between stages, changing occupancy, nonlinear cache traffic and acceptance changes with depth require a different cost or probability model.

## Training memory and gradients

For $k\geq1$ equal-size heads and $w$ bytes per logit, retaining all blocks costs $wkBSV$ bytes. Finishing and releasing each before the next costs $wBSV$ at peak. Their ratio is $k$. This accounts for live logits only. Parameters, activations, temporary workspaces, accumulated gradients and optimizer state are outside the count.

With fixed parameters, shared hidden rows $H$ and summed cross-entropy $L=\sum_h L_h$, linearity gives $\nabla L=\sum_h\nabla L_h$. No optimizer step intervenes. For head logits $z=WH+b$ on one column vector, let $e=\mathrm{softmax}(z)-\mathrm{onehot}(y)$. The contributions are $eH^\top$ for $W$, $e$ for $b$ and $W^\top e$ for $H$.

[training.py](training.py) uses integer $H,A,d$ and evaluates at $W=(\ln 2)A$, $b=(\ln 2)d$. Exponentials are powers of two. The shared gradient is represented by its rational coefficient of $\ln 2$. The simultaneous path differentiates the log partition and label terms separately. The sequential path accumulates the error-vector formulas. Equality is mathematical and makes no claim about floating-point summation order.

## Binary32 witnesses

For each row set $p=q+10^{-8}(1,0,\ldots,0,-1)$. The exact rejection mass is $10^{-8}$ and all correction probability goes to the first token. [The rational simulation](tests/rounding.py) rounds each intermediate to nearest with ties to even. [The C probe](tests/rounding.c) evaluates the corresponding float operations.

| $q$ | Operation | Binary32 result |
|---|---|---|
| $(0.5,0.5)$ | Round inputs, subtract, clip and normalize | Both entries round to $0.5$. The residual is zero and $0/0$ gives NaN under default IEC 60559 handling. |
| $(0.7,0.2,0.1)$ | Round $3p$ and $3q$, sum each left to right and normalize separately | The first difference is $-2^{-24}$ before clipping. |
| $(0.1,0.6,0.1,0.1,0.1)$ | Sum rounded overlaps left to right | The sum is $1+2^{-23}$, giving rejection mass $-2^{-23}$. |

Correct rounding of two inputs is monotone. Direct conversion alone cannot reverse a positive gap. The second example relies on different rounding errors in the two normalizations.

## Native integer scales

The native domain fixes $D=16$, $K=6$ and $V=4$. The 20 input columns of `--dump` are six heterogeneous rates, one uniform rate, head and KV costs, four target and four proposal masses, then $f,b,d$. Each is an integer numerator over $D$. Both distributions sum to $D$ in numerator units and the head cost is positive. The 21 following columns are in this order.

| Count | Integer value |
|---:|---|
| 2 | $D^6 E_6$ for the heterogeneous and uniform cases |
| 6 | $D^{k+2}M_k$ for $k=0,\ldots,5$ |
| 1 | Earliest maximizer of uniform speed on depths 0–6 |
| 1 | $D^7(E_6-1-6c)$ for heterogeneous rates, with the sign of $S_6-1$ |
| 2 | $DA$ and $D(1-A)$ |
| 1 | $D^3$ times the Markov bias |
| 8 | Four retained masses $Dm_x$, then four excesses $De_x$ |

The scalar and vector recurrences extend the survival sum by one power of $D$ at a time. The oracle counts first failures directly and cross-multiplies all candidate speeds. The maximum scaled sum is $7\cdot16^6<2^{27}$ and the maximum scaled cost is $16+6\cdot32=208$. Even their product is below $2^{35}$. Signed 32-by-32 multiplication into 64-bit lanes is exact on this domain. Larger denominators or depths require new bounds.
