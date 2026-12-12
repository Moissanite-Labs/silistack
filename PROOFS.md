# Proofs and witnesses

Indices start at zero for positions and one for heads. Causality always includes the current token. All exponentiated scores below use base 2.

## Slopes, bias and shifts

For $H\in\{4,8,16,32\}$ put $t=2^{1/4}>0$ and $b=32/H$. Then $m_h=t^{-bh}$ and $m_h^4=2^{-bh}$. Reducing the exponent modulo four gives a monomial $a t^p$ with $a$ dyadic. Positivity and the fourth power determine its value uniquely. If $m_h$ were rational, the exponent of 2 in its fourth power would be a multiple of four. Thus $m_h$ is rational exactly when $4$ divides $bh$.

| Heads | Adjacent ratio | Span $m_1/m_H$ | Heads with rational slopes |
| --- | --- | --- | --- |
| 4 | $1/4$ | $64$ | All |
| 8 | $1/2$ | $128$ | All |
| 16 | $1/\sqrt{2}$ | $128\sqrt{2}$ | Even indices |
| 32 | $1/t$ | $128t^3$ | Multiples of four |

Dividing successive powers gives $m_{h+1}/m_h=2^{-8/H}$. Since $m_H=1/256$, the span is $2^{8(H-1)/H}$. Any fixed positive penalty budget $P$ gives a continuous distance horizon $P/m_h$ with this same longest-to-shortest ratio.

For $j\le i$ the bias is $m_h j-m_h i=-m_h(i-j)$. Adding $\Delta$ to both indices cancels in the difference. It also preserves $j>i$, where the mask denotes $-\infty$. This proves equality for all valid integer shifts, including extension beyond any training prefix. It gives no accuracy guarantee on longer inputs. The verifier compares every signed shift within a $17\times17$ matrix, its length-eight prefix and a separate translation by $2^{80}$.

## Geometric mass

A uniform content score contributes the common factor $2^c$. Divide it out. The remaining masses are $r^d$ for $r=2^{-m_h}$ and $0\le d<n=i+1$. Since $0<r<1$, each successive mass is strictly smaller. For $1\le W\le n$,

$$
Z=\sum_{d=0}^{n-1}r^d=\frac{1-r^n}{1-r},\qquad
\frac{\sum_{d=W}^{n-1} r^d}{Z}
=1-\frac{1-r^W}{1-r^n}
=\frac{r^W-r^n}{1-r^n}.
$$

Multiplication by $1-r$ cancels all interior terms in either sum. Both denominators are positive. The verifier uses an indeterminate $X$, forms both sums directly and checks the cleared identities coefficient by coefficient for every prefix and window. This works without evaluating any irrational power. A window wider than the prefix has zero tail.

For a dyadic head here, $m=1/D$ with integer $D\ge2$. A rational $r$ cannot satisfy $r^D=1/2$ because the exponent of 2 in a rational $D$th power is divisible by $D$. The verifier also reduces the sums using $X^D=1/2$. Two different tables admit direct rational checks.

* Sampling distances $0,D,\ldots,16D$ gives ratio $1/2$, sum $131071/65536$ and mass $4095/131071$ beyond the five nearest sampled entries.
* Scaling the logits by 256 gives integer exponents at unit distance and ratio $2^{-256m}$. Scaling changes the attention distribution.

## Distant matches and finite precision

Take a query $q=2$, a matching key $7/4$ and a local key $1/4$. The match margin is $\Delta=3$. For any positive margin the penalized score gap is $\Delta-md$. It vanishes at $d^*=\Delta/m$ and is negative for $d>d^*$. The first losing integer is $\lfloor d^*\rfloor+1$. For every head the verifier proves minimality of the recorded integer $d$ by checking

$$
(d-1)^4m^4\le\Delta^4<d^4m^4.
$$

The terms are nonnegative and rational. Dyadic heads also get a direct score comparison at the tie and the following token. An upper bound on the margin yields the corresponding sufficient distance for loss. A smaller positive slope delays loss, and zero slope leaves the gap unchanged. The obstruction concerns the ranking of two logits in one head. A lower-ranked token can still have positive attention mass.

For $d=2^{22}$ and $m=1/256$, the exact bias is $-16384$. Its next binary32 neighbor toward zero is $2^{-10}$ higher. Both $1/10000$ and the nearest binary32 increment lie strictly below the midpoint gap $2^{-11}$. Adding the increment and rounding to nearest therefore returns the original bias even though the exact score increased. The verifier checks the stored bits, the adjacent representable value and the rounded sum for all 28 dyadic heads. This is absorption during addition. The bias itself is a normal, exactly representable value.

## Work and rolling memory

For $1\le W\le S$, row $i$ contains $\min(i+1,W)$ keys. Summing the ramp and plateau gives

$$
E_{\rm full}=\frac{S(S+1)}{2},\qquad
E_{\rm local}=\frac{W(W+1)}2+(S-W)W=SW-\frac{W(W-1)}2,
$$

$$
E_{\rm full}-E_{\rm local}=\frac{(S-W)(S-W+1)}2.
$$

For a score dot product and value accumulation of dimension $D$ each, counting a multiply-add as two operations and starting both sums at zero gives $4D$ operations per active edge. Multiply the saved edge count by this factor under that convention. Normalization, projections and any work on masked entries are excluded. Fixed $W$ gives linear active work in $S$.

Writing token $i$ to slot $i\bmod W$ replaces $i-W$ once $i\ge W$. The latest $\min(i+1,W)$ indices have distinct residues and occupy all live slots. Hence peak KV occupancy per layer is $\min(S,W)$ token pairs. For $K$ KV heads of dimension $D$ and $b$ bytes per scalar, the dense payload is $2KDb\min(S,W)$ bytes. Full causal caching takes $S$ pairs. These are payload sizes without allocator overhead.

## Reachability and blindness

Write $A_{ij}=1$ if $0\le i-j<W$ and zero otherwise. A length-$L$ path is a decomposition of $d=i-j$ into $L$ steps in $[0,W-1]$. Partial sums stay between the endpoints. For $d\ge0$ the path count is

$$
(A^L)_{ij}=[x^d]\,\left(1+x+\cdots+x^{W-1}\right)^L
=\sum_{k=0}^{\min(L,\lfloor d/W\rfloor)}(-1)^k \binom{L}{k}\binom{d-kW+L-1}{L-1}.
$$

The sum for $L\ge1$ follows by expanding $(1-x^W)^L(1-x)^{-L}$. Future entries are zero. No decomposition exceeds $L(W-1)$. For any $0\le d\le L(W-1)$ repeatedly take the smaller of the remaining distance and $W-1$, padding with zeros. This uses at most $L$ nonzero steps, including the case $W=1$ where only $d=0$ is possible. At depth zero the identity matrix gives the same support rule. The verifier multiplies integer matrices and compares every entry with the coefficient formula and support bound.

For arbitrary deterministic local layers, assume each output reads only states in its allowed window and fixed positional inputs. This permits residual connections, per-token operations and content-dependent attention. At depth zero the state at $i$ reads just input $i$. Taking the union of the preceding windows in the induction step puts every dependency in $[\max(0,i-L(W-1)),i]$. Thus whenever $i=L(W-1)+1<S$, changing input zero by any amount leaves output $i$ unchanged for all parameter choices. A path inside the cone permits dependence without guaranteeing it.

The rational witness starts at $x_i=(3-i)/5$. For $J_i$ the live window, let $a_{ij}=2^{(1+(i\bmod 2))(j\bmod 3)}$ and update

$$
x'_i=x_i+\frac23\frac{\sum_{j\in J_i}a_{ij}x_j}{\sum_{j\in J_i}a_{ij}}.
$$

The positional scores are fixed, so this block is linear. Propagating the unit vector at position zero gives the exact coefficient of a symbolic perturbation. All allowed coefficients are positive. The verifier checks a nonzero response at the boundary, zero response beyond it and agreement with a separate run using $\delta=-7/11$.

## Hybrid layers and sink eviction

Let $G$ be the full lower triangular mask. For $j\le i$, the summand at index $j$ in $(GA^k)_{ij}$ is positive because $(A^k)_{jj}=1$. Causality excludes every future position. Further local layers preserve full prefix support by their diagonal terms. The maximal reachable distance goes from $\min(S-1,k(W-1))$ to $S-1$ at the first global layer, possibly already saturated. With equal KV payload per token, peak mean occupancy over this block is $(kW+S)/(k+1)$ tokens per layer.

Give token zero mass 8 and all other tokens mass 1, with fixed logits. At query $W-1$ the denominator is $W+7$. At query $W$ the rolling buffer holds tokens 1 through $W$, so the denominator drops to $W$. A separate pinned slot retains zero and gives $W+8$ at that same query. For arbitrary positive fixed masses, deleting the sink from the pinned set decreases the denominator by its mass and changes each remaining probability to $p_j/(1-p_0)$. This is a strict increase. Across successive queries the incoming mass can cancel the outgoing mass exactly. Pinning prevents the eviction term while still admitting the new token.
