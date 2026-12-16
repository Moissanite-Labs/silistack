# What a merge preserves

## Matching and the cost of a cascade

Number the $m$ active tokens from zero. Each pair of consecutive indices contributes one index to each side, and an unpaired final index is even. Thus $A$ has $\lceil m/2\rceil$ members and $B$ has $\lfloor m/2\rfloor$. The inputs to each matching step are non-zero vectors. Sizes are positive integers, initially one per token.

For each even $i$, take the odd $j$ of largest cosine, then rank these row winners by cosine. The smaller destination index breaks a row tie and the smaller source index breaks a tie between rows. The oracle compares

$$
\frac{(x_i^\top x_j)\,\lvert x_i^\top x_j\rvert}
{\lVert x_i\rVert^2 \lVert x_j\rVert^2}.
$$

This is $c\lvert c\rvert$ for cosine $c$, a strictly increasing function on $[-1,1]$. Squaring alone would invert the order of two negative cosines. For $r=0$ the edge set is empty, even when $m=1$.

Select the first $r$ row winners, where $0\le r\le\lfloor m/2\rfloor$. The selected sources are distinct and none can be a destination. Several may choose the same odd token. Each destination forms one group with its incoming sources and each untouched token forms a singleton. Exactly $r$ slots disappear. Keep the survivors in their original index order and reindex before the next layer.

A group $G$ is represented by

$$
S_G=\sum_{i\in G}s_i,\qquad
\mu_G=\frac{\sum_{i\in G}s_i x_i}{S_G}.
$$

The groups partition the inputs. Summing $S_G$ therefore preserves mass and summing $S_G\mu_G$ preserves the first moment, including at shared destinations. Induction gives total size $N$ after any number of layers starting from $N$ unit tokens. With signed inputs a centroid can be zero. Such a vector needs a separate cosine convention before another match, so the oracle rejects it as a matching input.

Write $m_0=N$ and $m_t=m_{t-1}-r_t$. For the quadratic term of dense attention at a fixed width the fraction of work retained in step $t$ is $m_t^2/m_{t-1}^2$. Multiplying the step ratios gives $m_L^2/N^2$. Counting one attention evaluation **after each merge** gives a different quantity, the total fraction $\sum_{t=1}^L m_t^2/(LN^2)$. In either case the saving is one minus the retained fraction. This accounting excludes projections, matching and data movement.

## Proportional attention

Fix a query. Let $e_i=\exp(\ell_i)>0$ and let $v_i$ be the value at key $i$. Adding $\log s_i$ to each logit replaces $e_i$ by $s_i e_i$. Suppose the two identical tokens have common value $v$ and common factor $e$ for this query, including any mask or positional effect. Let $U$ and $Z$ denote the numerator and denominator contributed by every other key. Then

$$
\frac{U+s_a e v+s_b e v}{Z+s_a e+s_b e}
=\frac{U+(s_a+s_b)e v}{Z+(s_a+s_b)e}.
$$

Both sums agree separately, so the new probability equals the sum of the two old probabilities and every other probability is unchanged. The identity holds for each query satisfying the hypotheses. The argument uses distributivity alone and allows arbitrary positive real factors. The certificates supply positive rational factors directly. Clearing denominators gives identical integers, hence exactly the same bits in the canonical encoding. A floating-point softmax with a different summation order need not reproduce those bits.

With equal logits, unit sizes and values $(1,1,0)$, the output and the duplicates' combined probability are both $2/3$. After merging the two ones, a size of two preserves both quantities. Giving each surviving token unit size changes both to $1/2$, a loss of $1/6$.

## Reconstruction and pruning

Put $S=s_a+s_b$, $\Delta=x_a-x_b$ and $\mu=(s_a x_a+s_b x_b)/S$. The displacements are $s_b\Delta/S$ and $-s_a\Delta/S$. Consequently

$$
s_a\lVert x_a-\mu\rVert^2+s_b\lVert x_b-\mu\rVert^2
=\frac{s_a s_b}{S}\lVert\Delta\rVert^2.
$$

The error vanishes exactly for identical inputs. Moving the representative to $z$ adds $S\lVert z-\mu\rVert^2$ because the weighted displacements sum to zero. Pruning $a$ and reconstructing it by $b$ costs $s_a\lVert\Delta\rVert^2$. Applying the same expansion around each old centroid proves that summing the layer increments gives the final squared error measured against the original tokens.

There are two independent reasons a greedy edge can miss the smallest error.

* **Partition.** For $(1,0),(0,1),(1,0)$ both copies lie in $A$. Every legal edge costs 1, whereas joining the copies costs zero.
* **Ranking.** For $(10,0),(1,0),(1,1)$ the two legal squared cosines are 1 and $1/2$. Selecting the first costs $81/2$. Selecting the second costs $1/2$.

## Regrouping changes the answer

Start with $(1,0),(1,1),(1,2),(1,3),(2,1)$. In both schedules the best first edge is $2\to3$. Taking the second edge immediately joins $4$ to $1$. Waiting until the next layer moves the original token $4$ to an odd slot.

| Merges per layer | Final groups of original indices | Centres in survivor order | Squared error | Total work fraction |
| --- | --- | --- | --- | --- |
| 2 then 1 | {0, 1, 4}, {2, 3} | $(4/3,2/3)$, $(1,5/2)$ | $11/6$ | $13/50$ |
| 1 then 2 | {1, 2, 3}, {0, 4} | $(1,2)$, $(3/2,1/2)$ | $3$ | $2/5$ |

Both schedules end with two representatives, hence a final work fraction of $4/25$. The difference arises from recomputing the partition and the scores. Combining a fixed set by adding its sizes and moments is associative. One more merge in either schedule yields $(6/5,7/5)$.

## Where rounding reverses the order

Take $x_0=(54,59)/8$, $x_1=(33,47)/8$ and $x_2=(32,61)/8$. For each source $i$ form $D=x_i^\top x_1$ and evaluate $D^2/[(x_i^\top x_i)(x_1^\top x_1)]$. Round to nearest with ties to even after **each** multiplication, addition and division. All six coordinates are exactly representable in both formats.

| Arithmetic | Edge from 0 | Edge from 2 | Selected source |
| --- | --- | --- | --- |
| Rational | $20748025/21097306$ | $15389929/15649010$ | 0 |
| binary16 | $2013/2048$ | $2017/2048$ | 2 |
| binary32 | $16499456/16777216$ | $16499457/16777216$ | 2 |

The rational gap is $1406/50053358485$. Rounding the completed rational scores once produces a tie in each format. With intermediate rounding the second source wins strictly, by one unit in the last place in binary32. The [trace](certificates/rounding.json) records both experiments. A different reduction order or a fused operation defines a different experiment.
