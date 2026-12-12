# Certificate stream

[certificates.txt](certificates.txt) contains 528 ordered ASCII lines. Each line begins with a decimal type code. Every field is a signed decimal integer with no leading zeros, plus sign or padding. A single space separates fields and a single LF ends each row, including the last. **Q** denotes two fields, a reduced numerator and a positive denominator. The common scales below are part of the format.

The verifiers regenerate the complete stream before or during comparison. An untrusted number never determines a loop bound, allocation or arithmetic operation. `make regenerate` compares the independent streams before replacing the file.

| Type | Rows | Fields after type |
|---|---:|---|
| 10 | 20 | $i$, 8, cubic value **Q**, signed next Gram defect **Q** |
| 11, 12 | 14 each | $i$, 8, quintic value **Q** |
| 13 | 108 | polynomial type, $i,j$, six scaled input entries, six scaled output entries |
| 14 | 2 | precision, seven **Q** values for rounding diagnostics |
| 15 | 4 | precision, multiplier, exact determinant **Q**, stored determinant **Q**, eigenvalue **Q** or the pair `0 0` for a singular factor |
| 20 | 32 | two factors, gradient, determinants, leading minors, action, inverse scale, inverse triangle, condition number |
| 21 | 4 | $p,q,s_1,s_2$, Frobenius norm, nearest scalar, distance floor **Q**, optimum **Q** |
| 30 | 136 | $m,L$, then GD step, GD radius, heavy-ball step, momentum and radius, each **Q** |
| 31 | 136 | $m,L$, then $t,\rho,\beta$ and coefficient of the squared state difference, each **Q** |
| 32 | 1 | three cycle points followed by their gradients, all **Q** |
| 33 | 7 | $L$, step **Q**, multiplier **Q** |
| 40 | 50 | blend numerator, point, old momentum, signs, scaled new momentum, sign loss, scaled decrease, scaled lower bound |

## Polar and precision fields

Types 10 through 12 use $s=i/8$ with increasing $i$ from 1. The coefficient triples in increasing odd powers are $(3,-1,0)/2$, $(15,-10,3)/8$ and $(6889,-9550,4063)/2000$.

Type 13 uses those polynomials in order. For each, $i$ then $j$ range from 1 to 6 with $j$ varying fastest. The input is $X=U\operatorname{diag}(i/4,j/4)V^\top$, where

$$3U=\begin{pmatrix}1&2\\2&1\\2&-2\end{pmatrix},\qquad
5V=\begin{pmatrix}3&-4\\4&3\end{pmatrix}.$$

Entries are row-major. The input scale is 60 and the output scale is $15\cdot4^5$ times the coefficient denominator.

For each precision (8, then 24 significant bits), type 14 stores the rounded leading mode at initialization and after one step, both modes after 60 steps, the maximum absolute diagonal errors in the Gram and polar matrices, and the true diagonal Gram defect of the rounded rotation in absolute value. Two type 15 rows follow with multipliers 1 and 3. See the [precision experiments](../PROOFS.md#precision-experiments).

## Kronecker fields

Type 20 uses the upper triangles of $L,R$ in row order followed by the four entries of $G$ in **column order**. Next come the two factor determinants, the four leading principal minors of the product and the four entries of $\operatorname{vec}(RGL^\top)$. The scale is the product of the two factor determinants. The next ten fields give the scaled upper triangle of the inverse in row order. The final field is 1 for exact whitening.

The factors independently traverse $(2,1,3),(4,-1,2),(1,0,5),(3,2,4)$, left factor outermost. For each pair, the gradients are $(1,2,-3,4)$ and $(-2,0,5,1)$. Type 21 uses $(p,q)=(7,1),(17,7),(23,7),(31,17)$ and $H=\operatorname{diag}(p,q,q,p)$.

## Momentum and sign fields

Types 30 and 31 alternate for $m=u^2,L=v^2$ with $1\le u\le v\le16$ in lexicographic order. The type 32 cycle starts at $792/1225$. Type 33 traverses $L=1,4,9,16,25,64,256$ with step $3/L$.

In type 40, all vectors have three entries. Curvature is $(1,2,4)$, the step is $1/8$, the first blend coefficient is the stored numerator divided by 4, and the second is $7/8$. The sign-only setting uses a zero first coefficient, so its auxiliary momentum has no effect on the step. New momentum is scaled by 8. Objective decrease and its bound are scaled by 128.

The outer loop uses numerators 0 and 3. Points in order are $(1,-2,0),(0,0,0),(3,3,-1),(-1,1,1),(8,-4,2)$. The inner loop uses states $(0,0,0),(3,-2,1),(-1,2,-4),(-8,8,-8),(8,-8,8)$.
