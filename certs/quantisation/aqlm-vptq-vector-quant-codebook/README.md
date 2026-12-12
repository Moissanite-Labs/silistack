# Exact two-bit vector quantisation

Two eight-bit indices and one sixteen-bit index both cost two bits per weight in a group of eight. With sixteen-bit codebook components, the second layout stores **128 times as many table bits**. Whether a lower index rate saves space depends on how many groups share those tables.

These [certificates](certificates) cover the additive reconstruction used in AQLM and the vector lookup used in VPTQ. Seven theorems concern reconstruction, storage, the crossover in total cost, inner products and three vector–scalar separations. Four counterexamples concern greedy assignment, empty clusters, binary16 drift and a reversal of the nearest pair. Every proof uses integers and reduced fractions. All inputs are constructed here. `WEIGHTS=0`.

## Reproduction

The default `check` target in the [Makefile](Makefile) runs the entire experiment offline. It needs Python 3.10 or later with its standard library, a C11 compiler with x86 intrinsics and both address and undefined behaviour sanitisers, and a processor with AVX2 and AVX-512F. A missing instruction set fails the native check.

* `proofs` regenerates the certificates in memory, checks the committed records independently and compares every byte, including [SHA256SUMS](SHA256SUMS). All three runs are isolated with bytecode writes disabled. The second enables optimisation and the third treats warnings as errors.
* `mutations` changes four computations and eighteen fields in copies of the certificates. The mathematical checks must reject each change independently of the manifest.
* `native` checks the optimised and sanitised kernels, nine compiled mutations, seven-trial timings and agreement with rational arithmetic on a shared fixture.
* `regen` deliberately replaces the certificates and manifest. `clean` removes compiled files.

## What two bits buy

For $N$ groups of dimension $d$ sharing $M$ codebooks of $K=2^B$ vectors, each component takes $b_{\rm cb}$ bits. Counting the $NMB$ index bits and all components of the dense tables gives

$$
\widehat w(i)=\sum_{m=1}^M C_m[i_m], \qquad
\mathrm{bpw}=\frac{MB}{d}+\frac{M\,2^B d\,b_{\rm cb}}{Nd}.
$$

The [storage calculation](certificates/additive.json) excludes alignment and any auxiliary scales. At $d=8$ and $b_{\rm cb}=16$ the two layouts with equal index cost differ by 8,323,072 bits for every finite layer.

| Books × bits per index | Index bits per weight | Table bits | Total bits per weight at 4,096 groups |
|---|---:|---:|---:|
| 2 × 8 | 2 | 65,536 | 4 |
| 1 × 16 | 2 | 8,388,608 | 258 |
| 3 × 8 | 3 | 98,304 | 6 |

Against three eight-bit indices, one sixteen-bit index saves eight bits per group and costs 8,290,304 more table bits. At **1,036,288 groups** both cost $762/253$ bits per weight. The single book costs more below that point and less above it.

[Additive decoding](additive.py) splits eight symbols into two signed bit planes of magnitudes one and two. Their sums $s_j$ lie in $\{-3,-1,1,3\}$. Set $s_{-1}=0$ and take component $j$ to be $(3s_j+s_{j-1})/16$. The triangular map is invertible. The [independent decoder](reference.py) unpacks one sixteen-bit index directly. Both enumerate 65,536 distinct vectors in the same order.

## When a vector book beats every scalar book

Each [comparison](certificates/lattice.json) uses exactly $4^d$ active centres and two **index** bits per coordinate. The scalar competitor may choose four arbitrary real levels separately on every axis. The errors below are sums of squared distances over equally weighted finite sets.

| Region | Points | Centres | Vector error | Minimum scalar error |
|---|---:|---:|---:|---:|
| Diagonal $(i,i)$ for $0\le i<16$ | 16 | 16 | 0 | 40 |
| Integer octagon, Euclidean distance | 57 | 16 | 139/4 | 4619/120 |
| Same octagon, exact $A_2$ metric | 57 | 16 | 6737/196 | 448043/11760 |
| Odd integer points in a four-dimensional ball, $D_4$ book | 1,312 | 256 | 16505/4 | 5954048/1281 |

Sorted scalar levels induce intervals under nearest assignment. Moving each level to the weighted mean of its interval minimises its error, and splitting an interval cannot increase it. Consequently the minimum over all triples of cuts is a bound on **every** scalar assignment and is attainable. [The calculation](lattice.py) uses interval dynamic programming and checks the result by enumerating the cuts. It compares every point with every vector centre, breaking ties lexicographically.

The octagon has $|x|,|y|\le4$ and $|x|+|y|\le5$. Its centres are $(1/2+2i+j,7j/4)$ for integers satisfying $(1+4i+2j)^2+12j^2\le61$. A non-degenerate equilateral triangle with rational planar coordinates would have both rational area by the determinant formula and irrational area by its squared side length. The rational basis $(2,0),(1,7/4)$ therefore gives a slight Euclidean distortion. Under $\operatorname{diag}(1,48/49)$ its squared lengths are both four and its inner product is two, giving the exact triangular lattice geometry.

The four-dimensional sample has $\sum_j x_j^2\le64$ with all coordinates odd. Take the 256 smallest norms in $\tfrac52(D_4+(1/2,0,0,0))$, where $D_4$ consists of integer vectors with even coordinate sum. Lexicographic order resolves the last shell. The strict gains apply to these uniform samples. Training costs and codebook storage are separate questions.

## Where assignment and rounding fail

**Greedy residuals.** For $w=(1,1/2)$ the closest first word is $(3/4,1/2)$. The closest second word to the residual is zero, leaving squared error $1/16$. A beam of width two retains the first book's zero vector, which pairs exactly with $w$ in the second book. Exhausting all sixteen pairs proves uniqueness. This establishes a strict improvement on this instance. Narrow beams can still prune an optimum.

**Empty clusters.** Use the grid $\{-3,-1,1,3\}^2$ as the sample and initialise sixteen distinct centres at $(16i,0)$ for $0\le i<16$. Every point chooses the origin. Replacing empty centres by the global mean puts all sixteen at zero. With first-index ties this is a fixed point of squared error 160. A book containing the grid itself uses all codes equally and has zero error. Collapse loses all four bits of index entropy.

**Table rounding.** For $x=(1,1)$ and $h=1/2048$, the selected words $(1,h)$ and $(0,h)$ give an exact inner product $1+2h$. Storing the first dot product rounds $1+h$ to one. Adding the second table entry gives the same tie again. Both ties round to even. The result is one instead of $1025/1024$.

Keeping the norms exact in $\|x\|^2+\|\widehat w\|^2-2\langle x,\widehat w\rangle$ isolates the effect of the rounded dot product. The score of pair $(0,0)$ moves from $1046529/1048576$ to $1048577/1048576$, crossing the unchanged score of one for $(1,1)$. The [full score matrices](certificates/binary16.json) show that both winners are unique. [Binary16 rounding](binary16.py) uses integer quotient and remainder, checked by bracketing adjacent representable values.

## From inner products to integer kernels

For $G$ groups sharing the same activation slice $x$ and books, distributivity gives

$$
T_m[k]=\langle x,C_m[k]\rangle,\qquad
\langle x,\widehat w(i)\rangle
=\sum_j x_j\sum_m C_m[i_m]_j
=\sum_m T_m[i_m].
$$

Dense evaluation takes $Gd$ multiply–accumulates. Table construction takes $MKd$, followed by $GM$ additions into zeroed accumulators. Loading the first entry directly saves one addition per group. For the exhaustive example these counts are 524,288 dense operations against 4,096 setup operations and 131,072 additions from zero. The setup cost recurs whenever the activation slice changes.

The [C11 interface](native/kernels.h) accepts one or two coordinate-major books of eight-dimensional vectors with expanded indices. Inputs have denominator 256 and numerator magnitude at most 8,191. Outputs have denominator 65,536. The largest possible absolute dot sum is $16\cdot8191^2$ and the largest squared distance is $32\cdot8191^2=2146959392$. Both fit in signed 32-bit lanes, including all partial sums.

The [wider reference](native/verify.c) reconstructs weights before multiplication and expands the squared distances in 64 bits. It compares table entries, products, distances and first minimisers bit by bit against scalar, AVX2 and AVX-512F implementations over 1,115,284 groups and 2,121 book instances. The cases include signed extremes, ties across lanes and incomplete final vectors. The scalar build disables automatic vectorisation. Each backend must expose three faulty kernels that negate the activation, omit the second book or negate the query.

Timings use one thread and the median of seven process CPU-time trials with rotating execution order. Each matrix–vector call includes table construction and lookup. The two 256-entry books serve 1,024 or 4,096 groups, and the single 65,536-entry book serves 65,536 groups. Nearest search writes every squared distance in one book and returns the first minimum at each book size. The reported ratio divides scalar time by the time for the selected path. Fewer multiplications alone do not guarantee a faster gather.

[Apache-2.0](LICENSE)
