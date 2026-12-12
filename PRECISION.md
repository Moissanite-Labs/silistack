# Product range and diagonal balancing

For $|g|,|u|\le M$, ReLU is bounded by $M$. The magnitudes of $gu$ and
$g\sigma(g)u$ are bounded by $M^2$. Setting $g=u=M>0$ gives $M^2$ and
a value strictly above $M^2/2$, respectively. Both products thus have
quadratic worst-case growth.

## Rounding and overflow

Each product record uses two identical channels, input $x=1$, and down
weights $(1/2,-1/4)^T$. The arithmetic rounds to nearest, ties to even,
with a stored product and untrapped IEEE special values. With $p$
significand bits and maximum exponent $E$, the last spacing is
$h=2^{E+1-p}$. The largest finite number is $2^{E+1}-h$. The midpoint
$T=2^{E+1}-h/2$ rounds up to the even significand, causing overflow.

| Format | $(p,E)$ | $g=u$ | Stored product | Down output | After balancing |
|---|---|---:|---:|---:|---:|
| FP16 | (11,15) | 255 | 65024 | 16256 | 16256 |
| FP16 | (11,15) | 256 | +∞ | NaN | 16384 |
| FP16 | (11,15) | 260 | +∞ | NaN | 16896 |
| BF16 | (8,127) | 260 | 67584 | 16896 | 16896 |
| BF16 | (8,127) | $2^{63}$ | $2^{126}$ | $2^{124}$ | $2^{124}$ |
| BF16 | (8,127) | $2^{64}$ | +∞ | NaN | $2^{126}$ |

The generator rounds rational significands. The verifier searches
adjacent encodings and compares exact distances. It also checks the
midpoint of the last two finite numbers and $T-1,T,T+1$. In FP16 the
maximum is 65504 and $T=65520$.
A separate sweep checks all 31,744 FP16 and 32,640 BF16 positive midpoints,
from the first subnormal tie above zero through the overflow threshold.

The table applies to both bilinear and SiLU gates. For $g>0$, the first
three series terms give $e^g > A = 1 + g + g^2/2$, so

$$gA/(1+A) < \operatorname{SiLU}(g) < g.$$

Both endpoints round to $g$ in each row. After multiplication by either
$u$ or $u/2$, both endpoints still round to the same product as each other.
At 260 the exact bilinear product is 67600. The true SiLU product lies
strictly between $1151261800/17031$ and 67600, entirely above $T$ in FP16.

With an infinite product the two weighted terms have opposite infinite
signs. Their sum is invalid and yields NaN. Other down weights can leave an
infinity. A wider product format can avoid overflow here.

Replacing $u$ by $u/2$ and doubling both down weights preserves each real
channel contribution for every gate. The FP16 product at 260 now rounds
from 33800 to 33792 for a stored gate of 260. Both terms and their sum
are finite. The exact bilinear output remains 16900. Rescaling preserves
the mathematical function, with rounding error still possible.

## Symmetric INT8

Write $U,D$ for the up and down matrices. Only $U$ is quantised. Each
matrix uses one step $s=\max |U_{ij}|/127$ with integer codes in
$[-127,127]$. The verifier requires $2|U_{ij}-ks|\le s$ for each code
$k$, with even $k$ at equality. Let $Q(U)$ denote dequantised weights.

One column carries an outlier factor of 32, 64 or 128. The positive
diagonal $L$ removes it via $V=UL^{-1}$ and $D'=LD$. Exact channel
contributions agree for every gate. To compare errors in the original
units, the verifier measures squared Frobenius norms of

$$Q(U)-U,\quad X(Q(U)-U),\quad XQ(U)D-XUD$$

and their balanced versions using $Q(V)L$ in place of $Q(U)$. It evaluates
the balanced final projection directly as $XQ(V)D'$. Every input row starts
with 1. Taking each gate column to be the first coordinate vector makes
the true SwiGLU output $\sigma(1)XUD$. Its squared error has the same
positive factor $\sigma(1)^2$ before and after balancing.

Across the six witnesses the weight and up-projection squared errors
decrease by factors above 256, with three reaching zero. The output
coefficient squared error decreases by a factor above 64 or reaches zero.
With factor 128 and half-integer small entries, the up-projection error
falls from $341333/4$ to $77/4$. The examples establish existence.
Quantising the enlarged down weights would require a separate analysis.
