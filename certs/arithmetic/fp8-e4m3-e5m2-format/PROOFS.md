# Proofs and counterexamples

## Decoding and order

Let $s$ be bit 7, $E$ the exponent field, $t$ the trailing fraction field, $p$ its width and $B$ the exponent bias.
Use $(p,B)=(3,7)$ for E4M3FN and $(2,15)$ for E5M2.
After removing the specials, the integer pair $(m,e)$ in the tables satisfies $x=m\,2^e$.

| Condition | Signed significand $m$ | Exponent $e$ |
|---|---|---|
| $E=0$ | $(-1)^s t$ | $1-B-p$ |
| $E>0$ | $(-1)^s(2^p+t)$ | $E-B-p$ |

- E4M3FN assigns only `0x7f` and `0xff` to NaN. Each sign has one zero, 7 subnormals, $14\cdot8+7=119$ normals and 1 NaN. The last finite magnitude is $14\cdot2^5=448$ at `0x7e`.
- E5M2 assigns `0x7c` and `0xfc` to infinities, `0x7d`–`0x7f` and `0xfd`–`0xff` to NaNs. Each sign has one zero, 3 subnormals, $30\cdot4=120$ normals, 1 infinity and 3 NaNs. The last finite magnitude is $7\cdot2^{13}=57344$ at `0x7b`.

In the subnormal region the step is $2^{1-B-p}$, including the transition to the first normal.
For a normal binade with unbiased exponent $k$, successive values differ by $2^{k-p}$. The last step to the next power of two has this same size.
All steps are positive. Hence the nonnegative code interval maps bijectively onto its **finite set of representable magnitudes**. For instance, $1/3$ lies outside both sets.
XOR with `0x80` negates a finite value and exchanges the signed zeros. A rational zero by itself loses the sign.

## Rounding cells and overflow

For consecutive magnitudes $a<b$, the boundary is $(a+b)/2$.
Distance to the nearer endpoint is strictly smaller on either side. At equality the even code has the even retained significand, including when the exponent changes.
This gives 126 E4M3FN and 123 E5M2 positive midpoints. All finite points are fixed under encoding with the original zero sign.
The three entries in each policy array in [midpoints.jsonl](data/midpoints.jsonl) use offsets $-2^{-30},0,+2^{-30}$. The offset is smaller than half the minimum spacing of either format.
Reflecting the cells covers negative inputs. A nonzero magnitude at or below $2^{-10}$ in E4M3FN or $2^{-17}$ in E5M2 rounds to signed zero.

The last row for each format uses the next magnitude at the same precision before applying the range restriction.

| Format | Last finite | Next hypothetical | Midpoint | Nonsaturating at midpoint | Just above |
|---|---:|---:|---:|---|---|
| E4M3FN | 448 | 480 | 464 | `0x7e` (448) | `0x7f` (NaN) |
| E5M2 | 57344 | 65536 | 61440 | `0x7c` (+∞) | `0x7c` (+∞) |

E4M3FN retains 448 for both 463 and 464. At 465, saturation gives 448 and nonsaturation gives NaN.
E5M2 has an odd last code, so the tie rounds up. Saturation clamps either format to its signed finite limit.
For casts this implementation preserves the source sign, including for a canonical NaN of magnitude `0x7f`. NaN payloads may change.

## Precision and range

Take $2^k\le x<2^{k+1}$ with $-6\le k\le8$ and $x\le448$.
For either format the error is at most half the local spacing, giving

$$
\frac{|Q(x)-x|}{x} \le \frac{2^{k-p-1}}{2^k}=2^{-p-1}.
$$

The bounds are $1/16$ (6.25%) and $1/8$ (12.5%), a factor of two.
On $[a,b]$ with $a>0$, relative error rises as $1-a/x$ up to the midpoint and falls as $b/x-1$ afterward.
The peak $(b-a)/(b+a)$ is largest in the first cell of each binade. The sharp values $1/(2^{p+1}+1)$ are $1/17$ and $1/9$, with ratio $17/9$.
The shared top binade ends at 448 for this comparison. At 480, E4M3FN saturates with relative error $32/480=1/15$ or returns NaN.

The normal span is $448\cdot 2^6=28672$ for E4M3FN and $57344\cdot 2^{14}=939524096$ for E5M2.
Their ratio is $2^{15}$. For forward weights and activations that fit the smaller range, the extra fraction bit halves the spacing. Gradients spanning many orders of magnitude can benefit from E5M2's lower underflow threshold and higher ceiling.

## Casts and double rounding

Each code table contains both policy results for the other format.
Every nonzero finite E4M3FN magnitude lies in the E5M2 normal range.
The seven positive E4M3FN subnormals are exactly representable there. Each of its 15 normal binades contains four shared magnitudes, including the shortened last binade. With sign this gives $2(1+7+15\cdot4)=136$ exact finite casts each way.
Of the other 112 finite E5M2 codes, 40 underflow to zero, 16 round to nonzero subnormals and 56 exceed the E4M3FN overflow boundary.

Both formats widen exactly to binary16 and binary32. Finite E5M2 codes become binary16 by shifting left eight bits. Nonzero E4M3FN values fit the binary16 normal range with at most four significant bits.

For a double-rounding witness take $q=4863/4096$, exactly binary32 `0x3f97f800`.
The bracketing E4M3FN values are $9/8$ (`0x39`) and $5/4$ (`0x3a`). Their midpoint $19/16$ exceeds $q$ by $2^{-12}$.
In this binade binary16 spacing is $2^{-10}$, so the nearest binary16 value is the midpoint itself (`0x3cc0`).
Direct rounding gives `0x39`. Rounding through binary16 gives the even `0x3a`.

## Complete product grids

[products.jsonl](data/products.jsonl) stores 256 cyclic shifts for each ordered format pair.
At shift $d$, code $i$ pairs with $(i+d)\bmod 256$. Every ordered pair has the unique shift $(j-i)\bmod256$.
Each digest hashes 256 ASCII tokens in increasing $i$, comma-separated without a trailing separator or newline.
Tokens are reduced rational strings (both zeros use `0`), `+inf`, `-inf` or `NaN`. NaN operands and zero times infinity yield NaN. Other infinite products take the XOR sign.

| Left × right | Finite pairs | +∞ | −∞ | NaN | Product grid | Max unsigned significand product |
|---|---:|---:|---:|---:|---|---:|
| E4M3FN × E4M3FN | 64,516 | 0 | 0 | 1,020 | $2^{-18}$ | 225 |
| E4M3FN × E5M2 | 62,992 | 252 | 252 | 2,040 | $2^{-25}$ | 105 |
| E5M2 × E4M3FN | 62,992 | 252 | 252 | 2,040 | $2^{-25}$ | 105 |
| E5M2 × E5M2 | 61,504 | 494 | 494 | 3,044 | $2^{-32}$ | 49 |

`finite_dot` sums only finite terms in a shift. The special counts describe the omitted terms. The public dot APIs reject nonfinite operands.
The two cast arrays round this sum once in destination order E4M3FN, E5M2. An exact zero sum casts to positive zero.
Every finite product needs at most eight significant bits. Its nonzero magnitude lies between $2^{-32}$ and $57344^2<2^{32}$, within the binary32 normal range.
A running binary32 sum can still lose information. Adding $2^{-18}$ to $448^2$ rounds back to $448^2$. Subtracting $448^2$ then returns zero.

## Exact accumulation and swamping

Write E4M3FN inputs as integers times $2^{-9}$. A product then has integer coefficient bounded in magnitude by

$$
M=(448\cdot512)^2=52613349376.
$$

The bound is attained, and the smallest positive coefficient is 1.
A signed 32-bit register cannot hold even one maximal product on this grid.
For $n>0$ the required signed width is $1+\operatorname{bitlength}(nM)$ because all $n$ products may be positive maxima. For $n=256$ this is 45 bits.
Every partial sum over any subset is bounded by $nM$. Thus the native length guard $\lfloor(2^{63}-1)/M\rfloor=175304787$ also protects SIMD lane reductions.
The next length can overflow. The native engine returns failure before reading an oversized batch and leaves the output unchanged.

For a sequential rounded sum from zero, the first 16 multiples of $1/8$ are all exact.
The next addition lands halfway between 2 (`0x40`) and $9/4$ (`0x41`). Even parity returns 2, so every later step has the same input and result.
After 256 steps the loss is $30/32=93.75\%$. The exact integer and binary32 prefixes all equal $n/8$.
For 32 copies of 1, the first tie is at 17 between 16 and 18. This separate sequence loses 50%.

## Power-of-two scaling

For peak absolute value $A>0$ and finite limit $F$, choose the least power of two $s$ with $A\le sF$.
For all-zero blocks choose $s=1$. Encode $x/s$ and reconstruct $sQ(x/s)$.
The choice $sF/2<A\le sF$ rules out overflow. A nonzero input collapses to zero exactly when $|x|\le s\Delta/2$ for minimum spacing $\Delta$.
On a normal cell, multiplying the error and the input by the same positive scale leaves relative error unchanged.

[scaling.jsonl](data/scaling.jsonl) partitions the same 18 inputs into blocks of size 18, 4 and 1, keeping the final partial block. Tensor scales are $1/64$ and $1/8192$.
The four-element partition adapts to two smaller groups at factors $2^{-24}$ and $2^{-40}$, retaining their nonzero values. A zero block and the rational tail $1/3,-1/7$ exercise the remaining cases.
