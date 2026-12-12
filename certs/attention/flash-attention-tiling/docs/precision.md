# Precision obstructions

The six records use round to nearest with ties to even and gradual underflow.
Every finite operation in the traces uses integer or rational arithmetic.
The replay rounds a magnitude in binade $[2^e,2^{e+1})$ to an integer
multiple of $2^{\max(e,e_{\min})-f}$, where $f$ counts the trailing
significand bits. It uses exact integer rounding of the scaled fraction.
A carry beyond the maximum exponent yields infinity. The traces use
nontrapping division and represent exceptional results as JSON strings.
They assume the specified format at every rounding point. Wider intermediate
precision can change the result.

An independent check decodes the 16-bit exponent and fraction fields in
increasing magnitude order. It checks each finite endpoint and the exact
midpoint to its predecessor, using the low bit of the encoding to choose
the even endpoint. The final interval extends to the hypothetical next
power of two, so the overflow tie must yield infinity. The check covers
31,744 binary16 and 32,640 bfloat16 magnitude intervals in both signs.
Rational zero represents both signs of zero.

## Unshifted natural exponentials

The largest finite number has spacing $h=2^{e_{\max}-f}$ below the next
power of two. The overflow midpoint is $2^{e_{\max}+1}-h/2$. At the tie
the next power of two has an even significand and exceeds the exponent range.

| Format | $f$ | $e_{\max}$ | Overflow midpoint | Logit $x$ |
|---|---:|---:|---:|---:|
| binary16 | 10 | 15 | 65520 | 12 |
| bfloat16 | 7 | 127 | $2^{128}-2^{119}$ | 89 |

All omitted terms of the exponential series at one are positive, so

$$
\exp(x) > \left(\sum_{k=0}^5 \frac{1}{k!}\right)^x
= (163/60)^x.
$$

The verifier compares this rational lower bound with each midpoint. Both
bounds exceed the respective midpoint. Thus correctly rounded exponentials
for logits $[x,x]$ give two infinities, and each division by their sum
gives NaN. Subtracting the row maximum gives $[0,0]$, weights $[1,1]$ and
probabilities $[1/2,1/2]$ exactly. This argument requires no library
approximation to the exponential.

## Empty support

Take document IDs $[0,0,1]$. Query $i=2$ may attend only to keys in its own
document satisfying $i-2\le j<i$. The first condition excludes positions
zero and one. The second excludes position two. Both the scalar mass and
weighted sum are empty sums, so normalizing gives $0/0$ and hence NaN.
There is no finite row maximum to subtract. A caller must specify how to
handle the empty state before division.

## A late maximum erases an earlier contribution

Use base two and split after two keys. The scores are $[0,0,26,26]$ and
the values are $[32768,-8192,4096,-4096]$. The local states $(m,\ell,u)$
are $(0,2,24576)$ and $(26,2,0)$, both exactly representable in binary16.
The second value sum cancels. The exact merged output is

$$
\frac{24576\cdot2^{-26}}{2\cdot2^{-26}+2} =
\frac{12288}{67108865}.
$$

Rounding the scale $2^{-26}$ to binary16 **before** multiplication yields
zero, since it lies below half the smallest subnormal $2^{-24}$. The first
state loses both mass and value sum, producing zero. Rounding only the
exact output would give $3/16384$, a normal number.

## Signed cancellation depends on the reduction tree

Take three zero logits and values $[1,-A,A]$, with $A=2^{f+2}$. This gives
4096 in binary16 and 512 in bfloat16. The representable number just below
$A$ is $A-2$. The midpoint $A-1$ rounds to $A$ by the even tie rule.
Summing from the left therefore gives $-A+A=0$. Summing from the right
gives $1+0=1$. The mass is three in both orders. The exact output is $1/3$.
Only the second order produces its correctly rounded value.
