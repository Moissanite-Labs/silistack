# A two-ULP rotation witness

Use three one-token blocks. For block indices $(0,1,2)$ the masses are
$(1,1,4)$ and the scalar values are $(1,4,7)$. The dense weighted mean is
$(1 + 4 + 28)/6 = 11/2$. The inputs, the intermediate masses and the
exact final mean are all representable in binary32.

Start from the first block's mass and value. For accumulated state $(m,y)$
and next singleton $(w,v)$, let $R$ round to nearest binary32 with ties to
even. Evaluate each operation separately, with no fusion.

$$
s = R(m+w),\qquad a = R(m/s),\qquad b = R(w/s),\qquad
y' = R\big(R(a y) + R(b v)\big).
$$

Use $s$ and $y'$ as the next state. The table gives binary32 bit patterns
for both merges. One ULP at $11/2$ is $2^{-21}$.

| Start | Ring order | First merge | Final output | Error in ULPs |
| ---: | :--- | :--- | :--- | ---: |
| 0 | 0, 2, 1 | `0x40b99999` | `0x40afffff` | −1 |
| 1 | 1, 0, 2 | `0x40200000` | `0x40b00001` | +1 |
| 2 | 2, 1, 0 | `0x40cccccd` | `0x40b00000` | 0 |

The maximum pairwise gap is $2^{-20}$, giving a relative span of
$2^{-20}/(11/2) = 1/5767168$. Swapping the operands of a single merge
only swaps the two rounded addends here. Thus starts 0 and 1 evaluate
$(2 \oplus 0) \oplus 1$ and $2 \oplus (0 \oplus 1)$ up to reordering
operands within a merge. The different outputs disprove associativity
for this evaluation order.

The [verifier](../python/check_binary32.py) forms each unrounded operation
as a fraction. For a positive normal result in $[2^e,2^{e+1})$, it divides
by the spacing $2^{e-23}$, uses integer quotient and remainder to round the
significand and constructs the bits. It cross-checks every conversion with
the host's binary32 pack operation. The integer calculation defines the
result even where rounding by way of a wider format could introduce error.
