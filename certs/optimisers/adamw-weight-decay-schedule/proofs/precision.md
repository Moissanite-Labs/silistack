# When a weight stops moving

Take a constant gradient $c=\pm 3/4$ with zero decay and zero epsilon. The
corrected moments give $\hat m=c$ and $\sqrt{\hat v}=|c|$, so
$\delta=\eta\,\mathrm{sign}(c)$. Evaluate the subtraction exactly and
round the result once to nearest, ties to even. Subnormals are retained.

For a representable nonzero $x$, let $d$ be the gap to its finite neighbor
in the direction of $x-\delta$. When $0<2|\delta|<d$, $x$ is strictly closer
to the result than either neighbor. Rounding returns $x$ on every iteration
by induction. Equality selects the endpoint with even low bit.

The direction matters at powers of two. At $x=1$ in BF16 the upward gap is
$2^{-7}$ and the downward gap is $2^{-8}$. Subtracting $3/1024$ moves the
stored value to $255/256$ even though the update is below half the upward gap.

## Two mechanisms

Each format has six 4,096-step runs. The table gives magnitudes, with
both signs of the starting weight included.

| Start | Update magnitude | Direction | Exact final magnitude |
| --- | --- | --- | --- |
| $5/4$ | $2^{-13}$ | toward zero | $3/4$ |
| $5/4$ | $2^{-13}$ | away from zero | $7/4$ |
| $3u$ | $u/4$ | away from zero | $1027u$ |

Here $u$ is the smallest positive subnormal, $2^{-133}$ for BF16 and
$2^{-24}$ for binary16. In the first two cases the update itself is exactly
representable and the subtraction loses it. In the last case casting the
update alone also underflows to signed zero. The direct runs use the exact
update in all three cases. All 49,152 steps stall. Rounding the final
binary32 master back to the storage format changes the weight in every run.

An additional 120 one-step probes cover both signs and both directions
at the smallest subnormal, largest subnormal, smallest normal, one and
its next larger neighbor in magnitude. Each uses one quarter, one half
or three quarters of the directional gap.

## Independent checks

The producer rounds a rational significand by quotient and remainder.
The verifier works in integer multiples of $2^{-149}$. It searches the
ordered 16-bit magnitudes for the two nearest candidates, then compares
distance and parity. For every $k$ it exhibits a binary32 word decoding
exactly to $x_0-k\delta$. Since the initial value and update also have
exact encodings, correctly rounded binary32 subtraction reaches this
word by induction. This exactness claim applies to these trajectories.

In [the data](../data/precision.jsonl), bit strings are unsigned decimal
integers. `delta_bits` records a separate cast of the update. `direct` and
`master` give the final words, `truth` gives the rational endpoint and
`refreshed` gives the final master cast to storage precision. Each trace
hash covers the big-endian pair of post-step words (16 bits then 32 bits)
in step order.
