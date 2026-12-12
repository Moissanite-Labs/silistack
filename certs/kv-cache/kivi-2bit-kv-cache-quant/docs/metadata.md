# What rounding the metadata changes

Write $z$ for the minimum, $s$ for one grid step and $z',s'$ for the two
stored values. We round each metadata field once to nearest, with ties to
even. All subsequent arithmetic here is rational. This isolates the effect
of storage. A decoder that also rounds its additions or multiplications may
produce different results.

For a fixed code $k$, the decoder moves its reconstruction by
$(z'-z)+k(s'-s)$. For $s'>0$, the boundary between codes 1 and 2 moves by
$(z'-z)+3(s'-s)/2$. These two effects matter at different stages. An
encoder using the exact grid keeps its original codes. An encoder that
reads the rounded metadata can also change its choice of code.

## Overshoot and a change of bin

Consider a group with minimum $1/3$, maximum $2$ and a third sample
$x=7/6+2^{-25}$. The exact step is $5/9$ and the middle boundary is $7/6$.

| Format | Stored minimum | Stored step | Excess of code 3 over 2 | Increase in middle boundary |
| --- | ---: | ---: | ---: | ---: |
| binary16 | 1365/4096 | 569/1024 | 1/4096 | 1/12288 |
| binary32 | 11184811/33554432 | 2330169/4194304 | 3/33554432 | 5/100663296 |

Both increases in the boundary exceed $2^{-25}$. The exact grid assigns
code 2 to $x$, whereas each stored grid assigns code 1. All three decisions
are strict. The excess in the fourth column is the endpoint error even if
the encoder retained its exact codes.

## Collapse at zero

Let $u$ be the least positive subnormal, $2^{-24}$ for binary16 and
$2^{-149}$ for binary32. Choose endpoints $0$ and $3u/2$. The exact step
$u/2$ lies halfway between zero and $u$. The low bit of zero is even, so
the stored step vanishes. Every code decodes to zero and the upper endpoint
has absolute error $3u/2$. A division by the stored step would be undefined.
The certificate checks the collapse by decoding alone.

## Checking the bits

The [four records](../data/metadata.json) contain the full binary words,
most significant bit first. The generator rounds a rational significand to
an integer. The verifier decodes each submitted word directly and compares
its distance from the target with the distances of its neighbours. For
non-negative finite values the words increase in numerical order, including
across exponent boundaries. A nearest neighbour check therefore suffices,
with parity deciding a tie. Zero has only a successor in this ordering.
The verifier also finds the closest of all four grid points for the probe.
