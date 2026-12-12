# BPE and unigram Viterbi tokenisation

Give `bc` priority over `ab` and `cd`. On the word `abcd` the first merge
takes out the middle boundary, leaving `a|bc|d`. That's the very boundary
we'd have to keep to get `ab|cd`. Each merge shortens the sequence and yet
we finish with three tokens where two would do.

The same three rules matter if we tokenise a prompt before we know its
continuation. On its own `ab` is one token. Append a single `c` and the
tokenisation becomes `a|bc`. The new byte reopens a boundary inside the
old prompt. This is why token healing can require a streaming encoder to
revisit bytes it has already consumed.

[Inspect the witnesses](certs/proofs.json) · [Reproduce the checks](VERIFY.md) · [Apache-2.0](LICENSE)

The scalar C11, AVX2 and AVX-512F implementations reproduce the same
1,114,333 output words as the independent integer reference. The
[verification notes](VERIFY.md#timing) give the single-thread timings
and the exact work included in each measurement.

## What a merge preserves

Start with one token per byte. The six rules below, in order, introduce
tokens 256 to 261. The other 256 tokens are the bytes themselves.

| Rank | Left | Right | Result |
|---:|---|---|---|
| 0 | `b` | `c` | `bc` |
| 1 | `a` | `b` | `ab` |
| 2 | `c` | `d` | `cd` |
| 3 | `a` | `a` | `aa` |
| 4 | `aa` | `aa` | `aaaa` |
| 5 | `ab` | `ab` | `abab` |

Byte pair encoding (BPE) takes the lowest available rank and then the
leftmost occurrence. This orders every candidate, even when two matches
overlap. Replacing two neighbours by their concatenation preserves every
byte and gives $|T_{k+1}|=|T_k|-1$. The trace records each choice and
intermediate sequence. A second pass scans the rules in order to check that
no earlier choice was available and no merge remains at the end.

## What makes a path optimal

If a cheaper segmentation of a prefix existed, we could substitute it
without changing any of the tokens that follow. This is where the unigram
assumption matters. Each token contributes its own cost, independently of
the preceding token.

For a byte string $x$, let $D(0)=0$. At prefix length $j$ the Viterbi
recurrence takes the minimum over every vocabulary token ending there.

$$
D(j)=\min_{i<j,\ x[i:j]\in V}\{D(i)+c(x[i:j])\}.
$$

The certificate checks $D(j)\le D(i)+c(x[i:j])$ on **every** incoming
edge. Summing along any path bounds its cost from below by $D(n)$. The
recorded parents attain equality all the way back to zero, so reversing
that chain gives a segmentation which meets the bound.

There can be more than one minimiser. Both `aa|a` and `a|aa` cost two at
unit cost per token. Choosing the earliest predecessor on every tie selects `a|aa`
uniquely. The certificate also counts all minimisers. A bit at position
$i$ marks a cut after byte $i$ counting from zero. The first minimum in
increasing mask order has the same parent rule because the rightmost cut
where two paths differ is the most significant differing bit.

The [exact oracle](oracle.py) checks all $2^{n-1}$ cut masks for each
non-empty string in its exhaustive set, with one empty path for the empty
string. That gives 297,221 masks on 1,379 strings, including a run of
18 identical bytes. The [native enumeration](native/cuts.c) checks another
5,899,384 masks across the batch.

## When rounding changes the winner

Give `x` and `y` a negative natural log probability of 1 each, and `xy` a
cost of $2+2^{-23}$. The unused probability mass can go to a stop symbol.
The split costs exactly 2. The single token lies halfway between 2 and the
next binary32 number, so rounding to nearest with ties to even gives 2 as
well. Now the same earliest-parent rule picks `xy` and loses exactly
$\frac{1}{8\,388\,608}$ in the original units.

This example needs only two bytes. In the [larger batch](certs/batch.json)
we round each token cost and each addition, then price the chosen path
again in integers. On 1,184 of the 65,549 rows the rounded choice costs
strictly more. The batch deliberately includes costs close to a rounding
boundary, so this count tells us little about the frequency in ordinary text.

## Which map is invertible?

Any byte string has a path because every single byte is available.
Concatenating the tokens on either canonical path returns the original
bytes, including zeroes and ill-formed text. This gives a bijection between
byte strings and the **image of each encoder**. Arbitrary token lists can
still decode alike, as `ab` and `a|b` do.

A non-empty string of $n$ bytes and $m$ tokens satisfies $m\le n\le4m$
since each token covers one to four bytes. Both bounds are attained.
The empty string has zero tokens and no bytes-per-token ratio.

There is a separate question of recovering token numbers from a bitstream.
With one occurrence of each token, the canonical Huffman code has 250 words
of length eight and 12 of length nine. The verifier checks the prefix
condition and decodes all three paths in every batch row. The exact
Kraft–McMillan sum is $250/256+12/512=1$.

All the examples are synthetic. `WEIGHTS=0`.
