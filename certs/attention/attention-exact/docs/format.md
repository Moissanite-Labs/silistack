# Certificate stream v1

Each record is a one-letter ASCII tag, one space, and 1 to 2048
space-separated signed 64-bit decimal integers, terminated by LF. The
line limit including LF is 45,056 bytes. Zero is `0`. A minus sign is
allowed only on a negative integer. No leading zeroes or extra whitespace
are accepted. A `q` occupies two integers, numerator followed by positive
denominator in lowest terms. All indexing starts at zero.

The default mode requires the ordered 68-record release corpus and pins
its digest. `--records` verifies any nonempty sequence under the same
individual record rules. In either mode the verifier first recomputes
and checks each record's claims. A rejection produces no digest. Success
prints the lowercase SHA-256 hex digest of the following byte stream,
then LF.

```text
attention-exact-certs/v1\n
ok <first record including its LF>
ok <second record including its LF>
...
```

The first line has a single LF represented above by `\n`. The prefix
before each record contains exactly one space after `ok`. This digest
commits to the accepted inputs and claimed results. It provides no
authentication. `SHA256SUMS` separately covers the distributed files.

## A and T

Both start with `tag n d last shift:q`. Here $1\le n\le64$,
$1\le d\le8$, and $0\le\text{last}<n$. Input fractions have absolute
numerator at most 10,000 and denominator dividing 60. Result fractions
have only the general signed 64-bit field limit. Two rows are checked,
the full input and the prefix through `last` inclusive.

| Tag | Next n token records | Remaining claims, in order |
|---|---|---|
| A | `score:q k r:q value:q[d]` | `full:q[d] prefix:q[d]` |
| T | `score:q value:q[d]` | `weights:pair[n] full:pair[d] prefix:pair[d]` |

A `pair` is `lower:q upper:q`. In A, $-12\le k\le12$ and $1\le r<2$.
The weights $2^kr$ must be nondecreasing with score and identical on ties.
In T, scores are multiples of $1/4$ spanning at most one unit. The weight
pairs are the full row's degree 7 and 8 Taylor bounds. The visible prefix
uses its own maximum and recomputes its endpoints. Output pairs enclose
the exact signed output using numerator and denominator intervals.

For each row both implementations check tiles of widths 1, 2, 3, 4, 7,
8, 16, 32, and the row length, plus the repeating width sequences
`1 5 2 9` and `7 3 1`. Truncate the final tile to the remaining length.
Both left and right folds are tested. Singletons and short prefixes can
give duplicate partitions under different schedules.

## X

`X n` is followed by $n$ pairs of integer `score value` in
$[-10000,10000]$, with both score extremes required. The length range
is 1 to 64, with at least two tokens needed to attain the extremes.
For each distinct gap $g=\max s-s_i$, in increasing order, append
`gap count sum lower_exponent upper_exponent`. The two coefficients
multiply $e^{-g}$ in the mass and scalar numerator respectively.
The last fields are $-2g$ and $-g$, exponents of base two. The
translated test shifts every score by $-123$.

## R

`R a b m n C S relative norm gap2` is followed by four triples
`mass numerator_x numerator_y`. The circle parameter is $t=a/b$ with
$b>0$, $\gcd(a,b)=1$, $D=a^2+b^2\le25$, and $0\le m,n\le8192$.
The first five claims are the least nonnegative residues modulo
1,000,000,007 of the following integers.

1. `C` and `S` give real and imaginary parts of $((b^2-a^2)+2abi)^n$.
2. `relative` gives $D^{|n-m|}\langle q,R_{n-m}k\rangle$ for
   $q=(2,-3)$, $k=(-1,5)$.
3. `norm` gives $D^{2n}\|R_n(Wh+b_k)\|_2^2$.
4. `gap2` gives $D^{2n}\|R_n b_k-b_k\|_2^2$.

The projection has rows $(2,-1),(1,3)$, with $h=(5,-2)$, bias $(-3,4)$
and test error $(1,-2)$, all vector coordinates expressed in eighths.
The grouped-query fixture uses four queries, two KV groups and three
tokens per group. Its literal vectors are in `python/rotary.py` and
`c/rotary.c`. The triples are unnormalized moments with weights
$2^{\text{score}+8}$. The gauge is the one-step rotation with second
row negated for odd $m+n$.

## E

`E kind n d D Q mask` is followed by $n$ probability numerators and
$n d$ row-major value numerators. Divide them by $D$ and $Q$ respectively.
Keep index $i$ when bit $i$ of `mask` is set. High mask bits must be zero.
Probabilities must form a simplex and retained mass must be positive.
The limits are $1\le n\le32$, $1\le d\le16$, $1\le D\le512$,
$1\le Q\le128$ and value numerators of magnitude at most 256.

All following fields are reduced `q` values, in order.

```text
epsilon full[d] kept[d] error_inf error_sq bound_inf bound_sq diameter_inf diameter_sq
```

`bound` denotes the radius bound with factor $\epsilon/(1-\epsilon)$.
The `sq` fields use squared Euclidean norms. Both diameter inequalities
are independently checked as well.

| Kind | Additional requirements |
|---|---|
| 0 | General eviction |
| 1 | Two distinct constant clusters of positive weights, both sharp bounds attained |
| 2 | All probabilities positive, only token zero evicted, its value zero |
| 3 | Kind 2 with sink mass $19/20$ and nonzero full output |
| 4 | Kind 2 with normalized raw weights $(1,1/64,1/64,1/64,1/64)$ |

## K

`K n d maximum mass numerator[d]` records every integer in the final
fixed-point state. Shapes are the Cartesian product of `256 1024 4096`
and `64 128`. Each implementation constructs the input from the shape.
Here `^` is bitwise XOR and `//` is floor division.

```text
k[i]   = min((29*i + 5) % 20, 14) + (3*i // n)
v[i,j] = (((i+1)*73856093 ^ (j+1)*19349663 ^ i*j*83492791) % 255) - 127
w[i]   = 1 << (16 + k[i] - maximum)
```

The mass is $\sum_i w_i$, and numerator $j$ is $\sum_i w_i v_{ij}$.
The output is their exact ratio. C compares the full state to a checked
`__int128` global reference and the scalar and available vector kernels.
Python independently scales unshifted integer sums and checks tiled
accumulation. All backends check tile widths 16, 32, 64, 128 and 256.

## Custom verification

For example, extract one row and compare the two verdicts from the
repository root after `make`.

```sh
head -n 1 data/certificates.txt > build/one.txt
python3 -I -B python/verify.py --records build/one.txt
build/verify --records build/one.txt
```

The C fraction operations reduce by the gcd, cross-cancel before
multiplication and reject zero divisors, signed overflow and an
unrepresentable absolute value. C uses checked 128-bit intermediates
within the wire profiles. The Python exact APIs allow larger rational
inputs than those profiles. Changes to the canonical suite require
reviewing the new claims and explicitly updating the pinned release
digest in both runners.
