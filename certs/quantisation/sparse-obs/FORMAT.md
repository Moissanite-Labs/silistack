# Certificate format

Both verifiers consume ASCII. A record is a tag and a fixed sequence of
numbers separated by single spaces, with exactly one LF at the end. The
limit is 8192 bytes per record including LF. No comments, header, blank
lines or trailing bytes are allowed.

A rational is a decimal integer or a reduced fraction such as `-3/7`.
The only sign is a leading minus on a nonzero numerator. A denominator,
when present, must exceed one. Zero is `0`. No leading zeros are allowed.
Numerators have magnitude at most $2^{63}-1$ and denominators have the same
upper bound. Dimensions, masks, indices and all packed data are integers.

The default input is the following ordered sequence. In `--one` mode either
verifier accepts a single record of any of these types. Each bracket gives
a field count. Matrices are dense and row-major. Submatrices and vectors
keep their original coordinate order. Coordinates start at zero. A **set
mask bit means pruned**. The arrays of pivots contain the diagonal of $D$
in an unpivoted $LDL^T$ factorization with unit diagonal $L$.

| Tag | Count | Fields after tag |
| --- | ---: | --- |
| OBS | 12 | `n mask H[n*n] w[n] D[n] delta[n] S[p*p] loss` |
| MAG | 1 | Same as OBS, with a singleton mask and `n=4` |
| PAIR | 12 | `H[16] w[4] D[4] losses[6] bestMask greedyFirst greedySecond greedyLoss` |
| GAP | 1 | Same as PAIR, with strict gaps for both competing masks |
| ILL | 1 | Same as PAIR, with largest pivot greater than $2^{50}$ times smallest |
| BLOCK | 2 | `H[64] w[8] D[8] losses[36] bestMask loss` |
| RIDGE | 3 | `X[8] H0[16] v[4] a b Da[4] Db[4] Ga[16] Gb[16]` |
| PACK | 4 | `m k W[m*k] meta[m*ceil(k/8)] values[m*k/2] x[k] y[m]` |

## Exact algebra

In OBS, $1 \le n \le 8$, the mask fits in $n$ bits, and $p$ counts the
set bits. Empty and full masks are valid. The verifier checks the full
update, Schur complement $S$ and minimum loss. MAG additionally requires
the minimum-saliency deletion. Deleting the smallest absolute weight must
cost over 100 times the positive optimum both with and without compensation.

Pair losses use the pruned coordinate order `01 02 03 12 13 23` (decimal
masks `3 5 9 6 10 12`). Greedy indices refer to the original coordinates
even after elimination. Ties go to the lowest index or the lexicographically
first coordinate tuple. BLOCK uses a $4+4$ block diagonal matrix. The left
pair is the outer loop, the right pair the inner loop. Add four to the
right indices when forming the global mask. A candidate loss minimizes
over unrestricted kept coordinates. The verifier also requires the
winning update to leave exactly two nonzeros per group.

RIDGE uses a $2\times4$ design matrix, its Gram matrix, a nonzero null
vector and two positive shifts $a<b$. Each shift has four pivots and one
full inverse matrix. The verifier reconstructs the Gram matrix and
checks both inverses, the resolvent identity and strict definiteness of
the inverse difference.

## Packed integer data

PACK bounds the certificate dimensions to $1\le m\le4$ and
$4\le k\le128$ with $4\mid k$. The standalone kernel accepts larger
dimensions under the buffer and arithmetic limits in [spmv.h](c/spmv.h).

For each consecutive group of four signed 16-bit weights in a row, store
the two nonzero signed 16-bit values in order of increasing local index.
Pack the indices $0\le i_0<i_1<4$ into the nibble `i0 | (i1 << 2)`.
The six valid codes in pair order are `4 8 12 9 13 14`. Group zero occupies
the low nibble of the first byte. Group one occupies the high nibble.
Restart at the low nibble each row and zero any unused high nibble.
For instance the first two pairs `01 02` give one metadata byte `0x84`,
serialized as `132`. Activations are signed 16-bit. Exact outputs fit in
signed 64-bit. The text stores decimal numbers independently of host
byte order.

The C API uses separate contiguous buffers for metadata and values.
Validate incoming data with `s24_unpack` or produce it with `s24_pack`.
Pass those unchanged buffers to `s24_spmv`. The timed loop assumes this
precondition. For $k$ divisible by eight, a compressed row uses $9k/8$
bytes versus $2k$ dense. Half the weights are zero and metadata brings
the total storage to 56.25% of dense.

## Generating an individual proof

Run the following from the repository root after `make`. The initial
matrix is positive definite and coordinate 1 is pruned.

```sh
python3 -I -B - <<'PY' > build/example.txt
from runpy import run_path
generate = run_path("python/generate.py")
generate["obs"]([[2, 1], [1, 3]], [2, -1], [1])
PY
python3 -I -B python/verify.py --one build/example.txt
./build/verify --one build/example.txt
```

The record is `OBS 2 2 2 1 1 3 2 -1 2 5/2 -1/2 1 5/2 5/4`. It gives
$\delta=(-1/2,1)$ and $S=5/2$, hence a cost of $5/4$. Supply integers
or `fractions.Fraction` objects to the generator. The functions `pair`,
`independent` and `ridge` emit PAIR, BLOCK and RIDGE examples respectively.

Each verifier prints one lowercase SHA-256 digest and LF after successful
validation. The hash covers every accepted input byte including the final
LF. A different valid instance has its own digest. The committed manifest
pins the reference instance. A rejection returns nonzero and emits no digest.
