# Certificate format, version 1

[certificates.txt](../data/certificates.txt) is a fixed, ordered corpus. It is ASCII with one space between fields, LF after every record and no empty lines. Integers use minimal decimal spelling. Rational fields use a coprime numerator and positive denominator separated by `/`, including `0/1` and integer values such as `3/1`.

Both verifiers reconstruct each record from its definition, check the corresponding identities, compare the complete byte stream and require EOF. No file-supplied integer controls a loop or allocation. Alternative encodings, reordered records, omissions and appended bytes are rejected. On success the output is the lowercase SHA-256 of the matched bytes, one space, the number of lines and LF. The digest identifies the corpus. It provides no authentication of its publisher.

## Input rules

Indices start at zero. For a nonzero seed $u$, update $u\gets(1664525u+1013904223)\bmod 2^{32}$ before each entry. The sign is $-1$ if bit 31 is set and $+1$ otherwise. Seed zero in a record means $D=I$. This is a reproducible source of examples. The exhaustive sign average uses all bit masks independently of the generator.

* The base orders are 2, 4, 8, 16, 32, 64, 128, 256, 12, 20 and 28 in that order. The [mathematical definitions](mathematics.md) specify the matrices. The probe pair is $x_i=((17i+n)\bmod 43)-21$ and $y_i=((i^2+5i+11)\bmod 37)-18$.
* Tensor factors $(p,k)$ are $(12,16),(12,32),(12,128),(20,128),(28,128)$. Use the same probe pair with $n=pk$.
* Sign averages cover orders 4, 8, 12 and 16 in ascending order. The inputs are row 1, the mixed vector $((7i\bmod 13)-6)/3$ and $e_0$. The denominator field gives the common denominator before powering.
* The product input has nonzero gate values 15, fifteen copies of 4 and then 2. The other factor has 16, fifteen copies of 4 and then 5. Multiply coordinatewise and pad to 256. Use seed 3513.
* Matrix index $t$ runs from 0 through 15 with seed $100+t$. The paired activation is $x_i=((17i+3t)\bmod 23)-11$. Each row $r=0,1,2,3$ has width 256. Set $m=16\cdot2^r$, $A=32+t$, $j=(47t+53r)\bmod256$. Select $B$ by row from $(\lfloor 2A/3\rfloor+1,\lfloor A/2\rfloor+2,\lfloor 2A/3\rfloor+3,A+4)$. Define $z_0=(m-1)A$, $z_i=-A$ for $1\le i<m$, $z_m=B$ and zero elsewhere. The stored rule for a weight is $w_i=D_{ii}z_{i\oplus j}$ where $\oplus$ denotes binary XOR.
* Large kernel inputs are $x_i=((17i+23)\bmod257)-128$ in orders 256, 1024, 1536, 4096 and 8192. Order 1536 uses $H_{12}\otimes H_{128}$. The others use the natural-order Sylvester matrix.

## Record order and fields

| Type | Count | Fields following the type |
|---|---:|---|
| `HIC` | 1 | Version integer 1 |
| `MATRIX` | 11 | Order, number of Gram entries |
| `ROW` | 570 | Order, row index, literal sign string in column order |
| `PAIR` | 33 | Order, seed, input dot, output dot, all coordinates of $HDx$ then $HDy$ |
| `SPIKE` | 11 | Order, input and output $(\mu,\kappa)$ for $e_0$, column index, input and output $(\mu,\kappa)$ for that column |
| `WALSH` | 1 | Order 256, column 129, seed 42, signed output $\mu,\kappa$ |
| `TENSOR` | 5 | Outer order, inner order, Gram entry count, input dot, output dot, energy of first output |
| `CUBE` | 4 | Order, sign count, counts of subsets of sizes 2 and 4, coefficients of $x_i^4$ and $x_i^2x_j^2$ in the mean fourth power sum |
| `MEAN` | 12 | Order, kind, denominator, mean fourth power sum, mean kurtosis |
| `PRODUCT` | 2 | Order, bits, seed, pre/post coherence, pre/post kurtosis, pre/post MSE, gain |
| `QUANT` | 32 | Matrix index, bits, seed, pre/post mean MSE, gain, four pairs of original integer dot and rational signed error |
| `KERNEL` | 15 | Order, seed, every output coordinate in index order |

Each base matrix is followed by all its rows, the three pairs for seeds 0, 19 and 2026, its spike record and the optional order-256 Walsh record. The column index is $\min(n-1,\lfloor n/2\rfloor+1)$. Tensors follow the base matrices. Each cube precedes its means in the order `flat`, `mixed`, `spike`. The product and each matrix use 2 bits then 4 bits. Each kernel size uses seeds 0, 42 and 2026.

The shape fields of `SPIKE` are integers. Other shape, moment, error and gain fields are rational. MSE is per coordinate in original units and averaged over rows for `QUANT`. Gain is pre divided by post. For example, the first 2-bit matrix records pre-MSE `30543/128`, post-MSE `10601/2048` and gain `488688/10601`. Row zero has exact dot `-5680` and signed error `-3421/8`, so the de-rotated quantized dot is `-48861/8`.
