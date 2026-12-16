# Verification records

Run these commands from the repository root to check a certificate file
with both implementations.

```sh
make build/verify
python3 -I -B src/records.py data/certificates.txt
build/verify data/certificates.txt
```

Each reader prints the number of records on success. The native program
returns 1 for invalid data and 2 for a usage or input/output error.
Both reject empty files and stop at the first invalid line.

## Integer stream

[certificates.txt](certificates.txt) uses one ASCII record per line, one
space between fields, and a mandatory final LF. Decimal integers have
no leading zeros, plus sign, fractional part or negative zero. Brackets
below give the number of consecutive fields in a vector.

| Tag | Count | Fields following tag |
| --- | ---: | --- |
| E | 32 | `s x[256] energies[5]` |
| P | 135 | `s d q[256] x[256] y[256] delta Q R full certified` |
| B | 96 | `d u[d] v[d] hamming dot` |
| T | 96 | `d a[d] b[d] pp nn pn np dot` |
| A | 96 | `d q[d] v[d] dot l1` |
| H | 16 | `s d x[d] y[d] raw rotated dot ex ey` |

For E, P and H, each coordinate is the stored integer divided by the common
denominator `s` in 1 through 1000. Coordinate numerators range from −1000
through 1000. Divide quadratic quantities by `s²` to recover rational
scores and energies. Counts, widths and the decision bit are unscaled.
The largest possible difference energy numerator is 1,024,000,000.
Both squared gaps and products of tail energies fit in signed 64 bits,
bounded by $512000000^2$.

- E gives squared norms at widths 16, 32, 64, 128 and 256.
- P uses one of those widths. The signed gaps `delta` and `full` compare
  x against y. Q and R are squared tail norms of q and x−y. The decision
  bit is 1 exactly when the gap is positive and its square exceeds QR.
  A zero decision is valid evidence of an inconclusive test. The first
  90 P records cover the ordered top three, grouped by increasing width.
- B, T and A allow widths from 1 through 256. B requires two sign vectors.
  T allows −1, 0 and +1 and counts equal positive, equal negative,
  positive–negative and negative–positive intersections in that order.
  A requires a signed-byte query and sign document. Its last field is
  the sum of absolute query values.
- H uses width 4, 16, 64 or 256. It requires two nonzero orthogonal
  vectors, a raw sign collision and a strict separation after rotation.
  The final three fields refer to the original inner product and energies.

A valid record proves identities for its own inputs. The reader does not
authenticate the inputs or require a particular row order. The content
manifest and deterministic regeneration check the published corpus.
After staging a deliberate change, `make manifest` hashes every tracked
file except the checksum file itself.

## Cosine witnesses

[drift.jsonl](drift.jsonl) contains two fixed JSON objects, one per line.
The query and document pairs repeat to fill the specified dimension.
Score arrays use document order x, y. Rationals are strings in lowest
terms. `exact_cos2` and `stored_cos2` give squared cosines before and after
rounding the inputs. `exact_rounded` and `stored_rounded` round their
positive square roots once. `tree_rounded` applies rounding throughout
the balanced reduction. The native and Python programs each regenerate
these fixed witnesses and compare the resulting bytes with the file.
