# Exact rANS entropy coding

The binary example contains 65,536 symbols, of which 2,048 are non-zero.
Using range asymmetric numeral systems (rANS) with one lane and 16-bit
digits, the block takes **13,232 bits** including the header and final
state. A binary Huffman code uses **65,536 bits** for the same symbols.
With sixteen independent rANS lanes the frame takes **14,112 bits**.

The [proofs](PROOFS.md) cover every ordering of the symbols. For a block
of at least 65,536 symbols in the exact proportions **(31, 1)** or
**(62, 1, 1)**, using the corresponding frequency table, the framed rate
is below a quarter of a bit per symbol. This gives a factor greater than
four against Huffman coding with one codeword per symbol. The bound
allows either byte or word digits and includes up to sixteen lane headers.

## Counted bitstreams

Each row below uses 65,536 symbols. Both coders know the table. The
Huffman column counts only codewords. The rANS column counts the complete
binary frame, including the symbol count, lane states and digit counts.
The links show those bytes in hexadecimal. The last column gives the
exact ratio of rANS bits to symbols.

| Frequencies | Digit bits | Lanes | Huffman bits | rANS bits | Bits per symbol |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31, 1 | 8 | 1 | 65,536 | [13,240](data/binary-8-1.rans.hex) | 1655/8192 |
| 31, 1 | 16 | 1 | 65,536 | [13,232](data/binary-16-1.rans.hex) | 827/4096 |
| 31, 1 | 8 | 16 | 65,536 | [14,112](data/binary-8-16.rans.hex) | 441/2048 |
| 31, 1 | 16 | 16 | 65,536 | [14,112](data/binary-16-16.rans.hex) | 441/2048 |
| 62, 1, 1 | 8 | 16 | 67,584 | [16,160](data/ternary-8-16.rans.hex) | 505/2048 |
| 62, 1, 1 | 16 | 16 | 67,584 | [16,160](data/ternary-16-16.rans.hex) | 505/2048 |
| 15, 1 | 8 | 16 | 65,536 | [23,072](data/comparison-8-16.rans.hex) | 721/2048 |
| 15, 1 | 16 | 16 | 65,536 | [23,072](data/comparison-16-16.rans.hex) | 721/2048 |

The binary source with frequencies (31, 1) has entropy strictly between
0.20062 and 0.20063 bits per symbol. For (15, 1) it lies between 0.33729
and 0.33730. The last two rows show why a bias alone cannot justify the
quarter-bit claim. Integer power comparisons establish both intervals.

## What the certificates cover

The [evidence](data/certificates.json) covers seven results and five
obstructions. The general proofs use Euclidean division, induction and
integer inequalities. The executable checks use integers and exact
fractions throughout.

1. Encoding and decoding are mutual inverses on all non-negative states
   for positive integer frequencies with a power-of-two total.
2. For a total dividing 65,536 there is exactly one valid number of
   digits to emit. Normalised states fit in 32 unsigned bits.
3. Decoding recovers the entire source, restores the initial state and
   consumes exactly the digits emitted.
4. Sixteen lanes share a read-only table. Each lane has its own state
   and cursor, so the order of work across lanes cannot change the result.
5. The optimal binary prefix code for two symbols of positive probability
   costs exactly one bit per symbol.
6. The product of the bounds on the individual state changes gives the
   rate guarantee for every ordering of each specified histogram.
7. The stored frames independently witness the strict separation with
   exact bit counts.

The counterexamples cover a zero frequency, a total too large for the
chosen lower bound, emitting one step early or late, and a binary32
interval that collapses on the fifth rare symbol without rescaling.
The [byte](data/rare-8-16.rans.hex) and [word](data/rare-16-16.rans.hex) frames
both recover 4,096 consecutive copies of that symbol.

## Reproduction

The [verification instructions](REPRODUCING.md) describe the offline
build, the checks and the timing procedure. The default target runs
the full suite. It requires AVX2 and AVX-512F. The exact certificate
checks can also run on their own.

The [C11 kernels](native/kernels.h) decode complete rounds of sixteen
symbols and verify the integer encoding step. Replay compares the three
implementations against 2,048 distinct frames, covering 1,665,680 symbol
transitions per implementation. All symbols, states and digit cursors
must agree. The benchmark reports the median of seven single-threaded
CPU-time trials for each decoder. Sixteen independent updates per round
do not imply a sixteenfold speed-up.

The synthetic alphabets represent sparse quantised weights and activations.
No trained weights or external datasets are needed. `WEIGHTS=0`.

[Apache-2.0 licence](LICENSE)
