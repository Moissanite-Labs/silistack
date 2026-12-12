# Replay contract

The format is deliberately closed. Version 1 fixes the family order, inputs,
algorithms' obligations and witness definitions. Both verifiers reconstruct
the inputs from the case parameters. No input from the file controls matrix
dimensions, loop bounds, denominators, allocations or shifts.

The [corpus](../data/certificates.txt) is ASCII with LF line endings.
Its header is `SSM-SCAN-CERTS 1`. Each following line has one space
between fields and ends with a reduced rational witness followed by the
integer residual `0`. Even an integral witness has denominator one.
For example, `TUSTIN 8 10 1 1/1770 0` certifies order eight with step
$10/1$ and records the final pivot of $Q$. A failed predicate stops the
replay before that record can be accepted.

| Family and parameters | Witness | Records |
| --- | --- | ---: |
| HIPPO N | Last scaled moment at degree $2N$ | 4 |
| TUSTIN N numerator denominator | Last pivot of $Q$ | 20 |
| EULER N steps | Final signed coordinate | 1 |
| LTI L kind | Last output | 12 |
| AFFINE L dense block seed | Time-weighted state sum | 40 |
| SSD L chunk seed | Time-weighted output sum | 22 |
| KERNEL L D seed | Unsigned word checksum | 8 |

The two verifiers enumerate the following schedule independently.

1. For each order 2, 4, 6, 8, emit its HIPPO record and five TUSTIN records in order of increasing step size. Then emit the Euler record.
2. For each length 8, 16, 32, 64, emit three LTI inputs in kind order, the scalar then the dense affine scans in increasing block size, and every power-of-two SSD chunk width from one through the full length.
3. In increasing integer length, emit the 64-channel then the 128-channel case. Every seed in the file is 17.

Each program constructs a fresh expected record **after** checking every
underlying identity. It compares that record byte for byte with the file.
Python reads a bounded line and C reads the exact number of expected bytes.
Both reject extra bytes after the last LF. SHA-256 covers the reconstructed
header and all accepted records. A successful replay prints 64 lowercase
hexadecimal digits and a newline. The parity harness independently compares
each stdout stream with the hash of the file. The digest identifies the
transcript. The checks of full matrices, states and outputs establish
agreement within each implementation.

Python uses arbitrary-precision integers and `Fraction`. C reduces rationals
by the Euclidean algorithm, cross-cancels products and uses checked signed
128-bit intermediates. It rejects the most negative signed value to keep
negation well-defined, as well as zero divisors and unrepresentable
intermediates. The fixed corpus fits these bounds.

## Mutation protocol

`make audit` tests each malformed corpus against optimized Python, optimized
C and sanitized C. The mutations cover the header, separators, NUL bytes,
line lengths, canonical integers and fractions, residuals, every witness
family, record order, duplicate and omitted lines, truncation and appended
data. An unexpected exit code, a crash, or an unrelated diagnostic fails
the audit.

For each source mutation the harness requires a unique target in the
current source. It executes Python variants in isolated module namespaces
and compiles C variants with one header shadowed in a temporary directory
under `build/`. All C probes use ASan and UBSan. The unmodified probes must
first pass. A changed calculation must trigger the expected invariant.
A weakened guard must admit the specific bad input that the original
rejected. Compiler errors, ambiguous edits and sanitizer failures never
count as kills. The AVX-512F source mutant runs only when the runtime
feature test passes.

The score describes this finite set of adversarial edits. It gives no
coverage guarantee for other defects. The integer bounds and the
distinction between the symbolic identities and the finite replay cases
are detailed in [the scan notes](scan.md), [the stability notes](stability.md)
and [the kernel proof](kernel.md).
