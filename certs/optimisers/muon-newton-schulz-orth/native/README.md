# Native certificate format

`verify [--bench] data/native.jsonl` reads 4099 compact, newline-terminated
arrays of 37 signed decimal integers. Positions below start at zero. Matrices
are row-major. Let D = 5. The first two fields of the table supply matrices
G and O, each of shape 2 × 3, with integer numerators in [−5, 5]. The first
256 records certify optimal O. Remaining records use arbitrary candidates,
so the defect need not vanish.

| Positions | Quantity | Denominator |
| --- | --- | --- |
| 0–5 | G | D |
| 6–11 | O | D |
| 12–15 | GGᵀ | D² |
| 16–21 | classical cubic step on G | 2D³ |
| 22–27 | classical quintic step on G | 8D⁵ |
| 28–33 | steep quintic step on G | 10000D⁵ |
| 34 | squared Frobenius defect of OOᵀ against I₂ | D⁴ |
| 35 | Frobenius inner product of G and O | D² |
| 36 | squared Frobenius norm of G | D² |

The reader rejects malformed records and out-of-range inputs before any
matrix arithmetic. It compares all 25 reported integers with a separate C
calculation using the 3 × 3 right Gram matrix GᵀG. The kernels instead form
the 2 × 2 left Gram matrix. For the defect the reference expands the trace
in OᵀO, while the kernels square the entries of OOᵀ − I₂.

For each polar record, write g = DG, o = DO, H = goᵀ. The reference checks
ooᵀ = 25I₂, Ho = 25g and symmetry of H. Both diagonal entries of H and
its determinant must be nonnegative, which certifies H is positive
semidefinite. Then H² = 25ggᵀ and H/25 is the positive square root of GGᵀ.
The kernel trace numerator must equal tr(H), so the inner product attains
the nuclear norm. The reference also checks det(H)² = 625 det(ggᵀ) and
tr(H)² = 25 tr(ggᵀ) + 2 det(H). These equalities include singular H.

The scalar, AVX2 and AVX-512F kernels process one, four and eight matrices
at a time. Each tile stores one matrix coordinate across 128 independent
records. The last three records use the scalar tail. Runtime feature checks
enable every supported kernel. Each must write every output and agree bit
for bit with the reference. The vector multiply takes the signed low 32
bits of each operand and produces the full 64-bit product. The bounds in
[`kernel.inc`](kernel.inc) cover all intermediates, including negative values.
Each step starts from G. Output numerators are never reused as inputs.

The parser faces 11 invalid records and the polar test rejects nine
corrupted certificates. Per backend the fault tests flip all
64 bit positions of each of the 25 outputs individually and perturb all
12 input coordinates on each of 11 matrices. These checks exercise vector
lanes and the tail. The benchmark measures only kernel evaluation over
preloaded tiles, with a consumed result each pass. It reports median
wall time across seven samples of 256 passes and rechecks every result
after each sample. The build disables automatic vectorization to retain
a scalar baseline.
