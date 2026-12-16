# Three-bit coset stream

A high-tier matrix stores one 24-bit little-endian word per eight consecutive
weights in row order, then a row-major array of little-endian binary16 scales,
one per 64 weights. A 64-weight group therefore costs 24 + 2 = 26 bytes or
3.25 bits per weight. This excludes only the mixed file's separately counted
tier tags. The standalone uniform calibration streams have no tags.

The lattice word represents eight integers \(0\le n_i\le7\) with even
sum and a shared bit \(c\). Each lane takes bits \(3i\) through \(3i+2\).
Bit 21 holds \(c\) in place of the low bit of the last integer, which equals
the XOR of the low bits of the first seven. The decoder computes
\(y_i=4n_i+2c-15\). This is a bounded translate of
\(4E_8=4D_8\cup(4D_8+2\mathbf 1)\). There are exactly
\(2\cdot8^8/2=2^{24}\) words. The scalar control stores all eight integers
directly and computes \(y_i=2n_i-7\). Both multiply by the stored scale
divided by 32. No external per-matrix parameter or dictionary is required.

For each coset the encoder clips and rounds coordinates independently. An
odd sum requires at least one odd change. The least costly legal one-step
change is optimal because additional moves have nonnegative marginal cost
and rounding already chose a minimum for each lane. The encoder chooses
the cheaper repaired coset in squared Euclidean distance. Only this inner
search is exact.

Both arms use the same input-side signed orthogonal transform and the same
calibration Gram matrix with a diagonal ridge of 0.0001. Initial group
steps are 0.150 times group RMS for the lattice and 0.296 for scalar.
A reverse eight-column block LDL feedback sweep is followed by two
conditional sweeps. A conditional replacement must reduce the local
quadratic. After every sweep, each row's scale vector is fitted jointly
against the calibration metric with a proximal diagonal shift and a
bounded update. Every matrix is decoded and checked against its integer
coordinates before storage. The process retains one projection's working
arrays and shares Gram factors across projections with the same inputs.

Run `make -C high fit` with an optional `PYTHON=...` override after the
checkpoint and pinned calibration Grams are available. `make -C high check`
runs a separate two-state dynamic program for 32,768 synthetic nearest-point
checks, exercises both feedback paths and verifies the scale normal matrices
under address and undefined-behavior sanitizers. It requires no private data.
