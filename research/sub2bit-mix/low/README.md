# Rebuilding the low and medium tiers

With only the pinned checkpoint and calibration array under `cache/`, run
`make -C low PYTHON=python3` at the repository root. This rebuilds the
four starting streams used by the allocator. Intermediate arrays and
streams are local and never distributed.

1. `make -C low capture` computes 120 input Gram matrices and the FP32
   calibration teacher's final normalized activations. It uses three BLAS
   threads to reproduce the pinned FP32 accumulation order.
2. `make -C low fit` reads those Grams and streams through the projection
   weights once, using one BLAS thread and two encoder threads. Each
   projection is encoded four ways. Steps start at 0.26 times group RMS
   for shifted E8 or 0.5 times RMS for scalar. The same ridge, block
   factors and scale solver used in [the high tier](../high/) apply here.
   One reverse feedback sweep and one conditional sweep each end with a
   joint per-row scale fit. The encoder checks every integer round trip.
3. `make -C low check` is a short regression test on existing inputs.
   It compares the first matrix, including all scales, byte for byte
   against each of the four cached streams.

A private temporary directory under `build/` holds staged outputs. The
script checks complete SHA-256 digests before installing missing files by
hard link. Existing cache files, including linked sources, are only read
for comparison. A mismatch fails the run. Exact hashes are sensitive to
floating-point reduction order and the local numerical libraries.

Both widths use 16 bits per eight weights. In the lattice stream each
64-weight packet stores eight magnitude indices followed by eight sign
bytes. Sign-byte parity also chooses the common shift. In the scalar
control each byte holds four two-bit coordinates, least significant
coordinate first. Each matrix appends row-major binary16 scales multiplied
by 32. The half-row format uses two scales per row, the other one per 64
weights. Groups may cross packet boundaries. There is no padding.
