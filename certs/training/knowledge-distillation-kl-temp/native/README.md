# Native arithmetic and verification

Each of the 1,027 lines in `data/native.jsonl` is a compact array of 54 decimal
integers. The two tests on a row are independent. The dyadic distributions
need not be the softmax of that row's logits.

| Zero-based slots | Contents |
| --- | --- |
| 0–7, 8–15 | Depths $a,b$ in $[1,7]$, defining $p_i=2^{-a_i}$ and $q_i=2^{-b_i}$ |
| 16–23, 24–31 | Teacher and student logits $t,s$ in $[-1024,1024]$ |
| 32–34 | Forward KL, reverse KL and their absolute difference, in units of 1/128 bit |
| 35–37 | Raw, centered and gauge squared errors, each multiplied by $K=8$ |
| 38–45 | Constant coefficient of the scaled student gradient multiplied by $K^2$ |
| 46–53 | Linear coefficient in inverse temperature multiplied by $2K^4$ |

## Kernels

Each kernel works across independent rows. The loader checks both depth
tables sum to 128 after scaling and bounds the logits before dispatch.
The scalar and SIMD paths compute forward KL as
$\sum_i (128 \mathbin{\gg} a_i)(b_i-a_i)$ and swap the tables for reverse KL.
A separate output bit tests strict positivity in both directions for unequal
tables and exact zeros for identical tables.

Write $C_i(z)=Kz_i-\sum_j z_j$ and $h_i=C_i(s)^2-C_i(t)^2$.
The two gradient numerators are $C_i(s)-C_i(t)$ and $K h_i-\sum_j h_j$.
The AVX-512F kernel factors the difference of squares. It obtains the scaled
centered error by summing the squared first numerators and dividing by $K$.
The other kernels subtract the squared sum of logit differences from the
scaled raw error.

Every multiplicand passed to a widening SIMD multiply has magnitude at most
32,768. In particular $|C_i|\le 16{,}384$. Signed multiplication of the low
32 bits of each lane therefore yields the exact 64-bit product. The scaled
raw error is at most $2^{28}$ and the absolute second numerator is bounded
by $2K(16{,}384)^2=2^{32}$. All accumulations fit in signed 64 bits.

## Independent checks

The C audit computes each KL as cross-entropy minus entropy. For logits it
uses pairwise differences $d_{ij}(z)=z_i-z_j$ and
$v_i=\sum_j(d_{ij}(s)^2-d_{ij}(t)^2)$. The scaled centered error is
$\sum_{i<j}(d_{ij}(s)-d_{ij}(t))^2$. The two coefficient checks use
$\sum_j(d_{ij}(s)-d_{ij}(t))$ and $K(Kv_i-\sum_j v_j)$.
These expressions follow by expanding the squares and collecting sums.

The engine injects 98 input faults into the uniform first row. They cover both
range endpoints, incorrect normalization and valid inputs with stale outputs.
It flips one bit in each of the 23 output words on every row of each available
backend, cycling through all 64 bit positions. Both fixture comparison and
the independent audit must detect each fault.

## Dispatch and timing

On x86 the runtime CPU feature checks select the widest available path.
The verifier exercises every supported path, including scalar. Each column
starts on a 64-byte boundary. The last SIMD vector ends at row 1,027 and
recomputes a few earlier rows to avoid reading padding.

`make bench` times KL and logits separately using process CPU time. For each
kernel it rotates backend order over nine rounds, warms up before timing
1,024 calls per round, and compares all results after timing. The reported
speedup is the ratio of scalar to backend median times per row. Only the
benchmark clock and its report use floating point.
