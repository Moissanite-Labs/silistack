# Integer scan domain and proof

Each `KERNEL L D seed` record covers both chunk widths, 16 and 64. Its
witness is a 64-bit checksum of all `L × D` states in row-major order.
Starting at 14695981039346656037, XOR the low 32 bits of each state into the
accumulator, multiply by 1099511628211 and reduce modulo $2^{64}$. This
word-wise checksum is a compact witness. Each kernel also checks every
state against the reference, so a checksum collision cannot hide a difference
between the C implementations.

## Inputs

Use zero-based time $t$ and channel $d$. Let $s_t$ index the pattern
`1 2 1 3 2 1 1 2` at $(t+\lfloor t/8\rfloor+\mathrm{seed})\bmod 8$.
Every aligned eight-token tile has total shift 13. The gate is $2^{-s_t}$.
The generator chooses a bounded, exactly representable trajectory in order
to construct the input.

```text
z = (t + 1) * (257 + 3 * (d + 1)) + (d + 1) * 641 + seed * 7919
r[t,d] = 16 * (((z XOR (z >> 7) XOR (z >> 15)) mod 256) - 128)
b[t,d] = r[t,d] - r[t-1,d] / 2^s[t]       with r[-1,d] = 0
```

Only the gates and $b$ enter the state computations. The precomputed input
projection $b_t = B_t x_t$ is even, so one possible factorization uses
$x_t=2(-1)^t$ and integral $B_t=b_t/x_t$. The readout is
$C_{t,d}=(-1)^{t+d+\mathrm{seed}}(1+\lfloor d/2\rfloor\bmod 2)$.
These fixtures deliberately exercise exact division. An arbitrary sequence
of integer updates may need fractional intermediate states and lies outside
this kernel's domain.

## Exact interval maps

Within an interval write $p_i=\sum_{j\le i}s_j$ from its first token and
$z_i=\sum_{j\le i}2^{p_j} b_j$. The inclusive state given an entering $u$
is $(u+z_i)/2^{p_i}$. A short map stores $(p,z)$, and adjacent maps
compose as $(p+q,z+2^p w)$.

Storing such a numerator for the full sequence could require over 26,000
bits per channel. Once $p\ge13$, the actual entering state is recoverable
from $u=-z\pmod{2^p}$ because $|u|\le2048$. The centered residue must
fall in that bound. Store the exact affine map as
$f(h)=v+2^{-p}(h-u)$ with $v=(u+z)/2^p$. Joining two long maps checks
that the first output equals the second input, retains the two outer
endpoints and adds the exponents. For a short neighbor, the adjacent
endpoint can be propagated through the short map or its inverse. These
operations preserve the entire rational map even when $p$ exceeds the
machine word size. The C Blelloch tree uses this representation for its
upsweep and downsweep.

The chunked SSD path builds one affine summary per chunk and uses a
Kogge–Stone prefix across summaries to find each entering state. For each
local row it evaluates the causal triangle and adds the boundary term,
checking

$$
\sum_{j\le i} 2^{p_j} C_i^\top b_j + C_i^\top u
= 2^{p_i} C_i^\top h_i .
$$

It also checks the corresponding unprojected numerator for every state.
The scalar dot product and the AVX-512F dot product have magnitude bounded
by $128\cdot2\cdot3072<2^{20}$, including partial sums. As $p_i\le104$
and $\sum_{j\le i}2^{p_j}<2^{105}$, signed 128-bit checked arithmetic
suffices for the entire row.

Python verifies the same input with its own recurrence, a Brent–Kung
network within 64-token blocks and both chunk decompositions. It translates
states by 8192, so the translated updates $b_t+8192-8192/2^{s_t}$ are
positive. Packing values 128 bits apart in a Python integer lets shifts
and sums operate on all channels at once. A translated state is below
$2^{14}$, leaving room for 104 shift bits without cross-channel carry.
The readout sign factors out, so each projected input column is computed
once and used in the causal row sums.

## Timed scan

All three implementations run a balanced, eight-token inclusive scan
and carry the outgoing state into the next tile. The AVX-512F path
operates on 16 channels simultaneously. It shifts signed 32-bit updates
to a common numerator scale, applies a tree of integer additions, adds
the carry and shifts back. All partial sums including the carry are
bounded by $3072\cdot2^{14}+2048<2^{26}$. The reference pass checks
divisibility and bounds before timing. GCC tree vectorization is disabled
on the scalar scan. Only the explicitly targeted functions need AVX-512F.
Dispatch uses the compiler's runtime CPU and OS feature check.

Each timing covers one scan into a preallocated output after one warmup.
The five samples exclude generation, verification, checksum, SSD, and
allocation of the input and output containers. Python still allocates
integer objects during the scan. Logical traffic is $L(8D+1)$ bytes for
the int32 updates and outputs plus one byte per gate. It excludes cache
effects, carry reads, intermediate storage and Python object overhead.
A token is a full vector of $D$ channels. These rates describe the fixed
integer scan on the measured host and do not estimate training or
end-to-end inference throughput.
