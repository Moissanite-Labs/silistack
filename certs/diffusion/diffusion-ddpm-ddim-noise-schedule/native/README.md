# Integer verifier

The C fixtures are generated independently of the rational corpus. Enumeration
finds all 22 primitive positive Pythagorean triples with hypotenuse at most 65.
Each of the 21,142 rotation rows uses one triple and two signed inputs on a
31 by 31 grid. The 231 strictly increasing noise pairs each use nine values
of `eta = k/8`, including both endpoints, giving 2,079 variance rows.

## Rotation and recovery

For a triple `(a,b,d)`, set `c = a/d` and `s = b/d`. Let `x` and `e` be the
clean signal and noise. The fixture computes the integer witnesses
`X = d x_t` and `V = d v` by solving

```
X + V = (a-b)x + (a+b)e
X - V = (a+b)x + (b-a)e.
```

The numerators for both divisions by two are even. Each backend checks the
direct products `X = ax + be` and `V = ae - bx`, the circle equation, and

```
X - be = ax                  X - ax = be
aX - bV = d²x                bX + aV = d²e
X² + V² = d²(x² + e²).
```

Positive legs make the first two recoveries unique at fixed `X`. The vector
paths evaluate the final right side as `(dx)² + (de)²`.

## Posterior and DDIM scaling

Let `(p,q,r)` denote the previous triple and `(a,b,d)` the current triple.
Write `P,Q,R,A,B,D` for the respective squares. The two marginal variances
are `Q/R` and `B/D`. With increasing noise,

```
L = PD - AR = PB - AQ > 0
beta = L / (PD)
posterior = beta (Q/R) / (B/D) = QL / (RPB).
```

The generator uses `PB - AQ`, while each kernel evaluates `PD - AR`.
Multiplication by the common positive denominator `RPBD` turns the
sandwich into `0 < QDL < RBL`. Both numerators are checked bit for bit.

Set `H = 64` and `K = k²`. In units of `1/(HRPB)`, the squared coefficient
of the standardized residual interpolates between its deterministic and
posterior endpoints. The fixture stores that value as

```
drift = Q ((H-K) PB + K QA).
```

The kernels check `0 <= K <= H`, nonnegative drift, and both circle
equations. They add the independent innovation variance `KQL` and compare
the result with `HQPB`. This recovers exactly `Q/R` after scaling back.
The clean term has zero conditional variance.

## Arithmetic bounds and fault coverage

Only internal bounded fixtures reach these kernels. Their bounds include
the mutations below. Input legs and hypotenuses are at most 66, and the
absolute signal and noise values are below 2²³. Thus `X,V,dx,de` have
absolute value below 2³¹. Each sum of two squares is below 2⁶³ and the
inverse products are below 2³⁹ in magnitude. A flipped high witness bit
can raise a stored coordinate above 32 bits. Such witnesses enter only
64-bit comparisons or subtraction, never a widening multiplication.

For the variance kernels each squared coordinate is below 2¹³, and
`|K|` and `|H-K|` are below 2⁷. Products of two squared coordinates and
the magnitude of their difference are below 2²⁶. The sandwich numerators
are below 2⁵². The magnitude of drift is below 2⁴⁷ before corruption,
and even after a bit-48 flip the propagated sum stays below 2⁵⁰.
Each operand of a signed 32 by 32 vector product fits in 32 bits. All
products, sums and order comparisons use signed 64-bit lanes.

Runtime CPU detection registers the scalar verifier and every supported
vector path. Four- and eight-lane batches use scalar tails. A bitwise OR
of XOR differences flags every mismatched bit, so errors in different
rows cannot cancel. The checks run on the full grids and prefixes of
lengths 0 through 17. Each backend must reject 234 corruptions in nine
positions covering every lane and the tail. Per position, 12 input
columns receive a low-bit flip and five witness columns receive separate
bit-0 and bit-48 flips. Four further cases regenerate consistent witnesses
for equal or reversed schedules and for `K = -1` or `K = 65`.

The `--bench` option rotates backend order over nine rounds. Each sample
warms the kernel, then times over two million row checks using process CPU
time. Speedups divide the scalar median by each backend's median. Fixture
generation and fault tests run outside the timed region.
