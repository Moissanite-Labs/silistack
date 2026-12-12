/* Repeated inclusion generates three kernels with different arithmetic types.
   MUL uses signed widening 32 x 32 -> 64. See README.md for operand bounds. */
#define JOIN_INNER(a,b) a##b
#define JOIN(a,b) JOIN_INNER(a,b)
#define RESIDUAL JOIN(NAME,_residual)
#define READ(a) LOAD(&input.a[lane])
#define WRITE(f,x) STORE(&actual.value[f][lane], x)

/* Translate by an even integer to make the shift nonnegative. A half-step
   rounds up exactly when the lower grid point is odd. */
static ATTR inline VEC RESIDUAL(VEC x)
{
    VEC z = ADD(x, SET(16 * S));
    VEC odd = AND(SHR(z, SHIFT), SET(1));
    VEC rounded = AND(ADD(ADD(z, SET(S / 2 - 1)), odd), SET(31 * S));
    return SUB(z, rounded);
}

static ATTR void NAME(int start, int end, int q, int block)
{
    for (int lane = start; lane < end; lane += WIDTH) {
        VEC step[D], eager[D], lazy[D], pending[D], error[D];
        VEC zero = SET(0), sum = zero, quad = zero, boundary = zero;
        VEC delta = RESIDUAL(READ(w[q]));
        for (int i = 0; i < D; ++i) {
            step[i] = MUL(SUB(zero, delta), READ(g[i][q]));
            WRITE(STEP + i, step[i]);
            eager[i] = lazy[i] = READ(w[i]);
        }
        /* The step denominator is S * G_qq. Check stationarity including
           the multiplier at q in that same common denominator. */
        for (int i = 0; i < D; ++i) {
            VEC residual = i == q ? MUL(SET(C), delta) : zero;
            for (int j = 0; j < D; ++j)
                residual = ADD(residual, MUL(READ(h[i][j]), step[j]));
            WRITE(KKT + i, residual);
        }
        WRITE(MARGIN, SUB(MUL(READ(h[q][q]), READ(g[q][q])), SET(C)));

        for (int b = 0; b < D; b += block) {
            int stop = b + block;
            for (int k = b; k < stop; ++k) {
                VEC d = RESIDUAL(eager[k]);
                pending[k] = RESIDUAL(lazy[k]);
                WRITE(DELTA + k, d);
                WRITE(LAZY_DELTA + k, pending[k]);
                sum = ADD(sum, MUL(MUL(d, d), READ(s[k])));
                for (int j = k; j < D; ++j)
                    eager[j] = SUB(eager[j], MUL(d, READ(u[k][j])));
                for (int j = k; j < stop; ++j)
                    lazy[j] = SUB(lazy[j], MUL(pending[k], READ(u[k][j])));
            }
            /* One rank-block matrix product for the untouched columns. */
            for (int j = stop; j < D; ++j) {
                VEC product = zero;
                for (int k = b; k < stop; ++k)
                    product = ADD(product, MUL(pending[k], READ(u[k][j])));
                lazy[j] = SUB(lazy[j], product);
            }
            for (int j = b; j < D; ++j)
                boundary = OR(boundary, XOR(eager[j], lazy[j]));
        }
        for (int i = 0; i < D; ++i) {
            WRITE(EAGER + i, eager[i]);
            WRITE(LAZY + i, lazy[i]);
            error[i] = SUB(READ(w[i]), eager[i]);
        }
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                quad = ADD(quad, MUL(MUL(error[i], error[j]), READ(h[i][j])));
        WRITE(QUAD, quad);
        WRITE(SUM, sum);
        WRITE(BOUNDARY, boundary);
    }
}

#undef READ
#undef WRITE
#undef RESIDUAL
#undef JOIN
#undef JOIN_INNER
#undef NAME
#undef WIDTH
#undef ATTR
#undef VEC
#undef LOAD
#undef STORE
#undef SET
#undef ADD
#undef SUB
#undef MUL
#undef SHR
#undef AND
#undef OR
#undef XOR
