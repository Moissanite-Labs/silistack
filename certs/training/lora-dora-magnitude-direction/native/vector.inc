/* Instantiate once per vector width. MUL sign-extends the low 32 bits
   of each 64-bit lane and produces the full 64-bit product. Input bounds
   are checked before dispatch. No 64-bit multiply extension is needed. */
static void KERNEL(const Batch *x, Results *y, size_t n)
{
    const size_t lanes = sizeof(VECTOR) / sizeof(int64_t);
    size_t j = 0;
    for (; j + lanes <= n; j += lanes) {
        const VECTOR c0 = LOAD(x->c0 + j), c = LOAD(x->c + j), m = LOAD(x->m + j);
        const VECTOR c2 = MUL(c, c), a0 = LOAD(x->a[0] + j), a1 = LOAD(x->a[1] + j);
        const VECTOR plus = ADD(a0, a1), minus = SUB(a0, a1), z = ZERO();
        const VECTOR ba[DIM] = {plus, minus, SUB(z, plus), SUB(z, minus)};
        VECTOR w2 = z, v2 = z, g2 = z, radial = z, cross = z;
        VECTOR diff2 = z, scaled2 = z, v[DIM], g[DIM];

        for (size_t i = 0; i < DIM; ++i) {
            const VECTOR w = LOAD(x->w[i] + j);
            v[i] = LOAD(x->v[i] + j);
            g[i] = LOAD(x->g[i] + j);
            const VECTOR diff = SUB(v[i], w);
            const VECTOR scaled = SUB(MUL(m, v[i]), MUL(c, w));
            STORE(y->value[UPDATE + i] + j, SUB(ba[i], diff));
            diff2 = ADD(diff2, MUL(diff, diff));
            scaled2 = ADD(scaled2, MUL(scaled, scaled));
            w2 = ADD(w2, MUL(w, w));
            v2 = ADD(v2, MUL(v[i], v[i]));
            g2 = ADD(g2, MUL(g[i], g[i]));
            radial = ADD(radial, MUL(v[i], g[i]));
            cross = ADD(cross, MUL(v[i], w));
        }

        VECTOR orth = z, q2 = z;
        for (size_t i = 0; i < DIM; ++i) {
            const VECTOR q = SUB(MUL(c2, g[i]), MUL(radial, v[i]));
            STORE(y->value[TANGENT + i] + j, q);
            orth = ADD(orth, MUL(q, v[i]));
            q2 = ADD(q2, MUL(q, q));
        }
        STORE(y->value[NORM0] + j, SUB(w2, MUL(c0, c0)));
        STORE(y->value[NORM] + j, SUB(v2, c2));
        STORE(y->value[RADIAL] + j, radial);
        STORE(y->value[ORTHOGONAL] + j, orth);
        const VECTOR radial2 = MUL(radial, radial);
        const VECTOR tangent2 = SUB(MUL(c2, g2), radial2);
        STORE(y->value[ENERGY] + j, SUB(MUL(c2, tangent2), q2));

        const VECTOR gap = SUB(MUL(c0, c), cross);
        const VECTOR twice = ADD(gap, gap), dm = SUB(c, c0), ds = SUB(m, c0);
        STORE(y->value[DIST_LORA] + j, diff2);
        STORE(y->value[DIST_DORA] + j, scaled2);
        STORE(y->value[LORA] + j, SUB(diff2, ADD(MUL(dm, dm), twice)));
        const VECTOR rhs = ADD(MUL(c2, MUL(ds, ds)), MUL(MUL(m, c), twice));
        STORE(y->value[DORA] + j, SUB(scaled2, rhs));
    }
    scalar_range(x, y, j, n);
}
