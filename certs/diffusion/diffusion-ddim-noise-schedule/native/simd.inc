// SPDX-License-Identifier: Apache-2.0
/* Instantiated twice. Each lane holds one signed 64-bit numerator. */
KERNEL(const Input *in, Output *out, size_t first, size_t end)
{
    size_t i = first;
    for (; i + WIDTH <= end; i += WIDTH) {
        const V a = LOAD(in->a+i), b = LOAD(in->b+i);
        const V p = LOAD(in->p+i), q = LOAD(in->q+i);
        const V x = LOAD(in->x+i), e = LOAD(in->e+i);
        const V s = LOAD(in->xs+i), t = LOAD(in->xt+i);
        const V be = MUL(b, e), qe = MUL(q, e);
        const V vs = SUB(MUL(a, e), MUL(b, x));
        const V vt = SUB(MUL(p, e), MUL(q, x));
        STORE(out->col[XS]+i, ADD(MUL(a, x), be));
        STORE(out->col[VS]+i, vs);
        STORE(out->col[XT]+i, ADD(MUL(p, x), qe));
        STORE(out->col[VT]+i, vt);

        const V sx = SUB(MUL(a, s), MUL(b, vs));
        const V se = ADD(MUL(b, s), MUL(a, vs));
        const V tx = SUB(MUL(p, t), MUL(q, vt));
        const V te = ADD(MUL(q, t), MUL(p, vt));
        STORE(out->col[X_FROM_S]+i, sx);
        STORE(out->col[E_FROM_S]+i, se);
        STORE(out->col[X_FROM_T]+i, tx);
        STORE(out->col[E_FROM_T]+i, te);
        STORE(out->col[V_FORWARD]+i, ADD(MUL(p, sx), MUL(q, se)));
        STORE(out->col[V_REVERSE]+i, ADD(MUL(a, tx), MUL(b, te)));

        const V shift = SUB(t, qe);
        const V rev = ADD(MUL(a, shift), MUL(p, be));
        STORE(out->col[EPS_FORWARD]+i, ADD(MUL(p, SUB(s, be)), MUL(a, qe)));
        STORE(out->col[EPS_REVERSE]+i, MARK_ZERO(p, rev));
        const V pb = MUL(p, b), aq = MUL(a, q);
        const V lhs = ADD(MUL(pb, pb), LOAD(in->beta+i));
        const V leak = MUL(shift, shift);
        STORE(out->col[CLOSURE]+i, SUB(lhs, MUL(aq, aq)));
        STORE(out->col[LEAK]+i, leak);
        STORE(out->col[GAP]+i, SUB(leak, LOAD(in->claim+i)));
    }
    scalar(in, out, i, end);
}
#undef KERNEL
#undef V
#undef WIDTH
#undef LOAD
#undef STORE
#undef ADD
#undef SUB
#undef MUL
#undef MARK_ZERO
