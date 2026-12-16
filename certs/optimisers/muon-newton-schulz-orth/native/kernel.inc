/* Instantiate the same left-Gram formulas at three lane widths.
 * Each lane is a different 2-by-3 matrix. MUL multiplies signed low
 * 32-bit words to full 64-bit products. All its operands fit in 32 bits.
 *
 * |G|, |O| <= 5 entrywise, so |A| <= 75, |AG| <= 750 and |AAG| <= 112500.
 * The largest coefficient is 34445 * 625. The steep output is bounded by
 * 34445*625*5 + 47750*25*750 + 20315*112500 < 3.30e9. It is never fed back
 * into MUL. The Gram defect uses products of residuals of magnitude <= 100.
 */
ATTR static void KERNEL(const inputs *x, outputs *y, size_t start, size_t n)
{
    size_t k = start;
    for (; k + LANES <= n; k += LANES) {
        WORD g[2][3], a[2][2];
        WORD aa = K(0), ab = K(0), bb = K(0);
        WORD u = K(-25), v = K(0), w = K(-25), tr = K(0);
        for (size_t j = 0; j < 3; ++j) {
            WORD p = LOAD(&x->field[j][k]);
            WORD q = LOAD(&x->field[j + 3][k]);
            WORD r = LOAD(&x->field[j + 6][k]);
            WORD s = LOAD(&x->field[j + 9][k]);
            g[0][j] = p;
            g[1][j] = q;
            aa = ADD(aa, MUL(p, p));
            ab = ADD(ab, MUL(p, q));
            bb = ADD(bb, MUL(q, q));
            u = ADD(u, MUL(r, r));
            v = ADD(v, MUL(r, s));
            w = ADD(w, MUL(s, s));
            tr = ADD(tr, ADD(MUL(p, r), MUL(q, s)));
        }
        a[0][0] = aa;
        a[0][1] = a[1][0] = ab;
        a[1][1] = bb;
        for (size_t j = 0; j < 4; ++j)
            STORE(&y->field[j][k], a[j / 2][j % 2]);
        STORE(&y->field[FROB][k], ADD(aa, bb));
        STORE(&y->field[TRACE][k], tr);
        WORD cross = MUL(v, v);
        STORE(&y->field[DEFECT][k], ADD(ADD(MUL(u, u), MUL(w, w)), ADD(cross, cross)));

        for (size_t j = 0; j < 3; ++j) {
            WORD ag[2];
            for (size_t i = 0; i < 2; ++i)
                ag[i] = ADD(MUL(a[i][0], g[0][j]), MUL(a[i][1], g[1][j]));
            for (size_t i = 0; i < 2; ++i) {
                size_t t = 3 * i + j;
                WORD aag = ADD(MUL(a[i][0], ag[0]), MUL(a[i][1], ag[1]));
                WORD lin = g[i][j], cub = ag[i];
                WORD p3 = SUB(MUL(K(3 * 25), lin), cub);
                WORD p5 = ADD(SUB(MUL(K(15 * 625), lin), MUL(K(10 * 25), cub)),
                              MUL(K(3), aag));
                WORD steep = ADD(SUB(MUL(K(34445 * 625), lin), MUL(K(47750 * 25), cub)),
                                 MUL(K(20315), aag));
                STORE(&y->field[CUBIC + t][k], p3);
                STORE(&y->field[QUINTIC + t][k], p5);
                STORE(&y->field[STEEP + t][k], steep);
            }
        }
    }
#if LANES > 1
    if (k < n)
        scalar(x, y, k, n);
#endif
}

#undef ATTR
#undef KERNEL
#undef WORD
#undef LANES
#undef K
#undef LOAD
#undef STORE
#undef MUL
#undef ADD
#undef SUB
