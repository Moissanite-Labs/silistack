/* The last vector overlaps earlier lanes. All batches have fixed extents
   greater than LANES. This keeps every access in bounds, even at the tail. */
KERNEL(const Batch *x, Results *result)
{
    Row *out = result->field;
    const V den = SPLAT(DEN), den2 = SPLAT(DEN * DEN);
    const V cq = SPLAT(x->query.c), sq = SPLAT(x->query.s);
    const V cs = SPLAT(x->moved_query.c), ss = SPLAT(x->moved_query.s);
    for (int h = 0; h < HEADS; ++h) {
        const Head *p = &x->head[h];
        V projection[LATENT] = {0};
        for (int j = 0; j < LATENT; ++j)
            for (int i = 0; i < WIDTH; ++i)
                projection[j] += MUL(SPLAT(p->w[i][j]), SPLAT(p->q[i]));

        V u = SPLAT(p->qr[0]), v = SPLAT(p->qr[1]);
        V q0 = MUL(cq, u) - MUL(sq, v), q1 = MUL(cq, v) + MUL(sq, u);
        V s0 = MUL(cs, u) - MUL(ss, v), s1 = MUL(cs, v) + MUL(ss, u);
        for (int start = 0; start < TOKENS; start += LANES) {
            int t = start + LANES > TOKENS ? TOKENS - LANES : start;
            int lane = h * TOKENS + t;
            V latent[LATENT], absorbed = SPLAT(0), full = SPLAT(0);
            for (int j = 0; j < LATENT; ++j) {
                latent[j] = GET(&x->latent[j][t]);
                absorbed += MUL(projection[j], latent[j]);
            }
            for (int i = 0; i < WIDTH; ++i) {
                V key = SPLAT(0);
                for (int j = 0; j < LATENT; ++j)
                    key += MUL(SPLAT(p->w[i][j]), latent[j]);
                full += MUL(SPLAT(p->q[i]), key);
            }
            PUT(&out[MATERIAL][lane], full);
            PUT(&out[ABSORBED][lane], absorbed);

            V k0 = GET(&x->kr[0][t]), k1 = GET(&x->kr[1][t]);
            V c = GET(&x->key.c[t]), s = GET(&x->key.s[t]);
            V direct = MUL(q0, MUL(c, k0) - MUL(s, k1))
                     + MUL(q1, MUL(c, k1) + MUL(s, k0));
            PUT(&out[DIRECT][lane], MUL(full, den2) + direct);
            PUT(&out[COSINE][lane], MUL(cq, c) + MUL(sq, s));
            PUT(&out[SINE][lane], MUL(cq, s) - MUL(sq, c));

            c = GET(&x->moved_key.c[t]);
            s = GET(&x->moved_key.s[t]);
            V shifted = MUL(s0, MUL(c, k0) - MUL(s, k1))
                      + MUL(s1, MUL(c, k1) + MUL(s, k0));
            PUT(&out[SHIFTED][lane], MUL(absorbed, den2) + shifted);

            c = GET(&x->delta.c[t]);
            s = GET(&x->delta.s[t]);
            V relative = MUL(u, MUL(c, k0) - MUL(s, k1))
                       + MUL(v, MUL(c, k1) + MUL(s, k0));
            PUT(&out[RELATIVE][lane], MUL(absorbed, den2) + MUL(relative, den));
        }
    }

    for (int start = 0; start < ROWS; start += LANES) {
        int i = start + LANES > ROWS ? ROWS - LANES : start;
        V a = GET(&x->a[i]), b = GET(&x->b[i]), c = GET(&x->c[i]), d = GET(&x->d[i]);
        V co = GET(&x->cosine[i]), s = GET(&x->sine[i]);
        V e00 = (MUL(co, a) - MUL(s, c)) - (MUL(co, a) + MUL(s, b));
        V e01 = (MUL(co, b) - MUL(s, d)) - (MUL(co, b) - MUL(s, a));
        V e10 = (MUL(co, c) + MUL(s, a)) - (MUL(co, c) + MUL(s, d));
        V e11 = (MUL(co, d) + MUL(s, b)) - (MUL(co, d) - MUL(s, c));
        V norm = MUL(e00, e00) + MUL(e01, e01) + MUL(e10, e10) + MUL(e11, e11);
        V diff = MUL(a - d, a - d) + MUL(b + c, b + c);
        PUT(&out[NORM][i], norm);
        PUT(&out[DEFECT][i], MUL(MUL(s + s, s), diff));

        V bytes = GET(&x->bytes[i]);
        V mla = MUL(GET(&x->dc[i]) + GET(&x->dr[i]), bytes);
        V unit = MUL(SPLAT(2 * SCALE), MUL(GET(&x->width[i]), bytes));
        V mha = MUL(unit, GET(&x->heads[i])), gqa = MUL(unit, GET(&x->groups[i]));
        V m = GET(&x->mha_floor[i]), g = GET(&x->gqa_floor[i]);
        PUT(&out[MHA_LOW][i], mha - MUL(m, mla));
        PUT(&out[MHA_HIGH][i], MUL(m + SPLAT(1), mla) - mha);
        PUT(&out[GQA_LOW][i], gqa - MUL(g, mla));
        PUT(&out[GQA_HIGH][i], MUL(g + SPLAT(1), mla) - gqa);
    }
}
