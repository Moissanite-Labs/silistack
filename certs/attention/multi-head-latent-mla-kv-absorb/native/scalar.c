#include "engine.h"

static Rotation rotate(Rotation r, int64_t x, int64_t y)
{
    return (Rotation){r.c * x - r.s * y, r.s * x + r.c * y};
}

void scalar(const Batch *x, Results *result)
{
    Row *out = result->field;
    for (int h = 0; h < HEADS; ++h) {
        const Head *p = &x->head[h];
        int64_t query[LATENT] = {0};
        for (int i = 0; i < WIDTH; ++i)
            for (int j = 0; j < LATENT; ++j)
                query[j] += p->q[i] * p->w[i][j];

        Rotation q = rotate(x->query, p->qr[0], p->qr[1]);
        Rotation moved = rotate(x->moved_query, p->qr[0], p->qr[1]);
        for (int t = 0; t < TOKENS; ++t) {
            int lane = h * TOKENS + t;
            int64_t full = 0, absorbed = 0;
            for (int i = 0; i < WIDTH; ++i) {
                int64_t key = 0;
                for (int j = 0; j < LATENT; ++j)
                    key += p->w[i][j] * x->latent[j][t];
                full += p->q[i] * key;
            }
            for (int j = 0; j < LATENT; ++j)
                absorbed += query[j] * x->latent[j][t];
            out[MATERIAL][lane] = full;
            out[ABSORBED][lane] = absorbed;

            int64_t u = x->kr[0][t], v = x->kr[1][t];
            Rotation r = {x->key.c[t], x->key.s[t]};
            Rotation k = rotate(r, u, v);
            Rotation ks = rotate((Rotation){x->moved_key.c[t], x->moved_key.s[t]}, u, v);
            Rotation kd = rotate((Rotation){x->delta.c[t], x->delta.s[t]}, u, v);
            out[DIRECT][lane] = full * DEN * DEN + q.c * k.c + q.s * k.s;
            out[SHIFTED][lane] = absorbed * DEN * DEN + moved.c * ks.c + moved.s * ks.s;
            out[RELATIVE][lane] = absorbed * DEN * DEN
                + DEN * (p->qr[0] * kd.c + p->qr[1] * kd.s);
            out[COSINE][lane] = x->query.c * r.c + x->query.s * r.s;
            out[SINE][lane] = x->query.c * r.s - x->query.s * r.c;
        }
    }

    for (int i = 0; i < ROWS; ++i) {
        int64_t a = x->a[i], b = x->b[i], c = x->c[i], d = x->d[i];
        int64_t co = x->cosine[i], s = x->sine[i];
        int64_t e00 = (co * a - s * c) - (a * co + b * s);
        int64_t e01 = (co * b - s * d) - (b * co - a * s);
        int64_t e10 = (s * a + co * c) - (c * co + d * s);
        int64_t e11 = (s * b + co * d) - (d * co - c * s);
        out[NORM][i] = e00 * e00 + e01 * e01 + e10 * e10 + e11 * e11;
        out[DEFECT][i] = 2 * s * s * ((a - d) * (a - d) + (b + c) * (b + c));

        int64_t mla = (x->dc[i] + x->dr[i]) * x->bytes[i];
        int64_t mha = 2 * x->heads[i] * x->width[i] * x->bytes[i] * SCALE;
        int64_t gqa = 2 * x->groups[i] * x->width[i] * x->bytes[i] * SCALE;
        out[MHA_LOW][i] = mha - x->mha_floor[i] * mla;
        out[MHA_HIGH][i] = (x->mha_floor[i] + 1) * mla - mha;
        out[GQA_LOW][i] = gqa - x->gqa_floor[i] * mla;
        out[GQA_HIGH][i] = (x->gqa_floor[i] + 1) * mla - gqa;
    }
}
