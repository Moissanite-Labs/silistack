#include "engine.h"

#include <stdio.h>
#include <stdlib.h>

static void require(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "invalid reference: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static uint32_t state = UINT32_C(0xa37cd015);

static uint32_t draw(void)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int64_t small(void)
{
    return (int)(draw() % 63) - 31;
}

/* Numerators of ((3 + 4i) / 5)^t on the common denominator 5^5. */
static Rotation power(int t)
{
    int sign = t < 0 ? -1 : 1;
    Rotation r = {DEN, 0};
    for (int i = 0; i < sign * t; ++i) {
        int64_t c = 3 * r.c - 4 * sign * r.s;
        int64_t s = 3 * r.s + 4 * sign * r.c;
        require(c % 5 == 0 && s % 5 == 0, "inexact rotation");
        r = (Rotation){c / 5, s / 5};
    }
    require(r.c * r.c + r.s * r.s == DEN * DEN, "rotation norm");
    return r;
}

static void set_series(Series *series, int t, Rotation r)
{
    series->c[t] = r.c;
    series->s[t] = r.s;
}

/* Bounds for the packed kernels. Inputs to each widening multiply fit
   signed 32 bits. Content <= 24*31^3, rotated components <= 2*3125*31,
   relative dot before final scaling <= 4*3125*31^2. The combined
   numerator fits 44 signed bits. No multiplication narrows a final score. */
void generate(Batch *x, int position)
{
    x->query = power(position);
    x->moved_query = power(position + 1);
    for (int t = 0; t < TOKENS; ++t) {
        int k = t % POSITIONS;
        set_series(&x->key, t, power(k));
        set_series(&x->moved_key, t, power(k + 1));
        set_series(&x->delta, t, power(k - position));
        for (int i = 0; i < 2; ++i)
            x->kr[i][t] = t == 0 ? 31 : small();
        for (int j = 0; j < LATENT; ++j)
            x->latent[j][t] = t == 0 ? 31 : small();
    }
    for (int h = 0; h < HEADS; ++h) {
        Head *p = &x->head[h];
        for (int i = 0; i < 2; ++i)
            p->qr[i] = h == 0 ? 31 : small();
        for (int i = 0; i < WIDTH; ++i) {
            p->q[i] = h == 0 ? 31 : small();
            for (int j = 0; j < LATENT; ++j)
                p->w[i][j] = h == 0 ? 31 : small();
        }
    }

    /* |commutator entry| <= 63*8190. The sum of two squared
       differences is <= 2*8190^2, and the final norm is below 2^40. */
    static const int triples[][3] = {
        {3, 4, 5}, {5, -12, 13}, {-8, 15, 17}, {16, -63, 65}
    };
    for (int i = 0; i < ROWS; ++i) {
        const int *r = triples[i % 4];
        require(r[0] * r[0] + r[1] * r[1] == r[2] * r[2] && r[1] != 0, "triple");
        x->cosine[i] = r[0];
        x->sine[i] = r[1];
        x->a[i] = (int)(draw() % 8191) - 4095;
        x->b[i] = (int)(draw() % 8191) - 4095;
        x->c[i] = i % 8 == 0 ? -x->b[i] : (int)(draw() % 8191) - 4095;
        x->d[i] = i % 8 == 0 ? x->a[i] : (int)(draw() % 8191) - 4095;

        /* heads,width <= 256, dc+dr in [80,1152], bytes <= 4.
           floor + 1 <= 2^33/80 + 1. Scaled bytes <= 2^35. */
        uint32_t exponent = 3 + draw() % 6;
        x->heads[i] = i == 0 ? 128 : 1 << exponent;
        x->groups[i] = i == 0 ? 8 : 1 << (draw() % (exponent + 1));
        x->width[i] = i == 0 ? 128 : 32 << (draw() % 4);
        x->dc[i] = i == 0 ? 512 : 64 << (draw() % 5);
        x->dr[i] = i == 0 ? 64 : 16 << (draw() % 4);
        x->bytes[i] = 1 << (draw() % 3);
        int64_t den = x->dc[i] + x->dr[i];
        x->mha_floor[i] = 2 * x->heads[i] * x->width[i] * SCALE / den;
        x->gqa_floor[i] = 2 * x->groups[i] * x->width[i] * SCALE / den;
    }
    /* One maximal noncommuting block. Its norm exceeds 32 bits. */
    x->a[3] = x->b[3] = x->c[3] = 4095;
    x->d[3] = -4095;
}

/* Reference by expanded trilinear contraction, tabulated relative
   rotations, half-norm, and Euclidean division on byte counts. */
void reference(const Batch *x, int position, Results *expected)
{
    static const Rotation powers[POSITIONS] = {
        {3125, 0}, {1875, 2500}, {-875, 3000}, {-2925, 1100}, {-2635, -1680}
    };
    Row *out = expected->field;
    for (int n = 0; n < ROWS; ++n) {
        const Head *head = &x->head[n / TOKENS];
        int t = n % TOKENS;
        int64_t content = 0;
        for (int j = 0; j < LATENT; ++j)
            for (int i = 0; i < WIDTH; ++i)
                content += (head->q[i] * x->latent[j][t]) * head->w[i][j];

        int delta = t % POSITIONS - position;
        Rotation r = powers[abs(delta)];
        if (delta < 0)
            r.s = -r.s;
        int64_t u = head->qr[0], v = head->qr[1], a = x->kr[0][t], b = x->kr[1][t];
        int64_t dot = u * a + v * b, cross = v * a - u * b;
        int64_t total = DEN * (content * DEN + r.c * dot + r.s * cross);
        out[MATERIAL][n] = out[ABSORBED][n] = content;
        out[DIRECT][n] = out[SHIFTED][n] = out[RELATIVE][n] = total;
        out[COSINE][n] = DEN * r.c;
        out[SINE][n] = DEN * r.s;

        int64_t p = x->sine[n] * (x->a[n] - x->d[n]);
        int64_t q = x->sine[n] * (x->b[n] + x->c[n]);
        int64_t norm = 2 * (p * p + q * q);
        int conformal = x->a[n] == x->d[n] && x->b[n] == -x->c[n];
        require((norm == 0) == conformal, "commutation criterion");
        out[NORM][n] = out[DEFECT][n] = norm;

        int64_t divisor = (x->dc[n] + x->dr[n]) * x->bytes[n];
        int64_t unit = x->width[n] * x->bytes[n] * SCALE;
        int64_t m = unit * (x->heads[n] + x->heads[n]);
        int64_t g = unit * (x->groups[n] + x->groups[n]);
        require(m / divisor == x->mha_floor[n] && g / divisor == x->gqa_floor[n],
                "incorrect quotient");
        out[MHA_LOW][n] = m % divisor;
        out[MHA_HIGH][n] = divisor - m % divisor;
        out[GQA_LOW][n] = g % divisor;
        out[GQA_HIGH][n] = divisor - g % divisor;
    }
    require(out[NORM][3] > INT32_MAX && out[DIRECT][0] > INT32_MAX, "wide lanes");
}
