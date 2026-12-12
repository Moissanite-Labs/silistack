#include "attention.h"

/* Independent two-pass oracle. First materialize Q K^T on the mask.
   Accumulate relative to the minimum, then scale the entire row once. */
bool dense(const struct problem *p, struct scores *s, struct result *out)
{
    out->pairs = 0;
    out->skipped = 0;
    for (int i = 0; i < p->n; ++i) {
        for (int j = 0; j < p->n; ++j) {
            if (p->causal && j > i) {
                s->a[i][j] = INT64_MIN;
                continue;
            }
            int64_t score = 0;
            for (int h = 0; h < p->d; ++h)
                score += p->q[i][h] * p->k[j][h];
            s->a[i][j] = score;
            ++out->pairs;
        }
        if (p->causal && ((i + 1) % p->br == 0 || i + 1 == p->n))
            out->skipped += (p->n - 1) / p->bc - i / p->bc;
    }

    for (int i = 0; i < p->n; ++i) {
        struct state *r = &out->row[i];
        int64_t lo = INT64_MAX;
        r->m = INT64_MIN;
        const int count = p->causal ? i + 1 : p->n;
        for (int j = 0; j < count; ++j) {
            const int64_t x = s->a[i][j];
            if (x < lo) lo = x;
            if (x > r->m) r->m = x;
        }
        if (r->m - lo > SCALE) return false;
        const int64_t unit = INT64_C(1) << (SCALE - (r->m - lo));
        int64_t mass[MAX_N];
        r->z = 0;
        for (int j = 0; j < count; ++j) {
            mass[j] = INT64_C(1) << (s->a[i][j] - lo);
            r->z += mass[j];
        }
        r->z *= unit;
        for (int h = 0; h < p->dv; ++h) {
            int64_t sum = 0;
            for (int j = 0; j < count; ++j)
                sum += p->v[j][h] * mass[j];
            r->u[h] = sum * unit;
        }
    }
    return true;
}
