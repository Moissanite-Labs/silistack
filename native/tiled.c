#include "attention.h"

#include <string.h>

static int min_int(int a, int b)
{
    return a < b ? a : b;
}

static void append(const struct engine *e, const struct problem *p,
                   struct state *r, const int64_t *s, int start, int count)
{
    struct state block;
    int64_t maximum = s[0];
    for (int t = 1; t < count; ++t)
        if (s[t] > maximum) maximum = s[t];

    /* First block can be written directly into the running state. */
    struct state *dst = r->z == 0 ? r : &block;
    dst->m = maximum;
    dst->z = 0;
    memset(dst->u, 0, (size_t)p->dv * sizeof(*dst->u));
    for (int t = 0; t < count; ++t) {
        const int power = (int)(SCALE + s[t] - dst->m);
        dst->z += INT64_C(1) << power;
        e->accumulate(dst->u, p->v[start + t], p->dv, power);
    }
    if (dst == r) return;

    const int64_t m = r->m > block.m ? r->m : block.m;
    const int a = (int)(m - r->m), b = (int)(m - block.m);
    r->z = (r->z >> a) + (block.z >> b);
    e->merge(r->u, block.u, p->dv, a, b);
    r->m = m;
}

void tiled(const struct engine *e, const struct problem *p,
           const struct scores *cache, struct scores *trace,
           struct result *out, bool scores_only)
{
    int64_t scratch[MAX_N];
    out->pairs = 0;
    out->skipped = 0;
    for (int ib = 0; ib < p->n; ib += p->br) {
        const int ie = min_int(ib + p->br, p->n);
        for (int i = ib; i < ie; ++i)
            out->row[i].z = 0;
        for (int jb = 0; jb < p->n; jb += p->bc) {
            if (p->causal && jb >= ie) {
                ++out->skipped;
                continue;
            }
            const int je = min_int(jb + p->bc, p->n);
            for (int i = ib; i < ie; ++i) {
                const int end = p->causal ? min_int(je, i + 1) : je;
                if (end <= jb) continue;
                out->pairs += end - jb;
                const int64_t *s = scratch;
                if (cache) {
                    s = &cache->a[i][jb];
                } else {
                    for (int j = jb; j < end; ++j)
                        scratch[j - jb] = e->dot(p->q[i], p->k[j], p->d);
                }
                if (trace)
                    memcpy(&trace->a[i][jb], s, (size_t)(end - jb) * sizeof(*s));
                if (!scores_only)
                    append(e, p, &out->row[i], s, jb, end - jb);
            }
        }
    }
}
