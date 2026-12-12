#include "tickets.h"

size_t sc_emit(const uint32_t *p, const uint32_t *qc, const uint32_t *cdf,
               size_t n, uint64_t rank)
{
    if (!n || !p || !qc || !cdf)
        return n;
    uint64_t d = qc[n - 1], r = cdf[n - 1];
    uint64_t h = r ? r : 1;
    if (rank >= d * h)
        return n;
    uint64_t ticket = rank / h;
    size_t j = sc_draw(qc, n, (uint32_t)ticket);
    if (j == n)
        return n;
    uint64_t start = j ? qc[j - 1] : 0;
    if (ticket - start < p[j])
        return j;
    return sc_draw(cdf, n, (uint32_t)(rank % h));
}

uint64_t sc_cell(const uint32_t *p, const uint32_t *q, uint32_t rejection,
                 size_t i, size_t j)
{
    uint64_t h = rejection ? rejection : 1;
    uint64_t diag = p[i] < q[i] ? p[i] : q[i];
    uint64_t deficit = p[i] - diag;
    uint64_t excess = q[j] > p[j] ? q[j] - p[j] : 0;
    return i == j ? diag * h : deficit * excess;
}
