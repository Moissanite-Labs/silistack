#include "engine.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* Independent of the recurrence. Enumerate every partition in increasing
   cut mask order, which prefers the earliest final predecessor recursively. */
int enumerate_cuts(const uint32_t *data, size_t count, size_t stride)
{
    static const char *const extra[] = {"bc", "ab", "cd", "aa", "aaaa", "abab"};
    uint64_t total = 0, valid = 0;
    for (size_t row = 0; row < count; ++row) {
        const uint32_t *p = data + row;
        unsigned n = p[0];
        unsigned char raw[8];
        uint32_t edge[8][9] = {{0}};
        for (unsigned i = 0; i < n; ++i) {
            raw[i] = (unsigned char)(p[(1 + i / 4) * stride] >> (8 * (i % 4)));
            edge[i][i + 1] = p[3 * stride];
        }
        for (unsigned j = 0; j < 6; ++j) {
            unsigned len = (unsigned)strlen(extra[j]);
            for (unsigned i = 0; i + len <= n; ++i)
                if (memcmp(raw + i, extra[j], len) == 0)
                    edge[i][i + len] = p[(4 + j) * stride];
        }
        unsigned limit = n ? 1u << (n - 1) : 1u;
        uint32_t best = UINT32_MAX, ways = 0, winner = 0;
        total += limit;
        for (unsigned mask = 0; mask < limit; ++mask) {
            unsigned start = 0;
            uint32_t cost = 0;
            for (unsigned end = 1; end <= n; ++end) {
                if (end < n && !(mask & (1u << (end - 1))))
                    continue;
                if (!edge[start][end])
                    break;
                cost += edge[start][end];
                start = end;
            }
            if (start != n)
                continue;
            ++valid;
            if (cost < best) {
                best = cost;
                ways = 0;
                winner = n ? mask | limit : 0;
            }
            ways += cost == best;
        }
        if (best != (n ? p[(13 + n) * stride] : 0) ||
            ways != p[26 * stride] || winner != ((p[12 * stride] >> 8) & 255u))
            return 0;
    }
    printf("Enumerated %" PRIu64 " masks, %" PRIu64 " valid paths\n", total, valid);
    return 1;
}
