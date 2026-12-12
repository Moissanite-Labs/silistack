#include "engine.h"

#include <float.h>

#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || FLT_EVAL_METHOD != 0
#error "The rounding witness requires binary32 with no excess precision."
#endif

/* Array order is also merge priority. BYTE covers all 256 singletons. */
enum token { BYTE, BC, AB, CD, AA, AAAA, ABAB, TYPES };
static const unsigned width[TYPES] = {1, 2, 2, 2, 2, 4, 4};

static enum token pair(uint32_t window)
{
    switch (window & 0xffffu) {
    case 'b' * 256 + 'c': return BC;
    case 'a' * 256 + 'b': return AB;
    case 'c' * 256 + 'd': return CD;
    case 'a' * 256 + 'a': return AA;
    default: return BYTE;
    }
}

struct optimum {
    uint32_t cost;
    uint32_t ways;
    float rounded;
};

/* Consider edges shortest first. On equality keep both multiplicities but
   replace the parent, so the winning predecessor is the earliest one. */
static void extend(struct optimum *best, const struct optimum *prefix,
                   uint32_t cost, enum token edge,
                   enum token *parent, enum token *rounded_parent)
{
    uint32_t candidate = prefix->cost + cost;
    if (candidate <= best->cost) {
        best->ways = prefix->ways + (candidate == best->cost ? best->ways : 0u);
        best->cost = candidate;
        *parent = edge;
    }
    /* Scaling by a power of two commutes with both roundings in this range. */
    float rounded = prefix->rounded + (float)cost;
    if (rounded <= best->rounded) {
        best->rounded = rounded;
        *rounded_parent = edge;
    }
}

/* Each set bit denotes the boundary after that byte. A later rule can
   only combine earlier tokens, so each rank needs just one pass. */
static uint32_t greedy(unsigned n, const uint32_t cost[TYPES],
                       uint32_t removed[TYPES], uint32_t *total)
{
    uint32_t ends = (1u << n) - 1u;
    unsigned count = n;
    *total = n * cost[BYTE];
    for (unsigned r = BC; r <= ABAB; ++r) {
        unsigned child = BYTE;
        uint32_t available;
        if (r <= AA) {
            /* A singleton has an intact boundary on either side. */
            uint32_t singles = ends & ((ends << 1) | 1u);
            available = removed[r] & singles & (singles >> 1);
        } else {
            child = r == AAAA ? AA : AB;
            uint32_t pairs = removed[child];
            available = (pairs << 1) & (pairs >> 1);
        }
        removed[r] = 0;
        while (available) {
            uint32_t left = available & (0u - available);
            removed[r] |= left;
            ends &= ~left;
            --count;
            *total -= 2u * cost[child];
            *total += cost[r];
            /* Exclude a match reusing the right child. */
            available &= ~(left | (left << width[child]));
        }
    }
    return ends | (count << 24);
}

void scalar(const uint32_t *in, uint32_t *out, size_t count, size_t stride)
{
    for (size_t row = 0; row < count; ++row) {
        const uint32_t *src = in + row;
        uint32_t *dst = out + row;
        unsigned n = src[0];
        uint64_t text = src[stride] | ((uint64_t)src[2 * stride] << 32);
        uint32_t cost[TYPES], removed[TYPES] = {0};
        for (unsigned t = 0; t < TYPES; ++t)
            cost[t] = src[(3 + t) * stride];

        struct optimum dp[9];
        enum token exact[9], rounded[9];
        dp[0] = (struct optimum){0, 1, 0.0f};
        uint32_t window = 0, parents = 0, rounded_parents = 0;
        for (unsigned i = 1; i <= n; ++i) {
            window = (window << 8) | (uint32_t)(text & 255u);
            text >>= 8;
            struct optimum best = {dp[i - 1].cost + cost[BYTE], dp[i - 1].ways,
                                   dp[i - 1].rounded + (float)cost[BYTE]};
            enum token p = BYTE, q = BYTE;
            enum token t = pair(window);
            if (i >= 2 && t != BYTE) {
                removed[t] |= 1u << (i - 2);
                extend(&best, &dp[i - 2], cost[t], t, &p, &q);
                if (i >= 4 && (t == AA || t == AB) &&
                    (window >> 16) == (window & 0xffffu)) {
                    enum token quad = t == AA ? AAAA : ABAB;
                    extend(&best, &dp[i - 4], cost[quad], quad, &p, &q);
                }
            }
            dp[i] = best;
            exact[i] = p;
            rounded[i] = q;
            parents |= width[p] << (3 * (i - 1));
            rounded_parents |= width[q] << (3 * (i - 1));
            dst[(4 + i - 1) * stride] = best.cost;
        }
        for (unsigned i = n; i < 8; ++i)
            dst[(4 + i) * stride] = 0;

        uint32_t greedy_cost;
        uint32_t paths = greedy(n, cost, removed, &greedy_cost);
        for (unsigned i = n; i; i -= width[exact[i]]) {
            paths |= 1u << (8 + i - 1);
            paths += 1u << 28;
        }
        uint32_t actual = 0;
        for (unsigned i = n; i; i -= width[rounded[i]]) {
            paths |= 1u << (16 + i - 1);
            actual += cost[rounded[i]];
        }

        dst[0] = removed[BC] | (removed[AB] << 8) |
                 (removed[CD] << 16) | (removed[AA] << 24);
        dst[stride] = removed[AAAA] | (removed[ABAB] << 8);
        dst[2 * stride] = paths;
        dst[3 * stride] = parents;
        dst[12 * stride] = (uint32_t)dp[n].rounded;
        dst[13 * stride] = rounded_parents;
        dst[14 * stride] = greedy_cost;
        dst[15 * stride] = actual;
        dst[16 * stride] = dp[n].ways;
    }
}
