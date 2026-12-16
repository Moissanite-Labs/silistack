/* Reconstruct every layer from the original tokens. Only the schedule and
   initial coordinates are inputs. Edges and moments are checked as claims. */
#include <stdint.h>
#include <stdio.h>

enum { MAX_TOKENS = 12, CASES = 256 };

typedef struct {
    uint32_t size, x, y;  /* x and y are sums over the original members. */
} Token;

typedef struct {
    uint32_t src, dst;
    uint64_t num, den;
} Edge;

static int read_word(FILE *stream, uint32_t *word)
{
    unsigned char b[4];
    if (fread(b, 1, sizeof b, stream) != sizeof b)
        return 0;
    *word = (uint32_t)b[0] | (uint32_t)b[1] << 8 |
            (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    return 1;
}

static int expect(FILE *stream, uint32_t want)
{
    uint32_t got;
    return read_word(stream, &got) && got == want;
}

static uint64_t dot(Token a, Token b)
{
    return a.x * b.x + a.y * b.y;
}

/* The positive centroid denominators cancel. Coordinates are at most
   12 * 5, so all cross products are bounded by 7200^4 < 2^52. */
static Edge score(const Token *t, uint32_t i, uint32_t j)
{
    uint64_t d = dot(t[i], t[j]);
    return (Edge){i, j, d * d, dot(t[i], t[i]) * dot(t[j], t[j])};
}

static int better(Edge a, Edge b)
{
    return a.num * b.den > b.num * a.den;
}

static void rank_edges(const Token *t, uint32_t n, Edge *edges)
{
    /* Strict comparisons and ascending scans settle both kinds of tie. */
    for (uint32_t i = 0; i < n; i += 2) {
        Edge best = score(t, i, 1);
        for (uint32_t j = 3; j < n; j += 2) {
            Edge candidate = score(t, i, j);
            if (better(candidate, best))
                best = candidate;
        }
        uint32_t k = i / 2;
        while (k > 0 && better(best, edges[k - 1])) {
            edges[k] = edges[k - 1];
            --k;
        }
        edges[k] = best;
    }
}

static void add(Token *to, Token from)
{
    to->size += from.size;
    to->x += from.x;
    to->y += from.y;
}

static int check_case(FILE *stream)
{
    uint32_t n, layers;
    if (!read_word(stream, &n) || n < 1 || n > MAX_TOKENS ||
        !read_word(stream, &layers) || layers < 1 || layers > 6)
        return 0;
    Token t[MAX_TOKENS], initial = {0};
    for (uint32_t i = 0; i < n; ++i) {
        t[i].size = 1;
        if (!read_word(stream, &t[i].x) || !read_word(stream, &t[i].y) ||
            t[i].x > 5 || t[i].y > 5 || (t[i].x == 0 && t[i].y == 0))
            return 0;
        add(&initial, t[i]);
    }

    for (uint32_t layer = 0; layer < layers; ++layer) {
        uint32_t r;
        if (!read_word(stream, &r) || r > n / 2)
            return 0;
        Edge edges[(MAX_TOKENS + 1) / 2];
        if (r > 0)
            rank_edges(t, n, edges);
        for (uint32_t k = 0; k < r; ++k) {
            uint32_t src = edges[k].src, dst = edges[k].dst;
            if (!expect(stream, src) || !expect(stream, dst))
                return 0;
            add(&t[dst], t[src]);
            t[src].size = 0;
        }
        if (!expect(stream, (n - r) * (n - r)) || !expect(stream, n * n))
            return 0;

        uint32_t kept = 0;
        Token total = {0};
        for (uint32_t i = 0; i < n; ++i) {
            if (t[i].size == 0)
                continue;
            if (!expect(stream, t[i].size) || !expect(stream, t[i].x) ||
                !expect(stream, t[i].y))
                return 0;
            add(&total, t[i]);
            t[kept++] = t[i];
        }
        if (kept != n - r || total.size != initial.size ||
            total.x != initial.x || total.y != initial.y)
            return 0;
        n = kept;
    }
    return 1;
}

int cascade_check(FILE *stream)
{
    if (!expect(stream, CASES))
        return 0;
    for (unsigned i = 0; i < CASES; ++i)
        if (!check_case(stream))
            return 0;
    return 1;
}
