#include "engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(expr) do {                                                     \
    if (!(expr)) {                                                             \
        fprintf(stderr, "%s:%d failed %s\n", __FILE__, __LINE__, #expr);        \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
} while (0)

static size_t mutations;

/* Build exact common lengths by construction. Exercise every tail and
   alignment with nontrivial high words and unaligned starting addresses. */
static size_t test_matches(const Engine *engine)
{
    enum { N = 65, STRIDE = N + 3, SPACE = STRIDE * (N + 1) };
    const size_t blocks[] = {1, 4, 8, 16, 32};
    uint32_t x32[SPACE], y32[SPACE];
    uint64_t x64[SPACE], y64[SPACE];
    Pair pairs[N + 1];
    Match result[N + 1], reference[N + 1];
    size_t total = 0;
    for (size_t b = 0; b < sizeof(blocks) / sizeof(*blocks); ++b) {
        for (size_t n = 0; n <= N; ++n) {
            for (size_t i = 0; i <= n; ++i) {
                size_t x = i * STRIDE + i % 2, y = i * STRIDE + 2;
                pairs[i] = (Pair){x, y, n + (i % 2), n + 1 - (i % 2), blocks[b]};
                for (size_t j = 0; j <= n; ++j) {
                    x32[x+j] = UINT32_MAX - (uint32_t)(j * j);
                    x64[x+j] = UINT64_MAX - j;
                    y32[y+j] = x32[x+j] ^ (j == i ? UINT32_C(1) << (i % 32) : 0);
                    y64[y+j] = x64[x+j] ^ (j == i ? UINT64_C(1) << (i % 64) : 0);
                }
                reference[i] = (Match){i, i / blocks[b] * blocks[b]};
            }
            engine->match32(x32, y32, pairs, n+1, result);
            REQUIRE(memcmp(result, reference, (n+1)*sizeof(Match)) == 0);
            engine->match64(x64, y64, pairs, n+1, result);
            REQUIRE(memcmp(result, reference, (n+1)*sizeof(Match)) == 0);
            total += 2*(n+1);
        }
    }
    x32[pairs[N].x] ^= 1;
    engine->match32(x32, y32, pairs, N+1, result);
    REQUIRE(memcmp(result, reference, sizeof(result)) != 0);
    ++mutations;
    pairs[N].block = N;
    engine->match64(x64, y64, pairs, N+1, result);
    REQUIRE(memcmp(result, reference, sizeof(result)) != 0);
    ++mutations;
    return total;
}

/* Direct triangular attention with no running sum. */
static void triangular(const Tokens *in, States *out)
{
    for (int l = 0; l < LAYERS; ++l) {
        const Row *h = l == 0 ? in->x : (const Row *)out->hidden[l-1];
        for (int i = 0; i < in->n; ++i) {
            for (int j = 0; j < LANES; ++j) {
                out->key[l][i][j] = 2*h[i][j] + i;
                out->value[l][i][j] = 3*h[i][j] - 1;
                int64_t sum = h[i][j];
                for (int t = 0; t <= i; ++t)
                    sum += 3*h[t][j] - 1;
                out->hidden[l][i][j] = sum;
            }
        }
    }
}

static bool invariant(const States *a, const States *b, int length)
{
    for (int l = 0; l < LAYERS; ++l) {
        size_t bytes = (size_t)length * sizeof(Row);
        if (memcmp(a->key[l], b->key[l], bytes) ||
            memcmp(a->value[l], b->value[l], bytes) ||
            memcmp(a->hidden[l], b->hidden[l], bytes))
            return false;
    }
    return true;
}

static size_t test_states(const Engine *engine)
{
    Tokens x = {.n = LENGTH};
    States left, right, ref;
    for (int i = 0; i < LENGTH; ++i)
        for (int j = 0; j < LANES; ++j)
            x.x[i][j] = (37*i + 61*j) % 129 - 64;
    triangular(&x, &ref);
    engine->prefill(&x, &left);
    REQUIRE(invariant(&left, &ref, LENGTH));
    for (int p = 0; p <= LENGTH; ++p) {
        Tokens y = x;
        y.n = p + (LENGTH-p)/2;
        for (int i = p; i < y.n; ++i)
            for (int j = 0; j < LANES; ++j)
                y.x[i][j] = x.x[i][j] == 64 ? -64 : 64;
        triangular(&y, &ref);
        engine->prefill(&y, &right);
        REQUIRE(invariant(&right, &ref, y.n));
        REQUIRE(invariant(&left, &right, p));
    }
    for (int l = 0; l < LAYERS; ++l) {
        Row *parts[] = {right.key[l], right.value[l], right.hidden[l]};
        for (int k = 0; k < 3; ++k) {
            for (int j = 0; j < LANES; ++j) {
                parts[k][LENGTH-1][j] ^= 1;
                REQUIRE(!invariant(&left, &right, LENGTH));
                parts[k][LENGTH-1][j] ^= 1;
                ++mutations;
            }
        }
    }
    return LANES*(LENGTH+1);
}

typedef struct {
    uint8_t path[LENGTH];
    int depth, time;
} Prefix;

static int lookup(const Prefix *set, int n, const uint8_t *path, int depth)
{
    for (int i = 0; i < n; ++i)
        if (set[i].depth == depth && !memcmp(set[i].path, path, (size_t)depth))
            return i;
    return -1;
}

/* Independent replay uses complete paths, scans for descendants and
   reconstructs all parents from scratch instead of storing slot links. */
static int evict(const Prefix *set, int n, const uint8_t *path, int pinned)
{
    int best = -1;
    for (int i = 0; i < n; ++i) {
        Prefix a = set[i];
        if (a.depth <= pinned && !memcmp(a.path, path, (size_t)a.depth))
            continue;
        bool leaf = true;
        for (int j = 0; j < n && leaf; ++j)
            if (set[j].depth > a.depth && !memcmp(a.path, set[j].path, (size_t)a.depth))
                leaf = false;
        if (leaf && (best < 0 || a.time < set[best].time))
            best = i;
    }
    REQUIRE(best >= 0);
    return best;
}

static void path_replay(const Trace *in, Ledger *out)
{
    for (int j = 0; j < LANES; ++j) {
        Prefix set[LENGTH] = {0};
        int n = 0, time = 0;
        for (int r = 0; r < in->requests; ++r) {
            uint8_t path[LENGTH];
            int hits = 0;
            for (int d = 1; d <= in->length[r][j]; ++d) {
                path[d-1] = (uint8_t)in->token[r][d-1][j];
                int k = lookup(set, n, path, d);
                if (k < 0) {
                    k = n == in->capacity ? evict(set, n, path, d-1) : n++;
                    set[k].depth = d;
                    memcpy(set[k].path, path, (size_t)d);
                } else {
                    REQUIRE(hits == d-1);
                    ++hits;
                }
                set[k].time = ++time;
                REQUIRE(n <= in->capacity);
                for (int i = 0; i < n; ++i) {
                    int p = set[i].depth - 1;
                    REQUIRE(!p || lookup(set, n, set[i].path, p) >= 0);
                }
            }
            out->hits[r][j] = hits;
            out->live[r][j] = n;
        }
    }
}

void make_trace(Trace *in, int capacity, int requests, unsigned seed)
{
    in->capacity = capacity;
    in->requests = requests;
    for (int r = 0; r < requests; ++r) {
        for (int j = 0; j < LANES; ++j) {
            seed = seed * 1664525u + 1013904223u;
            int depth = 1 + (int)((seed >> 9) % (unsigned)capacity);
            in->length[r][j] = j < 2 ? capacity : depth;
            int family = j == 0 ? r % 2 : j == 1 ? r / 16 : (int)(seed % (unsigned)(j+1));
            for (int i = 0; i < capacity; ++i) {
                int value = i == 0 ? family : i;
                if (j >= 2 && i+1 == depth)
                    value = (int)(seed >> 24);
                in->token[r][i][j] = value;
            }
        }
    }
}

static size_t test_replay(const Engine *engine)
{
    Trace in = {0};
    Ledger reference, result;
    for (int c = 1; c <= LENGTH; ++c) {
        make_trace(&in, c, REQUESTS, (unsigned)c);
        path_replay(&in, &reference);
        engine->replay(&in, &result);
        REQUIRE(!memcmp(&result, &reference, sizeof(result)));
        for (int r = 0; r < REQUESTS; ++r) {
            REQUIRE(result.hits[r][0] == 0);
            REQUIRE(result.hits[r][1] == (r % 16 ? c : 0));
        }
    }
    in.token[1][0][0] = in.token[0][0][0];
    engine->replay(&in, &result);
    REQUIRE(result.hits[1][0] != reference.hits[1][0]);
    ++mutations;
    in.capacity--;
    for (int r = 0; r < REQUESTS; ++r)
        for (int j = 0; j < LANES; ++j)
            if (in.length[r][j] > in.capacity)
                in.length[r][j] = in.capacity;
    engine->replay(&in, &result);
    REQUIRE(result.live[0][0] != reference.live[0][0]);
    ++mutations;
    return LENGTH*REQUESTS*LANES;
}

int main(int argc, char **argv)
{
    dispatch();
    if (argc == 2 && !strcmp(argv[1], "--cross"))
        return cross();
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench"))) {
        fprintf(stderr, "usage: %s [--bench|--cross]\n", argv[0]);
        return EXIT_FAILURE;
    }
    for (int i = 0; i < count; ++i) {
        const Engine *e = engines[i];
        mutations = 0;
        size_t pairs = test_matches(e);
        size_t kv = test_states(e);
        size_t steps = test_replay(e);
        printf("PASS %s pairs=%zu kv_pairs=%zu requests=%zu differing_bits=0 mutations=%zu\n",
               e->name, pairs, kv, steps, mutations);
    }
    printf("dispatch=%s\n", engines[count-1]->name);
    return argc == 2 ? benchmark() : EXIT_SUCCESS;
}
