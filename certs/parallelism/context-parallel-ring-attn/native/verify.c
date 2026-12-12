/* Independent oracles. No generated fixtures or Python implementation required. */
#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum Field { NUM, Z, MASK, CONTIG, ZIGZAG, STRIPED, MARGIN, FIELDS };
static const char *const names[FIELDS] = {
    "numerator", "partition", "mask", "contiguous", "zigzag", "striped", "margin"
};
static const Kernels *engine;
static size_t checked[FIELDS], bit_flips, corruptions;

static void require(int condition, const char *reason)
{
    if (!condition) {
        fprintf(stderr, "verification failed: %s\n", reason);
        exit(EXIT_FAILURE);
    }
}

static int equal(size_t n, const int64_t *got, const int64_t *oracle)
{
    return memcmp(got, oracle, n * sizeof(*got)) == 0;
}

static void check(enum Field field, size_t n, int64_t *got, const int64_t *oracle)
{
    if (!equal(n, got, oracle)) {
        for (size_t i = 0; i < n; ++i) {
            if (got[i] != oracle[i]) {
                fprintf(stderr, "%s %s lane %zu: got %" PRId64 ", expected %" PRId64 "\n",
                        engine->name, names[field], i, got[i], oracle[i]);
                exit(EXIT_FAILURE);
            }
        }
        require(0, "different object representations");
    }
    /* Corrupt every bit position in a real output, varying the affected lane.
     * Test the same rejection predicate used for the clean comparison. */
    if (checked[field] == 0 && n > 0) {
        for (unsigned bit = 0; bit < 64; ++bit) {
            size_t i = (bit * (n - 1)) / 63;
            uint64_t mask = UINT64_C(1) << bit;
            uint64_t word;
            memcpy(&word, got + i, sizeof(word));
            word ^= mask;
            memcpy(got + i, &word, sizeof(word));
            require(!equal(n, got, oracle), "missed bit flip");
            got[i] = oracle[i];
            ++bit_flips;
        }
    }
    checked[field] += n;
}

static void reject(size_t n, const int64_t *mutant, const int64_t *oracle)
{
    require(!equal(n, mutant, oracle), "accepted a corrupted input");
    ++corruptions;
}

enum Layout { BLOCK, DUAL, STRIDE, LAYOUTS };

static int owner(int t, int p, int b, enum Layout layout)
{
    if (layout == BLOCK)
        return t / b;
    if (layout == STRIDE)
        return t % p;
    int c = t / (b / 2);
    return c < p ? c : 2*p - c - 1;
}

static int key_at(int shard, int offset, int p, int b, enum Layout layout)
{
    if (layout == BLOCK)
        return shard*b + offset;
    if (layout == STRIDE)
        return offset*p + shard;
    if (offset < b/2)
        return shard*(b/2) + offset;
    return p*b - (shard+1)*(b/2) + offset - b/2;
}

/* Dyadic weights with common scale 2^20 and signed integer values.
 * Scaled weight <= 2^40 and |v| <= 15. At most 384 terms per query. */
static int64_t mass(int i, int j)
{
    return INT64_C(1) << ((i * 13 + j * 23 + 9) % 41);
}

static int value(int j)
{
    return (17*j + 4) % 31 - 15;
}

static void verify_ring(void)
{
    enum { B = 6, MAX_P = 64, CAP = B * MAX_P };
    const int sizes[] = {3, 1, 2, 4, 5, 7, 8, 16, 32, MAX_P};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(*sizes); ++s) {
        int p = sizes[s], n = p*B;
        int64_t target[CAP] = {0}, norm[CAP] = {0};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                target[i] += mass(i, j) * value(j);
                norm[i] += mass(i, j);
            }
        }
        for (enum Layout layout = BLOCK; layout < LAYOUTS; ++layout) {
            for (int order = 0; order < 3; ++order) {
                int64_t num[CAP] = {0}, z[CAP] = {0};
                int64_t dn[CAP], dz[CAP];
                unsigned char visited[MAX_P] = {0};
                for (int hop = 0; hop < p; ++hop) {
                    int delta = hop;
                    if (order == 1)
                        delta = (p - hop) % p;
                    if (order == 2)
                        delta = hop % 2 ? p - 1 - hop/2 : hop/2;
                    require(!visited[delta], "duplicate ring offset");
                    visited[delta] = 1;
                    for (int i = 0; i < n; ++i) {
                        int shard = (owner(i, p, B, layout) + delta) % p;
                        dn[i] = dz[i] = 0;
                        for (int k = 0; k < B; ++k) {
                            int j = key_at(shard, k, p, B, layout);
                            require(owner(j, p, B, layout) == shard, "key ownership");
                            if (j <= i) {
                                dz[i] += mass(i, j);
                                dn[i] += mass(i, j) * value(j);
                            }
                        }
                    }
                    engine->merge((size_t)n, num, z, dn, dz);
                }
                check(NUM, (size_t)n, num, target);
                check(Z, (size_t)n, z, norm);
                /* Remove the last hop, then replay it with a one-bit scale error. */
                for (int i = 0; i < n; ++i) {
                    num[i] -= dn[i];
                    z[i] -= dz[i];
                    dn[i] *= 2;
                    dz[i] *= 2;
                }
                reject((size_t)n, num, target);
                reject((size_t)n, z, norm);
                engine->merge((size_t)n, num, z, dn, dz);
                reject((size_t)n, num, target);
                reject((size_t)n, z, norm);
            }
        }
    }
}

static void verify_masks(void)
{
    enum { END = 16, RANGES = (END+1)*(END+2)/2, CAP = RANGES*RANGES + 16 };
    static int64_t q0[CAP], q1[CAP], k0[CAP], k1[CAP], count[CAP], oracle[CAP];
    size_t n = 0;
    for (int a = 0; a <= END; ++a)
        for (int b = a; b <= END; ++b)
            for (int c = 0; c <= END; ++c)
                for (int d = c; d <= END; ++d) {
                    q0[n] = a;
                    q1[n] = b;
                    k0[n] = c;
                    k1[n] = d;
                    int allowed = 0;
                    for (int i = a; i < b; ++i)
                        for (int j = c; j < d; ++j)
                            allowed += j <= i;
                    oracle[n++] = allowed;
                }
    while (n < CAP) {
        int64_t end = (INT64_C(1) << 30) - 1;
        q0[n] = (int64_t)(n % 16);
        q1[n] = k1[n] = end;
        k0[n] = 0;
        /* Sum the arithmetic progression q0+1,...,end. */
        oracle[n] = (end - q0[n]) * (q0[n] + 1 + end) / 2;
        ++n;
    }
    memset(count, 0xff, sizeof(count));
    engine->mask(n, count, q0, q1, k0, k1);
    check(MASK, n, count, oracle);
    for (size_t i = 0; i < n; ++i)
        if (q1[i] > q0[i])
            --q1[i];  /* Drop the final query in each nonempty interval. */
    engine->mask(n, count, q0, q1, k0, k1);
    reject(n, count, oracle);
}

static void verify_work(void)
{
    enum { CAP = 5000 };
    static int64_t p[CAP], rank[CAP], b[CAP], out[LAYOUTS][CAP], want[LAYOUTS][CAP];
    size_t n = 0;
    for (int ranks = 1; ranks <= 64; ++ranks) {
        if (ranks > 32 && ranks < 64)
            continue;
        for (int width = 2; width <= 16; width += 2) {
            require(n + ranks <= CAP, "work capacity");
            for (int r = 0; r < ranks; ++r) {
                p[n+r] = ranks;
                rank[n+r] = r;
                b[n+r] = width;
            }
            /* Group global query rows by owner, counting each diagonal once
             * for the area convention and twice for the inclusive convention. */
            for (enum Layout layout = BLOCK; layout < LAYOUTS; ++layout) {
                for (int i = 0; i < width*ranks; ++i) {
                    int r = owner(i, ranks, width, layout);
                    want[layout][n+r] += 2*i + (layout == STRIDE ? 2 : 1);
                }
            }
            n += ranks;
        }
    }
    for (int j = 1; j <= 17; ++j) {
        int64_t width = (INT64_C(1) << 30) - 2*j;
        p[n] = 1;
        rank[n] = 0;
        b[n] = width;
        want[BLOCK][n] = want[DUAL][n] = width * width;
        want[STRIDE][n] = width * (width + 1);
        ++n;
    }
    for (int j = 1; j <= 16; ++j) {
        int64_t ranks = (INT64_C(1) << 29) - j;
        p[n] = ranks;
        rank[n] = ranks - 1;
        b[n] = 2;
        want[BLOCK][n] = 8*ranks - 4;
        want[DUAL][n] = 4*ranks;
        want[STRIDE][n] = 6*ranks;
        ++n;
    }
    memset(out, 0xff, sizeof(out));
    engine->work(n, out[BLOCK], out[DUAL], out[STRIDE], p, rank, b);
    check(CONTIG, n, out[BLOCK], want[BLOCK]);
    check(ZIGZAG, n, out[DUAL], want[DUAL]);
    check(STRIPED, n, out[STRIDE], want[STRIDE]);
    /* Halving a shard width changes all three loads. A reflected rank
     * changes only the two asymmetric layouts. */
    for (size_t i = 0; i < n; ++i)
        rank[i] = p[i] - 1 - rank[i];
    engine->work(n, out[BLOCK], out[DUAL], out[STRIDE], p, rank, b);
    reject(n, out[BLOCK], want[BLOCK]);
    reject(n, out[STRIDE], want[STRIDE]);
    require(equal(n, out[DUAL], want[DUAL]), "zigzag changed under reflection");
    for (size_t i = 0; i < n; ++i) {
        rank[i] = p[i] - 1 - rank[i];
        if (b[i] % 4 == 0)
            b[i] /= 2;
    }
    engine->work(n, out[BLOCK], out[DUAL], out[STRIDE], p, rank, b);
    for (int j = 0; j < LAYOUTS; ++j)
        reject(n, out[j], want[j]);
    memset(want, 0, sizeof(want));
}

static void verify_margins(void)
{
    enum { CAP = 4099 };
    static int64_t b[CAP], d[CAP], kv[CAP], width[CAP], bw[CAP], rate[CAP];
    static int64_t margin[CAP], oracle[CAP];
    for (int i = 0; i < CAP; ++i) {
        b[i] = 1 + (i * 67) % 257;
        d[i] = 1 + (i * 13) % 128;
        kv[i] = 1 + (i * 7) % 64;
        width[i] = INT64_C(1) << (i % 3);
        bw[i] = 1000000000 + 373 * i;
        rate[i] = INT64_C(100000000000) + 997 * i;
        /* Cross multiply the unsimplified transfer and compute times. */
        int64_t ops = 4 * b[i] * b[i] * d[i];
        int64_t traffic = 2 * b[i] * kv[i] * width[i];
        oracle[i] = (ops*bw[i] - traffic*rate[i]) / (2 * b[i]);
    }
    /* Both products are within a few units of INT64_MAX. */
    for (int i = 0; i < 24; ++i) {
        b[i] = d[i] = kv[i] = width[i] = 1;
        bw[i] = INT64_MAX / 2;
        rate[i] = INT64_MAX - i%3;
        oracle[i] = i%3 - 1;
    }
    for (int i = 0; i < CAP; ++i)
        margin[i] = ~oracle[i];
    engine->margin(CAP, margin, b, d, kv, width, bw, rate);
    check(MARGIN, CAP, margin, oracle);
    for (int i = 0; i < CAP; ++i)
        rate[i] &= UINT32_MAX;  /* Truncate the throughput to its low word. */
    engine->margin(CAP, margin, b, d, kv, width, bw, rate);
    reject(CAP, margin, oracle);
}

/* Exercise every vector remainder with unaligned buffers and guard cells.
 * The constants put the margin at equality and the sums at signed limits. */
static void verify_tails(void)
{
    enum { CAP = 19 };
    _Alignas(64) int64_t a[CAP], b[CAP], c[CAP], d[CAP], e[CAP], f[CAP], one[CAP];
    _Alignas(64) int64_t x[CAP], y[CAP], z[CAP];
    for (size_t n = 0; n <= CAP-2; ++n) {
        for (size_t i = 0; i < CAP; ++i) {
            a[i] = 2;
            b[i] = 1;
            one[i] = 1;
            c[i] = 4;
            d[i] = 2;
            e[i] = INT64_C(500000000000);
            f[i] = e[i]/2;
            x[i] = INT64_MIN + 1;
            y[i] = INT64_MAX - 1;
            z[i] = -1;
        }
        engine->merge(n, x+1, y+1, b+1, one+1);
        for (size_t i = 0; i < CAP; ++i) {
            int touched = i > 0 && i <= n;
            require(x[i] == INT64_MIN + 1 + touched && y[i] == INT64_MAX - 1 + touched,
                    "merge tail");
        }
        /* [1,4) x [2,4) must use disjoint buffers for both endpoints. */
        int64_t end[CAP];
        for (size_t i = 0; i < CAP; ++i)
            end[i] = 4;
        engine->mask(n, z+1, b+1, c+1, a+1, end+1);
        for (size_t i = 0; i < CAP; ++i)
            require(z[i] == (i > 0 && i <= n ? 3 : -1), "mask tail");
        engine->work(n, x+1, y+1, z+1, a+1, b+1, c+1);
        for (size_t i = 0; i < CAP; ++i) {
            if (i > 0 && i <= n)
                require(x[i] == 48 && y[i] == 32 && z[i] == 40, "work tail");
            else
                require(x[i] == INT64_MIN+1 && y[i] == INT64_MAX-1 && z[i] == -1,
                        "work guard");
        }
        engine->margin(n, z+1, a+1, b+1, c+1, d+1, e+1, f+1);
        for (size_t i = 0; i < CAP; ++i)
            require(z[i] == (i > 0 && i <= n ? 0 : -1), "margin tail");
    }
}

int main(void)
{
    const char *const paths[] = {"scalar", "avx2", "avx512f"};
    const Kernels *best = NULL;
    require(!select_kernels(NULL) && !select_kernels("invalid"), "bad dispatch request");
    for (size_t i = 0; i < sizeof(paths) / sizeof(*paths); ++i) {
        engine = select_kernels(paths[i]);
        if (!engine) {
            require(i != 0, "missing scalar path");
            printf("native backend=%s skipped (unsupported)\n", paths[i]);
            continue;
        }
        require(strcmp(engine->name, paths[i]) == 0, "wrong dispatch");
        best = engine;
        bit_flips = corruptions = 0;
        memset(checked, 0, sizeof(checked));
        verify_ring();
        verify_masks();
        verify_work();
        verify_margins();
        verify_tails();
        require(bit_flips == FIELDS * 64 && corruptions == 367, "incomplete fault test");
        printf("native backend=%s ring_rows=%zu tiles=%zu rank_loads=%zu margins=%zu "
               "differing_bits=0 flips_rejected=%zu corruptions_rejected=%zu\n", engine->name, checked[NUM],
               checked[MASK], checked[CONTIG] + checked[ZIGZAG] + checked[STRIPED],
               checked[MARGIN], bit_flips, corruptions);
    }
    require(select_kernels("auto") == best, "automatic dispatch");
    printf("native auto=%s\n", best->name);
    return EXIT_SUCCESS;
}
