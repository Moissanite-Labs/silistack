#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void require(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "verification failure: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static int sign(int mask)
{
    int s = 1;
    while (mask) {
        mask &= mask - 1;
        s = -s;
    }
    return s;
}

/* K4 has six edges and three edges incident at each vertex. Assign a
 * tetrahedral block to each vertex, one row per incident edge. */
static void steiner(Batch *a, int l)
{
    int row[4] = {1, 1, 1, 1}, edge = 0;
    for (int u = 0; u < 4; ++u) {
        for (int v = u + 1; v < 4; ++v) {
            for (int j = 0; j < 4; ++j) {
                a->w[4*u+j][edge][l] = sign(row[u] & j);
                a->w[4*v+j][edge][l] = sign(row[v] & j);
            }
            ++row[u];
            ++row[v];
            ++edge;
        }
    }
}

static void fixture(Batch *a, int d, int offset)
{
    memset(a, 0, sizeof(*a));
    a->d = d;
    a->m = d == 6 ? 16 : (d < 6 ? d + 1 : 2*d);
    for (int l = 0; l < LANES; ++l) {
        int t = offset + l;
        switch (d) {
        case 2:
            a->w[0][0][l] = a->w[1][1][l] = 5;
            a->w[2][0][l] = 3;
            a->w[2][1][l] = 4;
            a->c[l] = 25;
            a->z[0][l] = l < 3 ? 3 : (l == 3 || l == 7);
            a->z[1][l] = l == 3 || l == 4;
            a->z[2][l] = l == 5 ? 2 : 0;
            a->tau[l] = l < 3 ? 44 + l : 20;
            a->lam[l] = l == 7 ? 26 : l + 1;
            break;
        case 3:
            for (int i = 0; i < 4; ++i)
                for (int r = 0; r < 3; ++r)
                    a->w[i][r][l] = sign((r + 1) & i) * (i < 2 ? 1 : -1);
            /* Lanes zero and one encode the same x on disjoint supports. */
            a->z[2*(l%2)][l] = 1 + l/2;
            a->z[2*(l%2)+1][l] = l < 4;
            a->c[l] = 3;
            a->tau[l] = l + 1;
            a->lam[l] = 1 + l%3;
            break;
        case 6:
            steiner(a, l);
            a->z[l][l] = 3;
            a->z[15-l][l] = l%3;
            a->c[l] = 3;
            a->tau[l] = 3 + l;
            a->lam[l] = 1 + l;
            break;
        case 16:
            /* Two orthogonal active columns, strict inactive KKT margin. */
            for (int i = 0; i < d; ++i) {
                a->w[i][i][l] = 4;
                for (int r = 0; r < d; ++r)
                    a->w[d+i][r][l] = sign(i & r) * sign(i & t) * sign(r & t);
            }
            a->z[t%d][l] = 9;
            a->z[(t+3)%d][l] = 11;
            a->c[l] = 16;
            a->tau[l] = 100;
            a->lam[l] = 1 + t%15;
            break;
        case 32:
            /* The first two lanes force positive and negative 64-bit duals. */
            for (int i = 0; i < a->m; ++i) {
                a->z[i][l] = l == 1 && i >= 32 ? 0 : 64;
                for (int r = 0; r < d; ++r) {
                    int s = l == 0 ? 1 : (l == 1 ? sign(i & 32) : sign(i & (r+l)));
                    a->w[i][r][l] = s * 8;
                }
            }
            a->c[l] = 2048;
            a->tau[l] = l == 7 ? 16777216 : 0;
            a->lam[l] = l < 2 ? 131072 : 65537;
            break;
        default:
            require(0, "fixture dimension");
        }
    }
    require(valid(a), "unsafe input or unequal column norms");
}

/* Check the frame operator instead of reusing the off-diagonal sum, and
 * recompute the encoder and the KKT dual through G instead of through x. */
static int verify_lane(const Batch *a, const Bounds *b, const Encoding *e, int l)
{
    int m = a->m, d = a->d;
    int64_t c = a->c[l], lam = a->lam[l], norm = 0, peak = 0;
    for (int r = 0; r < d; ++r) {
        int64_t x = 0;
        for (int i = 0; i < m; ++i)
            x += a->w[i][r][l] * a->z[i][l];
        if (x != e->x[r][l])
            return 0;
        for (int s = 0; s < d; ++s) {
            int64_t t = r == s ? -m*c : 0;
            for (int i = 0; i < m; ++i)
                t += d * a->w[i][r][l] * a->w[i][s][l];
            norm += t*t;
        }
    }
    if (norm % d || norm / d != b->slack[l])
        return 0;
    int64_t residual[MAX_M];
    for (int i = 0; i < m; ++i) {
        int64_t scaled = c * a->z[i][l];
        residual[i] = scaled < lam ? scaled : lam;
        if (e->p[i][l] != scaled - residual[i])
            return 0;
    }
    int recovered = 1, kkt = 1;
    for (int i = 0; i < m; ++i) {
        int64_t corr = 0, dual = 0;
        for (int j = 0; j < m; ++j) {
            int64_t g = 0;
            for (int r = 0; r < d; ++r)
                g += a->w[i][r][l] * a->w[j][r][l];
            if (b->gram[i][j][l] != g)
                return 0;
            if (i != j && llabs(g) > peak)
                peak = llabs(g);
            corr += g * a->z[j][l];
            dual += g * residual[j];
        }
        if (e->corr[i][l] != corr || e->dual[i][l] != dual ||
            e->jump[i][l] != (corr > a->tau[l]))
            return 0;
        if ((corr <= a->tau[l]) != (a->z[i][l] == 0))
            recovered = 0;
        if (llabs(dual) > c*lam || (e->p[i][l] && dual != c*lam))
            kkt = 0;
    }
    return peak == b->peak[l] && b->welch[l] == 1 &&
           d * (m-1) * peak * peak >= (m-d) * c * c &&
           recovered == e->recovered[l] && kkt == e->kkt[l];
}

static int inject_outputs(const Batch *a, Bounds *b, Encoding *e)
{
    int count = 0;
    for (int l = 0; l < LANES; ++l) {
        int i = l % a->m;
        int64_t *fields[] = {
            b->gram[i][(i+1)%a->m], b->slack, b->peak, b->welch, e->x[l%a->d],
            e->corr[i], e->jump[i], e->p[i], e->dual[i], e->recovered, e->kkt
        };
        for (size_t f = 0; f < sizeof(fields)/sizeof(fields[0]); ++f) {
            fields[f][l] ^= 1;
            require(!verify_lane(a, b, e, l), "undetected output corruption");
            fields[f][l] ^= 1;
            ++count;
        }
    }
    return count;
}

static int inject_inputs(Batch *a)
{
    struct Mutation { int64_t *value; int64_t bad; } mutations[] = {
        {a->c, 0}, {a->c + 1, INT64_MAX}, {a->lam, 0}, {a->lam + 2, 131073},
        {a->tau + 3, -1}, {a->tau, 16777217}, {a->w[0][0], INT64_MIN},
        {a->w[1][1] + 4, 9}, {a->w[0][0] + 7, 0},
        {a->z[0] + 5, -1}, {a->z[0] + 6, 65}
    };
    int count = 0;
    for (size_t i = 0; i < sizeof(mutations)/sizeof(mutations[0]); ++i) {
        int64_t *target = mutations[i].value, original = *target;
        *target = mutations[i].bad;
        require(!valid(a), "undetected input corruption");
        *target = original;
        ++count;
    }
    int d = a->d, m = a->m;
    const int dims[][2] = {{0, m}, {MAX_D+1, MAX_D+2}, {d, d}, {d, MAX_M+1}};
    for (size_t i = 0; i < sizeof(dims)/sizeof(dims[0]); ++i) {
        a->d = dims[i][0];
        a->m = dims[i][1];
        require(!valid(a), "undetected dimension corruption");
        ++count;
    }
    a->d = d;
    a->m = m;
    require(valid(a), "bad mutation rollback");
    return count;
}

static void print_vector(const Pack *v, int n, int l)
{
    putchar('[');
    for (int i = 0; i < n; ++i)
        printf("%s%" PRId64, i ? "," : "", v[i][l]);
    putchar(']');
}

static void dump(const Batch *a, const Bounds *b, const Encoding *e, int l)
{
    printf("{\"w\":[");
    for (int r = 0; r < a->d; ++r) {
        printf("%s[", r ? "," : "");
        for (int i = 0; i < a->m; ++i)
            printf("%s%" PRId64, i ? "," : "", a->w[i][r][l]);
        putchar(']');
    }
    printf("],\"z\":");
    print_vector(a->z, a->m, l);
    printf(",\"tau\":%" PRId64 ",\"lam\":%" PRId64 ",\"c\":%" PRId64,
           a->tau[l], a->lam[l], a->c[l]);
    printf(",\"gram\":[");
    for (int i = 0; i < a->m; ++i) {
        if (i)
            putchar(',');
        print_vector(b->gram[i], a->m, l);
    }
    printf("],\"slack\":%" PRId64 ",\"peak\":%" PRId64, b->slack[l], b->peak[l]);
    printf(",\"welch\":%" PRId64 ",\"x\":", b->welch[l]);
    print_vector(e->x, a->d, l);
    printf(",\"corr\":");
    print_vector(e->corr, a->m, l);
    printf(",\"jump\":");
    print_vector(e->jump, a->m, l);
    printf(",\"p\":");
    print_vector(e->p, a->m, l);
    printf(",\"dual\":");
    print_vector(e->dual, a->m, l);
    printf(",\"recovered\":%" PRId64 ",\"kkt\":%" PRId64 "}\n",
           e->recovered[l], e->kkt[l]);
}

static uint32_t sample(uint32_t *state, uint32_t limit)
{
    *state = UINT32_C(1664525) * *state + UINT32_C(1013904223);
    return (*state >> 8) % limit;
}

/* Exercise every allowed shape. Random row magnitudes and independent
 * signs preserve equal column norms in each reproducible dictionary. */
static int sweep(const Engine *available, size_t n)
{
    static Batch a;
    static Bounds b[MAX_ENGINES];
    static Encoding e[MAX_ENGINES];
    uint32_t state = UINT32_C(129086925);
    int count = 0;
    for (int d = 1; d <= MAX_D; ++d) {
        for (int m = d+1; m <= MAX_M; ++m) {
            a.d = d;
            a.m = m;
            for (int l = 0; l < LANES; ++l) {
                a.lam[l] = 1 + sample(&state, 131072);
                a.tau[l] = sample(&state, 65536);
                a.c[l] = 0;
                for (int i = 0; i < m; ++i)
                    a.z[i][l] = sample(&state, 65);
                for (int r = 0; r < d; ++r) {
                    int64_t mag = 1 + sample(&state, 8);
                    a.c[l] += mag * mag;
                    for (int i = 0; i < m; ++i)
                        a.w[i][r][l] = sample(&state, 2) ? mag : -mag;
                }
            }
            require(valid(&a), "dimension sweep input");
            for (size_t k = 0; k < n; ++k) {
                available[k].gram(&a, &b[k]);
                available[k].encode(&a, &e[k]);
                require(!memcmp(b, &b[k], sizeof(*b)), "sweep Gram mismatch");
                require(!memcmp(e, &e[k], sizeof(*e)), "sweep encoding mismatch");
            }
            for (int l = 0; l < LANES; ++l)
                require(b[0].welch[l], "sweep Welch check");
            count += LANES;
        }
    }
    return count;
}

static void test(const Engine *available, size_t n, int emit)
{
    static Batch a;
    static Bounds b, reference_b;
    static Encoding e, reference_e;
    int dims[] = {2, 3, 6, 16, 32};
    int cases = 0, mutations = 0, hits = 0, fits = 0;
    for (size_t f = 0; f < sizeof(dims)/sizeof(dims[0]); ++f) {
        int d = dims[f];
        fixture(&a, d, 0);
        mutations += inject_inputs(&a);
        memset(&reference_b, 0, sizeof(reference_b));
        memset(&reference_e, 0, sizeof(reference_e));
        available[0].gram(&a, &reference_b);
        available[0].encode(&a, &reference_e);
        for (size_t k = 0; k < n; ++k) {
            memset(&b, 0, sizeof(b));
            memset(&e, 0, sizeof(e));
            available[k].gram(&a, &b);
            available[k].encode(&a, &e);
            require(!memcmp(&reference_b, &b, sizeof(b)), "Gram path mismatch");
            require(!memcmp(&reference_e, &e, sizeof(e)), "encoder path mismatch");
            for (int l = 0; l < LANES; ++l)
                require(verify_lane(&a, &b, &e, l), available[k].name);
            mutations += inject_outputs(&a, &b, &e);
        }
        if (emit) {
            const Engine *selected = &available[n-1];
            selected->gram(&a, &b);
            selected->encode(&a, &e);
        }
        for (int l = 0; l < LANES; ++l) {
            if (d == 3 || d == 6)
                require(b.slack[l] == 0 && b.peak[l] == 1, "ETF attainment");
            if (d == 16)
                require(b.slack[l] == 0 && b.peak[l] == 4 && e.recovered[l] && e.kkt[l],
                        "two orthogonal bases");
            if (emit)
                dump(&a, &b, &e, l);
            ++cases;
            hits += (int)e.recovered[l];
            fits += (int)e.kkt[l];
        }
        if (d == 2)
            require(e.jump[2][0] && !e.jump[2][1] && !e.jump[2][2], "strict threshold");
        if (d == 3)
            for (int r = 0; r < d; ++r)
                require(e.x[r][0] == e.x[r][1], "disjoint support collision");
        if (d == 32)
            require(e.dual[0][0] == (INT64_C(1) << 34) &&
                    e.dual[32][1] == -(INT64_C(1) << 33), "64-bit stress cases");
    }
    require(hits && hits < cases && fits && fits < cases, "missing negative control");
    if (!emit) {
        int checked = sweep(available, n);
        printf("native cases=%d sweep=%d support_matches=%d kkt_matches=%d paths=",
               cases, checked, hits, fits);
        for (size_t i = 0; i < n; ++i)
            printf("%s%s", i ? "," : "", available[i].name);
        printf(" dispatch=%s differing_bits=0 mutations_rejected=%d\n",
               available[n-1].name, mutations);
    }
}

enum { BATCHES = 8, TRIALS = 7 };

static int64_t ticks(void)
{
    struct timespec t;
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "monotonic clock");
    return INT64_C(1000000000)*t.tv_sec + t.tv_nsec;
}

static int compare_times(const void *left, const void *right)
{
    int64_t a = *(const int64_t *)left, b = *(const int64_t *)right;
    return (a > b) - (a < b);
}

static void benchmark(const Engine *available, size_t n)
{
    static Batch a[BATCHES];
    static Bounds actual_b[BATCHES], expected_b[BATCHES];
    static Encoding actual_e[BATCHES], expected_e[BATCHES];
    for (int j = 0; j < BATCHES; ++j) {
        fixture(&a[j], 16, LANES * j);
        available[0].gram(&a[j], &expected_b[j]);
        available[0].encode(&a[j], &expected_e[j]);
        for (int l = 0; l < LANES; ++l)
            require(verify_lane(&a[j], &expected_b[j], &expected_e[j], l), "benchmark input");
    }
    for (int encode = 0; encode <= 1; ++encode) {
        int repeats = encode ? 512 : 64;
        int64_t times[MAX_ENGINES][TRIALS];
        /* One warm-up, then rotate the order. Include dispatch via function
         * pointer in the timing. Verify every output batch outside it. */
        for (int t = -1; t < TRIALS; ++t) {
            for (size_t order = 0; order < n; ++order) {
                size_t i = (order + (size_t)(t+1)) % n;
                const Engine *path = &available[i];
                int64_t start = ticks();
                if (encode) {
                    for (int r = 0; r < repeats; ++r)
                        for (int j = 0; j < BATCHES; ++j)
                            path->encode(&a[j], &actual_e[j]);
                } else {
                    for (int r = 0; r < repeats; ++r)
                        for (int j = 0; j < BATCHES; ++j)
                            path->gram(&a[j], &actual_b[j]);
                }
                int64_t elapsed = ticks() - start;
                require(elapsed > 0, "clock resolution");
                if (t >= 0)
                    times[i][t] = elapsed;
                if (encode)
                    require(!memcmp(actual_e, expected_e, sizeof(actual_e)), "benchmark encoding");
                else
                    require(!memcmp(actual_b, expected_b, sizeof(actual_b)), "benchmark Gram");
            }
        }
        for (size_t i = 0; i < n; ++i) {
            qsort(times[i], TRIALS, sizeof(times[i][0]), compare_times);
            int calls = repeats * BATCHES;
            double ns = (double)times[i][TRIALS/2] / calls;
            double speedup = (double)times[0][TRIALS/2] / times[i][TRIALS/2];
            printf("%s %s d=16 m=32 trials=%d calls_per_trial=%d dictionaries_per_call=%d "
                   "median_ns_per_call=%.1f ns_per_dictionary=%.1f speedup=%.3fx\n",
                   encode ? "encode" : "gram", available[i].name, TRIALS, calls, LANES,
                   ns, ns/LANES, speedup);
        }
    }
}

int main(int argc, char **argv)
{
    Engine available[MAX_ENGINES];
    size_t n = engines(available);
    int emit = argc == 2 && !strcmp(argv[1], "--dump");
    int bench = argc == 2 && !strcmp(argv[1], "--bench");
    if (argc > 1 && !emit && !bench) {
        fprintf(stderr, "usage: %s [--dump|--bench]\n", argv[0]);
        return EXIT_FAILURE;
    }
    test(available, n, emit);
    if (bench)
        benchmark(available, n);
    return EXIT_SUCCESS;
}
