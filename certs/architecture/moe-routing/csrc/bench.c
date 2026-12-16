#define _POSIX_C_SOURCE 200809L
#include "moe_routing.h"

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_T = 16384, MAX_E = 128, MAX_N = MAX_T * 8, ROUNDS = 11 };

typedef struct {
    uint32_t choice[MAX_N], slot[MAX_N], offset[MAX_E+1], scatter[MAX_N];
} Storage;

typedef struct {
    uint32_t t, e, k, capacity;
    float *scores, *bias;
    MoeOutput scalar, selected;
} Batch;

static MoeOutput view(Storage *p) {
    return (MoeOutput){p->choice, p->slot, p->offset, p->scatter};
}

static void require(int predicate, const char *message) {
    if (!predicate) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

static float dyadic(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return ((int)(x & 65535) - 32768) * 0x1p-15f;
}

/* The timing cases use pattern 0. Other patterns stress cancellation, signs,
 * ties across vectors, a half-ulp round-to-even boundary and extreme values. */
static void fill(Batch b, unsigned pattern) {
    uint32_t seed = 1 + b.t * 17 + b.e * 29 + b.k;
    for (uint32_t e = 0; e < b.e; ++e) {
        switch (pattern) {
        case 1: b.bias[e] = (float)e; break;
        case 2: b.bias[e] = e % 2 ? -0.0f : 0.0f; break;
        case 3: b.bias[e] = e % 2 ? 0x1p-24f : 0.0f; break;
        case 4: b.bias[e] = 0; break;
        default: b.bias[e] = dyadic(&seed) * 0x1p-5f;
        }
    }
    for (uint32_t i = 0; i < b.t * b.e; ++i) {
        uint32_t t = i / b.e, e = i % b.e;
        static const float extreme[] = {-FLT_MAX, -FLT_MIN, -FLT_TRUE_MIN,
                                         FLT_MAX,  FLT_MIN,  FLT_TRUE_MIN};
        float x;
        switch (pattern) {
        case 1: x = -(float)e; break;
        case 2: x = e % 2 ? -0.0f : 0.0f; break;
        case 3: x = (t + e) % 7 == 0 ? 0x1.000002p0f : 1.0f; break;
        case 4: x = extreme[(e + t) % 6]; break;
        default: x = dyadic(&seed);
        }
        b.scores[i] = x;
    }
}

static int route(Batch b, int backend) {
    return moe_route(b.scores, b.bias, b.t, b.e, b.k, b.capacity,
                     backend == MOE_SCALAR ? b.scalar : b.selected, backend);
}

/* Independent reference: select every rank by rescanning unclaimed experts.
 * Validate dispatch as a stable bijection on exactly the first C arrivals. */
static void reference(Batch b) {
    MoeOutput o = b.scalar;
    uint32_t n = b.t * b.k, seen[MAX_E] = {0};
    require(o.offset[0] == 0 && o.offset[b.e] <= n, "invalid scan bounds");
    for (uint32_t t = 0; t < b.t; ++t) {
        unsigned char taken[MAX_E] = {0};
        for (uint32_t r = 0; r < b.k; ++r) {
            float best = -INFINITY;
            uint32_t winner = b.e;
            for (uint32_t e = 0; e < b.e; ++e) {
                float v = b.scores[t * b.e + e] + b.bias[e];
                if (!taken[e] && v > best) {
                    best = v;
                    winner = e;
                }
            }
            uint32_t i = t * b.k + r;
            require(winner < b.e && winner == o.choice[i], "wrong reference rank");
            taken[winner] = 1;
            if (seen[winner] < b.capacity) {
                uint32_t j = o.offset[winner] + seen[winner]++;
                require(j < n && o.slot[i] == j && o.scatter[j] == i, "bad scatter");
            } else {
                require(o.slot[i] == UINT32_MAX, "missing capacity drop");
            }
        }
    }
    for (uint32_t e = 0; e < b.e; ++e)
        require(o.offset[e+1] == o.offset[e] + seen[e], "wrong expert size");
    for (uint32_t j = o.offset[b.e]; j < n; ++j)
        require(o.scatter[j] == UINT32_MAX, "bad scatter padding");
}

static uint64_t digest = UINT64_C(14695981039346656037);
static uint32_t cases, tokens, assignments;

static void compare(const uint32_t *a, const uint32_t *b, uint32_t n) {
    require(memcmp(a, b, n * sizeof *a) == 0, "backend index mismatch");
    for (uint32_t i = 0; i < n; ++i)
        digest = (digest ^ a[i]) * UINT64_C(1099511628211);
}

static void check(Batch b, unsigned pattern) {
    fill(b, pattern);
    require(route(b, MOE_SCALAR) == MOE_OK, "scalar failed");
    require(route(b, MOE_AUTO) == MOE_OK, "automatic selection failed");
    reference(b);
    uint32_t n = b.t * b.k;
    compare(b.scalar.choice, b.selected.choice, n);
    compare(b.scalar.slot, b.selected.slot, n);
    compare(b.scalar.offset, b.selected.offset, b.e+1);
    compare(b.scalar.scatter, b.selected.scatter, n);
    ++cases;
    tokens += b.t;
    assignments += n;
}

static void check_errors(Batch b) {
    b.t = 1; b.e = 8; b.k = 1;
    fill(b, 0);
    int status = route(b, MOE_AVX512F);
    require(status == (moe_has_avx512f() ? MOE_OK : MOE_UNAVAILABLE),
            "incorrect forced backend status");
    require(route(b, -1) == MOE_INVALID, "bad backend accepted");
    const float invalid[] = {NAN, INFINITY, -INFINITY, FLT_MAX};
    b.bias[7] = FLT_MAX;
    for (size_t j = 0; j < sizeof invalid / sizeof *invalid; ++j) {
        b.scores[7] = invalid[j];
        require(route(b, MOE_SCALAR) == MOE_NONFINITE &&
                route(b, MOE_AUTO) == MOE_NONFINITE, "bad shifted score accepted");
    }
    b.k = 3;
    require(route(b, MOE_AUTO) == MOE_INVALID, "bad k accepted");
    b.k = 8; b.t = UINT32_MAX;
    require(route(b, MOE_AUTO) == MOE_INVALID, "index overflow accepted");
}

static const char *selected(void) {
    return moe_has_avx512f() ? "avx512f" : "scalar";
}

static int64_t now_ns(void) {
    struct timespec ts;
    require(clock_gettime(CLOCK_MONOTONIC, &ts) == 0, "clock unavailable");
    return ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

static double measure(Batch b, int backend) {
    uint32_t repeats = MAX_T / b.t;
    int64_t start = now_ns();
    for (uint32_t i = 0; i < repeats; ++i)
        require(route(b, backend) == MOE_OK, "timed routing failed");
    int64_t elapsed = now_ns() - start;
    require(elapsed > 0, "zero elapsed time");
    return elapsed / (1000.0 * repeats);
}

static int order(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static void benchmark(Batch b) {
    double samples[2][ROUNDS];
    for (int r = 0; r < ROUNDS; ++r) {
        for (int i = 0; i < 2; ++i) {
            int backend = (r + i) % 2;
            samples[backend][r] = measure(b, backend ? MOE_AUTO : MOE_SCALAR);
        }
    }
    for (int i = 0; i < 2; ++i)
        qsort(samples[i], ROUNDS, sizeof(double), order);
    double a = samples[0][ROUNDS/2], z = samples[1][ROUNDS/2];
    printf("%s\t%u\t%u\t%u\t%u\t%u\t0\t%.3f\t%.3f\t%.4f\t%.4f\t%.4f\n",
           selected(), b.t, b.e, b.k, b.capacity, b.t * b.k - b.scalar.offset[b.e],
           a, z, b.t / a, b.t / z, a / z);
}

int main(int argc, char **argv) {
    require(argc == 2 && (!strcmp(argv[1], "--bench") || !strcmp(argv[1], "--check")),
            "usage: bench --check | --bench");
    int timed = !strcmp(argv[1], "--bench");
    float *scores = malloc(MAX_T * MAX_E * sizeof(float));
    Storage *outputs = malloc(2 * sizeof(Storage));
    require(scores && outputs, "allocation failed");
    float bias[MAX_E];
    Batch b = {17, 8, 1, 0, scores, bias, view(outputs), view(outputs+1)};
    if (timed) {
        puts("backend\ttokens\texperts\tk\tcapacity\tdropped\tmismatches\tscalar_us"
             "\tselected_us\tscalar_mtok_s\tselected_mtok_s\tspeedup");
    } else {
        check_errors(b);
        uint32_t sizes[] = {8, 16, 64, 128};
        uint32_t capacities[] = {0, 1, 5, UINT32_MAX};
        for (unsigned j = 0; j < 4; ++j) {
            b.e = sizes[j];
            for (b.k = 1; b.k <= 8; b.k *= 2) {
                for (unsigned c = 0; c < 4; ++c) {
                    b.capacity = capacities[c];
                    for (unsigned p = 0; p < 5; ++p) check(b, p);
                }
            }
        }
    }
    for (b.e = 64; b.e <= 128; b.e *= 2) {
        for (b.k = 2; b.k <= 8; b.k *= 4) {
            for (b.t = 1024; b.t <= MAX_T; b.t *= 2) {
                b.capacity = b.t * b.k / b.e;
                check(b, 0);
                if (timed) benchmark(b);
            }
        }
    }
    if (!timed)
        printf("{\"backend\":\"%s\",\"cases\":%u,\"tokens\":%u,\"assignments\":%u,"
               "\"mismatches\":0,\"digest\":\"%016" PRIx64 "\"}\n",
               selected(), cases, tokens, assignments, digest);
    free(outputs);
    free(scores);
    return 0;
}
