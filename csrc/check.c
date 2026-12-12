#include "kernel.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "check failed on line %d (%s)\n", __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static void check_projection(int isa, int schedule, int p, int wide) {
    enum { M = 5, K = 9, H = 37, N = 17 };
    int32_t x[M*K], a[K*H], b[H*N];
    int64_t out[8*M*N];
    int widths[8];
    int left = H;
    for (int r = 0; r < p - 1; ++r) {
        widths[r] = 1 + (r % 4);
        left -= widths[r];
    }
    widths[p - 1] = left;
    for (int i = 0; i < M*K; ++i)
        x[i] = (i % 13 - 6) * (wide ? 91001 : 97);
    for (int i = 0; i < K*H; ++i)
        a[i] = (i % 17 - 8) * (wide ? 17003 : 53);
    for (int i = 0; i < H*N; ++i)
        b[i] = i % 37 - 18;
    CHECK(tp_project(isa, schedule, p, M, K, H, N, widths, x, a, b, out) == TP_OK);
    CHECK(tp_verify(p, M, K, H, N, x, a, b, out) == TP_OK);
    out[p*M*N - 1] ^= 1;
    CHECK(tp_verify(p, M, K, H, N, x, a, b, out) == TP_MISMATCH);
}

static void check_reduction(int isa, int schedule, int p, int len) {
    int64_t v[8*67], expected[67] = {0};
    for (int i = 0; i < p*len; ++i) {
        v[i] = (i % 19 - 9) * INT64_C(8589934593) + i;
        expected[i % len] += v[i];
    }
    CHECK(tp_reduce(isa, schedule, p, len, v) == TP_OK);
    for (int i = 0; i < p*len; ++i)
        CHECK(v[i] == expected[i % len]);
}

static void check_boundaries(int isa) {
    int partition[] = {1, 1};
    int32_t a[] = {INT32_MIN, INT32_MIN};
    int32_t b[] = {-1, 0, 1, -1, 1, 0, 1, -1, 1};
    int64_t out[9];
    CHECK(tp_project(isa, TP_RING, 1, 1, 1, 1, 9, partition, a, a, b, out) == TP_OK);
    for (int i = 0; i < 9; ++i)
        CHECK(out[i] == b[i] * (INT64_C(1) << 62));
    CHECK(tp_project(isa, TP_TREE, 1, 1, 2, 1, 1, partition, a, a, b, out) == TP_RANGE);
    CHECK(tp_project(isa, TP_RING, 2, 1, 1, 2, 1, partition, a, a, b, out) == TP_RANGE);
    CHECK(tp_verify(2, 1, 1, 2, 1, a, a, b, out) == TP_RANGE);
    CHECK(tp_project(isa, TP_FLAT, 1, 1, 1, 2, 1, partition, b, b, b, out) == TP_INVALID);
    partition[0] = 0;
    CHECK(tp_project(isa, TP_FLAT, 2, 1, 1, 2, 1, partition, b, b, b, out) == TP_INVALID);
    CHECK(tp_verify(1, INT_MAX, 1, 1, INT_MAX, a, a, b, out) == TP_INVALID);
    CHECK(tp_project(isa, TP_TREE, 0, 1, 1, 1, 1, partition, a, a, b, out) == TP_INVALID);
    CHECK(tp_project(isa, TP_TREE, 1, 1, 1, 1, 1, NULL, a, a, b, out) == TP_INVALID);
    int64_t v[] = {7, INT64_MAX, 8, 1};
    CHECK(tp_reduce(isa, TP_TREE, 2, 2, v) == TP_RANGE);
    CHECK(v[0] == 7 && v[2] == 8);
    v[3] = 0;
    CHECK(tp_reduce(isa, TP_TREE, 2, 2, v) == TP_OK);
    CHECK(v[1] == INT64_MAX && v[3] == INT64_MAX);
    v[0] = INT64_MIN;
    CHECK(tp_reduce(isa, TP_RING, 1, 1, v) == TP_RANGE);
    CHECK(tp_reduce(isa, TP_RING, 1, 0, v) == TP_INVALID);
    CHECK(tp_reduce(isa, TP_RING, 1, 1, NULL) == TP_INVALID);
    CHECK(tp_reduce(isa, 3, 1, 1, v) == TP_INVALID);
}

static void self_test(void) {
    const int ranks[] = {1, 2, 3, 4, 8};
    const int lengths[] = {1, 4, 8, 13, 64, 67};
    int projections = 0, reductions = 0;
    CHECK(tp_supported(TP_SCALAR) && tp_supported(TP_AUTO) && !tp_supported(3));
    for (int isa = TP_AUTO; isa <= TP_AVX512F; ++isa) {
        if (!tp_supported(isa)) {
            int64_t v = 0;
            CHECK(tp_reduce(isa, TP_RING, 1, 1, &v) == TP_UNSUPPORTED);
            continue;
        }
        check_boundaries(isa);
        for (int s = TP_FLAT; s <= TP_RING; ++s) {
            for (size_t i = 0; i < sizeof(ranks) / sizeof(*ranks); ++i) {
                for (int wide = 0; wide <= 1; ++wide) {
                    check_projection(isa, s, ranks[i], wide);
                    ++projections;
                }
                for (size_t j = 0; j < sizeof(lengths) / sizeof(*lengths); ++j) {
                    check_reduction(isa, s, ranks[i], lengths[j]);
                    ++reductions;
                }
            }
        }
    }
    printf("native self-test passed projections=%d reductions=%d including auto\n",
           projections, reductions);
}

/* Each timed projection includes bounds, scratch space and the collective.
   Reduction timing includes restoring the input before each checked call. */
enum { P = 4, M = 32, K = 128, H = 256, N = 128, LEN = 16384, SAMPLES = 5 };
static const int widths[P] = {64, 64, 64, 64};
static int32_t x[M*K], w1[K*H], w2[H*N];
static int64_t out[P*M*N], input[P*LEN], reduced[P*LEN];

static int projection(int isa, int schedule) {
    return tp_project(isa, schedule, P, M, K, H, N, widths, x, w1, w2, out);
}

static int reduction(int isa, int schedule) {
    memcpy(reduced, input, sizeof(input));
    return tp_reduce(isa, schedule, P, LEN, reduced);
}

typedef int (*operation)(int isa, int schedule);

static double elapsed(operation run, int isa, int schedule, int iterations) {
    clock_t start = clock();
    for (int i = 0; i < iterations; ++i)
        CHECK(run(isa, schedule) == TP_OK);
    clock_t end = clock();
    CHECK(start != (clock_t)-1 && end != (clock_t)-1 && end >= start);
    return (double)(end - start) / CLOCKS_PER_SEC;
}

static double throughput(operation run, int isa, int schedule, double useful_ops) {
    int iterations = 1;
    while (elapsed(run, isa, schedule, iterations) < 0.025) {
        CHECK(iterations <= INT_MAX / 2);
        iterations *= 2;
    }
    double times[SAMPLES];
    for (int i = 0; i < SAMPLES; ++i) {
        double seconds = elapsed(run, isa, schedule, iterations);
        int j = i;
        while (j > 0 && times[j-1] > seconds) {
            times[j] = times[j-1];
            --j;
        }
        times[j] = seconds;
    }
    CHECK(times[SAMPLES / 2] > 0.0);
    return 1e-9 * iterations * useful_ops / times[SAMPLES / 2];
}

static void benchmark(void) {
    const char *names[] = {"scalar", "avx2", "avx512f"};
    for (int i = 0; i < M*K; ++i)
        x[i] = i % 131 - 65;
    for (int i = 0; i < K*H; ++i)
        w1[i] = i % 109 - 54;
    for (int i = 0; i < H*N; ++i)
        w2[i] = i % 113 - 56;
    for (int i = 0; i < P*LEN; ++i)
        input[i] = (i % 43 - 21) * INT64_C(4294967297);
    printf("ranks=%d m=%d k=%d h=%d n=%d reduction_length=%d samples=%d\n",
           P, M, K, H, N, LEN, SAMPLES);
    puts("schedule isa project_GMAC/s speedup reduce_Gadd/s speedup");
    for (int schedule = TP_TREE; schedule <= TP_RING; ++schedule) {
        double base_project = 0, base_reduce = 0;
        for (int isa = TP_SCALAR; isa <= TP_AVX512F; ++isa) {
            if (!tp_supported(isa))
                continue;
            double project = throughput(projection, isa, schedule, M*H*(K+N));
            CHECK(tp_verify(P, M, K, H, N, x, w1, w2, out) == TP_OK);
            double reduce = throughput(reduction, isa, schedule, (P-1)*LEN);
            for (int j = 0; j < LEN; ++j) {
                int64_t sum = 0;
                for (int r = 0; r < P; ++r)
                    sum += input[r*LEN + j];
                for (int r = 0; r < P; ++r)
                    CHECK(reduced[r*LEN + j] == sum);
            }
            if (isa == TP_SCALAR) {
                base_project = project;
                base_reduce = reduce;
            }
            printf("%s %s %.3f %.2fx %.3f %.2fx\n", schedule == TP_TREE ? "tree" : "ring",
                   names[isa], project, project/base_project, reduce, reduce/base_reduce);
        }
    }
}

int main(int argc, char **argv) {
    if (argc == 1) {
        self_test();
    } else if (argc == 2 && strcmp(argv[1], "bench") == 0) {
        benchmark();
    } else {
        fputs("usage: native [bench]\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
