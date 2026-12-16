#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "kernels.h"

enum { GROUPS = 65536, BACKENDS = 3 };
static const struct kernels *const methods[BACKENDS] = {&scalar, &avx2, &avx512f};
static int32_t books[MAX_BOOKS * DIM * MAX_ENTRIES], x[DIM], q[DIM];
static int32_t codes[MAX_BOOKS * GROUPS];

struct output {
    int32_t table[MAX_BOOKS * MAX_ENTRIES], y[GROUPS];
    int32_t dist[MAX_BOOKS * MAX_ENTRIES];
    size_t best[MAX_BOOKS];
};
static struct output ref, got;

static void require(int ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

static uint32_t rng = UINT32_C(0x92c565ab);

static uint32_t draw(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static int32_t coordinate(void)
{
    return (int32_t)(draw() % (2*LIMIT + 1)) - LIMIT;
}

static void generate(size_t n, size_t m, size_t g)
{
    static int32_t serial = 0;
    for (size_t j = 0; j < DIM; ++j) {
        x[j] = coordinate();
        q[j] = coordinate();
    }
    for (size_t b = 0; b < m; ++b) {
        int32_t *c = books + b*DIM*n;
        for (size_t i = 0; i < DIM*n; ++i)
            c[i] = coordinate();
        /* Make distinct books a construction invariant. */
        require(serial < LIMIT, "too many books");
        c[0] = ++serial;
        for (size_t h = 0; h < g; ++h)
            codes[b*g+h] = (int32_t)(draw() % n);
        codes[b*g] = 0;
        codes[(b+1)*g-1] = (int32_t)n - 1;
    }
}

/* A wider oracle expands the square and traverses ties in reverse order.
 * The matrix-vector product reconstructs each weight before multiplying. */
static void oracle(size_t n, size_t m, size_t g)
{
    for (size_t b = 0; b < m; ++b) {
        int64_t low = INT64_MAX;
        for (size_t k = n; k-- > 0;) {
            int64_t dot = 0, sq = 0;
            for (size_t j = 0; j < DIM; ++j) {
                int64_t v = books[(b*DIM+j)*n+k], t = q[j];
                dot += v * x[j];
                sq += v*v + t*t - 2*v*t;
            }
            ref.table[b*n+k] = (int32_t)dot;
            ref.dist[b*n+k] = (int32_t)sq;
            if (sq <= low) {
                low = sq;
                ref.best[b] = k;
            }
        }
    }
    for (size_t h = 0; h < g; ++h) {
        int64_t dot = 0;
        for (size_t j = 0; j < DIM; ++j) {
            int64_t w = 0;
            for (size_t b = 0; b < m; ++b)
                w += books[(b*DIM+j)*n + (size_t)codes[b*g+h]];
            dot += w * x[j];
        }
        ref.y[h] = (int32_t)dot;
    }
}

static void product(const struct kernels *ops, size_t n, size_t m, size_t g)
{
    for (size_t b = 0; b < m; ++b)
        ops->setup(n, books + b*DIM*n, x, got.table + b*n);
    ops->gemv(n, m, g, got.table, codes, got.y);
}

static uint64_t differences(const int32_t *a, const int32_t *b, size_t count)
{
    uint64_t result = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t delta = (uint32_t)a[i] ^ (uint32_t)b[i];
        if (delta != 0)
            result += (unsigned)__builtin_popcount(delta);
    }
    return result;
}

struct errors { uint64_t setup, gemv, nearest; };

static struct errors compare(const struct kernels *ops, size_t n, size_t m, size_t g)
{
    /* Initialise every output to an impossible value to expose skipped stores. */
    for (size_t i = 0; i < m*n; ++i)
        got.table[i] = got.dist[i] = INT32_MIN;
    for (size_t i = 0; i < g; ++i)
        got.y[i] = INT32_MIN;
    product(ops, n, m, g);
    uint64_t indices = 0;
    for (size_t b = 0; b < m; ++b) {
        got.best[b] = ops->nearest(n, books + b*DIM*n, q, got.dist + b*n);
        indices += (unsigned)__builtin_popcountll(got.best[b] ^ ref.best[b]);
    }
    return (struct errors){
        differences(got.table, ref.table, n*m),
        differences(got.y, ref.y, g),
        differences(got.dist, ref.dist, n*m) + indices
    };
}

static size_t checked_books, checked_groups, checked_entries;

static void verify_case(size_t n, size_t m, size_t g)
{
    oracle(n, m, g);
    for (int p = 0; p < BACKENDS; ++p) {
        const struct kernels *ops = methods[p];
        struct errors e = compare(ops, n, m, g);
        if (e.setup || e.gemv || e.nearest) {
            fprintf(stderr, "%s K=%zu M=%zu G=%zu differing bits "
                    "setup=%" PRIu64 " gemv=%" PRIu64 " nearest=%" PRIu64 "\n",
                    ops->name, n, m, g, e.setup, e.gemv, e.nearest);
            exit(EXIT_FAILURE);
        }
    }
    checked_books += m;
    checked_groups += g;
    checked_entries += m*n;
}

static void verify(void)
{
    for (size_t r = 0; r < 1024; ++r) {
        size_t g = 1009 + r % 32;
        generate(256, 2, g);
        verify_case(256, 2, g);
    }
    generate(65536, 1, GROUPS);
    verify_case(65536, 1, GROUPS);
    for (size_t n = 1; n <= 33; ++n) {
        generate(n, 2, 34-n);
        verify_case(n, 2, 34-n);
    }
    /* Extreme signed inputs, all ties, a tie crossing a lane boundary
     * and finally a unique minimum in the scalar tail. */
    enum { N = 33 };
    for (size_t j = 0; j < DIM; ++j)
        x[j] = q[j] = LIMIT;
    for (size_t i = 0; i < 2*DIM*N; ++i)
        books[i] = -LIMIT;
    for (size_t i = 0; i < 2*N; ++i)
        codes[i] = (int32_t)(i % N);
    verify_case(N, 2, N);
    for (size_t j = 0; j < DIM; ++j) {
        x[j] = -LIMIT;
        books[j*N+7] = books[j*N+16] = LIMIT;
    }
    verify_case(N, 2, N);
    for (size_t j = 0; j < DIM; ++j)
        books[j*N+32] = LIMIT;
    books[7] = books[16] = LIMIT-1;
    verify_case(N, 2, N);
    printf("scalar avx2 avx512f vs int64 oracle: %zu books, %zu entries, "
           "%zu groups, 0 differing bits\n", checked_books, checked_entries, checked_groups);
}

#ifdef TEST_MUTANTS
extern const struct kernels bad_scalar, bad_avx2, bad_avx512f;

static void mutations(void)
{
    const struct kernels *bad[] = {&bad_scalar, &bad_avx2, &bad_avx512f};
    generate(256, 2, 1027);
    oracle(256, 2, 1027);
    for (int p = 0; p < BACKENDS; ++p) {
        /* Activate only one mutated function in each comparison. */
        struct kernels ops = *methods[p];
        ops.setup = bad[p]->setup;
        uint64_t t = compare(&ops, 256, 2, 1027).setup;
        ops = *methods[p];
        ops.gemv = bad[p]->gemv;
        uint64_t y = compare(&ops, 256, 2, 1027).gemv;
        ops = *methods[p];
        ops.nearest = bad[p]->nearest;
        uint64_t d = compare(&ops, 256, 2, 1027).nearest;
        printf("%s mutant differing bits: negated activation=%" PRIu64
               " omitted book=%" PRIu64 " negated query=%" PRIu64 "\n", ops.name, t, y, d);
        require(t && y && d, "surviving native mutation");
    }
    printf("native mutations killed: %d/%d\n", BACKENDS*3, BACKENDS*3);
}
#endif

static void fixture(void)
{
    enum { N = 256, G = 19 };
    for (int j = 0; j < DIM; ++j) {
        x[j] = 17*j - 49;
        for (int b = 0; b < 2; ++b)
            for (int k = 0; k < N; ++k)
                books[(b*DIM+j)*N+k] = (k*k + 37*k*j + 97*b*(j+1) + 53*j) % 509 - 254;
    }
    for (int b = 0; b < 2; ++b)
        for (int h = 0; h < G; ++h)
            codes[b*G+h] = (47*h + 113*b + 29) % 256;
    for (int p = 0; p < BACKENDS; ++p) {
        const struct kernels *ops = methods[p];
        product(ops, N, 2, G);
        for (int h = 0; h < G; ++h) {
            for (int j = 0; j < DIM; ++j)
                q[j] = (71*h + 43*j + 17*h*j) % 521 - 260;
            printf("%s %d %" PRId32, ops->name, h, got.y[h]);
            for (size_t b = 0; b < 2; ++b) {
                size_t best = ops->nearest(N, books + b*DIM*N, q, got.dist);
                require(best < N, "invalid nearest index");
                printf(" %zu %" PRId32, best, got.dist[best]);
            }
            putchar('\n');
        }
    }
}

enum { TRIALS = 7 };

static clock_t median(clock_t a[TRIALS])
{
    for (size_t i = 1; i < TRIALS; ++i) {
        clock_t t = a[i];
        size_t j = i;
        while (j > 0 && a[j-1] > t) {
            a[j] = a[j-1];
            --j;
        }
        a[j] = t;
    }
    return a[TRIALS / 2];
}

static void benchmark_case(size_t n, size_t m, size_t g, int search)
{
    /* Search 2^23 codewords or produce 2^24 group outputs per trial. */
    size_t repetitions = search ? 8388608 / n : 16777216 / g;
    generate(n, m, g);
    verify_case(n, m, g);

    clock_t samples[BACKENDS][TRIALS];
    for (int trial = 0; trial < TRIALS; ++trial) {
        for (int r = 0; r < BACKENDS; ++r) {
            int p = (trial+r) % BACKENDS;
            const struct kernels *ops = methods[p];
            clock_t begin = clock();
            if (search) {
                for (size_t i = 0; i < repetitions; ++i)
                    got.best[0] = ops->nearest(n, books, q, got.dist);
            } else {
                for (size_t i = 0; i < repetitions; ++i)
                    product(ops, n, m, g);
            }
            clock_t end = clock();
            require(begin >= 0 && end > begin, "invalid CPU clock sample");
            samples[p][trial] = end-begin;
            if (search)
                require(got.best[0] == ref.best[0] && !differences(got.dist, ref.dist, n),
                        "bad benchmark distances");
            else
                require(!differences(got.y, ref.y, g), "bad benchmark product");
        }
    }

    if (search)
        printf("nearest (K=%zu, distances + first minimum)", n);
    else
        printf("LUT-GEMV (M=%zu, K=%zu, G=%zu, setup + lookup)", m, n, g);
    printf(", %zu calls/trial\n", repetitions);
    uint64_t baseline = 0;
    for (int p = 0; p < BACKENDS; ++p) {
        uint64_t ticks = (uint64_t)median(samples[p]);
        if (p == 0)
            baseline = ticks;
        /* Keep the raw median. Decimal values are rounded for display only. */
        uint64_t divisor = (uint64_t)CLOCKS_PER_SEC * repetitions;
        require(ticks <= (UINT64_MAX - divisor/2) / UINT64_C(1000000000),
                "trial too long for nanosecond conversion");
        uint64_t ns = (ticks * UINT64_C(1000000000) + divisor/2) / divisor;
        uint64_t speed = (1000 * baseline + ticks/2) / ticks;
        printf("  %-7s median %" PRIu64 " ticks, %" PRIu64 " ns/call, "
               "%" PRIu64 ".%03" PRIu64 "x scalar\n",
               methods[p]->name, ticks, ns, speed/1000, speed%1000);
    }
}

static void benchmark(void)
{
    printf("7 CPU-time trials, %" PRIu64 " ticks/s, d=8\n",
           (uint64_t)CLOCKS_PER_SEC);
    benchmark_case(256, 2, 1024, 0);
    benchmark_case(256, 2, 4096, 0);
    benchmark_case(65536, 1, 65536, 0);
    benchmark_case(256, 1, 1, 1);
    benchmark_case(65536, 1, 1, 1);
}

int main(int argc, char **argv)
{
    require(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f"),
            "verification requires AVX2 and AVX-512F");
    if (argc == 1) {
        verify();
#ifdef TEST_MUTANTS
        mutations();
#endif
    } else if (argc == 2 && strcmp(argv[1], "--fixture") == 0) {
        fixture();
    } else if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        benchmark();
    } else {
        require(0, "expected --fixture, --bench or no arguments");
    }
    return EXIT_SUCCESS;
}
