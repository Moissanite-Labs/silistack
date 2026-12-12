#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct pair { int64_t x, y; };

static struct pair multiply(struct pair p, struct pair q)
{
    return (struct pair){p.x * q.x - p.y * q.y, p.x * q.y + p.y * q.x};
}

static int64_t dot(struct pair p, struct pair q)
{
    return p.x * q.x + p.y * q.y;
}

static struct pair power(struct pair base, int64_t exponent)
{
    struct pair z = {1, 0};
    for (int64_t j = 0; j < exponent; ++j)
        z = multiply(z, base);
    return z;
}

static void require(int ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", message);
        exit(EXIT_FAILURE);
    }
}

/* Evaluate the two barycentric weights independently at tau = t / d.
 * Both auxiliary rationals give 50 < 8*tau < 51 and 1608 < 256*tau
 * < 1609. Every integer X therefore has the same band in both runs. */
static int64_t project(int64_t x, int64_t s, int64_t t, int64_t d)
{
    const int64_t lo = 8 * t, hi = 256 * t, y = x * d;
    const int64_t clipped = y < lo ? lo : y > hi ? hi : y;
    return x * ((hi - clipped) + s * (clipped - lo));
}

static void reference(const struct inputs *in, struct outputs *out, size_t count)
{
    memset(out, 0x55, sizeof(*out));
    for (size_t i = 0; i < count; ++i) {
        const int64_t x = in->col[X][i], s = in->col[S][i];
        const int64_t z = project(x, s, 710, 113), w = project(x, s, 333, 53);
        out->col[BAND][i] = x <= 50 ? 0 : x <= 1608 ? 1 : 2;
        out->col[NUM][i] = z;
        out->col[DEN][i] = INT64_C(32768) * 248 * 710 * s;
        out->col[M_NUM][i] = in->col[M][i] * z;
        out->col[N_NUM][i] = in->col[N][i] * z;
        /* Solve z = 710 C + 113 D, w = 333 C + 53 D. Determinant 1. */
        out->col[COEFF_C][i] = 53 * z - 113 * w;
        out->col[COEFF_D][i] = 710 * w - 333 * z;

        const struct pair u = {in->col[U][i], in->col[V][i]};
        const struct pair a = {in->col[A][i], in->col[B][i]};
        const struct pair q = {in->col[QX][i], in->col[QY][i]};
        const struct pair k = {in->col[KX][i], in->col[KY][i]};
        /* Apply each complex factor twice instead of building a matrix. */
        const struct pair rq = multiply(u, multiply(u, q));
        const struct pair rk = multiply(a, multiply(a, k));
        const int64_t rd = dot(u, u), sd = dot(a, a);
        out->col[RX][i] = rq.x;
        out->col[RY][i] = rq.y;
        out->col[RD][i] = rd;
        out->col[SX][i] = rk.x;
        out->col[SY][i] = rk.y;
        out->col[SD][i] = sd;
        require(dot(rq, rq) == rd * rd * dot(q, q), "query norm");
        require(dot(rk, rk) == sd * sd * dot(k, k), "key norm");

        /* Pull the key rotation back onto the query as a conjugate. */
        const struct pair offset = multiply(u, (struct pair){a.x, -a.y});
        const struct pair relative = multiply(multiply(offset, offset), q);
        out->col[DOT_NUM][i] = dot(relative, k);
        out->col[DOT_DEN][i] = dot(offset, offset);
        require(dot(relative, k) == dot(rq, rk), "relative dot");
        require(dot(offset, offset) == rd * sd, "relative denominator");
    }
}

static const struct engine *available[MAX_ENGINES];
static size_t n_engines, lanes;

static void verify_batch(const struct inputs *in, size_t count)
{
    struct outputs want, actual;
    reference(in, &want, count);
    for (size_t e = 0; e < n_engines; ++e) {
        const struct engine *engine = available[e];
        memset(&actual, 0x55, sizeof(actual));
        engine->run(in, &actual, count);
        /* Include the unwritten tail in every comparison. */
        if (memcmp(&want, &actual, sizeof(actual)) != 0) {
            for (size_t j = 0; j < OUTPUTS; ++j) {
                for (size_t i = 0; i < CAPACITY; ++i) {
                    if (actual.col[j][i] != want.col[j][i]) {
                        fprintf(stderr, "FAIL %s field=%zu lane=%zu got=%" PRId64
                                " expected=%" PRId64 "\n", engine->name, j, i,
                                actual.col[j][i], want.col[j][i]);
                        exit(EXIT_FAILURE);
                    }
                }
            }
            require(0, "unexpected object representation");
        }
    }
    memset(&actual, 0x55, sizeof(actual));
    require(evaluate(in, &actual, count) == available[n_engines - 1], "dispatch");
    require(memcmp(&actual, &want, sizeof(actual)) == 0, "dispatch output");
    lanes += count;
}

static void fill_vectors(struct inputs *in, size_t i, int64_t seed)
{
    in->col[U][i] = (seed * 29 + 17) % 2049 - 1024;
    in->col[V][i] = (seed * 137 + 577) % 2049 - 1024;
    in->col[A][i] = (seed * 37 + 812) % 2049 - 1024;
    in->col[B][i] = (seed * 43 + 1452) % 2049 - 1024;
    if (!in->col[U][i] && !in->col[V][i])
        in->col[U][i] = 1;
    if (!in->col[A][i] && !in->col[B][i])
        in->col[B][i] = 1;
    in->col[QX][i] = (seed * 31 + 81) % 511 - 255;
    in->col[QY][i] = (seed * 71 + 378) % 511 - 255;
    in->col[KX][i] = (seed * 125 + 191) % 511 - 255;
    in->col[KY][i] = (seed * 23 + 74) % 511 - 255;
}

static void sample(struct inputs *in)
{
    static const int64_t edges[] = {50, 51, 1608, 1609, 32768, 1};
    for (size_t i = 0; i < CAPACITY; ++i) {
        in->col[X][i] = i < 16 ? 32768 >> i : (int64_t)(i * 127 % 32768) + 1;
        in->col[S][i] = i < 16 ? 32 : 2 + i % 63;
        in->col[M][i] = 131072;
        in->col[N][i] = 131073;
        fill_vectors(in, i, (int64_t)i);
    }
    for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); ++i) {
        in->col[X][16 + i] = edges[i];
        in->col[S][16 + i] = 64;
        in->col[M][16 + i] = 262144;
        in->col[N][16 + i] = 0;
    }
    for (size_t j = U; j < INPUTS; ++j) {
        const int64_t bound = j <= B ? 1024 : 255;
        in->col[j][20] = bound;
        in->col[j][21] = -bound;
    }
}

static void dump(void)
{
    struct inputs in;
    struct outputs out;
    sample(&in);
    require(evaluate(&in, &out, CAPACITY) != NULL, "sample");
    for (size_t i = 0; i < CAPACITY; ++i) {
        for (size_t j = 0; j < INPUTS; ++j)
            printf("%" PRId64 "\t", in.col[j][i]);
        for (size_t j = 0; j < OUTPUTS; ++j)
            printf("%" PRId64 "%c", out.col[j][i], j + 1 == OUTPUTS ? '\n' : '\t');
    }
}

static void invalid_cases(struct inputs *in)
{
    struct outputs out, original;
    memset(&out, 0x55, sizeof(out));
    memset(&original, 0x55, sizeof(original));
    require(!evaluate(NULL, &out, 1) && !evaluate(in, NULL, 1) &&
            !evaluate(in, &out, CAPACITY + 1), "invalid buffer");
    const int64_t lo[] = {1, 2, 0, 0, -1024, -1024, -1024, -1024, -255, -255, -255, -255};
    const int64_t hi[] = {32768, 64, 262144, 262144, 1024, 1024, 1024, 1024, 255, 255, 255, 255};
    for (size_t j = 0; j < INPUTS; ++j) {
        const int64_t saved = in->col[j][7];
        const int64_t bad[] = {lo[j] - 1, hi[j] + 1, INT64_MIN, INT64_MAX};
        for (size_t b = 0; b < sizeof(bad) / sizeof(bad[0]); ++b) {
            in->col[j][7] = bad[b];
            require(!evaluate(in, &out, 8), "invalid component");
        }
        in->col[j][7] = saved;
    }
    in->col[U][7] = in->col[V][7] = 0;
    require(!evaluate(in, &out, 8), "zero query rotation");
    in->col[U][7] = 1;
    in->col[A][7] = in->col[B][7] = 0;
    require(!evaluate(in, &out, 8), "zero key rotation");
    require(memcmp(&out, &original, sizeof(out)) == 0, "write on invalid input");
}

static void grid(int64_t scale, int emit)
{
    struct inputs in;
    struct outputs out;
    int64_t row = (scale - 2) * 32768;
    for (int64_t start = 1; start <= 32768; start += CAPACITY) {
        for (size_t i = 0; i < CAPACITY; ++i, ++row) {
            in.col[X][i] = start + (int64_t)i;
            in.col[S][i] = scale;
            in.col[M][i] = row % 262145;
            in.col[N][i] = 262144 - in.col[M][i];
            fill_vectors(&in, i, row);
        }
        verify_batch(&in, CAPACITY);
        if (emit) {
            require(evaluate(&in, &out, CAPACITY) != NULL, "grid dispatch");
            for (size_t i = 0; i < CAPACITY; ++i)
                printf("%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64
                       "\t%" PRId64 "\t%" PRId64 "\n", in.col[X][i], out.col[BAND][i],
                       out.col[NUM][i], out.col[DEN][i], out.col[COEFF_C][i], out.col[COEFF_D][i]);
        }
    }
}

/* For these high frequencies the step parameter is theta'/2 = 1/2^(j+1).
 * Powers of (2^(j+1) + i) give exact rotation inputs within the lane bounds. */
static size_t powers(void)
{
    struct inputs in;
    size_t i = 0;
    const int64_t limit[] = {8, 4, 3, 2, 1};
    for (int j = 0; j < 5; ++j) {
        const struct pair base = {2 << j, 1};
        for (int64_t m = 0; m <= limit[j]; ++m) {
            for (int64_t n = 0; n <= limit[j]; ++n) {
                fill_vectors(&in, i, (int64_t)i);
                const struct pair u = power(base, m), a = power(base, n);
                in.col[X][i] = 32768 >> j;
                in.col[S][i] = 32;
                in.col[M][i] = m;
                in.col[N][i] = n;
                in.col[U][i] = u.x;
                in.col[V][i] = u.y;
                in.col[A][i] = a.x;
                in.col[B][i] = a.y;
                const struct pair z = multiply(u, (struct pair){a.x, -a.y});
                struct pair diff = power(base, m >= n ? m - n : n - m);
                if (m < n)
                    diff.y = -diff.y;
                const int64_t factor = m < n ? dot(u, u) : dot(a, a);
                require(z.x == diff.x * factor && z.y == diff.y * factor, "offset power");
                ++i;
            }
        }
    }
    verify_batch(&in, i);
    return i;
}

static void verify(void)
{
    struct inputs in;
    sample(&in);
    for (size_t i = CAPACITY + 1; i > 0; --i)
        verify_batch(&in, i - 1);
    invalid_cases(&in);
    for (int64_t s = 2; s <= 64; ++s)
        grid(s, 0);
    const size_t cases = powers();
    printf("native PASS engines=");
    for (size_t e = 0; e < n_engines; ++e)
        printf("%s%s", e ? "," : "", available[e]->name);
    printf(" dispatch=%s lanes=%zu powers=%zu fields=%d bits_per_engine=%" PRIu64
           " differing_bits=0\n", available[n_engines - 1]->name, lanes, cases,
           OUTPUTS, (uint64_t)lanes * OUTPUTS * 64);
}

enum { TRIALS = 7, WIDTH = 128, REPEATS = 32768 };

static void benchmark(void)
{
    struct inputs in;
    struct outputs out, want;
    uint64_t times[MAX_ENGINES][TRIALS];
    sample(&in);
    require(evaluate(&in, &out, WIDTH) != NULL, "benchmark input");
    reference(&in, &want, WIDTH);
    for (size_t t = 0; t < TRIALS; ++t) {
        for (size_t step = 0; step < n_engines; ++step) {
            const size_t e = (t + step) % n_engines;
            const struct engine *engine = available[e];
            memset(&out, 0x55, sizeof(out));
            engine->run(&in, &out, WIDTH);
            const clock_t start = clock();
            for (size_t rep = 0; rep < REPEATS; ++rep)
                engine->run(&in, &out, WIDTH);
            const clock_t end = clock();
            require(start != (clock_t)-1 && end != (clock_t)-1 && end > start, "CPU clock");
            require(memcmp(&out, &want, sizeof(out)) == 0, "benchmark output");
            const uint64_t ticks = (uint64_t)(end - start);
            size_t j = t;
            while (j > 0 && times[e][j - 1] > ticks) {
                times[e][j] = times[e][j - 1];
                --j;
            }
            times[e][j] = ticks;
        }
    }
    printf("benchmark trials=%d lanes_per_trial=%d clock=process_cpu\n", TRIALS, WIDTH * REPEATS);
    for (size_t e = 0; e < n_engines; ++e) {
        const uint64_t median = times[e][TRIALS / 2];
        const uint64_t ns = median * UINT64_C(1000000000) / CLOCKS_PER_SEC;
        const uint64_t ratio = (1000 * times[0][TRIALS / 2] + median / 2) / median;
        printf("%s median_cpu_ns=%" PRIu64 " speedup=%" PRIu64 ".%03" PRIu64 "x\n",
               available[e]->name, ns, ratio / 1000, ratio % 1000);
    }
}

int main(int argc, char **argv)
{
    n_engines = engines(available);
    if (argc == 1)
        verify();
    else if (argc == 2 && strcmp(argv[1], "--bench") == 0)
        benchmark();
    else if (argc == 2 && strcmp(argv[1], "--dump") == 0)
        dump();
    else if (argc == 2 && strcmp(argv[1], "--grid") == 0)
        grid(32, 1);
    else {
        fputs("expected no arguments, --bench, --dump or --grid\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
