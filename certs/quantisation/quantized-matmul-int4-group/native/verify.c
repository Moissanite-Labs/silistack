#define _POSIX_C_SOURCE 200809L
#include "gemm.h"

#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void fail(const char *why)
{
    fprintf(stderr, "native error: %s\n", why);
    exit(EXIT_FAILURE);
}

static int next_char(void)
{
    int c;
    do {
        c = getchar();
    } while (isspace(c));
    if (ferror(stdin))
        fail("input read failed");
    return c;
}

/* Validate before narrowing. No input field needs magnitude 2^63. */
static int64_t number(int64_t low, int64_t high)
{
    int c = next_char(), negative = c == '-';
    if (negative)
        c = getchar();
    if (!isdigit(c))
        fail("expected decimal integer");
    int64_t x = 0;
    do {
        int d = c - '0';
        if (x > (INT64_MAX - d) / 10)
            fail("integer overflow");
        x = 10 * x + d;
        c = getchar();
    } while (isdigit(c));
    if (c != EOF && !isspace(c))
        fail("invalid token");
    if (negative)
        x = -x;
    if (x < low || x > high)
        fail("integer out of range");
    return x;
}

static void read_case(Problem *p, Output *oracle)
{
    p->m = (int)number(1, DIM);
    p->n = (int)number(1, DIM);
    p->k = (int)number(1, K_MAX);
    p->g = (int)number(32, 128);
    if (p->g != 32 && p->g != 64 && p->g != 128)
        fail("unsupported group size");
    p->za = (int)number(-128, 127);
    for (int j = 0; j < p->m * p->k; ++j)
        p->a[j] = (int8_t)number(-128, 127);
    int stride = (p->k + 1) / 2;
    for (int j = 0; j < p->n * stride; ++j) {
        p->packed[j] = (uint8_t)number(0, 255);
        if (p->k % 2 && (j + 1) % stride == 0 && p->packed[j] > 15)
            fail("nonzero padding");
    }
    int count = p->n * groups(p);
    for (int j = 0; j < count; ++j)
        p->z[j] = (int32_t)number(0, 15);
    for (int j = 0; j < count; ++j)
        p->scale[j] = (int32_t)number(1, SCALE_MAX);
    for (int j = 0; j < p->m * count; ++j)
        oracle->partial[j] = (int32_t)number(INT32_MIN, INT32_MAX);
    int64_t limit = (int64_t)p->k * 255 * 15 * SCALE_MAX;
    for (int j = 0; j < p->m * p->n; ++j)
        oracle->total[j] = number(-limit, limit);
}

static int equal(const Problem *p, const Output *x, const Output *y)
{
    size_t cells = (size_t)(p->m * p->n);
    return memcmp(x->partial, y->partial, cells * (size_t)groups(p) * sizeof(int32_t)) == 0
        && memcmp(x->total, y->total, cells * sizeof(int64_t)) == 0;
}

/* A control with two distinct full groups, one odd tail, and totals above
   2^32. Derive its expected values directly from the centered pairs. */
static int mutations(Engine engine, int g)
{
    Problem control = {.m=1, .n=1, .k=2*g+1, .g=g, .za=-128,
                       .z={2,14,5}, .scale={1000000,999999,999998}};
    for (int t = 0; t < g; ++t) {
        control.a[2*t] = 127;
        control.a[2*t+1] = -127;
        control.packed[t] = 0x1f;
    }
    control.a[2*g] = 127;
    control.packed[g] = 15;
    Output ref = {.partial={g/2 * (255*13-1), g/2 * (255-13), 255*10}};
    ref.total[0] = INT64_C(1000000) * ref.partial[0]
                 + INT64_C(999999) * ref.partial[1]
                 + INT64_C(999998) * ref.partial[2];

    enum Fault {
        CLEAN, LOW, HIGH, TAIL, SIGN, ZA, ZG, SCALE, PARTIAL_BIT, TOTAL_BIT,
        CROSS_TERM, PADDED_LENGTH, NARROW_PARTIAL, NARROW_TOTAL, END
    };
    for (int fault = CLEAN; fault < END; ++fault) {
        Problem p = control;
        Output got;
        switch (fault) {
        case LOW:   p.packed[0] ^= 1; break;
        case HIGH:  p.packed[g-1] ^= 16; break;
        case TAIL:  p.packed[g] ^= 8; break;
        case SIGN:  p.a[1] = 1; break;
        case ZA:    p.za = 0; break;
        case ZG:    p.z[1] = 0; break;
        case SCALE: p.scale[2] = 1; break;
        }
        gemm(&p, engine.dot, &got);
        switch (fault) {
        case PARTIAL_BIT: got.partial[2] ^= 1; break;
        case TOTAL_BIT:   got.total[0] ^= INT64_C(1) << 40; break;
        case CROSS_TERM:  got.partial[0] -= g * p.za * p.z[0]; break;
        case PADDED_LENGTH: got.partial[2] += (g-1) * p.za * p.z[2]; break;
        case NARROW_PARTIAL:
            got.partial[0] = (got.partial[0] + 32768) % 65536 - 32768;
            break;
        case NARROW_TOTAL: {
            int64_t half = INT64_C(1) << 31;
            got.total[0] = (got.total[0] + half) % (2*half) - half;
            break;
        }
        }
        if (equal(&control, &got, &ref) != (fault == CLEAN)) {
            fprintf(stderr, "%s g=%d fault=%d\n", engine.name, g, fault);
            fail("mutation control failed");
        }
    }
    return END - 1;
}

static void check_engines(const Engine *engines, int count, const Problem *p,
                          const Output *oracle, int trial)
{
    Output got;
    for (int i = count-1; i >= 0; --i) {
        memset(&got, 0xa5, sizeof got);
        gemm(p, engines[i].dot, &got);
        if (!equal(p, oracle, &got)) {
            fprintf(stderr, "%s case=%d M=%d N=%d K=%d G=%d\n",
                    engines[i].name, trial, p->m, p->n, p->k, p->g);
            fail("oracle mismatch");
        }
    }
}

/* Exercise every legal K with non-square strides, then the full capacity.
   Center each original nibble before packing and scale each term directly. */
static void sweep(const Engine *engines, int count)
{
    int cases = 0, partials = 0, cells = 0;
    for (int g = 32; g <= 128; g *= 2) {
        for (int k = 1; k <= K_MAX + 1; ++k) {
            int full = k > K_MAX;
            Problem p = {.m=full ? DIM : 2, .n=full ? DIM : 3, .k=full ? K_MAX : k,
                         .g=g, .za=(31*k + g) % 256 - 128};
            Output ref = {0};
            int ng = 1 + (p.k-1)/g, stride = (p.k+1)/2;
            for (int c = 0; c < p.n * ng; ++c) {
                p.z[c] = (7*c + k/16) % 16;
                p.scale[c] = 1 + (1237*c + 7919*k) % SCALE_MAX;
            }
            for (int t = 0; t < p.k; ++t) {
                for (int i = 0; i < p.m; ++i)
                    p.a[i*p.k+t] = (int8_t)((3*k + 49*t + 7*i + 13) % 256 - 128);
                for (int j = 0; j < p.n; ++j) {
                    int q = (9*k + 5*t + 7*j + t/16) % 16;
                    int c = j*ng + t/g;
                    for (int i = 0; i < p.m; ++i) {
                        int cell = i*p.n + j;
                        int product = (p.a[i*p.k+t] - p.za) * (q - p.z[c]);
                        ref.partial[cell*ng + t/g] += product;
                        ref.total[cell] += (int64_t)product * p.scale[c];
                    }
                    p.packed[j*stride + t/2] |= (uint8_t)(q << (4*(t%2)));
                }
            }
            check_engines(engines, count, &p, &ref, ++cases);
            cells += p.m * p.n;
            partials += p.m * p.n * ng;
        }
    }
    printf("native sweep cases=%d partials=%d totals=%d differing_bits=0\n", cases, partials, cells);
}

static void verify(const Engine *engines, int count)
{
    int cases = (int)number(1, INT_MAX);
    int64_t partials = 0, cells = 0;
    for (int trial = 0; trial < cases; ++trial) {
        Problem p;
        Output oracle;
        read_case(&p, &oracle);
        check_engines(engines, count, &p, &oracle, trial+1);
        cells += p.m * p.n;
        partials += p.m * p.n * groups(&p);
    }
    if (next_char() != EOF)
        fail("trailing tokens");

    int detected = 0;
    for (int i = 0; i < count; ++i) {
        for (int g = 32; g <= 128; g *= 2)
            detected += mutations(engines[i], g);
    }
    printf("native cases=%d partials=%" PRId64 " totals=%" PRId64 " engines=", cases, partials, cells);
    for (int i = 0; i < count; ++i)
        printf("%s%s", i ? "," : "", engines[i].name);
    printf(" dispatch=%s differing_bits=0 mutations_rejected=%d\n", engines[count-1].name, detected);
    sweep(engines, count);
}

static double seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        fail("clock unavailable");
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int compare(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void bench(const Engine *engines, int count)
{
    enum { ROUNDS = 9, REPS = 64 };
    Problem p = {.m=DIM, .n=DIM, .k=K_MAX, .za=-17};
    for (int t = 0; t < p.m * p.k; ++t)
        p.a[t] = (int8_t)((73*t + 31*(t/256) + 17) % 256 - 128);
    for (int t = 0; t < p.n * (p.k/2); ++t)
        p.packed[t] = (uint8_t)(107*t + 37*(t/256) + 23);
    for (int t = 0; t < p.n * GROUPS; ++t) {
        p.z[t] = (5*t+3) % 16;
        p.scale[t] = 1 + 1753*t;
    }

    /* Rotating order, one warmup per engine, full GEMM including row/column
       sums. Volatile indirect calls keep all repetitions in the timed loop. */
    void (*volatile run)(const Problem *, RawDot, Output *) = gemm;
    printf("bench M=%d N=%d K=%d samples=%d reps=%d\n", p.m, p.n, p.k, ROUNDS, REPS);
    for (p.g = 32; p.g <= 128; p.g *= 2) {
        double samples[MAX_ENGINES][ROUNDS];
        Output ref, result;
        gemm(&p, engines[0].dot, &ref);
        for (int r = -1; r < ROUNDS; ++r) {
            for (int j = 0; j < count; ++j) {
                int i = (j + r + count) % count;
                double start = seconds();
                for (int k = 0; k < (r < 0 ? 1 : REPS); ++k)
                    run(&p, engines[i].dot, &result);
                double elapsed = seconds() - start;
                if (!equal(&p, &ref, &result))
                    fail("benchmark mismatch");
                if (r >= 0)
                    samples[i][r] = elapsed * 1e6 / REPS;
            }
        }
        for (int i = 0; i < count; ++i) {
            qsort(samples[i], ROUNDS, sizeof(double), compare);
            double median = samples[i][ROUNDS/2];
            if (median <= 0)
                fail("invalid time measurement");
            printf("G=%d %s median_us=%.3f speedup=%.3fx\n",
                   p.g, engines[i].name, median, samples[0][ROUNDS/2] / median);
        }
    }
}

int main(int argc, char **argv)
{
    Engine engines[MAX_ENGINES];
    int count = detect(engines);
    if (argc == 1)
        verify(engines, count);
    else if (argc == 2 && strcmp(argv[1], "--bench") == 0)
        bench(engines, count);
    else
        fail("usage: gemm [--bench]");
    return EXIT_SUCCESS;
}
