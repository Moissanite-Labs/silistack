#include "engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

struct rotations rot;
struct variances step;
struct triple { int c, s, d; };

static void require(int ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "native verification failed: %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static int gcd(int a, int b)
{
    while (b) {
        const int r = a % b;
        a = b;
        b = r;
    }
    return a;
}

static int sample(int i)
{
    if (i == -RADIUS) return -(1 << 22);
    if (i == RADIUS) return 1 << 22;
    return 1237*i*i*i + i;
}

static void rotation_row(size_t i, struct triple t, int x, int e)
{
    const int64_t a = t.c, b = t.s;
    /* Synthesize the witness in the sum/difference basis. */
    const int64_t sum = (a-b)*x + (a+b)*e;
    const int64_t diff = (a+b)*x + (b-a)*e;
    rot.x[i] = x;
    rot.e[i] = e;
    rot.a[i] = t.c;
    rot.b[i] = t.s;
    rot.d[i] = t.d;
    rot.xt[i] = (sum+diff)/2;
    rot.v[i] = (sum-diff)/2;
}

static void variance_row(size_t i, struct triple prev, struct triple curr, int k2)
{
    const int64_t p = prev.c*prev.c, q = prev.s*prev.s, r = prev.d*prev.d;
    const int64_t a = curr.c*curr.c, b = curr.s*curr.s, d = curr.d*curr.d;
    /* Independent loss numerator from the legs, without hypotenuses. */
    const int64_t loss = p*b - a*q;
    step.p2[i] = (int32_t)p;
    step.q2[i] = (int32_t)q;
    step.r2[i] = (int32_t)r;
    step.a2[i] = (int32_t)a;
    step.b2[i] = (int32_t)b;
    step.d2[i] = (int32_t)d;
    step.k2[i] = k2;
    step.posterior[i] = q*loss*d;
    step.beta[i] = r*loss*b;
    /* Squared residual coefficient, interpolated between the two endpoints. */
    step.drift[i] = q*((H-k2)*p*b + k2*q*a);
}

static void initialize(void)
{
    struct triple points[ANGLES];
    size_t count = 0, nr = 0, nv = 0;
    for (int d = 5; d <= 65; ++d)
        for (int a = 1; a < d; ++a)
            for (int b = 1; b < d; ++b)
                if (a*a + b*b == d*d && gcd(a,b) == 1) {
                    require(count < ANGLES, "angle capacity");
                    points[count++] = (struct triple){a, b, d};
                }
    require(count == ANGLES, "angle coverage");
    for (size_t i = 0; i < count; ++i) {
        for (int x = -RADIUS; x <= RADIUS; ++x)
            for (int e = -RADIUS; e <= RADIUS; ++e)
                rotation_row(nr++, points[i], sample(x), sample(e));
        for (size_t j = 0; j < count; ++j) {
            if (points[i].c*points[j].d <= points[j].c*points[i].d) continue;
            require(nv + ETA_DEN + 1 <= VARIANCES, "pair capacity");
            for (int k = 0; k <= ETA_DEN; ++k)
                variance_row(nv++, points[i], points[j], k*k);
        }
    }
    require(nr == ROTATIONS && nv == VARIANCES, "grid coverage");
}

/* Nine rows cover each position in an eight-lane batch and its scalar tail. */
static size_t corrupt(check_fn fn, int32_t **inputs, size_t ni,
                      int64_t **witnesses, size_t nw)
{
    size_t tests = 0;
    for (size_t lane = 0; lane < 9; ++lane) {
        for (size_t j = 0; j < ni; ++j) {
            inputs[j][lane] ^= 1;
            require(!fn(9), "missed input corruption");
            inputs[j][lane] ^= 1;
            ++tests;
        }
        for (size_t j = 0; j < nw; ++j) {
            for (int bit = 0; bit <= 48; bit += 48) {
                witnesses[j][lane] ^= INT64_C(1) << bit;
                require(!fn(9), "missed witness corruption");
                witnesses[j][lane] ^= INT64_C(1) << bit;
                ++tests;
            }
        }
    }
    return tests;
}

static size_t mutation_tests(struct backend cpu)
{
    int32_t *ri[] = {rot.x, rot.e, rot.a, rot.b, rot.d};
    int64_t *rw[] = {rot.xt, rot.v};
    int32_t *vi[] = {step.p2, step.q2, step.r2, step.a2, step.b2, step.d2, step.k2};
    int64_t *vw[] = {step.posterior, step.beta, step.drift};
    size_t tests = corrupt(cpu.rotation, ri, COUNT(ri), rw, COUNT(rw));
    tests += corrupt(cpu.variance, vi, COUNT(vi), vw, COUNT(vw));

    /* Recompute all dependent columns after corrupting the schedule.
       Each of these still satisfies the marginal and witness equalities. */
    const struct triple early = {4,3,5}, late = {3,4,5};
    for (size_t i = 0; i < 9; ++i) {
        variance_row(i, early, early, 0);
        require(!cpu.variance(9), "accepted zero posterior");
        variance_row(i, late, early, 0);
        require(!cpu.variance(9), "accepted reversed schedule");
        variance_row(i, early, late, -1);
        require(!cpu.variance(9), "accepted negative noise variance");
        variance_row(i, early, late, H+1);
        require(!cpu.variance(9), "accepted eta squared above one");
        variance_row(i, early, late, H);
        require(cpu.variance(9), "restored schedule");
        tests += 4;
    }
    initialize();
    return tests;
}

static void verify(struct backend cpu)
{
    for (size_t n = 0; n <= 17; ++n)
        require(cpu.rotation(n) && cpu.variance(n), "prefix or tail");
    require(cpu.rotation(ROTATIONS), "rotation");
    require(cpu.variance(VARIANCES), "posterior or DDIM variance");
    const size_t tests = mutation_tests(cpu);
    require(cpu.rotation(ROTATIONS) && cpu.variance(VARIANCES), "restored inputs");
    printf("native %s rotations=%d pairs=%d variances=%d differing_bits=0 "
           "mutations_rejected=%zu\n", cpu.name, ROTATIONS, PAIRS, VARIANCES, tests);
}

enum { ROUNDS = 9 };

static double measure(check_fn fn, size_t n)
{
    const size_t repeats = 1 + 2000000 / n;
    require(fn(n), "warm-up");
    const clock_t begin = clock();
    int ok = 1;
    for (size_t i = 0; i < repeats; ++i) ok &= fn(n);
    const clock_t end = clock();
    require(ok, "timed result");
    require(begin != (clock_t)-1 && end > begin, "CPU clock");
    return 1e9*(double)(end-begin)/CLOCKS_PER_SEC/(double)(repeats*n);
}

static int compare(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void benchmark(const struct backend *available, size_t count, int rotation)
{
    double times[3][ROUNDS];
    for (size_t trial = 0; trial < ROUNDS; ++trial) {
        for (size_t j = 0; j < count; ++j) {
            const size_t i = (trial+j) % count;
            const struct backend cpu = available[i];
            times[i][trial] = rotation ? measure(cpu.rotation, ROTATIONS)
                                       : measure(cpu.variance, VARIANCES);
        }
    }
    for (size_t i = 0; i < count; ++i) {
        qsort(times[i], ROUNDS, sizeof(double), compare);
        const double elapsed = times[i][ROUNDS/2];
        printf("bench %s %s median_ns_per_row=%.4f speedup=%.3fx\n",
               rotation ? "rotation" : "variance", available[i].name, elapsed,
               times[0][ROUNDS/2]/elapsed);
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench") != 0)) {
        fputs("usage: verifier [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    initialize();
    struct backend available[3];
    const size_t count = detect(available);
    printf("native dispatch=%s\n", available[count-1].name);
    for (size_t i = 0; i < count; ++i) verify(available[i]);
    if (argc == 2) {
        benchmark(available, count, 1);
        benchmark(available, count, 0);
    }
    return EXIT_SUCCESS;
}
