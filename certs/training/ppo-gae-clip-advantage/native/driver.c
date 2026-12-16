#include "rollout.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ADV, CLIP, DUAL, OUTSIDE, CLIPPED, ACTIVE, FIELDS };
enum { PATHS = 3, TRIALS = 7, REPEATS = 2048 };
static const char *const labels[FIELDS] = {
    "advantage", "clip", "dual", "outside", "clipped", "active"
};

typedef struct {
    const char *name;
    gae_fn *gae;
    ppo_fn *ppo;
} engine;

static const engine paths[PATHS] = {
    {"scalar", gae_scalar, ppo_scalar},
    {"AVX2", gae_avx2, ppo_avx2},
    {"AVX-512F", gae_avx512, ppo_avx512}
};

typedef struct {
    size_t n, steps;
    int32_t p, q, scale, eps, cap;
    int32_t *delta, *ratio;
    int32_t *output[PATHS][FIELDS];
} batch;

static void fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(2);
}

static int32_t *buffer(size_t count)
{
    /* Keep exact allocation lengths for the sanitised tail tests. The
     * benchmark uses full cache lines, aligned equally for every path. */
    const size_t bytes = count * sizeof(int32_t);
    int32_t *data = bytes % 64 ? malloc(bytes) : aligned_alloc(64, bytes);
    if (!data)
        fail("allocation failed");
    return data;
}

static uint32_t sample(uint32_t *seed)
{
    uint32_t x = *seed;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *seed = x;
    return x;
}

static batch prepare(size_t n, size_t steps, int32_t p, int32_t q, int32_t eps)
{
    const size_t count = n * steps;
    batch b = {n, steps, p, q, 100, eps, 300, buffer(count), buffer(count), {{NULL}}};
    uint32_t seed = UINT32_C(0x138ac06d) ^ (uint32_t)n;
    for (size_t i = 0; i < count; ++i) {
        b.delta[i] = (int32_t)(sample(&seed) % 33u) - 16;
        switch (sample(&seed) % 16u) {
        case 0: b.ratio[i] = b.scale - eps; break;
        case 1: b.ratio[i] = b.scale + eps; break;
        case 2: b.ratio[i] = b.cap; break;
        case 3: b.ratio[i] = 0; break;
        default: b.ratio[i] = (int32_t)(sample(&seed) % 513u);
        }
    }
    if (!valid(n, steps, p, q, b.scale, eps, b.cap, b.delta, b.ratio))
        fail("generated batch outside the arithmetic domain");
    for (size_t k = 0; k < PATHS; ++k) {
        for (size_t f = 0; f < FIELDS; ++f) {
            b.output[k][f] = buffer(count);
            memset(b.output[k][f], (int)k + 1, count * sizeof(int32_t));
        }
    }
    return b;
}

static void release(batch *b)
{
    free(b->delta);
    free(b->ratio);
    for (size_t k = 0; k < PATHS; ++k)
        for (size_t f = 0; f < FIELDS; ++f)
            free(b->output[k][f]);
}

static void run_gae(const batch *b, size_t k)
{
    paths[k].gae(b->n, b->steps, b->p, b->q, b->delta, b->output[k][ADV]);
}

static void run_ppo(const batch *b, size_t k)
{
    int32_t *const *out = b->output[k];
    paths[k].ppo(b->n*b->steps, b->scale, b->eps, b->cap, b->ratio, out[ADV],
                 out[CLIP], out[DUAL], out[OUTSIDE], out[CLIPPED], out[ACTIVE]);
}

static void run_both(const batch *b, size_t k)
{
    run_gae(b, k);
    run_ppo(b, k);
}

static void compare(const batch *b)
{
    const size_t count = b->n * b->steps;
    for (size_t k = 1; k < PATHS; ++k) {
        for (size_t f = 0; f < FIELDS; ++f) {
            const int32_t *s = b->output[0][f], *v = b->output[k][f];
            if (memcmp(s, v, count * sizeof *s) != 0) {
                size_t i = 0;
                while (s[i] == v[i])
                    ++i;
                fprintf(stderr, "MISMATCH %s %s at t=%zu trajectory=%zu "
                        "scalar=%" PRId32 " vector=%" PRId32 "\n",
                        labels[f], paths[k].name, i/b->n, i%b->n, s[i], v[i]);
                exit(1);
            }
        }
    }
}

static void check_domain(void)
{
    const int32_t one[] = {1, 1}, zero[] = {0, 0}, negative[] = {-1};
    const int32_t largest[] = {INT32_MAX}, smallest[] = {INT32_MIN};
    const int32_t two[] = {2};
    if (!valid(1, 1, 0, 1, 2, 1, 3, one, largest) ||
        valid(0, 1, 0, 1, 2, 1, 3, one, one) ||
        valid(SIZE_MAX, 2, 0, 1, 2, 1, 3, one, one) ||
        valid(1, 1, 0, 0, 2, 1, 3, one, one) ||
        valid(1, 1, 2, 1, 2, 1, 3, one, one) ||
        valid(1, 1, 0, 1, 2, 2, 3, one, one) ||
        valid(1, 1, 0, 1, 2, 1, 2, one, one) ||
        valid(1, 1, 0, 1, INT32_MAX-1, 2, INT32_MAX, one, one) ||
        valid(1, 1, 0, 1, 2, 1, 3, smallest, one) ||
        valid(1, 1, 0, 1, 2, 1, 3, one, negative) ||
        valid(1, 1, 0, 1, 2, 1, 3, two, largest) ||
        valid(1, 2, 1, INT32_MAX, 2, 1, 3, one, zero))
        fail("domain guard regression");
    const int32_t zeros[33] = {0};
    if (!valid(1, 31, 1, 2, 2, 1, 3, zeros, zeros) ||
        valid(1, 32, 1, 2, 2, 1, 3, zeros, zeros))
        fail("denominator power guard regression");
}

static void verify(void)
{
    check_domain();
    size_t trajectories = 0, samples = 0, outside = 0, clipped = 0, active = 0;
    const int32_t p[] = {0, 1, 1, 2, 3, 4}, q[] = {1, 1, 2, 3, 4, 4};
    /* Odd step counts give every possible tail for both kernels. Include
     * short rows with no complete vector and longer ones with many. */
    for (size_t j = 0; j < 32; ++j) {
        const size_t n = j < 16 ? j+1 : 4096+j-16;
        batch b = prepare(n, j < 16 ? 1 : 7, p[j%6], q[j%6], j%5 ? 20 : 0);
        for (size_t k = 0; k < PATHS; ++k)
            run_both(&b, k);
        compare(&b);
        for (size_t i = 0; i < n*b.steps; ++i) {
            outside += (size_t)b.output[0][OUTSIDE][i];
            clipped += (size_t)b.output[0][CLIPPED][i];
            active += (size_t)b.output[0][ACTIVE][i];
        }
        trajectories += n;
        samples += n*b.steps;
        release(&b);
    }
    if (!(0 < clipped && clipped < outside && outside < samples &&
          0 < active && active + clipped < samples))
        fail("insufficient mask coverage");
    printf("scalar / AVX2 / AVX-512F: %zu trajectories, %zu samples, "
           "%zu compared bits, 0 differing bits\n", trajectories, samples,
           samples * FIELDS * (PATHS-1) * 32);
    printf("outside %zu/%zu, clipped %zu/%zu, active %zu/%zu\n",
           outside, samples, clipped, samples, active, samples);
}

static int order(const void *left, const void *right)
{
    const clock_t a = *(const clock_t *)left, b = *(const clock_t *)right;
    return (a > b) - (a < b);
}

static void measure(const batch *b, const char *name,
                    void (*run)(const batch *, size_t))
{
    clock_t times[PATHS][TRIALS];
    for (size_t j = 0; j < TRIALS; ++j) {
        for (size_t i = 0; i < PATHS; ++i) {
            const size_t k = (i+j) % PATHS;
            run(b, k);
            const clock_t begin = clock();
            for (size_t rep = 0; rep < REPEATS; ++rep)
                run(b, k);
            const clock_t end = clock();
            if (begin == (clock_t)-1 || end == (clock_t)-1 || end <= begin)
                fail("CPU timer unavailable or too coarse");
            times[k][j] = end - begin;
        }
        compare(b);
    }
    /* Timing is the only non-integer calculation in this driver. */
    printf("%s", name);
    for (size_t k = 0; k < PATHS; ++k) {
        qsort(times[k], TRIALS, sizeof(clock_t), order);
        const double median = (double)times[k][TRIALS/2];
        printf("  %s %.3f ms (%.3fx)", paths[k].name,
               median * 1000 / CLOCKS_PER_SEC, (double)times[0][TRIALS/2] / median);
    }
    putchar('\n');
}

static void benchmark(void)
{
    batch b = prepare(512, 8, 3, 4, 20);
    for (size_t k = 0; k < PATHS; ++k)
        run_both(&b, k);
    compare(&b);
    printf("%d-trial CPU-time medians, %d repeats of %zu x %zu, one thread\n",
           TRIALS, REPEATS, b.n, b.steps);
    measure(&b, "GAE", run_gae);
    measure(&b, "PPO + dual + masks", run_ppo);
    measure(&b, "combined", run_both);
    release(&b);
}

int main(int argc, char **argv)
{
    if (!supported())
        fail("AVX2 and AVX-512F required for three-way verification");
    if (argc == 2 && strcmp(argv[1], "verify") == 0)
        verify();
    else if (argc == 2 && strcmp(argv[1], "benchmark") == 0)
        benchmark();
    else
        fail("expected verify or benchmark");
    return 0;
}
