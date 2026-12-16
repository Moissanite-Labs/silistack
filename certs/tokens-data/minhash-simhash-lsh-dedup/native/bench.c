#include "corpus.h"
#include <string.h>
#include <time.h>

enum { N = 1024, ROWS = 64, TRIALS = 7 };
enum task { MIN32, MIN64, SIM64, SIM256 };
static uint32_t x[N * ROWS], y[N * ROWS];
static uint64_t a[N * ROWS], b[N * ROWS], u[N * 4], v[N * 4];
static uint64_t counts[N], bands[N * 4], want_counts[N], want_bands[N * 4];

static void fill(void)
{
    for (size_t i = 0; i < N * ROWS; ++i) {
        a[i] = next_word();
        b[i] = next_word() % 4 ? a[i] : next_word();
        x[i] = (uint32_t)a[i];
        y[i] = (uint32_t)b[i];
    }
    for (size_t i = 0; i < N * 4; ++i) {
        u[i] = next_word();
        v[i] = u[i] ^ (next_word() & next_word() & next_word());
    }
}

static void run(enum task t, const struct kernels *k)
{
    int status;
    switch (t) {
    case MIN32: status = k->min32(x, y, N, ROWS, 4, counts, bands); break;
    case MIN64: status = k->min64(a, b, N, ROWS, 4, counts, bands); break;
    case SIM64: status = k->sim(u, v, N, 64, 8, counts, bands); break;
    case SIM256: status = k->sim(u, v, N, 256, 8, counts, bands); break;
    default: exit(EXIT_FAILURE);
    }
    if (status)
        exit(EXIT_FAILURE);
}

static double trial(enum task t, unsigned p, unsigned repeats)
{
    clock_t start = clock();
    for (unsigned i = 0; i < repeats; ++i)
        run(t, paths[p]);
    clock_t end = clock();
    if (start == (clock_t)-1 || end == (clock_t)-1 || end < start ||
        memcmp(counts, want_counts, sizeof counts) ||
        memcmp(bands, want_bands, sizeof(uint64_t) * N * (t == SIM256 ? 4u : 1u)))
        exit(EXIT_FAILURE);
    return (double)(end - start) / CLOCKS_PER_SEC;
}

static int order(const void *left, const void *right)
{
    double x1 = *(const double *)left;
    double x2 = *(const double *)right;
    return (x1 > x2) - (x1 < x2);
}

static void measure(enum task t, const char *name)
{
    unsigned repeats[PATHS];
    double times[PATHS][TRIALS], median[PATHS];
    run(t, &scalar);
    memcpy(want_counts, counts, sizeof counts);
    memcpy(want_bands, bands, sizeof bands);

    /* Calibrate outside the seven trials. Rotate the order to spread drift. */
    for (unsigned p = 0; p < PATHS; ++p) {
        repeats[p] = 32;
        while (trial(t, p, repeats[p]) < 0.010) {
            if (repeats[p] > 1000000)
                exit(EXIT_FAILURE);
            repeats[p] *= 2;
        }
    }
    for (unsigned i = 0; i < TRIALS; ++i) {
        for (unsigned j = 0; j < PATHS; ++j) {
            unsigned p = (i + j) % PATHS;
            times[p][i] = trial(t, p, repeats[p]) * 1e9 / repeats[p] / N;
        }
    }
    for (unsigned p = 0; p < PATHS; ++p) {
        qsort(times[p], TRIALS, sizeof(double), order);
        median[p] = times[p][TRIALS / 2];
        if (median[p] <= 0.0)
            exit(EXIT_FAILURE);
    }
    printf("%-11s scalar %.3f  AVX2 %.3f (%.2fx)  AVX-512F %.3f (%.2fx)\n",
           name, median[0], median[1], median[0] / median[1], median[2], median[0] / median[2]);
}

int main(void)
{
    require_cpu();
    fill();
    puts("CPU time, 7-trial medians in ns/pair, 1024 pairs per batch, one thread");
    measure(MIN32, "MinHash32");
    measure(MIN64, "MinHash64");
    measure(SIM64, "SimHash64");
    measure(SIM256, "SimHash256");
    return EXIT_SUCCESS;
}
