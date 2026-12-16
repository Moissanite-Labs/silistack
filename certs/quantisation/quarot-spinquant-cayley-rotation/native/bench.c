#include <stdlib.h>
#include <time.h>

#include "fixtures.h"

/* Each path sees the same 64 rows in the same order, with data generation,
   clock conversion and output comparison outside the timed section. */
enum { ROWS = 64, TRIALS = 7 };
enum operation { FWHT, APPLY, MEASURE };
static int32_t inputs[ROWS][MAX_D];
static int32_t matrix[MAX_D * MAX_D];

static double trial(const backend *path, enum operation op, int d, int rounds,
                    uint64_t *checksum)
{
    int32_t outputs[ROWS][MAX_D];
    uint64_t sum = 0;
    const clock_t start = clock();
    for (int r = 0; r < rounds; ++r) {
        if (op == MEASURE) {
            for (int b = 0; b < ROWS; ++b) {
                const metrics m = path->measure(inputs[b], d);
                sum += m.peak2 ^ m.energy;
            }
        } else if (op == APPLY) {
            for (int b = 0; b < ROWS; ++b) {
                path->apply(inputs[b], matrix, outputs[b], d);
            }
        } else {
            for (int b = 0; b < ROWS; ++b) {
                path->fwht(inputs[b], outputs[b], d);
            }
        }
    }
    const clock_t end = clock();
    if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start) {
        fputs("Process CPU clock unavailable or too coarse\n", stderr);
        exit(1);
    }
    if (op != MEASURE) {
        for (int b = 0; b < ROWS; ++b) {
            for (int i = 0; i < d; ++i) {
                sum += (uint32_t)outputs[b][i];
            }
        }
    }
    *checksum = sum;
    return (double)(end - start) * 1e9 / ((double)CLOCKS_PER_SEC * ROWS * rounds);
}

static double median(double samples[TRIALS])
{
    for (int i = 1; i < TRIALS; ++i) {
        const double item = samples[i];
        int j = i;
        while (j > 0 && samples[j - 1] > item) {
            samples[j] = samples[j - 1];
            --j;
        }
        samples[j] = item;
    }
    return samples[TRIALS / 2];
}

static void compare(const char *name, enum operation op, int d, int rounds)
{
    double samples[PATHS][TRIALS];
    double ns[PATHS];
    uint64_t baseline = 0;
    for (int t = 0; t < TRIALS; ++t) {
        for (int i = 0; i < PATHS; ++i) {
            const int p = (t + i) % PATHS;
            uint64_t checksum;
            samples[p][t] = trial(&paths[p], op, d, rounds, &checksum);
            if (t == 0 && p == 0) {
                baseline = checksum;
            } else if (checksum != baseline) {
                fprintf(stderr, "Benchmark checksum mismatch for %s %s\n", name, paths[p].name);
                exit(1);
            }
        }
    }
    for (int p = 0; p < PATHS; ++p) {
        ns[p] = median(samples[p]);
    }
    printf("%2d  %-7s %7d  %9.2f  %8.2f (%5.2fx)  %8.2f (%5.2fx)\n",
           d, name, ROWS * rounds, ns[0], ns[1], ns[0] / ns[1], ns[2], ns[0] / ns[2]);
}

int main(void)
{
    if (!have_vectors()) {
        return 77;
    }
    uint32_t state = UINT32_C(0x914f1c83);
    for (int b = 0; b < ROWS; ++b) {
        for (int i = 0; i < MAX_D; ++i) {
            inputs[b][i] = (int32_t)(next_word(&state) % 65535u) - 32767;
        }
    }
    puts("Median of seven trials, CPU ns/block (speed-up over scalar)");
    puts(" d  kernel   blocks     scalar     AVX2                AVX-512F");
    for (int d = 16; d <= MAX_D; d *= 2) {
        make_matrix(matrix, d, 25);
        compare("FWHT", FWHT, d, 131072 / d);
        compare("apply", APPLY, d, 32768 / d);
        compare("measure", MEASURE, d, 8192);
    }
    return 0;
}
