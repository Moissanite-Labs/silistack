/* Timings cover validation, activation layout and any table construction.
 * Only fixture generation and the comparison with the reference are untimed. */
#include "implementations.h"

#include <inttypes.h>
#include <string.h>
#include <time.h>

enum { ROWS = 512, K = 2560, STRIDE = K / 5, TRIALS = 7, REPEATS = 12 };
enum operation { UNPACK, GEMV, LUT4 };
static uint8_t packed[ROWS * STRIDE];
static int8_t x[K], trits[ROWS * K], reference[ROWS * K];
static int32_t result[ROWS], expected[ROWS];

static uint32_t next_word(void)
{
    static uint32_t state = UINT32_C(0x158);
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void prepare(void)
{
    for (size_t i = 0; i < K; ++i)
        x[i] = (int8_t)((int)(next_word() % 255) - 127);
    for (size_t i = 0; i < sizeof packed; ++i) {
        unsigned code = next_word() % 243;
        packed[i] = (uint8_t)code;
        for (size_t j = 0; j < 5; ++j, code /= 3) {
            int q = (int)(code % 3) - 1;
            reference[5 * i + j] = (int8_t)q;
            expected[i / STRIDE] += q * x[(5 * i + j) % K];
        }
    }
}

static void run(const struct implementation *engine, enum operation op)
{
    if (op == UNPACK) {
        for (size_t i = 0; i < ROWS; ++i)
            if (!engine->unpack(packed + i * STRIDE, K, trits + i * K))
                exit(EXIT_FAILURE);
    } else {
        matrix_fn fn = op == GEMV ? engine->gemv : engine->lut4;
        if (!fn(packed, ROWS, K, x, result))
            exit(EXIT_FAILURE);
    }
}

static void compare(enum operation op)
{
    if (op == UNPACK ? memcmp(trits, reference, sizeof trits) :
                       memcmp(result, expected, sizeof result)) {
        fputs("benchmark differs from reference\n", stderr);
        exit(EXIT_FAILURE);
    }
}

static uint64_t median(uint64_t samples[TRIALS])
{
    for (size_t i = 1; i < TRIALS; ++i) {
        uint64_t value = samples[i];
        size_t j = i;
        while (j && samples[j - 1] > value) {
            samples[j] = samples[j - 1];
            --j;
        }
        samples[j] = value;
    }
    return samples[TRIALS / 2];
}

static void measure(enum operation op, const char *label)
{
    uint64_t times[ENGINE_COUNT][TRIALS];
    for (size_t p = 0; p < ENGINE_COUNT; ++p) {
        run(&engines[p], op);
        compare(op);
    }
    for (size_t trial = 0; trial < TRIALS; ++trial) {
        for (size_t j = 0; j < ENGINE_COUNT; ++j) {
            size_t p = (j + trial) % ENGINE_COUNT;
            clock_t start = clock();
            for (size_t n = 0; n < REPEATS; ++n)
                run(&engines[p], op);
            clock_t end = clock();
            if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start) {
                fputs("CPU clock unavailable or too coarse\n", stderr);
                exit(EXIT_FAILURE);
            }
            times[p][trial] = (uint64_t)(end - start);
            compare(op);
        }
    }
    uint64_t base = 0;
    for (size_t p = 0; p < ENGINE_COUNT; ++p) {
        uint64_t ticks = median(times[p]);
        if (p == 0)
            base = ticks;
        uint64_t ratio = (100 * base + ticks / 2) / ticks;
        uint64_t ns = ticks * UINT64_C(1000000000) / ((uint64_t)CLOCKS_PER_SEC * REPEATS);
        printf("%-7s %-8s %9" PRIu64 " ns/matrix  %2" PRIu64 ".%02" PRIu64 "x\n",
               label, engines[p].name, ns, ratio / 100, ratio % 100);
    }
}

int main(void)
{
    require_vector_support();
    prepare();
    printf("CPU-time medians, %d trials of %d matrices (%d by %d), one thread\n",
           TRIALS, REPEATS, ROWS, K);
    measure(UNPACK, "unpack");
    measure(GEMV, "GEMV");
    measure(LUT4, "LUT4");
    return EXIT_SUCCESS;
}
