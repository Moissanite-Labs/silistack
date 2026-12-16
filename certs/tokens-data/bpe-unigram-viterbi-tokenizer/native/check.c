#include "engine.h"
#include <fenv.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t data[COLS * ROWS], out[OUTPUTS * ROWS];
static const char *const names[] = {"scalar", "AVX2", "AVX-512F"};
static kernel *const engines[] = {scalar, avx2, avx512};

static int reject(const char *reason)
{
    fprintf(stderr, "reject: %s\n", reason);
    return 1;
}

static int load_table(const char *file)
{
    FILE *f = fopen(file, "rb");
    if (!f)
        return 0;
    int ok = fread(data, sizeof data, 1, f) == 1 && fgetc(f) == EOF && !ferror(f);
    if (fclose(f) != 0 || !ok)
        return 0;
    for (size_t i = 0; i < ROWS; ++i) {
        uint32_t n = data[i];
        uint64_t raw = data[ROWS + i] | ((uint64_t)data[2 * ROWS + i] << 32);
        if (n > 8 || (n < 8 && (raw >> (8 * n)) != 0))
            return 0;
        for (size_t j = 3; j < INPUTS; ++j) {
            uint32_t cost = data[j * ROWS + i];
            if (cost == 0 || cost >= (1u << 25))
                return 0;
        }
    }
    return 1;
}

static int compare(unsigned which)
{
    const uint32_t *want = data + INPUTS * ROWS;
    for (size_t i = 0; i < OUTPUTS * ROWS; ++i)
        out[i] = ~want[i];
    engines[which](data, out, ROWS, ROWS);
    for (size_t i = 0; i < OUTPUTS * ROWS; ++i) {
        if (out[i] != want[i]) {
            fprintf(stderr, "%s row %zu column %zu expected %08" PRIx32 " got %08" PRIx32 "\n",
                    names[which], i % ROWS, INPUTS + i / ROWS, want[i], out[i]);
            return 0;
        }
    }
    return 1;
}

/* Repack the last n records with a guard before each column. A masked
   access past the final live word also reaches the allocator red zone. */
static int tails(unsigned which, size_t n)
{
    const size_t stride = n + 1;
    const uint32_t guard = 0xdeadbeefu;
    uint32_t *in = malloc(INPUTS * stride * sizeof *in);
    uint32_t *result = malloc(OUTPUTS * stride * sizeof *result);
    if (!in || !result) {
        free(in);
        free(result);
        return 0;
    }
    for (size_t j = 0; j < INPUTS; ++j) {
        in[j * stride] = guard;
        memcpy(in + j * stride + 1, data + (j + 1) * ROWS - n, n * sizeof *in);
    }
    for (size_t k = 0; k < OUTPUTS * stride; ++k)
        result[k] = guard;
    engines[which](in + 1, result + 1, n, stride);
    int ok = 1;
    for (size_t j = 0; j < OUTPUTS; ++j) {
        const uint32_t *ref = data + (INPUTS + j + 1) * ROWS - n;
        if (result[j * stride] != guard ||
            memcmp(result + j * stride + 1, ref, n * sizeof *ref) != 0)
            ok = 0;
    }
    free(result);
    free(in);
    return ok;
}

static int order(const void *left, const void *right)
{
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static int benchmark(void)
{
    enum { TRIALS = 7, REPEATS = 64 };
    double times[3][TRIALS];
    /* Warm each kernel. Rotate the first kernel so that a fixed order
       cannot consistently favour one vector width. */
    for (int k = 0; k < 3; ++k)
        engines[k](data, out, ROWS, ROWS);
    for (int t = 0; t < TRIALS; ++t) {
        for (int j = 0; j < 3; ++j) {
            int k = (t + j) % 3;
            clock_t start = clock();
            for (int r = 0; r < REPEATS; ++r)
                engines[k](data, out, ROWS, ROWS);
            clock_t finish = clock();
            if (start == (clock_t)-1 || finish == (clock_t)-1 || finish <= start ||
                memcmp(out, data + INPUTS * ROWS, sizeof out) != 0)
                return reject("timed run");
            times[k][t] = 1e9 * (double)(finish - start) / CLOCKS_PER_SEC / REPEATS / ROWS;
        }
    }
    printf("One thread, process CPU ns/row, %d passes per trial\n", REPEATS);
    for (int k = 0; k < 3; ++k) {
        printf("%-8s", names[k]);
        for (int t = 0; t < TRIALS; ++t)
            printf(" %7.2f", times[k][t]);
        qsort(times[k], TRIALS, sizeof(double), order);
        printf("  median %7.2f  %5.2fx\n", times[k][3], times[0][3] / times[k][3]);
    }
    return 0;
}

int main(int argc, char **argv)
{
    int timing = argc == 2 && strcmp(argv[1], "--bench") == 0;
    if (!timing && argc != 1 && argc != 3)
        return reject("usage: check [--bench | TABLE LENGTHS]");
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f") ||
        fegetround() != FE_TONEAREST)
        return reject("requires AVX2, AVX-512F and nearest rounding");
    if (!read_codes(argc == 3 ? argv[2] : "certs/lengths.txt"))
        return reject("Huffman lengths");
    if (!load_table(argc == 3 ? argv[1] : "build/batch.bin"))
        return reject("table format");
    for (unsigned k = 0; k < 3; ++k) {
        if (!compare(k))
            return reject("differing bits");
        for (size_t n = 0; n <= 33; ++n)
            if (!tails(k, n))
                return reject("tail");
    }
    if (!verify_paths(data, ROWS, ROWS))
        return reject("token reconstruction");
    if (!enumerate_cuts(data, ROWS, ROWS))
        return reject("exhaustive paths");
    printf("%d rows x %d output words, scalar / AVX2 / AVX-512F: 0 differing bits, "
           "tails 0..33 passed\n", ROWS, OUTPUTS);
    return timing ? benchmark() : 0;
}
