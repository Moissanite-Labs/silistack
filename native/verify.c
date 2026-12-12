#include "history.h"
#include "quant.h"

#include <float.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128
#error "The reciprocal experiment requires binary32"
#endif

typedef void (*kernel)(const uint32_t *, uint32_t *, size_t, unsigned, unsigned);
static kernel const kernels[] = {quant_scalar, quant_avx2, quant_avx512};
static const char *const names[] = {"C11", "AVX2", "AVX-512F"};
enum { ENGINES = 3, POLICIES = 4, MAX_COUNT = 1 << 20 };

static int compare(const uint32_t *actual, const uint32_t *expected, size_t n,
                   int engine, unsigned fmt, unsigned sat)
{
    for (size_t i = 0; i < n; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "%s mismatch fmt=%u sat=%u n=%zu i=%zu "
                    "got=%08" PRIx32 " expected=%08" PRIx32 "\n",
                    names[engine], fmt, sat, n, i, actual[i], expected[i]);
            return 0;
        }
    }
    return 1;
}

int verify_batch(const uint32_t *input, const uint32_t *expected, size_t n,
                 unsigned fmt, unsigned sat)
{
    /* Poison unfilled lanes so even a missing zero store is observable. */
    uint32_t *out = malloc((n + 1) * sizeof *out);
    if (!out)
        return 0;
    for (int k = 0; k < ENGINES; ++k) {
        memset(out, 0xff, (n + 1) * sizeof *out);
        kernels[k](input, out + 1, n, fmt, sat);
        if (out[0] != UINT32_MAX || !compare(out + 1, expected, n, k, fmt, sat)) {
            free(out);
            return 0;
        }
    }
    free(out);
    return 1;
}

static int tails(const uint32_t *input, const uint32_t *expected, size_t count,
                 unsigned fmt, unsigned sat)
{
    /* End both allocations exactly at the requested length. Vary the
       alignment and put the last few input words in the scalar remainders. */
    for (size_t n = 0; n <= 257 && n <= count; ++n) {
        size_t pad = 1 + n % 16;
        uint32_t *copy = malloc((pad + n) * sizeof *copy);
        if (!copy)
            return 0;
        uint32_t *x = copy + pad;
        size_t start = count - n;
        memcpy(x, input + start, n * sizeof *x);
        int ok = verify_batch(x, expected + start, n, fmt, sat);
        for (int k = 0; k < ENGINES && ok; ++k) {
            memcpy(x, input + start, n * sizeof *x);
            kernels[k](x, x, n, fmt, sat);
            ok = compare(x, expected + start, n, k, fmt, sat);
        }
        free(copy);
        if (!ok)
            return 0;
    }
    return 1;
}

static uint32_t raw(float value)
{
    uint32_t word;
    memcpy(&word, &value, sizeof word);
    return word;
}

static int reciprocal(const uint32_t *w, unsigned fmt)
{
    float x, s;
    if (sizeof x != sizeof *w || w[0] < 0x00800000 || w[0] >= 0x7f800000 ||
        w[1] < 0x00800000 || w[1] >= 0x7f800000)
        return 0;
    memcpy(&x, w, sizeof x);
    memcpy(&s, w + 1, sizeof s);
    volatile float inv = 1.0f / s;
    volatile float quotient = x / s;
    volatile float product = x * inv;
    if (w[2] != raw(inv) || w[3] != raw(quotient) || w[4] != raw(product) ||
        w[4] != w[3] + 1 || w[5] == w[6])
        return 0;
    /* Fill a complete vector so both operations reach every implementation. */
    uint32_t inputs[32], codes[32];
    for (int i = 0; i < 32; ++i) {
        inputs[i] = w[3 + i % 2];
        codes[i] = w[5 + i % 2];
    }
    return verify_batch(inputs, codes, 32, fmt, 0);
}

static double measure(kernel convert, const uint32_t *data, uint32_t *output,
                      size_t n, unsigned repetitions)
{
    clock_t total = 0;
    for (unsigned p = 0; p < POLICIES; ++p) {
        clock_t start = clock();
        for (unsigned r = 0; r < repetitions; ++r)
            convert(data, output, n, p / 2, p % 2);
        clock_t end = clock();
        if (start == (clock_t)-1 || end <= start ||
            memcmp(output, data + (p + 1) * n, n * sizeof *data))
            return -1;
        total += end - start;
    }
    return (double)total / CLOCKS_PER_SEC;
}

static int benchmark(const uint32_t *data, size_t n)
{
    enum { TRIALS = 7, REPEATS = 24 };
    double times[ENGINES][TRIALS];
    uint32_t *out = malloc(n * sizeof *out);
    if (!out)
        return 0;
    /* Full verification has already warmed up all three kernels. */
    for (int trial = 0; trial < TRIALS; ++trial) {
        for (int i = 0; i < ENGINES; ++i) {
            int k = (i + trial) % ENGINES;
            double seconds = measure(kernels[k], data, out, n, REPEATS);
            if (seconds <= 0) {
                free(out);
                return 0;
            }
            int j = trial;
            while (j > 0 && times[k][j - 1] > seconds) {
                times[k][j] = times[k][j - 1];
                --j;
            }
            times[k][j] = seconds;
        }
    }
    free(out);
    printf("Single thread, %d CPU-time trials, %zu conversions per trial\n",
           TRIALS, n * POLICIES * REPEATS);
    for (int k = 0; k < ENGINES; ++k) {
        double median = times[k][TRIALS / 2];
        printf("%-8s median %8.3f ms  %8.2f M/s  %.2fx  trials_ms",
               names[k], median * 1000, n * POLICIES * REPEATS / median / 1e6,
               times[0][TRIALS / 2] / median);
        for (int j = 0; j < TRIALS; ++j)
            printf(" %.3f", times[k][j] * 1000);
        putchar('\n');
    }
    return 1;
}

/* The target is little-endian x86. The magic also detects a swapped file. */
static int load(FILE *f, uint32_t **data, size_t *n)
{
    uint32_t header[2];
    if (fread(header, sizeof *header, 2, f) != 2 || header[0] != 0x46503831 ||
        header[1] == 0 || header[1] > MAX_COUNT)
        return 0;
    *n = header[1];
    *data = malloc(5 * *n * sizeof **data);
    if (!*data)
        return 0;
    for (size_t i = 0; i < *n; ++i) {
        uint32_t row[5];
        if (fread(row, sizeof *row, 5, f) != 5)
            return 0;
        for (int j = 0; j < 5; ++j)
            (*data)[j * *n + i] = row[j];
    }
    for (unsigned fmt = 0; fmt < 2; ++fmt) {
        uint32_t w[7];
        if (fread(w, sizeof *w, 7, f) != 7 || !reciprocal(w, fmt))
            return 0;
    }
    return fgetc(f) == EOF && !ferror(f);
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 4 || (argc == 4 && strcmp(argv[3], "--bench"))) {
        fputs("usage: verify BATCH HISTORY [--bench]\n", stderr);
        return 2;
    }
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("Full verification requires AVX2 and AVX-512F\n", stderr);
        return 2;
    }
    uint32_t *data = NULL;
    size_t count = 0;
    FILE *file = fopen(argv[1], "rb");
    int ok = file && load(file, &data, &count);
    if (file)
        fclose(file);
    for (unsigned p = 0; ok && p < POLICIES; ++p) {
        const uint32_t *expected = data + (p + 1) * count;
        ok = verify_batch(data, expected, count, p / 2, p % 2) &&
             tails(data, expected, count, p / 2, p % 2);
    }
    if (ok) {
        file = fopen(argv[2], "rb");
        ok = file && verify_history(file);
        if (file)
            fclose(file);
    }
    if (ok)
        printf("PASS %zu batch words per kernel, lengths 0..%zu, "
               "history and reciprocals, 0 differing bits\n",
               count * POLICIES, count < 257 ? count : (size_t)257);
    else
        fputs("rejected fixture\n", stderr);
    if (ok && argc == 4)
        ok = benchmark(data, count);
    free(data);
    return ok ? 0 : 1;
}
