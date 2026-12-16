#include "engine.h"

#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Static_assert(CHAR_BIT == 8 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_EVAL_METHOD == 0 && sizeof(float) == 4, "binary32 required");

enum { ENGINES = 3, TRIALS = 7, PASSES = 64 };
static const char *names[ENGINES] = {"scalar", "AVX2", "AVX-512F"};
static Kernel *const matches[ENGINES] = {match_scalar, match_avx2, match_avx512};
static Kernel *const scores[ENGINES] = {score_scalar, score_avx2, score_avx512};

/* Reject malformed domains before any vector arithmetic. The two tables
   have fixed dimensions. The x86 targets read little-endian words. */
static int bounded(const uint32_t *match, const uint32_t *score)
{
    for (size_t i = 0; i < SCORE_ROWS * 4; ++i)
        if (score[i] < 8 || score[i] > 64)
            return 0;
    for (size_t i = 0; i < MATCH_ROWS; ++i) {
        const uint32_t *row = match + i;
        unsigned n = row[11 * MATCH_ROWS] ? 4 : 3;
        for (unsigned j = 0; j < 4; ++j) {
            uint32_t x = row[2*j * MATCH_ROWS], y = row[(2*j+1) * MATCH_ROWS];
            uint32_t size = row[(8+j) * MATCH_ROWS];
            if (j < n) {
                if (x > 10 || y > 10 || (x | y) == 0 || size < 1 || size > 4)
                    return 0;
            } else if (x || y) {
                return 0;
            }
        }
        if (row[12 * MATCH_ROWS] > n/2)
            return 0;
        for (unsigned j = 13; j <= 14; ++j)
            if (row[j * MATCH_ROWS] < 1 || row[j * MATCH_ROWS] > 8)
                return 0;
    }
    return 1;
}

static int read_corpus(FILE *fp, uint32_t *match, uint32_t *score)
{
    char tag[8];
    if (fread(tag, 1, 8, fp) != 8 || memcmp(tag, "TOMEv1\r\n", 8) ||
        !precision_check(fp) || !cascade_check(fp))
        return 0;
    size_t ns = SCORE_ROWS * SCORE_COLS, nm = MATCH_ROWS * MATCH_COLS;
    if (fread(score, 4, ns, fp) != ns || fread(match, 4, nm, fp) != nm ||
        fgetc(fp) != EOF || ferror(fp))
        return 0;
    return bounded(match, score);
}

/* Check both boundaries. The suffix ends exactly at the allocation limit.
   In the prefix, poison a bit immediately outside, then immediately inside.
   The kernel must report precisely the in-range bit, including on tails. */
static int tails(Kernel *kernel, uint32_t *table, size_t n, size_t inputs, size_t cols)
{
    for (size_t len = 0; len <= 257; ++len) {
        if (kernel(table, n, n - len, n))
            return 0;
        size_t slot = (inputs + len % (cols - inputs))*n + len;
        uint32_t bit = UINT32_C(1) << (len % 32);
        table[slot] ^= bit;
        uint32_t outside = kernel(table, n, 0, len);
        table[slot] ^= bit;
        if (outside)
            return 0;
        if (len) {
            table[slot-1] ^= bit;
            uint32_t inside = kernel(table, n, 0, len);
            table[slot-1] ^= bit;
            if (inside != bit)
                return 0;
        }
    }
    return 1;
}

static int verify(uint32_t *match, uint32_t *score)
{
    for (unsigned e = 0; e < ENGINES; ++e) {
        uint32_t a = matches[e](match, MATCH_ROWS, 0, MATCH_ROWS);
        uint32_t b = scores[e](score, SCORE_ROWS, 0, SCORE_ROWS);
        if (a || b) {
            fprintf(stderr, "%s mismatch: match=%08" PRIx32 " score=%08" PRIx32 "\n",
                    names[e], a, b);
            return 0;
        }
        if (!tails(matches[e], match, MATCH_ROWS, 15, MATCH_COLS) ||
            !tails(scores[e], score, SCORE_ROWS, 4, SCORE_COLS)) {
            fprintf(stderr, "%s tail mismatch\n", names[e]);
            return 0;
        }
        printf("%s rows=%d+%d differing_bits=0 tails=0..257 PASS\n",
               names[e], MATCH_ROWS, SCORE_ROWS);
    }
    return 1;
}

static int compare(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int benchmark(const uint32_t *match, const uint32_t *score)
{
    double times[ENGINES][TRIALS];
    /* Verification warmed all three paths. Rotate the first engine. The
       kernels are in separate translation units and every result is used. */
    for (int t = 0; t < TRIALS; ++t) {
        for (int j = 0; j < ENGINES; ++j) {
            int e = (t + j) % ENGINES;
            uint32_t flags = 0;
            clock_t start = clock();
            for (int pass = 0; pass < PASSES; ++pass) {
                flags |= matches[e](match, MATCH_ROWS, 0, MATCH_ROWS);
                flags |= scores[e](score, SCORE_ROWS, 0, SCORE_ROWS);
            }
            clock_t stop = clock();
            if (flags || start == (clock_t)-1 || stop == (clock_t)-1 || stop <= start)
                return 0;
            times[e][t] = (double)(stop - start) * 1000 / CLOCKS_PER_SEC / PASSES;
        }
    }
    printf("CPU ms per pass, %d trials of %d passes, %d rows/pass\n",
           TRIALS, PASSES, MATCH_ROWS + SCORE_ROWS);
    for (int e = 0; e < ENGINES; ++e) {
        printf("%-9s", names[e]);
        for (int t = 0; t < TRIALS; ++t)
            printf(" %.6f", times[e][t]);
        qsort(times[e], TRIALS, sizeof(double), compare);
        double median = times[e][TRIALS/2];
        printf(" median=%.6f speedup=%.3fx\n", median, times[0][TRIALS/2]/median);
    }
    return 1;
}

int main(int argc, char **argv)
{
    if (argc > 3 || (argc == 3 && strcmp(argv[2], "--bench") != 0)) {
        fputs("usage: verify [corpus [--bench]]\n", stderr);
        return 2;
    }
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("Full verification needs AVX2 and AVX-512F\n", stderr);
        return 2;
    }
    FILE *fp = fopen(argc > 1 ? argv[1] : "build/corpus.bin", "rb");
    if (!fp) {
        perror("corpus");
        return 2;
    }
    uint32_t *match = malloc(sizeof *match * MATCH_ROWS * MATCH_COLS);
    uint32_t *score = malloc(sizeof *score * SCORE_ROWS * SCORE_COLS);
    int status = 0;
    if (!match || !score) {
        fputs("allocation failure\n", stderr);
        status = 2;
    } else if (!read_corpus(fp, match, score)) {
        fputs("invalid corpus\n", stderr);
        status = 1;
    } else if (!verify(match, score)) {
        status = 1;
    } else if (argc == 3 && !benchmark(match, score)) {
        fputs("benchmark failed\n", stderr);
        status = 2;
    }
    if (fclose(fp))
        status = 2;
    free(match);
    free(score);
    return status;
}
