/* Replay the little-endian oracle stream on x86. The timing loop excludes I/O. */
#include "kernels.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_N = 65536, STREAMS = 2048, PATHS = 3, TRIALS = 7, REPEATS = 128 };

typedef struct {
    const char *name;
    Decode *decode;
    Encode *encode;
} Kernel;

static const Kernel paths[PATHS] = {
    {"scalar", decode_scalar, encode_scalar},
    {"AVX2", decode_avx2, encode_avx2},
    {"AVX-512F", decode_avx512, encode_avx512}
};

/* The exported corpus bounds the alphabet and block length by 2^16. */
typedef struct {
    Rans initial;
    uint32_t n, f[MAX_N], c[MAX_N], slots[MAX_N], residues[MAX_N];
    uint32_t digits[2 * MAX_N], source[MAX_N], trace[MAX_N][2];
} Block;

static Block block;
static uint32_t output[MAX_N];

static void check(int ok, const char *error)
{
    if (!ok) {
        fprintf(stderr, "error: %s\n", error);
        exit(2);
    }
}

static void compare(int ok, const Kernel *k, size_t stream, size_t row, const char *field)
{
    if (!ok) {
        fprintf(stderr, "mismatch: %s stream %zu row %zu %s\n", k->name, stream, row, field);
        exit(1);
    }
}

static void read_bytes(FILE *in, void *dest, size_t n)
{
    check(fread(dest, 1, n, in) == n, "short oracle input");
}

static uint32_t next_word(FILE *in)
{
    uint32_t v;
    read_bytes(in, &v, sizeof v);
    return v;
}

static void read_block(FILE *in, Block *p)
{
    Rans *r = &p->initial;
    r->m = next_word(in);
    r->bits = next_word(in);
    check(r->m <= 16 && (r->bits == 8 || r->bits == 16), "model parameters");
    const uint32_t total = 1u << r->m;
    const uint32_t k = next_word(in);
    check(k && k <= total, "alphabet size");
    uint32_t start = 0;
    for (uint32_t s = 0; s < k; ++s) {
        const uint32_t f = next_word(in);
        check(f && f <= total - start, "invalid frequency");
        p->f[s] = f;
        p->c[s] = start;
        for (uint32_t u = 0; u < f; ++u) {
            p->slots[start + u] = ((f - 1u) << 16) | s;
            p->residues[start + u] = u;
        }
        start += f;
    }
    check(start == total, "incomplete partition");
    r->slots = p->slots;
    r->residues = p->residues;
    r->digits = p->digits;

    p->n = next_word(in);
    check(p->n && p->n <= MAX_N && p->n % LANES == 0, "block length");
    uint32_t pos = 0;
    for (size_t i = 0; i < LANES; ++i) {
        r->x[i] = next_word(in);
        const uint32_t count = next_word(in);
        check(count <= (16u / r->bits) * (p->n / LANES), "lane length");
        r->pos[i] = pos;
        pos += count;
        r->end[i] = pos;
    }
    for (size_t j = 0; j < pos; ++j) {
        p->digits[j] = 0;
        read_bytes(in, &p->digits[j], r->bits / 8);
    }
    read_bytes(in, p->source, p->n * sizeof p->source[0]);
    read_bytes(in, p->trace, p->n * sizeof p->trace[0]);
    for (size_t i = 0; i < p->n; ++i)
        check(p->source[i] < k, "unknown source symbol");
}

static int exact_end(const Rans *r)
{
    for (size_t i = 0; i < LANES; ++i)
        if (r->x[i] != LOWER || r->pos[i] != r->end[i])
            return 0;
    return 1;
}

static void replay(const Block *p, const Kernel *k, size_t stream)
{
    Rans r = p->initial;
    const size_t rounds = p->n / LANES;
    /* All legal symbols fit in 16 bits, so omitted stores cannot pass. */
    memset(output, 0xff, p->n * sizeof *output);
    compare(k->decode(&r, rounds, output) && exact_end(&r)
            && !memcmp(output, p->source, p->n * sizeof *output), k, stream, 0, "full decode");

    /* Also pause after each row. The encoder's trace supplies the expected
       starting state for the next row of the decoder, including all refills. */
    r = p->initial;
    for (size_t row = 0; row < rounds; ++row) {
        uint32_t z[LANES], f[LANES], c[LANES], y[LANES] = {0}, next[LANES];
        const size_t first = row * LANES;
        for (size_t i = 0; i < LANES; ++i) {
            const uint32_t s = p->source[first + i];
            z[i] = p->trace[first + i][0];
            /* L is a power of either radix. No low digit can change how
               many refills are needed to reach it from the reduced state. */
            next[i] = r.pos[i] + (z[i] < LOWER) + (r.bits == 8 && z[i] < 256);
            f[i] = p->f[s];
            c[i] = p->c[s];
            compare(r.x[i] == p->trace[first + i][1], k, stream, row, "state");
        }
        k->encode(r.m, z, f, c, y);
        compare(!memcmp(y, r.x, sizeof y), k, stream, row, "encode");
        memset(output, 0xff, sizeof y);
        compare(k->decode(&r, 1, output) && !memcmp(output, p->source + first, sizeof y)
                && !memcmp(r.pos, next, sizeof next),
                k, stream, row, "single round");
    }
    compare(exact_end(&r), k, stream, rounds, "terminal states or digit cursors");
}

/* Exercise word states with the high bit set, invalid digits and a truncated
   lane. An error must not commit partially updated cursors or states. */
static void boundaries(const Kernel *k)
{
    const uint32_t slots[2] = {0, 1}, residues[2] = {0, 0};
    uint32_t digits[LANES] = {0}, f[LANES], c[LANES], y[LANES];
    Rans r = {.m = 1, .bits = 16, .slots = slots, .residues = residues, .digits = digits};
    for (size_t i = 0; i < LANES; ++i) {
        r.x[i] = UINT32_MAX;
        f[i] = 1;
        c[i] = 1;
        r.pos[i] = (uint32_t)i;
        r.end[i] = (uint32_t)i + 1;
    }
    memset(output, 0xff, sizeof y);
    compare(k->decode(&r, 1, output), k, STREAMS, 0, "upper limit");
    memset(y, 0, sizeof y);
    k->encode(r.m, r.x, f, c, y);
    for (size_t i = 0; i < LANES; ++i) {
        compare(y[i] == UINT32_MAX && output[i] == 1 && r.pos[i] == i,
                k, STREAMS, 0, "full-width state");
        r.x[i] = UINT32_MAX;
        f[i] = 65536;
        c[i] = 0;
    }
    memset(y, 0, sizeof y);
    k->encode(16, r.x, f, c, y);
    compare(!memcmp(y, r.x, sizeof y), k, STREAMS, 0, "full-width dividend");
    for (size_t i = 0; i < LANES; ++i)
        r.x[i] = LOWER;
    for (unsigned d = 8; d <= 16; d += 8) {
        r.bits = d;
        for (unsigned fault = 0; fault < 4; ++fault) {
            Rans test = r;
            digits[15] = 0;
            if (fault == 0) test.end[15] = test.pos[15];
            if (fault == 1) digits[15] = 1u << d;
            if (fault == 2) test.x[15] = LOWER - 1;
            if (fault == 3) test.pos[15] = test.end[15] + 1;
            Rans before = test;
            compare(!k->decode(&test, 1, output)
                    && !memcmp(before.x, test.x, sizeof test.x)
                    && !memcmp(before.pos, test.pos, sizeof test.pos),
                    k, STREAMS, fault, "invalid input");
        }
    }
}

static int by_time(const void *lhs, const void *rhs)
{
    const clock_t a = *(const clock_t *)lhs, b = *(const clock_t *)rhs;
    return (a > b) - (a < b);
}

static void benchmark(const Block *p)
{
    clock_t times[PATHS][TRIALS];
    check(p->n == MAX_N && p->initial.m == 8 && p->initial.bits == 8, "benchmark block");
    for (size_t t = 0; t < TRIALS; ++t) {
        for (size_t j = 0; j < PATHS; ++j) {
            const size_t i = (j + t) % PATHS;
            const Kernel *k = &paths[i];
            Rans r;
            const clock_t start = clock();
            for (size_t repeat = 0; repeat < REPEATS; ++repeat) {
                r = p->initial;
                check(k->decode(&r, p->n / LANES, output), "benchmark decode");
            }
            const clock_t finish = clock();
            check(start != (clock_t)-1 && finish > start, "CPU clock");
            times[i][t] = finish - start;
            compare(exact_end(&r) && !memcmp(output, p->source, p->n * sizeof *output),
                    k, 0, t, "benchmark output");
        }
    }
    printf("7 CPU-time trials, %u symbols per trial, %ld ticks/s\n",
           REPEATS * p->n, (long)CLOCKS_PER_SEC);
    for (size_t i = 0; i < PATHS; ++i) {
        printf("%-8s ticks", paths[i].name);
        for (size_t t = 0; t < TRIALS; ++t)
            printf(" %jd", (intmax_t)times[i][t]);
        qsort(times[i], TRIALS, sizeof(clock_t), by_time);
        const intmax_t median = times[i][TRIALS / 2];
        const intmax_t speed = (100 * (intmax_t)times[0][TRIALS / 2] + median / 2) / median;
        printf("  median %jd  speed %jd.%02jdx\n", median, speed / 100, speed % 100);
    }
}

int main(int argc, char **argv)
{
    const int bench = argc == 3 && !strcmp(argv[1], "--bench");
    check(argc == 2 || bench, "usage: replay [--bench] corpus");
    check(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f"),
          "full verification requires AVX2 and AVX-512F");
    FILE *in = fopen(argv[argc - 1], "rb");
    check(in != NULL, "cannot open oracle input");
    char tag[8];
    read_bytes(in, tag, sizeof tag);
    check(!memcmp(tag, "RANS16V1", sizeof tag) && next_word(in) == STREAMS, "oracle header");
    size_t symbols = 0;
    for (size_t s = 0; s < (bench ? 1 : STREAMS); ++s) {
        read_block(in, &block);
        for (size_t i = 0; i < PATHS; ++i)
            replay(&block, &paths[i], s);
        symbols += block.n;
    }
    if (bench) {
        benchmark(&block);
    } else {
        check(fgetc(in) == EOF && !ferror(in), "trailing oracle data or input error");
        for (size_t i = 0; i < PATHS; ++i)
            boundaries(&paths[i]);
        printf("%d frames, %zu transitions per path, scalar/AVX2/AVX-512F, 0 differing bits\n",
               STREAMS, symbols);
    }
    check(!fclose(in), "cannot close oracle input");
    return 0;
}
