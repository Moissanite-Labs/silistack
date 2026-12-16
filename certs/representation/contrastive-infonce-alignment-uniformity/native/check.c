#include "kernel.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BATCHES = 4096, TRIALS = 7, REPEATS = 512, PATHS = 3 };
static kernel *const path[PATHS] = {scalar, avx2, avx512};
static const char *const label[PATHS] = {"scalar", "AVX2", "AVX-512F"};

static int draw(uint32_t *state, int limit)
{
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return (int)(*state % (uint32_t)limit);
}

/* Repeat a Pythagorean pair h² times, then sign and permute each row.
 * This gives norm h*c before applying the common integer scale. */
static void generate(batch *b, int index)
{
    static const int triples[][3] = {
        {1, 0, 1}, {3, 4, 5}, {5, 12, 13}, {8, 15, 17}, {7, 24, 25}, {33, 56, 65}
    };
    uint32_t state = (uint32_t)index + 1u;
    b->k = index % 97 == 0 ? MAX_K : 4 + 2 * draw(&state, 10);
    b->d = index % 127 == 0 ? MAX_D : 1 + draw(&state, 39);
    if (index < 3 || index >= BATCHES) {
        b->k = MAX_K;
        b->d = MAX_D;
    }
    const int *triple = triples[b->d == 1 || index < 3 || index >= BATCHES
                                ? 0 : draw(&state, 6)];
    int width = triple[1] == 0 ? 1 : 2;
    int h = 1;
    while ((h + 1) * (h + 1) * width <= b->d)
        ++h;
    if (index >= 3 && index < BATCHES)
        h = 1 + draw(&state, h);
    int radius = h * triple[2];
    int scale = (index < 3 || index >= BATCHES)
                ? MAX_Q / radius : 1 + draw(&state, MAX_Q / radius);
    b->q = radius * scale;
    for (int i = 0; i < b->k; ++i) {
        int32_t *u = b->u + i*b->d;
        for (int a = 0; a < b->d; ++a) {
            int value = a < width*h*h ? scale * triple[a % width] : 0;
            u[a] = draw(&state, 2) ? value : -value;
        }
        for (int a = b->d - 1; a > 0; --a) {
            int j = draw(&state, a + 1);
            int32_t t = u[a];
            u[a] = u[j];
            u[j] = t;
        }
        /* Boundary cases: collapse, opposite views, only antipodal negatives
         * for the first pair. They exercise the extremal integer bounds. */
        if (index < 3 && i > 0) {
            int sign = (index == 1 && i % 2) || (index == 2 && i >= 2) ? -1 : 1;
            for (int a = 0; a < b->d; ++a)
                u[a] = sign * b->u[a];
        }
    }
}

static int valid_shape(const batch *b)
{
    return b->k >= 4 && b->k <= MAX_K && b->k % 2 == 0 &&
           b->d >= 1 && b->d <= MAX_D && b->q >= 1 && b->q <= MAX_Q;
}

static int valid(const batch *b)
{
    if (!valid_shape(b))
        return 0;
    for (int i = 0; i < b->k; ++i) {
        int64_t square = 0;
        for (int a = 0; a < b->d; ++a) {
            int64_t x = b->u[i*b->d + a];
            if (x < -b->q || x > b->q)
                return 0;
            square += x * x;
        }
        if (square != b->q * b->q)
            return 0;
    }
    return 1;
}

/* Return 1 for a bounded decimal integer, 0 at clean EOF, -1 on error.
 * Reject oversize magnitudes before any arithmetic could overflow. */
static int read_number(int *remaining, int *out)
{
    int started = 0, digits = 0, sign = 1, value = 0;
    for (;;) {
        int c = getchar();
        if (c == EOF) {
            if (ferror(stdin))
                return -1;
            if (!started)
                return 0;
            break;
        }
        if (--*remaining < 0)
            return -1;
        if (isspace(c)) {
            if (started)
                break;
            continue;
        }
        if (!started && (c == '+' || c == '-')) {
            sign = c == '-' ? -1 : 1;
        } else {
            if (c < '0' || c > '9' || ++digits > 10)
                return -1;
            value = 10 * value + (c - '0');
            if (value > MAX_Q)
                return -1;
        }
        started = 1;
    }
    if (digits == 0)
        return -1;
    *out = sign * value;
    return 1;
}

static int read_batch(batch *b)
{
    int remaining = 128 * 1024;
    int value;
    if (read_number(&remaining, &b->k) != 1 ||
        read_number(&remaining, &b->d) != 1 ||
        read_number(&remaining, &value) != 1)
        return 0;
    b->q = value;
    if (!valid_shape(b))
        return 0;
    for (int i = 0; i < b->k*b->d; ++i) {
        if (read_number(&remaining, &value) != 1)
            return 0;
        b->u[i] = value;
    }
    return read_number(&remaining, &value) == 0;
}

/* Independent distance and centroid identities, with widened arithmetic. */
static void reference(const batch *b, result *out)
{
    const int64_t norm = (int64_t)b->q * b->q;
    out->off_diagonal = -b->k * norm;
    for (int a = 0; a < b->d; ++a) {
        int64_t centre = 0;
        for (int i = 0; i < b->k; ++i)
            centre += b->u[i*b->d + a];
        out->off_diagonal += centre * centre;
    }
    out->potential = out->alignment = 0;
    for (int i = 0; i < b->k; ++i) {
        int64_t pos = 0, nearest = 4 * norm;
        for (int j = 0; j < b->k; ++j) {
            int64_t dist = 0;
            for (int a = 0; a < b->d; ++a) {
                int64_t delta = b->u[i*b->d + a] - b->u[j*b->d + a];
                dist += delta * delta;
            }
            int64_t g = norm - dist / 2;
            out->gram[i*b->k+j] = (int32_t)g;
            out->potential += g * g;
            if (j == (i ^ 1))
                pos = dist;
            else if (i != j && dist < nearest)
                nearest = dist;
        }
        out->alignment += pos;
        out->margin[i] = (int32_t)((nearest - pos) / 2);
    }
}

static unsigned differences(uint64_t x)
{
    unsigned count = 0;
    for (; x; x &= x - 1)
        ++count;
    return count;
}

static unsigned mismatch(const result *a, const result *b, int k, const char **field)
{
    unsigned bits = 0;
    *field = "gram";
    for (int i = 0; i < k*k; ++i)
        bits += differences((uint32_t)a->gram[i] ^ (uint32_t)b->gram[i]);
    if (bits)
        return bits;
    *field = "potential";
    if (a->potential != b->potential)
        return differences((uint64_t)a->potential ^ (uint64_t)b->potential);
    *field = "off_diagonal";
    if (a->off_diagonal != b->off_diagonal)
        return differences((uint64_t)a->off_diagonal ^ (uint64_t)b->off_diagonal);
    *field = "alignment";
    if (a->alignment != b->alignment)
        return differences((uint64_t)a->alignment ^ (uint64_t)b->alignment);
    *field = "margin";
    for (int i = 0; i < k; ++i)
        bits += differences((uint32_t)a->margin[i] ^ (uint32_t)b->margin[i]);
    return bits;
}

static int verify(const batch *b, int index, result *actual)
{
    result expected;
    if (!valid(b)) {
        fprintf(stderr, "invalid batch %d\n", index);
        return 2;
    }
    reference(b, &expected);
    for (int p = 0; p < PATHS; ++p) {
        const char *field;
        memset(actual, 0xa5, sizeof(*actual));
        path[p](b, actual);
        unsigned bits = mismatch(&expected, actual, b->k, &field);
        if (bits) {
            fprintf(stderr, "%s %s mismatch batch=%d differing_bits=%u\n",
                    label[p], field, index, bits);
            return 1;
        }
    }
    return 0;
}

static void emit(const batch *b, const result *r)
{
    printf("%d %d %" PRId32, b->k, b->d, b->q);
    for (int i = 0; i < b->k*b->d; ++i)
        printf(" %" PRId32, b->u[i]);
    for (int i = 0; i < b->k*b->k; ++i)
        printf(" %" PRId32, r->gram[i]);
    printf(" %" PRId64 " %" PRId64 " %" PRId64,
           r->potential, r->alignment, r->off_diagonal);
    for (int i = 0; i < b->k; ++i)
        printf(" %" PRId32, r->margin[i]);
    putchar('\n');
}

static int benchmark(void)
{
    enum { INPUTS = 8 };
    static batch inputs[INPUTS];
    result out, last;
    clock_t samples[PATHS][TRIALS];
    const char *threads = getenv("OMP_NUM_THREADS");
    if (!threads || strcmp(threads, "1") != 0) {
        fputs("benchmark requires OMP_NUM_THREADS=1\n", stderr);
        return 2;
    }
    for (int i = 0; i < INPUTS; ++i) {
        generate(&inputs[i], BATCHES + i);
        int status = verify(&inputs[i], BATCHES + i, &out);
        if (status)
            return status;
    }
    reference(&inputs[(REPEATS - 1) % INPUTS], &last);
    /* One warm verification above, then rotate the measurement order. */
    for (int t = 0; t < TRIALS; ++t) {
        for (int j = 0; j < PATHS; ++j) {
            const int p = (t + j) % PATHS;
            clock_t start = clock();
            for (int i = 0; i < REPEATS; ++i)
                path[p](&inputs[i % INPUTS], &out);
            clock_t end = clock();
            const char *field;
            if (mismatch(&last, &out, MAX_K, &field)) {
                fprintf(stderr, "benchmark %s %s mismatch\n", label[p], field);
                return 1;
            }
            if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start) {
                fputs("process clock unavailable or too coarse\n", stderr);
                return 2;
            }
            clock_t elapsed = end - start;
            int slot = t;
            while (slot > 0 && samples[p][slot - 1] > elapsed) {
                samples[p][slot] = samples[p][slot - 1];
                --slot;
            }
            samples[p][slot] = elapsed;
        }
    }
    printf("Process CPU medians, %d trials × %d batches, K=%d d=%d, OMP_NUM_THREADS=1\n",
           TRIALS, REPEATS, MAX_K, MAX_D);
    for (int p = 0; p < PATHS; ++p) {
        clock_t median = samples[p][TRIALS / 2];
        printf("%s %.3f ms, %.2fx scalar\n", label[p],
               1000.0 * (double)median / CLOCKS_PER_SEC,
               (double)samples[0][TRIALS / 2] / (double)median);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("Full verification requires AVX2 and AVX-512F.\n", stderr);
        return 77;
    }
    if (argc == 2 && strcmp(argv[1], "--bench") == 0)
        return benchmark();
    int single = argc == 2 && strcmp(argv[1], "--input") == 0;
    int stream = single || (argc == 2 && strcmp(argv[1], "--emit") == 0);
    if (!stream && argc != 1) {
        fputs("usage: verify [--emit|--input|--bench]\n", stderr);
        return 2;
    }
    batch b;
    result out;
    if (single && !read_batch(&b)) {
        fputs("expected K d q followed by K*d bounded integer coordinates\n", stderr);
        return 2;
    }
    for (int i = 0; i < (single ? 1 : BATCHES); ++i) {
        if (!single)
            generate(&b, i);
        int status = verify(&b, i, &out);
        if (status)
            return status;
        if (stream)
            emit(&b, &out);
    }
    if (!stream)
        printf("scalar AVX2 AVX-512F distances: batches=%d differing_bits=0\n", BATCHES);
    return fflush(stdout) == EOF ? 2 : 0;
}
