#include "nf4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BLOCKS = 32 * GROUP, DUMP = 2 * GROUP };
static uint8_t packed[BLOCKS * PACKED], fp8[BLOCKS];
static float multiplier[BLOCKS / GROUP];
_Alignas(64) static float x[BLOCKS * BLOCK];
static const nf4_input input = { packed, fp8, multiplier, x };
static nf4_output reference[BLOCKS], actual[BLOCKS];

enum path { SCALAR, AVX2, AVX512F, PATHS };
static const char *const name[PATHS] = { "scalar", "AVX2", "AVX-512F" };
static nf4_kernel *const run[PATHS] = { nf4_scalar, nf4_avx2, nf4_avx512f };
static bool available[PATHS];

static uint32_t bits(float value)
{
    uint32_t word;
    memcpy(&word, &value, sizeof word);
    return word;
}

static float from_bits(uint32_t word)
{
    float value;
    memcpy(&value, &word, sizeof value);
    return value;
}

/* The first two exact ratios are midpoints 0 and 12. Rounding each
   numerator before exact power-of-two scaling gives the stored weight.
   The last three weights are already representable. Only division rounds. */
static bool check_normalisation(void)
{
    static const struct {
        int32_t numerator;
        int32_t denominator;
        float scale;
        uint32_t stored, rounded;
    } cases[] = {
        {-85372179, 33554432, 3.0f, 0xc022d5a2, 0xbf591cd8},
        {151497279, 33554432, 9.0f, 0x40907aa4, 0x3f006d04},
        {-10411987,  8388608, 9.0f, 0xbf9edfd3, 0xbe0d38bc},
        { 12016223, 33554432, 9.0f, 0x3eb75a5f, 0x3d22faff},
        { 11023151,  4194304, 9.0f, 0x4028332f, 0x3e9582d4}
    };
    const size_t count = sizeof cases / sizeof *cases;
    for (size_t i = 0; i < count; ++i) {
        volatile int32_t n = cases[i].numerator;
        volatile float absmax = cases[i].scale;
        const float w = (float)n / (float)cases[i].denominator;
        if (bits(w) != cases[i].stored || bits(w / absmax) != cases[i].rounded) {
            fprintf(stderr, "Binary32 normalisation mismatch for input %zu\n", i);
            return false;
        }
    }
    printf("Binary32 normalisation witnesses matched=%zu/%zu\n", count, count);
    return true;
}

/* A fixed stream with a non-zero initial state. */
static uint32_t sample(void)
{
    static uint32_t state = UINT32_C(0x4f3dbc8f);
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fixtures(void)
{
    for (size_t g = 0; g < BLOCKS / GROUP; ++g) {
        const uint32_t exponent = 117u + (uint32_t)(g % 17u);
        multiplier[g] = from_bits((exponent << 23) | (sample() & 0x7fffffu));
    }
    for (size_t b = 0; b < BLOCKS; ++b) {
        fp8[b] = (uint8_t)(b % 127u);
        for (size_t i = 0; i < PACKED; ++i)
            packed[b * PACKED + i] = (uint8_t)sample();
        for (size_t i = 0; i < BLOCK; ++i) {
            const uint32_t exponent = 120u + sample() % 11u;
            x[b * BLOCK + i] = from_bits((exponent << 23) | (sample() & 0x807fffffu));
        }
        /* Preserve both signs of zero in decoded weights and +0 in the dot. */
        if (!fp8[b]) {
            packed[b * PACKED] = 0x0f;
            x[b * BLOCK] = 1.0f;
        }
    }
    for (size_t i = 0; i < 256; ++i)
        packed[PACKED + i] = (uint8_t)i;
    memset(packed + 9 * PACKED, 0x77, PACKED);
    x[9 * BLOCK] = 1.0f;
    memset(packed + 10 * PACKED, 0x00, PACKED);
    memset(packed + 11 * PACKED, 0xff, PACKED);
}

/* Even and odd subtrees meet at their parent. The deepest sums pair
   neighbouring subtrees' leaves 32 positions apart. */
static float dot(const float *w, const float *v, size_t stride)
{
    if (stride == BLOCK)
        return *w * *v;
    return dot(w, v, stride * 2) + dot(w + stride, v + stride, stride * 2);
}

static void build_reference(size_t count)
{
    static const uint32_t table[16] = {
        0xbf800000, 0xbf3239b1, 0xbf066b30, 0xbeca32a0,
        0xbe91a24d, 0xbe3d353f, 0xbdba7871, 0x00000000,
        0x3da2faff, 0x3e24cae3, 0x3e7c04dd, 0x3ead033a,
        0x3ee1a4b8, 0x3f1007ab, 0x3f3913b3, 0x3f800000
    };
    for (size_t b = 0; b < count; ++b) {
        nf4_output *y = reference + b;
        const unsigned exponent = fp8[b] / 8;
        const unsigned significand = (exponent ? 8u : 0u) + fp8[b] % 8u;
        float scale = significand / 512.0f;
        for (unsigned j = 1; j < exponent; ++j)
            scale *= 2.0f;
        y->scale = multiplier[b / GROUP] * scale;
        for (size_t i = 0; i < PACKED; ++i) {
            const unsigned byte = packed[b * PACKED + i];
            y->index[2 * i] = (uint8_t)(byte % 16);
            y->index[2 * i + 1] = (uint8_t)(byte / 16);
        }
        for (size_t i = 0; i < BLOCK; ++i)
            y->weight[i] = from_bits(table[y->index[i]]) * y->scale;
        y->dot = dot(y->weight, x + b * BLOCK, 1);
    }
}

static size_t distance(uint32_t a, uint32_t b)
{
    size_t count = 0;
    for (uint32_t v = a ^ b; v; v &= v - 1)
        ++count;
    return count;
}

enum field { INDEX, SCALE, WEIGHT, DOT, FIELDS };

static size_t compare(size_t count, size_t diff[FIELDS])
{
    for (size_t b = 0; b < count; ++b) {
        const nf4_output *a = actual + b;
        const nf4_output *r = reference + b;
        diff[SCALE] += distance(bits(a->scale), bits(r->scale));
        diff[DOT] += distance(bits(a->dot), bits(r->dot));
        for (size_t i = 0; i < BLOCK; ++i) {
            diff[INDEX] += distance(a->index[i], r->index[i]);
            diff[WEIGHT] += distance(bits(a->weight[i]), bits(r->weight[i]));
        }
    }
    return diff[INDEX] + diff[SCALE] + diff[WEIGHT] + diff[DOT];
}

static bool verify(size_t count, bool quiet)
{
    build_reference(count);
    for (int k = 0; k < PATHS; ++k) {
        if (!available[k])
            continue;
        nf4_input bad = input;
        for (unsigned v = 127; v <= 255; ++v) {
            const uint8_t code = (uint8_t)v;
            bad.fp8 = &code;
            if (run[k](1, &bad, actual)) {
                fprintf(stderr, "%s accepted invalid scale %u\n", name[k], v);
                return false;
            }
        }
        memset(actual, 0xa5, count * sizeof *actual);
        if (!run[k](count, &input, actual)) {
            fprintf(stderr, "%s rejected valid scales\n", name[k]);
            return false;
        }
        size_t diff[FIELDS] = {0};
        const size_t total = compare(count, diff);
        if (total || !quiet)
            fprintf(total ? stderr : stdout,
                    "%s blocks=%zu weights=%zu differing_bits=%zu "
                    "(indices=%zu scales=%zu weights=%zu dots=%zu)\n",
                    name[k], count, count * BLOCK, total,
                    diff[INDEX], diff[SCALE], diff[WEIGHT], diff[DOT]);
        if (total)
            return false;
    }
    return true;
}

/* Little-endian x86 records, emitted field by field to exclude padding. */
static bool dump(void)
{
    for (size_t b = 0; b < DUMP; ++b) {
        const nf4_output *y = actual + b;
        if (fwrite(packed + b * PACKED, PACKED, 1, stdout) != 1 ||
            fwrite(fp8 + b, 1, 1, stdout) != 1 ||
            fwrite(multiplier + b / GROUP, sizeof(float), 1, stdout) != 1 ||
            fwrite(x + b * BLOCK, sizeof(float), BLOCK, stdout) != BLOCK ||
            fwrite(y->index, 1, BLOCK, stdout) != BLOCK ||
            fwrite(&y->scale, sizeof(float), 1, stdout) != 1 ||
            fwrite(y->weight, sizeof(float), BLOCK, stdout) != BLOCK ||
            fwrite(&y->dot, sizeof(float), 1, stdout) != 1)
            return false;
    }
    return fflush(stdout) == 0;
}

#ifdef NF4_MUTATE
enum fault injected = NONE;

static bool mutations(void)
{
    static const struct {
        enum fault fault;
        enum path path;
        enum field field;
    } cases[] = {
        {WRONG_BIAS, SCALAR, SCALE}, {FLUSH_SUBNORMALS, SCALAR, SCALE},
        {FIRST_GROUP, SCALAR, SCALE}, {NO_FP8, SCALAR, SCALE},
        {SWAP_NIBBLES, SCALAR, INDEX}, {THREE_BITS, SCALAR, INDEX},
        {NO_ZERO, SCALAR, WEIGHT}, {NO_SCALE, SCALAR, WEIGHT},
        {SEQUENTIAL_SUM, SCALAR, DOT}, {BAD_SPLIT, AVX2, WEIGHT},
        {LOW_TABLE, AVX512F, WEIGHT}, {LOST_QUARTER, AVX512F, DOT}
    };
    const size_t count = sizeof cases / sizeof *cases;
    size_t killed = 0, skipped = 0;
    for (size_t i = 0; i < count; ++i) {
        const enum path path = cases[i].path;
        if (!available[path]) {
            ++skipped;
            continue;
        }
        injected = cases[i].fault;
        const bool ok = run[path](DUMP, &input, actual);
        injected = NONE;
        size_t diff[FIELDS] = {0};
        if (!ok || !compare(DUMP, diff) || !diff[cases[i].field]) {
            fprintf(stderr, "Mutation %zu in %s escaped detection\n", i, name[path]);
            return false;
        }
        ++killed;
    }
    printf("Native mutations killed=%zu/%zu skipped=%zu\n", killed, count, skipped);
    return true;
}
#endif

static bool benchmark(void)
{
    enum { BATCH = 4 * GROUP, PASSES = 512, TRIALS = 7 };
    double times[PATHS][TRIALS] = {{0}};
    if (!verify(BATCH, true))
        return false;
    for (int t = 0; t < TRIALS; ++t) {
        for (int j = 0; j < PATHS; ++j) {
            const int k = (t + j) % PATHS;
            if (!available[k])
                continue;
            const clock_t start = clock();
            for (int p = 0; p < PASSES; ++p)
                if (!run[k](BATCH, &input, actual))
                    return false;
            const clock_t stop = clock();
            if (start == (clock_t)-1 || stop == (clock_t)-1 || stop <= start) {
                fputs("CPU timer failed\n", stderr);
                return false;
            }
            size_t diff[FIELDS] = {0};
            if (compare(BATCH, diff)) {
                fputs("Benchmark output mismatch\n", stderr);
                return false;
            }
            /* Insert this time into the sorted prefix of trials. */
            const double ms = 1000.0 * (double)(stop - start) / CLOCKS_PER_SEC;
            int i = t;
            while (i && times[k][i - 1] > ms) {
                times[k][i] = times[k][i - 1];
                --i;
            }
            times[k][i] = ms;
        }
    }
    printf("CPU time, trials=%d passes=%d blocks_per_pass=%d\n", TRIALS, PASSES, BATCH);
    for (int k = 0; k < PATHS; ++k) {
        if (available[k]) {
            const double ms = times[k][TRIALS / 2];
            printf("%s median_ms=%.3f speedup=%.2fx\n",
                   name[k], ms, times[SCALAR][TRIALS / 2] / ms);
        }
    }
    return true;
}

int main(int argc, char **argv)
{
    available[SCALAR] = true;
    available[AVX2] = __builtin_cpu_supports("avx2");
    available[AVX512F] = __builtin_cpu_supports("avx512f");
    for (int k = 0; k < PATHS; ++k)
        if (!available[k])
            fprintf(stderr, "Skipping %s (unavailable)\n", name[k]);
    fixtures();
    if (argc == 2 && !strcmp(argv[1], "--bench"))
        return benchmark() ? EXIT_SUCCESS : EXIT_FAILURE;
    if (argc == 2 && !strcmp(argv[1], "--dump"))
        return verify(DUMP, true) && dump() ? EXIT_SUCCESS : EXIT_FAILURE;
    if (argc != 1) {
        fputs("Expected no options, --bench or --dump\n", stderr);
        return EXIT_FAILURE;
    }
    if (!check_normalisation() || !verify(BLOCKS, false))
        return EXIT_FAILURE;
#ifdef NF4_MUTATE
    if (!mutations())
        return EXIT_FAILURE;
#endif
    return EXIT_SUCCESS;
}
