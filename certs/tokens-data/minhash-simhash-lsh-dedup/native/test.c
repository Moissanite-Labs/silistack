#include "corpus.h"
#include <float.h>
#include <inttypes.h>
#include <string.h>

enum { CORPORA = 4096, MISMATCH = 2 };

/* Put the logical end right at the allocation boundary. Offset by an element
   to exercise unaligned vector accesses and check the prefix on return. */
static void *buffer(size_t n, size_t element)
{
    void *p = malloc((n + 1) * element);
    if (!p)
        exit(EXIT_FAILURE);
    memset(p, 0xa5, (n + 1) * element);
    return p;
}

static void compare(const char *name, const char *field, unsigned id, unsigned width,
                    unsigned r, const uint64_t *got, const uint64_t *want, size_t n)
{
    for (size_t i = 0; i <= n; ++i) {
        if (got[i] != want[i]) {
            fprintf(stderr, "mismatch %s %s corpus=%u width=%u r=%u slot=%zu xor=%016" PRIx64 "\n",
                    name, field, id, width, r, i, got[i] ^ want[i]);
            exit(MISMATCH);
        }
    }
}

/* Both all-or-nothing signatures and partial matches are intentional.
   Single-bit differences expose accidental truncation of either word size. */
static uint64_t delta(unsigned mode, unsigned bits)
{
    switch (mode % 8) {
    case 0: return 0;
    case 1: return UINT64_MAX;
    case 2: return UINT64_C(1) << (bits - 1);
    case 3: return UINT64_C(1) << (next_word() % bits);
    case 4: return next_word() & next_word() & next_word();
    case 5: return next_word();
    default: return next_word() % 4 == 0 ? next_word() : 0;
    }
}

static void exercise(unsigned id, unsigned width, unsigned r, unsigned hash_bits, size_t n)
{
    /* hash_bits is 32 or 64 for MinHash, zero for packed SimHash. */
    unsigned words = hash_bits ? 1 : width / 64;
    size_t inputs = n * (hash_bits ? width : words);
    size_t size = hash_bits == 32 ? sizeof(uint32_t) : sizeof(uint64_t);
    void *a = buffer(inputs, size);
    void *b = buffer(inputs, size);
    uint64_t *counts = buffer(n, sizeof *counts);
    uint64_t *bands = buffer(n * words, sizeof *bands);
    memset(counts + 1, 0, n * sizeof *counts);
    memset(bands + 1, 0, n * words * sizeof *bands);

    for (size_t i = 0; i < inputs; ++i) {
        uint64_t x = next_word();
        unsigned mode = id + (unsigned)(i / (hash_bits ? width : words));
        uint64_t y = x ^ delta(mode, hash_bits ? hash_bits : 64);
        if (hash_bits == 32) {
            ((uint32_t *)a)[i + 1] = (uint32_t)x;
            ((uint32_t *)b)[i + 1] = (uint32_t)y;
        } else {
            ((uint64_t *)a)[i + 1] = x;
            ((uint64_t *)b)[i + 1] = y;
        }
    }

    /* Independent reference: walk every row or bit, closing one band at a time. */
    for (size_t i = 0; i < n; ++i) {
        int hit = 1;
        for (unsigned j = 0; j < width; ++j) {
            size_t index = 1 + i * width + j;
            int equal;
            if (hash_bits == 32)
                equal = ((uint32_t *)a)[index] == ((uint32_t *)b)[index];
            else if (hash_bits == 64)
                equal = ((uint64_t *)a)[index] == ((uint64_t *)b)[index];
            else {
                size_t w = 1 + i * words + j / 64;
                uint64_t bit = UINT64_C(1) << (j % 64);
                equal = (((uint64_t *)a)[w] & bit) == (((uint64_t *)b)[w] & bit);
            }
            counts[i + 1] += (unsigned)(hash_bits ? equal : !equal);
            hit &= equal;
            if ((j + 1) % r == 0) {
                if (hit)
                    bands[1 + i * words + j / 64] |= UINT64_C(1) << (j % 64);
                hit = 1;
            }
        }
    }

    for (unsigned p = 0; p < PATHS; ++p) {
        const struct kernels *k = paths[p];
        uint64_t *got = buffer(n, sizeof *got);
        uint64_t *mask = buffer(n * words, sizeof *mask);
        int status;
        if (hash_bits == 32)
            status = k->min32((uint32_t *)a + 1, (uint32_t *)b + 1, n, width, r, got + 1, mask + 1);
        else if (hash_bits == 64)
            status = k->min64((uint64_t *)a + 1, (uint64_t *)b + 1, n, width, r, got + 1, mask + 1);
        else
            status = k->sim((uint64_t *)a + 1, (uint64_t *)b + 1, n, width, r, got + 1, mask + 1);
        if (status)
            exit(EXIT_FAILURE);
        compare(k->name, hash_bits ? "matches" : "distance", id, width, r, got, counts, n);
        compare(k->name, hash_bits ? "MinHash bands" : "SimHash bands", id, width, r,
                mask, bands, n * words);
        free(got);
        free(mask);
    }
    free(bands);
    free(counts);
    free(b);
    free(a);
}

static void dimensions(const struct kernels *k)
{
    uint64_t a = 0, b = 0, out = 0, bands = 0;
    uint32_t x = 0, y = 0;
    if (k->min32(NULL, NULL, 0, 3, 1, NULL, NULL) ||
        k->min64(NULL, NULL, 0, 64, 8, NULL, NULL) ||
        k->sim(NULL, NULL, 0, 256, 256, NULL, NULL) ||
        !k->min32(&x, &y, 1, 0, 1, &out, &bands) ||
        !k->min32(&x, &y, 1, 65, 1, &out, &bands) ||
        !k->min32(&x, &y, SIZE_MAX, 1, 1, &out, &bands) ||
        !k->min64(&a, &b, 1, 1, 0, &out, &bands) ||
        !k->min64(&a, &b, 1, 1, 2, &out, &bands) ||
        !k->min64(&a, &b, 1, 1, 1, NULL, &bands) ||
        !k->sim(&a, &b, 1, 128, 2, &out, &bands) ||
        !k->sim(&a, &b, 1, 64, 3, &out, &bands) ||
        !k->sim(&a, NULL, 1, 64, 1, &out, &bands) ||
        !k->sim(&a, &b, SIZE_MAX, 256, 1, &out, &bands))
        exit(EXIT_FAILURE);
}

/* Reproduce the loss of significance on actual binary32 hardware. */
static void cancellation(void)
{
    if (FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || sizeof(float) != 4)
        exit(EXIT_FAILURE);
    volatile float row = 0.5f;
    volatile float band = 1.0f;
    for (unsigned i = 0; i < 26; ++i)
        band *= row;
    volatile float miss = 1.0f - band;
    volatile float product = 1.0f;
    for (unsigned i = 0; i < 64; ++i)
        product *= miss;
    volatile float candidate = 1.0f - product;
    if (band != 0x1p-26f || miss != 1.0f || candidate != 0.0f)
        exit(EXIT_FAILURE);
    puts("binary32 witness s=1/2 r=26 b=64: band=2^-26, candidate=0");
}

int main(void)
{
    require_cpu();
    for (unsigned p = 0; p < PATHS; ++p)
        dimensions(paths[p]);
    unsigned id = 0;
    size_t pairs = 0;
    while (id < CORPORA) {
        for (unsigned rows = 1; rows <= 64 && id < CORPORA; ++rows) {
            for (unsigned r = 1; r <= rows && id < CORPORA; ++r) {
                if (rows % r)
                    continue;
                size_t n = 1 + id % 31;
                exercise(id, rows, r, 32, n);
                exercise(id, rows, r, 64, n);
                exercise(id, 64, 1u << (id % 7), 0, n);
                exercise(id, 256, 1u << (id % 9), 0, n);
                pairs += 4 * n;
                ++id;
            }
        }
    }
    printf("scalar, AVX2, AVX-512F: %u corpora per format, %zu pairs, 0 differing bits\n",
           id, pairs);
    cancellation();
    return EXIT_SUCCESS;
}
