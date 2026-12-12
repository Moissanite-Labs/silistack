/* Native API boundary tests. Run with address and undefined behavior
 * sanitizers to check the final loads from each exact-sized allocation. */
#include "../csrc/kv.h"

#include <stdio.h>
#include <stdlib.h>

static unsigned checks;

static void check(int condition, const char *name)
{
    ++checks;
    if (!condition) {
        fprintf(stderr, "native check %u failed (%s)\n", checks, name);
        exit(EXIT_FAILURE);
    }
}

/* All four buffers are valid for two rows of three INT4 coordinates.
 * Perturb one parameter at a time, including a bad final padding nibble. */
static void invalid_inputs(void)
{
    int8_t query[] = {-1, 2, 3};
    uint8_t data[] = {0x08, 0x04, 0x21, 0x0e};
    int32_t scale[] = {1, -1};
    int64_t output[] = {91, 92};
    struct args {
        int isa;
        unsigned bits;
        size_t length, rank;
        const int8_t *q;
        size_t nq;
        const uint8_t *cache;
        size_t ncache;
        const int32_t *scales;
        size_t nscales;
        int64_t *out;
        size_t nout;
    };
    const struct args valid = {
        KV_AUTO, 4, 2, 3, query, 3, data, 4, scale, 2, output, 2
    };
#define INVALID(field, value) do {                                        \
        struct args a = valid;                                            \
        a.field = (value);                                                \
        int rc = kv_scores(a.isa, a.bits, a.length, a.rank, a.q, a.nq,    \
                           a.cache, a.ncache, a.scales, a.nscales,        \
                           a.out, a.nout);                                \
        check(rc == KV_INVALID && output[0] == 91 && output[1] == 92,    \
              #field " = " #value);                                       \
    } while (0)
    INVALID(isa, -1);
    INVALID(isa, 4);
    INVALID(bits, 0);
    INVALID(bits, 3);
    INVALID(bits, 16);
    INVALID(length, 0);
    INVALID(length, KV_MAX_LENGTH + 1);
    INVALID(rank, 0);
    INVALID(rank, KV_MAX_RANK + 1);
    INVALID(q, NULL);
    INVALID(cache, NULL);
    INVALID(scales, NULL);
    INVALID(out, NULL);
    INVALID(nq, 2);
    INVALID(nq, 4);
    INVALID(ncache, 3);
    INVALID(ncache, 5);
    INVALID(nscales, 1);
    INVALID(nscales, 3);
    INVALID(nout, 1);
    INVALID(nout, 3);
    data[3] |= 0x80;
    INVALID(cache, data);
    data[3] &= 0x0f;
    data[1] |= 0x10;
    INVALID(cache, data);
#undef INVALID
}

/* Derive expected sums from signed values before packing. Check mixed
 * signs and the worst-case magnitude with both extreme multipliers. */
static void score_case(unsigned bits, size_t rank, int mixed)
{
    enum { rows = 3 };
    size_t stride = (rank * bits + 7) / 8;
    size_t blocks = (rank + KV_BLOCK - 1) / KV_BLOCK;
    int8_t *q = malloc(rank);
    uint8_t *cache = calloc(rows, stride);
    int32_t *scales = malloc(rows * blocks * sizeof(*scales));
    if (!q || !cache || !scales)
        exit(EXIT_FAILURE);
    int64_t expected[rows] = {0};
    const int modulus = 1 << bits;
    for (size_t j = 0; j < rank; ++j)
        q[j] = mixed ? (int8_t)((int)(37 * j % 256) - 128) : INT8_MIN;
    for (size_t t = 0; t < rows; ++t) {
        const int32_t multipliers[] = {INT32_MIN, INT32_MAX, -7};
        for (size_t b = 0; b < blocks; ++b)
            scales[t * blocks + b] = multipliers[(t + (mixed ? b : 0)) % rows];
        for (size_t j = 0; j < rank; ++j) {
            int x = mixed ? (int)(13 * j + 73 * t) % modulus : 0;
            int k = x - modulus / 2;
            int code = k < 0 ? k + modulus : k;
            cache[t * stride + j * bits / 8] |= (uint8_t)(code << (j * bits % 8));
            expected[t] += (int64_t)q[j] * k * scales[t * blocks + j / KV_BLOCK];
        }
    }
    for (int isa = KV_SCALAR; isa <= KV_AUTO; ++isa) {
        int64_t out[rows] = {1, 2, 3};
        int rc = kv_scores(isa, bits, rows, rank, q, rank, cache, rows * stride,
                           scales, rows * blocks, out, rows);
        if (kv_available(isa)) {
            check(rc == KV_OK, "valid call");
            for (size_t t = 0; t < rows; ++t)
                check(out[t] == expected[t], "scaled score");
        } else {
            check(rc == KV_UNAVAILABLE, "unavailable implementation");
            for (size_t t = 0; t < rows; ++t)
                check(out[t] == (int64_t)t + 1, "output modified on failure");
        }
    }
    free(q);
    free(cache);
    free(scales);
}

int main(void)
{
    check(kv_available(KV_SCALAR) && kv_available(KV_AUTO), "portable paths");
    check(!kv_available(-1) && !kv_available(4), "unknown ISA");
#ifdef KV_SCALAR_ONLY
    check(!kv_available(KV_AVX2) && !kv_available(KV_AVX512F), "scalar build");
#endif
    invalid_inputs();
    for (unsigned bits = 2; bits <= 8; bits *= 2) {
        for (size_t rank = 1; rank <= 130; ++rank)
            score_case(bits, rank, 1);
        score_case(bits, KV_MAX_RANK, 0);
        score_case(bits, KV_MAX_RANK, 1);
    }
    printf("native checks=%u\n", checks);
    return EXIT_SUCCESS;
}
