#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t state = UINT32_C(0x8a43cddd);

static unsigned next_byte(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state & 255;
}

static void fail(const char *what, int isa, size_t d) {
    fprintf(stderr, "failure in %s (path %d, dimension %zu)\n", what, isa, d);
    exit(EXIT_FAILURE);
}

static void *allocate(size_t size) {
    void *ptr = malloc(size);
    if (!ptr) fail("allocation", 0, size);
    return ptr;
}

static void check_arguments(void) {
    uint8_t bits = 1;
    int8_t q = -128;
    int64_t score = 42;
    int best = eq_best();
    if (best < EQ_SCALAR || best > EQ_AVX512F || !eq_supported(best) ||
        !eq_supported(EQ_AUTO) || !eq_supported(EQ_SCALAR)) fail("dispatch", best, 0);
    for (int isa = -1; isa <= EQ_AVX512F + 1; ++isa) {
        int ok = eq_supported(isa);
        if ((isa < EQ_AUTO || isa > EQ_AVX512F) && ok) fail("unknown path", isa, 0);
        if (!ok) {
            if (eq_binary(isa, 1, 1, &bits, &bits, &score) != -1 ||
                eq_asymmetric(isa, 1, 1, &q, &bits, &score) != -1)
                fail("unsupported path", isa, 1);
            continue;
        }
        if (eq_binary(isa, 0, 1, &bits, &bits, &score) != -1 ||
            eq_asymmetric(isa, 0, 1, &q, &bits, &score) != -1 ||
            eq_binary(isa, 1, 1, NULL, &bits, &score) != -1 ||
            eq_asymmetric(isa, 1, 1, &q, NULL, &score) != -1 ||
            eq_binary(isa, 1, 1, &bits, &bits, NULL) != -1 ||
            eq_binary(isa, 1, SIZE_MAX, &bits, &bits, &score) != -1 ||
            eq_asymmetric(isa, 81, SIZE_MAX / 10, &q, &bits, &score) != -1 ||
            eq_binary(isa, 1, 0, NULL, NULL, NULL) != 0 ||
            eq_asymmetric(isa, 1, 0, NULL, NULL, NULL) != 0)
            fail("argument checks", isa, 1);
#if SIZE_MAX > INT64_MAX / 128
        if (eq_asymmetric(isa, (size_t)(INT64_MAX / 128) + 1, 1, &q, &bits, &score) != -1)
            fail("score range", isa, 1);
#endif
        if (score != 42) fail("unexpected write", isa, 1);
    }
}

static int coordinate(const uint8_t *data, size_t i) {
    return data[i / 8] & (1u << (i % 8)) ? 1 : -1;
}

static void check_corpus(size_t d) {
    enum { N = 13 };
    size_t bytes = (d + 7) / 8;
    /* Offset all inputs, with no spare byte after their final element. */
    uint8_t *bits = (uint8_t *)allocate(bytes + 1) + 1;
    uint8_t *docs = (uint8_t *)allocate(bytes * N + 1) + 1;
    int8_t *q = (int8_t *)allocate(d + 1) + 1;
    for (size_t i = 0; i < bytes; ++i) bits[i] = (uint8_t)next_byte();
    for (size_t i = 0; i < d; ++i) q[i] = (int8_t)((int)next_byte() - 128);
    for (size_t i = 0; i < bytes * N; ++i) docs[i] = (uint8_t)next_byte();
    memcpy(docs, bits, bytes);
    for (size_t i = 0; i < bytes; ++i) docs[bytes + i] = (uint8_t)~bits[i];
    if (d % 8) docs[bytes - 1] ^= (uint8_t)(255u << (d % 8));
    int64_t binary[N] = {0}, asym[N] = {0};
    for (size_t r = 0; r < N; ++r) {
        for (size_t i = 0; i < d; ++i) {
            int x = coordinate(docs + r * bytes, i);
            binary[r] += coordinate(bits, i) * x;
            asym[r] += q[i] * x;
        }
    }
    for (int isa = EQ_AUTO; isa <= EQ_AVX512F; ++isa) {
        if (!eq_supported(isa)) continue;
        int64_t a[N], b[N];
        if (eq_binary(isa, d, N, bits, docs, a) || eq_asymmetric(isa, d, N, q, docs, b))
            fail("scoring", isa, d);
        for (size_t r = 0; r < N; ++r) {
            if (a[r] != binary[r] || b[r] != asym[r]) {
                fprintf(stderr, "row %zu gave %" PRId64 " %" PRId64
                        ", expected %" PRId64 " %" PRId64 "\n", r, a[r], b[r], binary[r], asym[r]);
                fail("parity", isa, d);
            }
        }
    }
    free(q - 1);
    free(docs - 1);
    free(bits - 1);
}

static void check_large(void) {
    const size_t d = ((size_t)1 << 24) + 33;
    size_t bytes = (d + 7) / 8;
    int8_t *q = allocate(d);
    uint8_t *docs = allocate(2 * bytes);
    memset(q, 128, d);
    memset(docs, 0, bytes);
    memset(docs + bytes, 255, bytes);
    for (int isa = EQ_AUTO; isa <= EQ_AVX512F; ++isa) {
        if (!eq_supported(isa)) continue;
        int64_t score[2];
        if (eq_asymmetric(isa, d, 2, q, docs, score) ||
            score[0] != 128 * (int64_t)d || score[1] != -128 * (int64_t)d)
            fail("wide accumulator", isa, d);
        if (eq_binary(isa, d, 2, docs, docs, score) ||
            score[0] != (int64_t)d || score[1] != -(int64_t)d)
            fail("long binary scan", isa, d);
    }
    free(docs);
    free(q);
}

int main(void) {
    const size_t extra[] = {767, 768, 769, 1023, 1024, 1025, 1537, 3583, 3584,
                            3585, 4095, 4096, 4097, 7680, 7681, 8193, 65537};
    check_arguments();
    for (size_t d = 1; d <= 513; ++d) check_corpus(d);
    size_t count = sizeof extra / sizeof extra[0];
    for (size_t i = 0; i < count; ++i) check_corpus(extra[i]);
    check_large();
    printf("native parity passed for %zu dimensions including 64-bit sums\n", 514 + count);
    return EXIT_SUCCESS;
}
