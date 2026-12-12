/* Small direct ABI test. Exact-sized heap arrays expose overreads to sanitizers. */
#include "lattice.h"
#include "ternary.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *storage(size_t bytes)
{
    void *p = calloc(1, bytes);
    if (!p)
        exit(EXIT_FAILURE);
    return p;
}

static uint32_t next_word(void)
{
    static uint32_t seed = 12345;
    seed = seed * UINT32_C(1664525) + UINT32_C(1013904223);
    return seed;
}

static int check_product(size_t cols, unsigned mode, unsigned paths)
{
    enum { rows = 3 };
    const size_t blocks = (cols + 63) / 64;
    const size_t bytes = rows * blocks * 8;
    int16_t *x = storage(cols * sizeof *x);
    int16_t *scales = storage(rows * blocks * sizeof *scales);
    uint8_t *masks = storage(bytes);
    uint8_t *stream = storage(bytes);
    int64_t expected[rows] = {0};
    size_t active = 0;
    for (size_t j = 0; j < cols; ++j)
        x[j] = mode == 1 ? INT16_MIN : (int32_t)(next_word() >> 16) - 32768;
    for (size_t i = 0; i < rows * blocks; ++i)
        scales[i] = mode == 1 ? INT16_MIN : (int32_t)(next_word() >> 16) - 32768;

    for (size_t r = 0; r < rows; ++r) {
        for (size_t j = 0; j < cols; ++j) {
            const uint32_t u = next_word();
            int w = (u >> 31) ? 1 : -1;
            if (mode == 0 || (mode == 2 && u % 19) || (mode == 3 && u % 3 == 0))
                w = 0;
            if (mode == 1)
                w = r == 0 ? -1 : 1;
            expected[r] += (int64_t)w * x[j] * scales[r * blocks + j / 64];
            if (w) {
                masks[r * blocks * 8 + j / 8] |= 1u << (j % 8);
                if (w < 0)
                    stream[active / 8] |= 1u << (active % 8);
                ++active;
            }
        }
    }

    const size_t sign_bytes = (active + 7) / 8;
    uint8_t *signs = sign_bytes ? storage(sign_bytes) : NULL;
    if (signs)
        memcpy(signs, stream, sign_bytes);
    free(stream);
    int ok = 1;
    for (unsigned path = 0; path <= TERNARY_AVX512; path = path ? path * 2 : 1) {
        if (path && !(paths & path))
            continue;
        int64_t y[rows] = {1, 2, 3};
        const int rc = ternary_gemv(path, rows, cols, masks, bytes, signs, sign_bytes,
                                    scales, rows * blocks, x, cols, y, rows);
        if (rc || memcmp(y, expected, sizeof y)) {
            fprintf(stderr, "failed path %u, width %zu, pattern %u, status %d\n",
                    path, cols, mode, rc);
            ok = 0;
        }
    }
    free(signs);
    free(masks);
    free(scales);
    free(x);
    return ok;
}

static int check_errors(unsigned paths)
{
    uint8_t mask[16] = {1}, sign[1] = {0};
    int16_t x[1] = {INT16_MIN}, scales[2] = {INT16_MAX, 1};
    int64_t y[2] = {17, 19};
    mask[8] = 1;

#define REJECT(code, ...) do { \
    if (ternary_gemv(__VA_ARGS__) != (code) || y[0] != 17 || y[1] != 19) { \
        fprintf(stderr, "rejection failed on line %d\n", __LINE__); \
        return 0; \
    } \
} while (0)

    for (unsigned p = 0; p <= TERNARY_AVX512; p = p ? p * 2 : 1) {
        if (p && !(paths & p)) {
            REJECT(TERNARY_UNSUPPORTED, p, 2, 1, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
            continue;
        }
        REJECT(TERNARY_ARGUMENT, p, 0, 1, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
        REJECT(TERNARY_ARGUMENT, p, 2, 0, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
        REJECT(TERNARY_ARGUMENT, p, SIZE_MAX, 1, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
        REJECT(TERNARY_ARGUMENT, p, 2, SIZE_MAX, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
        REJECT(TERNARY_ARGUMENT, p, 2, 1, NULL, 16, sign, 1, scales, 2, x, 1, y, 2);
        REJECT(TERNARY_ARGUMENT, p, 2, 1, mask, 16, NULL, 1, scales, 2, x, 1, y, 2);
        REJECT(TERNARY_ARGUMENT, p, 2, 1, mask, 16, sign, 1, NULL, 2, x, 1, y, 2);
        REJECT(TERNARY_ARGUMENT, p, 2, 1, mask, 16, sign, 1, scales, 2, NULL, 1, y, 2);
        REJECT(TERNARY_ARGUMENT, p, 2, 1, mask, 16, sign, 1, scales, 2, x, 1, NULL, 2);
        REJECT(TERNARY_FORMAT, p, 2, 1, mask, 15, sign, 1, scales, 2, x, 1, y, 2);
        REJECT(TERNARY_FORMAT, p, 2, 1, mask, 16, NULL, 0, scales, 2, x, 1, y, 2);
        REJECT(TERNARY_FORMAT, p, 2, 1, mask, 16, sign, 1, scales, 1, x, 1, y, 2);
        REJECT(TERNARY_FORMAT, p, 2, 1, mask, 16, sign, 1, scales, 2, x, 0, y, 2);
        REJECT(TERNARY_FORMAT, p, 2, 1, mask, 16, sign, 1, scales, 2, x, 1, y, 1);
        mask[15] = 128;
        REJECT(TERNARY_FORMAT, p, 2, 1, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
        mask[15] = 0;
        sign[0] = 4;
        REJECT(TERNARY_FORMAT, p, 2, 1, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
        sign[0] = 0;
    }
    REJECT(TERNARY_UNSUPPORTED, 3, 2, 1, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
    REJECT(TERNARY_UNSUPPORTED, 8, 2, 1, mask, 16, sign, 1, scales, 2, x, 1, y, 2);
#undef REJECT
    return 1;
}

static int check_lattice(void)
{
    const int32_t origin[8] = {0};
    const int32_t halves[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const int32_t large[8] = {-10000, 10000};
    const int32_t invalid[8] = {INT32_MIN};
    return lattice_check(8, halves, 4, 1, halves) == 0 &&
           lattice_check(8, halves, 4, 1, origin) == 0 &&
           lattice_check(8, halves, 3, 1, origin) == 2 &&
           lattice_check(4, halves, 4, 1, halves) == 1 &&
           lattice_check(8, large, 10000, 10000, origin) == 0 &&
           lattice_check(8, origin, 10000, 10000, large) == 2 &&
           lattice_check(8, invalid, 1, 1, origin) == 1;
}

int main(void)
{
    if (!check_lattice()) {
        fputs("lattice check failed\n", stderr);
        return EXIT_FAILURE;
    }
    const unsigned paths = ternary_paths();
    if (!(paths & TERNARY_SCALAR) || !check_errors(paths))
        return EXIT_FAILURE;

    const size_t extra[] = {511, 512, 513, 1025};
    unsigned count = 0;
    for (unsigned mode = 0; mode < 5; ++mode) {
        for (size_t i = 1; i <= 257 + sizeof extra / sizeof *extra; ++i) {
            const size_t n = i <= 257 ? i : extra[i - 258];
            if (!check_product(n, mode, paths))
                return EXIT_FAILURE;
            ++count;
        }
    }
    printf("native: %u matrices, paths %u and automatic dispatch, rejection tests passed\n",
           count, paths);
    return EXIT_SUCCESS;
}
