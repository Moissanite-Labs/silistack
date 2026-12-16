#include "fwht.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t checks;

static void check(bool ok, size_t n, bool vector, const char *what)
{
    if (!ok) {
        fprintf(stderr, "%s n=%zu: %s\n", vector ? "avx512f" : "scalar", n, what);
        exit(EXIT_FAILURE);
    }
    ++checks;
}

/* A dense oracle independent of the kernel's butterflies and bit mask. */
static int entry(size_t n, size_t row, size_t col)
{
    int sign = 1;
    if (n == 1536) {
        size_t i = row / 128, j = col / 128;
        if (i && j) {
            sign = -1;
            for (size_t k = 1; k <= 5; ++k)
                if ((i+j-2) % 11 == (k*k) % 11)
                    sign = 1;
        }
        row %= 128;
        col %= 128;
    }
    unsigned x = (unsigned)(row & col);
    x ^= x >> 8;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return x & 1u ? -sign : sign;
}

static void test_size(size_t n)
{
    static int32_t input[8192], signbuf[8193], ref[8192];
    static _Alignas(64) int32_t buf[8194];
    int32_t *signs = signbuf + 1, *v = buf + 1;
    size_t bytes = n * sizeof(*v);
    for (size_t i = 0; i < n; ++i) {
        input[i] = (int32_t)((i*31+13) % 49) - 24;
        signs[i] = (i*47+3) % 83 < 41 ? 1 : -1;
    }
    for (size_t i = 0; i < n; ++i) {
        int32_t sum = 0;
        for (size_t j = 0; j < n; ++j)
            sum += entry(n, i, j) * signs[j] * input[j];
        ref[i] = sum;
    }
    for (int mode = 0; mode <= (int)fwht_avx512(); ++mode) {
        buf[0] = INT32_MIN;
        v[n] = INT32_MAX;
        memcpy(v, input, bytes);
        check(fwht(v, signs, n, mode) && memcmp(v, ref, bytes) == 0, n, mode, "dense signed");
        check(fwht(v, NULL, n, mode), n, mode, "inverse call");
        bool exact = true;
        for (size_t i = 0; i < n; ++i)
            exact &= v[i] == (int32_t)n * signs[i] * input[i];
        check(exact, n, mode, "inverse value");

        int32_t limit = INT32_MAX / (int32_t)n;
        for (int direction = -1; direction <= 1; direction += 2) {
            for (size_t i = 0; i < n; ++i)
                v[i] = direction * signs[i] * limit;
            bool ok = fwht(v, signs, n, mode) && v[0] == direction * limit * (int32_t)n;
            for (size_t i = 1; i < n; ++i)
                ok &= v[i] == 0;
            check(ok, n, mode, "inclusive endpoint");
        }

        const int32_t invalid[] = {limit+1, -limit-1, INT32_MIN, INT32_MAX};
        for (size_t k = 0; k < sizeof(invalid)/sizeof(*invalid); ++k) {
            int32_t save = input[n-1];
            input[n-1] = invalid[k];
            memcpy(v, input, bytes);
            check(!fwht(v, signs, n, mode) && memcmp(v, input, bytes) == 0,
                  n, mode, "overflow rejection before write");
            input[n-1] = save;
        }
        memcpy(v, input, bytes);
        const int32_t bad_signs[] = {0, -2, 2, INT32_MIN, INT32_MAX};
        for (size_t k = 0; k < sizeof(bad_signs)/sizeof(*bad_signs); ++k) {
            int32_t save = signs[n-1];
            signs[n-1] = bad_signs[k];
            check(!fwht(v, signs, n, mode) && memcmp(v, input, bytes) == 0,
                  n, mode, "sign rejection before write");
            signs[n-1] = save;
        }
        check(buf[0] == INT32_MIN && v[n] == INT32_MAX, n, mode, "canaries");
    }
}

int main(void)
{
    int32_t v[3] = {1,-1,1};
    const size_t malformed[] = {0, 1, 3, 12, 1535, 1537, 8193, 16384, SIZE_MAX};
    for (int mode = 0; mode <= (int)fwht_avx512(); ++mode) {
        for (size_t i = 0; i < sizeof(malformed)/sizeof(*malformed); ++i) {
            size_t n = malformed[i];
            check(!fwht(v, NULL, n, mode), n, mode, "invalid size");
        }
        check(!fwht(NULL, NULL, 2, mode), 2, mode, "null input");
        check(!fwht(v, v, 2, mode), 2, mode, "complete overlap");
        check(!fwht(v, v+1, 2, mode), 2, mode, "forward overlap");
        check(!fwht(v+1, v, 2, mode), 2, mode, "backward overlap");
    }
    if (!fwht_avx512())
        check(!fwht(v, NULL, 2, true), 2, true, "unsupported vector call");
    for (size_t n = 2; n <= 8192; n *= 2)
        test_size(n);
    test_size(1536);
    printf("kernel checks=%zu sizes=14 avx512f=%d\n", checks, (int)fwht_avx512());
    return EXIT_SUCCESS;
}
