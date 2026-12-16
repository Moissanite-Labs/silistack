/* One decimal row per distribution. Each backend emits four results. */
#include "kernels.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

enum { HEADER = 6, MAX_N = 1024 };

static int evaluate(const uint32_t *row, size_t count)
{
    if (count < HEADER)
        return 0;
    size_t n = row[0];
    uint32_t p = row[1], q = row[2], a = row[3], b = row[4], draw = row[5];
    if (!n || n != count - HEADER || !p || p > q || !a || a > b)
        return 0;
    const uint32_t *w = row + HEADER;
    uint64_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i && w[i] > w[i - 1])
            return 0;
        total += w[i];
    }
    if (!total || total > UINT32_MAX)
        return 0;
    uint32_t target = (uint32_t)((total * p + q - 1) / q);
    const struct kernels *paths[] = {&scalar, &avx2, &avx512};
    for (size_t i = 0; i < sizeof paths / sizeof *paths; ++i) {
        const struct kernels *k = paths[i];
        size_t m = k->nucleus(w, n, target);
        size_t keep = k->min_p(w, n, a, b);
        if (!m || m > n || !keep || keep > n)
            return 0;
        uint32_t z = k->mass(w, m);
        /* Check the draw against the actual prefix before calling sample,
         * even when testing a defective mass kernel. */
        uint32_t prefix = 0;
        for (size_t j = 0; j < m; ++j)
            prefix += w[j];
        if (z != prefix || draw >= z)
            return 0;
        size_t token = k->sample(w, m, draw);
        if (token >= m || printf("%s%zu %zu %" PRIu32 " %zu",
                                 i ? " " : "", m, keep, z, token) < 0)
            return 0;
    }
    return putchar('\n') != EOF;
}

int main(void)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("AVX2 and AVX-512F are required\n", stderr);
        return EXIT_FAILURE;
    }

    /* Accumulate digits explicitly. Oversized integers must be rejected
     * before conversion, and rows must never borrow fields from a neighbour. */
    uint32_t row[HEADER + MAX_N];
    size_t count = 0;
    int c = getchar();
    for (;;) {
        if (c == EOF || c == '\n') {
            if (c == EOF && !count)
                break;
            if (!evaluate(row, count))
                return EXIT_FAILURE;
            if (c == EOF)
                break;
            count = 0;
        } else if (isdigit(c)) {
            if (count == HEADER + MAX_N)
                return EXIT_FAILURE;
            uint64_t value = 0;
            do {
                value = 10 * value + (unsigned)(c - '0');
                if (value > UINT32_MAX)
                    return EXIT_FAILURE;
                c = getchar();
            } while (isdigit(c));
            row[count++] = (uint32_t)value;
            continue;
        } else if (!isspace(c)) {
            return EXIT_FAILURE;
        }
        c = getchar();
    }
    return ferror(stdin) || fflush(stdout) == EOF ? EXIT_FAILURE : EXIT_SUCCESS;
}
