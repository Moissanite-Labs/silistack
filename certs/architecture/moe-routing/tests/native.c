/* Read private, host-endian test vectors. Only fields, expected IDs and
 * binary32 words cross the language boundary. No expected verdicts do. */
#include "moe_routing.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef TEST_VARIANTS
#include "variants.h"
#endif

static void read_bytes(void *data, size_t n) {
    if (fread(data, 1, n, stdin) != n) exit(2);
}

static uint32_t word(void) {
    uint32_t u;
    read_bytes(&u, sizeof u);
    return u;
}

static void check_rounding(void) {
    uint32_t E = word(), k = word();
    if (E > 128 || k > 8) exit(2);
    float scores[128], bias[128];
    uint32_t indices[8], slots[8], offsets[129], scatter[8], expected[8];
    MoeOutput out = {indices, slots, offsets, scatter};
    read_bytes(scores, E * sizeof *scores);
    read_bytes(bias, E * sizeof *bias);
    read_bytes(expected, k * sizeof *expected);
    const int backends[] = {MOE_SCALAR, MOE_AUTO};
    for (size_t i = 0; i < 2; ++i) {
        if (moe_route(scores, bias, 1, E, k, 1, out, backends[i]) != MOE_OK ||
            memcmp(indices, expected, k * sizeof *expected) != 0)
            exit(3);
    }
}

int main(void) {
    int64_t fields[159];
    uint32_t cases = word();
    if (!cases || moe_verify(NULL, 158)) return 2;
    for (uint32_t j = 0; j < cases; ++j) {
        uint32_t n = word();
        if (n > 159) return 2;
        read_bytes(fields, n * sizeof *fields);
        int ok = moe_verify(fields, n);
        if (j == 0 && !ok) return 3;
        putchar(ok ? '1' : '0');
#ifdef TEST_VARIANTS
        if (j == 0) {
            for (size_t i = 0; i < sizeof variants / sizeof *variants; ++i) {
                int accepted = variants[i](fields, n);
                if (accepted != 0 && accepted != 1) return 3;
                putchar(accepted ? '1' : '0');
            }
        }
#endif
    }
    uint32_t trials = word();
    for (uint32_t i = 0; i < trials; ++i) check_rounding();
    if (!trials || getchar() != EOF || ferror(stdin)) return 2;
    putchar('\n');
    return ferror(stdout) ? 2 : 0;
}
