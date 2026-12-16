/* Exhaustive small domains, independently of the generated fixtures. */
#include "support.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void packed_groups(const mx_kernel *paths[], size_t count)
{
    for (unsigned first = 0; first < (1u << 24); first += 8) {
        uint8_t codes[32], bytes[24];
        for (unsigned group = 0; group < 8; ++group) {
            unsigned word = first + group;
            for (unsigned j = 0; j < 3; ++j)
                bytes[3*group+j] = (uint8_t)(word >> (8*j));
            for (unsigned j = 0; j < 4; ++j)
                codes[4*group+j] = (uint8_t)((word >> (6*j)) & 63u);
        }
        for (size_t p = 0; p < count; ++p) {
            uint8_t data[24], got[32];
            paths[p]->pack(codes, data);
            paths[p]->unpack(bytes, got);
            if (memcmp(data, bytes, sizeof data) || memcmp(got, codes, sizeof got)) {
                fprintf(stderr, "%s packing mismatch in batch starting at %u\n",
                        paths[p]->name, first);
                exit(EXIT_FAILURE);
            }
        }
    }
}

static void fixed_grid(const mx_kernel *paths[], size_t count, mx_format f)
{
    /* Start at zero. Spacing doubles at each normal binade after the first. */
    int levels[32] = {0};
    const int width = f == MX_E3M2 ? 4 : 8;
    int step = f == MX_E3M2 ? 256 : 512;
    for (int c = 1; c < 32; ++c) {
        levels[c] = levels[c-1] + step;
        if (c >= 2*width && c % width == 0)
            step *= 2;
    }
    for (int start = -131072; start < 131072; start += 32) {
        int32_t x[32];
        uint8_t expected[32];
        for (int j = 0; j < 32; ++j) {
            x[j] = start + j;
            int a = abs(x[j]), best = 0;
            for (int c = 1; c < 32; ++c) {
                int d = abs(a - levels[c]), current = abs(a - levels[best]);
                if (d < current || (d == current && c % 2 == 0))
                    best = c;
            }
            expected[j] = (uint8_t)(best + (x[j] < 0 ? 32 : 0));
        }
        for (size_t p = 0; p < count; ++p) {
            uint8_t got[32];
            paths[p]->quantise(f, x, got);
            if (memcmp(got, expected, sizeof got)) {
                fprintf(stderr, "%s %s quantisation mismatch in batch starting at %d\n",
                        paths[p]->name, f == MX_E3M2 ? "E3M2" : "E2M3", start);
                exit(EXIT_FAILURE);
            }
        }
    }
}

int main(void)
{
    const mx_kernel *paths[3];
    size_t count = mx_available(paths);
    packed_groups(paths, count);
    fixed_grid(paths, count, MX_E3M2);
    fixed_grid(paths, count, MX_E2M3);
    printf("%zu paths, 16777216 four-code groups, 262144 inputs per format, 0 differing bits\n",
           count);
    return EXIT_SUCCESS;
}
