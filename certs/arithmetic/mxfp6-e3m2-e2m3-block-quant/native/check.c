/* Compare each path directly with the little-endian records from tests/vectors.py. */
#include "support.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CASES = 4096, PAIRS = 64 * 64 + CASES };
_Static_assert(sizeof(int) == 4, "the fixture stream uses 32-bit exponents");

static void read_exact(void *dst, size_t bytes)
{
    if (fread(dst, 1, bytes, stdin) != bytes) {
        fputs("Incomplete oracle stream\n", stderr);
        exit(EXIT_FAILURE);
    }
}

static void mismatch(const mx_kernel *path, mx_format f, int index, const char *field)
{
    fprintf(stderr, "mismatch %s %s case %d %s\n", path->name,
            f == MX_E3M2 ? "E3M2" : "E2M3", index, field);
    exit(EXIT_FAILURE);
}

static void quantisers(const mx_kernel *paths[], size_t count, mx_format f)
{
    for (int i = 0; i < CASES; ++i) {
        int32_t x[32];
        int k;
        uint8_t expected[32];
        mx_block reference;
        read_exact(x, sizeof x);
        read_exact(expected, sizeof expected);
        read_exact(&k, sizeof k);
        read_exact(&reference, sizeof reference);
        for (size_t p = 0; p < count; ++p) {
            uint8_t codes[32];
            mx_block result;
            paths[p]->quantise(f, x, codes);
            if (memcmp(codes, expected, sizeof codes))
                mismatch(paths[p], f, i, "quantise");
            paths[p]->encode(f, x, k, &result);
            if (memcmp(&result, &reference, sizeof result))
                mismatch(paths[p], f, i, "encode");
        }
    }
}

static void codec(const mx_kernel *path, mx_format f, int i, const int32_t lut[64],
                  const uint8_t codes[32], const mx_block *reference)
{
    uint8_t data[24], unpacked[32];
    int32_t units[32];
    path->pack(codes, data);
    if (memcmp(data, reference->data, sizeof data))
        mismatch(path, f, i, "pack");
    path->unpack(reference->data, unpacked);
    if (memcmp(unpacked, codes, sizeof unpacked))
        mismatch(path, f, i, "unpack");
    path->decode(f, codes, units);
    for (int j = 0; j < 32; ++j)
        if (units[j] != lut[codes[j]])
            mismatch(path, f, i, "decode");
}

static void products(const mx_kernel *paths[], size_t count, mx_format f,
                     const int32_t lut[64])
{
    for (int i = 0; i < PAIRS; ++i) {
        uint8_t left[32], right[32];
        mx_block a, b;
        mx_product reference;
        read_exact(left, sizeof left);
        read_exact(right, sizeof right);
        read_exact(&a, sizeof a);
        read_exact(&b, sizeof b);
        read_exact(&reference.coefficient, sizeof reference.coefficient);
        read_exact(&reference.exponent, sizeof reference.exponent);
        for (int j = 0; j < 32; ++j) {
            if (left[j] > 63 || right[j] > 63 ||
                (i < 4096 && (left[j] != i / 64 || right[j] != i % 64))) {
                fputs("Invalid code pair in oracle stream\n", stderr);
                exit(EXIT_FAILURE);
            }
        }
        for (size_t p = 0; p < count; ++p) {
            mx_product result;
            codec(paths[p], f, i, lut, left, &a);
            codec(paths[p], f, i, lut, right, &b);
            if (!paths[p]->dot(f, &a, &b, &result) ||
                result.coefficient != reference.coefficient ||
                result.exponent != reference.exponent)
                mismatch(paths[p], f, i, "dot");
            if (i == 0) {
                mx_block nan = a;
                nan.scale = 255;
                if (paths[p]->dot(f, &nan, &b, &result) ||
                    paths[p]->dot(f, &a, &nan, &result))
                    mismatch(paths[p], f, i, "NaN scale");
            }
        }
    }
}

int main(void)
{
    const mx_kernel *paths[3];
    const size_t count = mx_available(paths);
    const mx_format formats[] = {MX_E3M2, MX_E2M3};
    for (size_t i = 0; i < 2; ++i) {
        int32_t lut[64];
        read_exact(lut, sizeof lut);
        quantisers(paths, count, formats[i]);
        products(paths, count, formats[i], lut);
    }
    if (fgetc(stdin) != EOF || ferror(stdin)) {
        fputs("Invalid end of oracle stream\n", stderr);
        return EXIT_FAILURE;
    }
    for (size_t p = 0; p < count; ++p)
        printf("%s  128 codes, %d quantised blocks, %d packed dots, 0 differing bits\n",
               paths[p]->name, 2 * CASES, 2 * PAIRS);
    if (count != 3)
        puts("Partial native coverage. Unsupported instruction sets were skipped.");
    return EXIT_SUCCESS;
}
