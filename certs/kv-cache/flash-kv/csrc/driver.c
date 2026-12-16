/* A single little-endian binary request on stdin, raw reply on stdout. */
#include "flash_kv.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ATTENTION = 1, FWHT, DOT, PACK };
enum { MAX_N = 8192, MAX_D = 128 };
static float matrix[MAX_N * MAX_D], scores[MAX_N], query[MAX_D];
static float scales[MAX_N * MAX_D / 32], out[MAX_N];
static unsigned char codes[MAX_N * MAX_D / 2];

static int floats(float *buf, size_t n)
{
    if (fread(buf, sizeof(float), n, stdin) != n)
        return 0;
    for (size_t i = 0; i < n; ++i)
        if (!isfinite(buf[i]))
            return 0;
    return 1;
}

static int emit(const void *data, size_t n)
{
    return fwrite(data, 1, n, stdout) == n && fflush(stdout) == 0;
}

int main(int argc, char **argv)
{
    const uint32_t one = 1;
    if (sizeof(float) != 4 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 ||
        *(const unsigned char *)&one != 1 || argc != 2)
        return 2;
    if (!strcmp(argv[1], "probe")) {
        puts(kv_avx512() ? "avx512f" : "scalar");
        return 0;
    }
    int vec = 0;
    if (!strcmp(argv[1], "auto"))
        vec = kv_avx512();
    else if (strcmp(argv[1], "scalar"))
        return 2;

    uint32_t hdr[4];
    if (fread(hdr, sizeof *hdr, 4, stdin) != 4 ||
        hdr[0] < ATTENTION || hdr[0] > PACK || hdr[1] < 1 || hdr[1] > MAX_N ||
        (hdr[2] != 64 && hdr[2] != 128))
        return 2;
    const int op = (int)hdr[0], n = (int)hdr[1], d = (int)hdr[2];
    if ((op == ATTENTION && hdr[3] != 32 && hdr[3] != 64) ||
        (op == FWHT && (hdr[3] != 0 || n != 1)) ||
        (op >= DOT && hdr[3] != 2 && hdr[3] != 4))
        return 2;
    const int param = (int)hdr[3];
    const size_t count = (size_t)n * d, groups = count / 32;
    const size_t bytes = count * param / 8;
    if (op == DOT) {
        if (!floats(query, d) || !floats(scales, groups) ||
            fread(codes, 1, bytes, stdin) != bytes)
            return 2;
        const unsigned mask = (1u << param) - 1;
        for (size_t i = 0; i < groups; ++i)
            if (scales[i] < 0)
                return 2;
        for (size_t i = 0; i < bytes; ++i)
            for (int b = 0; b < 8; b += param)
                if (((codes[i] >> b) & mask) == mask)
                    return 2;
    } else if ((op == ATTENTION && !floats(scores, n)) || !floats(matrix, count)) {
        return 2;
    }
    if (fgetc(stdin) != EOF || ferror(stdin))
        return 2;
    switch (op) {
    case ATTENTION:
        kv_attention(vec, n, d, param, scores, matrix, out);
        return !emit(out, d * sizeof *out);
    case FWHT:
        kv_fwht(vec, d, matrix);
        return !emit(matrix, d * sizeof *matrix);
    case DOT:
        kv_dot(vec, n, d, param, query, scales, codes, out);
        return !emit(out, n * sizeof *out);
    default:
        kv_pack(vec, n, d, param, matrix, scales, codes);
        return !(emit(scales, groups * sizeof *scales) && emit(codes, bytes));
    }
}
