#include "cert.h"
#include "fwht.h"
#include "sha256.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *input;
static sha256 hash;
static size_t count;
static bool separated;
static bool use_vector;

/* No file integer is parsed or used as a size. Consume exactly the bytes
 * implied by the independently computed record, including separators. */
static void match(const char *s)
{
    for (const char *p = s; *p; ++p) {
        if (getc(input) != (unsigned char)*p) {
            fprintf(stderr, "rejected: record %zu differs\n", count + 1);
            exit(EXIT_FAILURE);
        }
    }
    sha_update(&hash, s, strlen(s));
}

void token(const char *s)
{
    if (separated)
        match(" ");
    match(s);
    separated = true;
}

static void decimal(wide v, bool first)
{
    char buf[42];
    char *p = buf + sizeof buf;
    *--p = 0;
    /* Taking the magnitude of each remainder also handles INT128_MIN. */
    do {
        *--p = (char)('0' + mag(v % 10));
    } while ((v /= 10) != 0);
    if (first)
        token(p);
    else
        match(p);
}

void number(wide v)
{
    if (v < 0) {
        token("-");
        decimal(v, false);
    } else {
        decimal(v, true);
    }
}

void fraction(wide a, wide b)
{
    check(b > 0, "nonpositive denominator");
    wide g = b, r = mag(a % b);
    while (r) {
        wide t = g % r;
        g = r;
        r = t;
    }
    number(a/g);
    match("/");
    decimal(b/g, false);
}

void end_record(void)
{
    match("\n");
    ++count;
    separated = false;
}

void make_signs(int32_t *dst, size_t n, uint32_t seed)
{
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        dst[i] = seed & 0x80000000u ? -1 : 1;
    }
}

void transform(int32_t *v, const int32_t *signs, size_t n)
{
    int32_t parallel[8192];
    check(n <= 8192, "transform size");
    if (use_vector) {
        memcpy(parallel, v, n * sizeof(*v));
        check(fwht(parallel, signs, n, true), "AVX-512F input");
    }
    check(fwht(v, signs, n, false), "scalar input");
    if (use_vector)
        check(memcmp(v, parallel, n * sizeof(*v)) == 0, "AVX-512F parity");
}

static void kernel_records(void)
{
    const int sizes[] = {256, 1024, 1536, 4096, 8192};
    const int seeds[] = {0, 42, 2026};
    int32_t x[8192], v[8192], signs[8192];
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i) {
        int n = sizes[i];
        for (size_t j = 0; j < sizeof seeds / sizeof *seeds; ++j) {
            int seed = seeds[j];
            make_signs(signs, n, seed);
            for (int k = 0; k < n; ++k) {
                x[k] = v[k] = ((k*17+23) % 257) - 128;
                if (!seed)
                    signs[k] = 1;
            }
            transform(v, seed ? signs : NULL, n);
            token("KERNEL");
            number(n);
            number(seed);
            wide before = 0, after = 0;
            for (int k = 0; k < n; ++k) {
                number(v[k]);
                before = add(before, mul(x[k], x[k]));
                after = add(after, mul(v[k], v[k]));
            }
            check(after == mul(n, before), "kernel energy");
            transform(v, NULL, n);
            for (int k = 0; k < n; ++k)
                check(v[k] == mul(n, mul(signs[k], x[k])), "kernel round trip");
            end_record();
        }
    }
}

int main(int argc, char **argv)
{
    check(argc == 2 || (argc == 3 && (!strcmp(argv[1], "--scalar") ||
          !strcmp(argv[1], "--avx512f"))), "usage: verify [--scalar|--avx512f] FILE");
    use_vector = argc == 2 ? fwht_avx512() : !strcmp(argv[1], "--avx512f");
    check(!use_vector || fwht_avx512(), "AVX-512F unavailable");
    input = fopen(argv[argc-1], "rb");
    check(input != NULL, "open file");
    sha_init(&hash);
    token("HIC");
    number(1);
    end_record();
    structural_records();
    moment_records();
    quant_records();
    kernel_records();
    check(getc(input) == EOF && !ferror(input), "trailing data or read error");
    check(fclose(input) == 0, "close file");
    unsigned char digest[32];
    sha_finish(&hash, digest);
    for (size_t i = 0; i < sizeof digest; ++i)
        printf("%02x", (unsigned)digest[i]);
    printf(" %zu\n", count);
    return EXIT_SUCCESS;
}
