#define _POSIX_C_SOURCE 200809L
#include <stdarg.h>
#include "exact.h"
#include "sha256.h"
#include "scan.h"
#include "stability.h"
#include "kernel.h"

typedef struct {
    FILE *file;
    unsigned line;
    Sha256 hash;
} Reader;

/* Read exactly one canonical record. No numeric field in the untrusted file
 * is used as a loop bound, shift, memory size or arithmetic operand. */
static void consume(Reader *r, const char *expected) {
    ++r->line;
    size_t n = strlen(expected);
    unsigned char buf[192];
    require(n < sizeof buf, "record size");
    if (fread(buf, 1, n, r->file) != n || memcmp(buf, expected, n) != 0) {
        fprintf(stderr, "line %u: ", r->line);
        fail("certificate mismatch");
    }
    sha_update(&r->hash, expected, n);
}

static void decimal(char out[42], Wide x) {
    char *end = out;
    Wide t = magnitude(x);
    if (x < 0) *end++ = '-';
    char *start = end;
    do {
        *end++ = (char)('0' + t % 10);
        t /= 10;
    } while (t);
    *end = 0;
    while (start < --end) {
        char swap = *start;
        *start++ = *end;
        *end = swap;
    }
}

static void record(Reader *r, Rat witness, const char *fmt, ...) {
    char label[80], line[192], n[42], d[42];
    va_list args;
    va_start(args, fmt);
    int size = vsnprintf(label, sizeof label, fmt, args);
    va_end(args);
    require(size > 0 && (size_t)size < sizeof label, "record label");
    require(witness.d > 0 && common_factor(witness.n, witness.d) == 1, "noncanonical witness");
    decimal(n, witness.n);
    decimal(d, witness.d);
    size = snprintf(line, sizeof line, "%s %s/%s 0\n", label, n, d);
    require(size > 0 && (size_t)size < sizeof line, "record formatting");
    consume(r, line);
}

static const int lengths[] = {256, 1024, 4096, 16384};
enum { SEED = 17 };

static void verify(const char *path, int scalar) {
    Reader r = {.file = fopen(path, "rb"), .hash = sha_init()};
    require(r.file != NULL, "cannot open corpus");
    consume(&r, "SSM-SCAN-CERTS 1\n");
    const int step[][2] = {{1,4}, {1,2}, {1,1}, {2,1}, {10,1}};
    for (int n = 2; n <= 8; n += 2) {
        record(&r, hippo(n), "HIPPO %d", n);
        for (int j = 0; j < 5; ++j) {
            int p = step[j][0], q = step[j][1];
            record(&r, tustin(n,p,q), "TUSTIN %d %d %d", n,p,q);
        }
    }
    record(&r, euler(6,64), "EULER 6 64");
    for (int length = 8; length <= 64; length *= 2) {
        for (int kind = 0; kind < 3; ++kind)
            record(&r, lti(length,kind), "LTI %d %d", length,kind);
        const int blocks[] = {3,4,7,8,16};
        for (int dense = 0; dense <= 1; ++dense)
            for (int j = 0; j < 5; ++j)
                record(&r, affine(length,dense,blocks[j],SEED),
                       "AFFINE %d %d %d %d", length,dense,blocks[j],SEED);
        for (int chunk = 1; chunk <= length; chunk *= 2)
            record(&r, ssd(length,chunk,SEED), "SSD %d %d %d", length,chunk,SEED);
    }
    for (int j = 0; j < 4; ++j)
        for (int d = 64; d <= 128; d *= 2)
            record(&r, ri(kernel(lengths[j],d,SEED,scalar)), "KERNEL %d %d %d", lengths[j],d,SEED);
    require(fgetc(r.file) == EOF && !ferror(r.file), "trailing certificate data or read error");
    require(fclose(r.file) == 0, "closing corpus");
    char digest[65];
    sha_hex(&r.hash, digest);
    puts(digest);
}

int main(int argc, char **argv) {
    int scalar = argc >= 2 && strcmp(argv[1], "--scalar") == 0;
    require(argc == 2 + scalar, "usage: verify [--scalar] FILE | --benchmark | --features");
    const char *arg = argv[1+scalar];
    if (strcmp(arg, "--benchmark") == 0) {
        for (int j = 0; j < 4; ++j)
            for (int d = 64; d <= 128; d *= 2)
                kernel_bench(lengths[j],d,SEED,scalar);
    } else if (strcmp(arg, "--features") == 0) {
        puts(!scalar && avx_available() ? "avx512f" : "scalar");
    } else {
        verify(arg, scalar);
    }
    return 0;
}
