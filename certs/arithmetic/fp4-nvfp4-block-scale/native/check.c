#include "engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { GRID = 64 * 1024, LANES = 2 * GRID, COLS = 4096 };

static int32_t x[LANES], scale[LANES/16], twice[LANES];
static uint8_t packed[LANES/2];
static int64_t source[16*COLS], result[16*COLS];

/* Independent oracle. Decode the bit fields and minimize integer distance
 * over all eight magnitudes. A negative input retains its sign at zero. */
static int64_t value2(unsigned g, int32_t s)
{
    unsigned e = (g >> 1) & 3, m = g & 1;
    int64_t magnitude = e ? (2u + m) << (e - 1) : m;
    return (g & 8 ? -magnitude : magnitude) * s;
}

static unsigned nearest(int32_t v, int32_t s)
{
    if (!s)
        return 0;
    int64_t a = 2 * llabs(v);
    int64_t best = a;
    unsigned k = 0;
    for (unsigned m = 1; m < 8; ++m) {
        int64_t d = llabs(a - value2(m, s));
        if (d < best || (d == best && !(m & 1))) {
            best = d;
            k = m;
        }
    }
    return k | (v < 0 ? 8 : 0);
}

static int envelope(int32_t v, int32_t s, int32_t y)
{
    int64_t a = llabs(v);
    int64_t err2 = llabs(2LL*v - y);
    if (!s)
        return y == 0;
    if (a < s)
        return 2*err2 <= s;           /* |error| <= s/4 */
    if (a <= 6*s)
        return 5*err2 <= 2*a;         /* relative error <= 1/5 */
    return err2 == 2*(a - 6*s);       /* exact clipping loss */
}

static unsigned code(size_t i)
{
    return (packed[i/2] >> (4*(i%2))) & 15;
}

static int valid_lane(size_t i, int32_t s)
{
    unsigned g = code(i);
    return g == nearest(x[i], s) && twice[i] == value2(g, s)
        && envelope(x[i], s, twice[i]);
}

static int check_blocks(const struct engine *e, size_t width, size_t blocks,
                        const uint8_t *expected)
{
    size_t n = width * blocks;
    for (size_t i = 0; i < n; ++i)
        if (x[i] < -LIMIT || x[i] > LIMIT || scale[i/width] < 0 || scale[i/width] > LIMIT)
            return 0;
    memset(packed, 0xa5, n/2);
    memset(twice, 0x5a, n * sizeof *twice);
    e->encode(blocks, width, x, scale, packed);
    e->decode(blocks, width, packed, scale, twice);
    for (size_t i = 0; i < n; ++i) {
        if (!valid_lane(i, scale[i/width])
            || (expected && expected[i/2] != packed[i/2])) {
            fprintf(stderr, "%s B=%zu lane=%zu failed RTNE or reconstruction\n",
                    e->name, width, i);
            return 0;
        }
    }
    return 1;
}

static void fill(size_t width)
{
    /* Every (x,s) in [-512,511] x [1,64], then a wider deterministic sweep. */
    for (size_t i = 0; i < GRID; ++i) {
        x[i] = (int32_t)(i % 1024) - 512;
        scale[i/width] = 1 + (int32_t)(i / 1024);
    }
    uint32_t state = 17;
    for (size_t i = GRID; i < LANES; ++i) {
        state = state * 1664525u + 1013904223u;
        x[i] = (int32_t)(state % (2*LIMIT+1)) - LIMIT;
        if (i % width == 0)
            scale[i/width] = 1 + (int32_t)((state >> 9) % (LIMIT/5));
    }

    /* First two rows in the wider sweep cover both signs of all seven
     * ties. The next three test collapse, clipping and a zero scale. */
    const int32_t ties[16] = {1,3,5,7,10,14,20,24, -1,-3,-5,-7,-10,-14,-20,-24};
    int32_t *s = scale + GRID/width;
    s[0] = 4;
    s[1] = 174760;
    s[2] = s[3] = 8;
    s[4] = 0;
    s[5] = LIMIT;
    for (size_t j = 0; j < width; ++j) {
        x[GRID+j] = ties[j%16];
        x[GRID+width+j] = ties[j%16] * (s[1]/4);
        x[GRID+2*width+j] = j ? 1 : 48;
        x[GRID+3*width+j] = j ? -1 : -100;
        x[GRID+4*width+j] = j ? -1 : 0;
        x[GRID+5*width+j] = j%2 ? -LIMIT : LIMIT;
    }
}

/* Inject a packed fault even when the decoded value is updated to match.
 * Then corrupt every bit in the decoder output with the encoding intact. */
static size_t quant_faults(size_t width)
{
    size_t rejected = 0;
    for (size_t i = GRID; i < GRID + 6*width; ++i) {
        int32_t s = scale[i/width], saved = twice[i];
        for (int bit = 0; bit < 4; ++bit) {
            unsigned mask = 1u << (4*(i%2) + bit);
            packed[i/2] ^= mask;
            twice[i] = (int32_t)value2(code(i), s);
            rejected += !valid_lane(i, s);
            packed[i/2] ^= mask;
        }
        twice[i] = saved;
        unsigned char *p = (unsigned char *)&twice[i];
        for (int bit = 0; bit < 32; ++bit) {
            p[bit/8] ^= 1u << (bit%8);
            rejected += !valid_lane(i, s);
            p[bit/8] ^= 1u << (bit%8);
        }
    }
    return rejected;
}

static int check_decoder(const struct engine *e, size_t width)
{
    for (size_t i = 0; i < 256; ++i) {
        packed[i] = (uint8_t)i;
        scale[2*i/width] = LIMIT;
    }
    memset(twice, 0x5a, 512 * sizeof *twice);
    e->decode(512/width, width, packed, scale, twice);
    for (size_t i = 0; i < 512; ++i)
        if (twice[i] != value2(code(i), LIMIT))
            return 0;
    return 1;
}

static void fill_columns(void)
{
    uint32_t state = 9;
    for (size_t i = 0; i < 16; ++i) {
        for (size_t b = 0; b < COLS; ++b) {
            state = state * 22695477u + 1u;
            int64_t v = (int32_t)(state % (2*LIMIT+1)) - LIMIT;
            if (b < 16)
                v = i == b;
            else if (b == 16)
                v = i ? 1 : 48;
            else if (b == 17)
                v = LIMIT;
            else if (b == 18)
                v = i%2 ? LIMIT : -LIMIT;
            source[i*COLS+b] = v;
        }
    }
}

static int valid_column(size_t b)
{
    /* Magnitudes <= 2^24 keep both energy sums <= 2^52. */
    int64_t before = 0, after = 0;
    for (size_t i = 0; i < 16; ++i) {
        int64_t v = source[i*COLS+b], w = result[i*COLS+b];
        if (w < -16*LIMIT || w > 16*LIMIT)
            return 0;
        before += v*v;
        after += w*w;
    }
    if (after != 16*before)
        return 0;

    /* A norm check alone cannot see a row permutation or sign flip. */
    for (size_t i = 0; i < 16; ++i) {
        int64_t sum = 0;
        for (size_t j = 0; j < 16; ++j) {
            size_t bits = i & j;
            unsigned parity = (bits ^ (bits >> 1) ^ (bits >> 2) ^ (bits >> 3)) & 1;
            int64_t v = source[j*COLS+b];
            sum += parity ? -v : v;
        }
        if (result[i*COLS+b] != sum)
            return 0;
    }
    return 1;
}

static size_t hadamard_faults(void)
{
    size_t rejected = 0;
    for (size_t i = 0; i < 16; ++i) {
        for (size_t b = 0; b < 16; ++b) {
            int64_t *w = &result[i*COLS+b], saved = *w;
            *w = -saved;             /* wrong transform, same energy */
            rejected += !valid_column(b);
            *w = 2*saved;            /* wrong energy */
            rejected += !valid_column(b);
            *w = saved;
        }
    }
    return rejected;
}

static int verify(const struct engine *e)
{
    size_t rejected = 0;
    for (size_t width = 16; width <= 32; width *= 2) {
        fill(width);
        if (!check_blocks(e, width, LANES/width, NULL))
            return 0;
        size_t first = GRID + 2*width;
        if (code(first) != 7 || twice[first] != 96)
            return 0;
        for (size_t j = 1; j < width; ++j)
            if (code(first+j) || twice[first+j])
                return 0;
        rejected += quant_faults(width);
        if (!check_decoder(e, width))
            return 0;
    }
    fill_columns();
    memset(result, 0, sizeof result);
    e->h16(COLS, source, result);
    for (size_t b = 0; b < COLS; ++b)
        if (!valid_column(b))
            return 0;
    rejected += hadamard_faults();
    if (rejected != 6*(16+32)*(4+32) + 2*16*16)
        return 0;
    printf("%s B16=%d B32=%d lanes=%d decode_bytes=%d H16=%d faults_rejected=%zu mismatches=0\n",
           e->name, LANES/16, LANES/32, 2*LANES, 2*256, COLS, rejected);
    return 1;
}

/* Strict interchange: B s x0 ... x(B-1) packed_hex LF. */
static int number(const char **cursor, int32_t *out)
{
    const char *p = *cursor;
    int neg = (*p == '-');
    p += neg;
    if (*p < '0' || *p > '9' || (*p == '0' && (neg || p[1] != ' ')))
        return 0;
    int32_t v = 0;
    do {
        v = 10*v + (*p++ - '0');
        if (v > LIMIT)
            return 0;
    } while (*p >= '0' && *p <= '9');
    if (*p++ != ' ')
        return 0;
    *out = neg ? -v : v;
    *cursor = p;
    return 1;
}

static int parse(const char *p, size_t *width, uint8_t *expected)
{
    int32_t w;
    if (!number(&p, &w) || (w != 16 && w != 32)
        || !number(&p, scale) || scale[0] < 0)
        return 0;
    *width = (size_t)w;
    for (size_t i = 0; i < *width; ++i)
        if (!number(&p, x+i))
            return 0;
    if (strlen(p) != *width)
        return 0;
    const char *digits = "0123456789abcdef";
    for (size_t i = 0; i < *width; i += 2) {
        const char *hi = strchr(digits, p[i]), *lo = strchr(digits, p[i+1]);
        if (!hi || !lo)
            return 0;
        expected[i/2] = (uint8_t)(16*(hi-digits) + (lo-digits));
    }
    return 1;
}

static int vectors(const char *path, const struct engine **engines, size_t n)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 0;
    }
    size_t rows = 0, lanes = 0, used = 0;
    char line[512];
    int ch;
    while ((ch = fgetc(f)) != EOF) {
        if (ch != '\n') {
            if (ch < 32 || ch > 126 || used >= sizeof line - 1)
                break;
            line[used++] = (char)ch;
            continue;
        }
        size_t width;
        uint8_t expected[16];
        line[used] = '\0';
        if (!parse(line, &width, expected))
            break;
        for (size_t k = 0; k < n; ++k) {
            if (!check_blocks(engines[k], width, 1, expected)) {
                fprintf(stderr, "external vector %zu disagrees\n", rows+1);
                fclose(f);
                return 0;
            }
        }
        ++rows;
        lanes += width;
        used = 0;
    }
    int ok = ch == EOF && !ferror(f) && !used && rows;
    if (fclose(f) || !ok) {
        fprintf(stderr, "invalid vector stream at row %zu\n", rows+1);
        return 0;
    }
    printf("external blocks=%zu lanes=%zu engines=%zu mismatches=0\n", rows, lanes, n);
    return 1;
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    int bench = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--vectors") && !path && i+1 < argc)
            path = argv[++i];
        else if (!strcmp(argv[i], "--bench") && !bench)
            bench = 1;
        else {
            fputs("usage: verifier [--vectors file] [--bench]\n", stderr);
            return EXIT_FAILURE;
        }
    }
    const struct engine *engines[MAX_ENGINES];
    size_t n = available(engines);
    printf("dispatch=%s\n", engines[n-1]->name);
    for (size_t k = 0; k < n; ++k) {
        if (!verify(engines[k])) {
            fprintf(stderr, "%s verification failed\n", engines[k]->name);
            return EXIT_FAILURE;
        }
    }
    if (path && !vectors(path, engines, n))
        return EXIT_FAILURE;
    if (bench && !benchmark(engines, n))
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
