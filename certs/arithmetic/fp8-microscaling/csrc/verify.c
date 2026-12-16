/* Independent, integer-only verification of canonical lattice and block rows. */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum format_id { E2M1, E2M3, E3M2, E4M3, E5M2, E8M0 };

struct format {
    const char *name;
    int sign_bit, fraction_bits, bias, last_finite;
};

static const struct format formats[] = {
    [E2M1] = {"E2M1", 0x08, 1,   1, 0x07},
    [E2M3] = {"E2M3", 0x20, 3,   1, 0x1f},
    [E3M2] = {"E3M2", 0x20, 2,   3, 0x1f},
    [E4M3] = {"E4M3", 0x80, 3,   7, 0x7e},
    [E5M2] = {"E5M2", 0x80, 2,  15, 0x7b},
    [E8M0] = {"E8M0",    0, 0, 127, 0xfe}
};

enum kind { ZERO, SUBNORMAL, NORMAL, INFINITY_CODE, NAN_CODE };
static const char *const labels[] = {"zero", "subnormal", "normal", "inf", "nan"};

struct value {
    enum kind kind;
    int mant, exp;
};

static struct value decode(const struct format *f, int code)
{
    int sign = code & f->sign_bit;
    int magnitude = code - sign;
    int hidden = 1 << f->fraction_bits;
    int field = magnitude / hidden;
    int frac = magnitude % hidden;
    if (magnitude > f->last_finite) {
        enum kind kind = f->sign_bit && !frac ? INFINITY_CODE : NAN_CODE;
        return (struct value){kind, 0, 0};
    }
    if (!f->sign_bit)
        return (struct value){NORMAL, 1, code - f->bias};
    if (!magnitude)
        return (struct value){ZERO, 0, 0};
    int mant = field ? hidden + frac : frac;
    int exp = (field ? field : 1) - f->bias - f->fraction_bits;
    return (struct value){field ? NORMAL : SUBNORMAL, sign ? -mant : mant, exp};
}

enum { ROW_SIZE = 128, VALID = 0, INVALID = 1, FAILURE = 2 };

/* Read only the predicted number of bytes. This also rejects embedded NULs,
   alternative decimal spellings and arbitrary-length fields. */
static int check_row(FILE *fp, unsigned row, const char *expected, int length)
{
    char bytes[ROW_SIZE];
    if (length <= 0 || length >= ROW_SIZE) {
        fputs("internal certificate construction failure\n", stderr);
        return FAILURE;
    }
    size_t n = (size_t)length;
    if (fread(bytes, 1, n, fp) != n || memcmp(bytes, expected, n)) {
        fprintf(stderr, "certificate mismatch at row %u\n", row);
        return ferror(fp) ? FAILURE : INVALID;
    }
    return VALID;
}

static int interval(char *row, const struct format *f, int code)
{
    struct value a = decode(f, code);
    struct value b = decode(f, code + 1);
    if (a.kind > NORMAL || b.kind > NORMAL)
        return -1;

    /* Align just the neighbors. Even at the extremes of E8M0, both
       coefficients fit in [-16, 16] and the gap is exactly one unit. */
    int unit = a.kind == ZERO ? b.exp : a.exp;
    if (b.exp != unit && b.exp != unit + 1)
        return -1;
    int x = a.mant;
    int y = b.mant * (b.exp == unit ? 1 : 2);
    int direction = (code & f->sign_bit) ? -1 : 1;
    if (y - x != direction)
        return -1;

    /* The midpoint has odd coefficient x+y in half units. For E8M0
       parity is defined on the stored exponent byte. */
    int mid = x + y;
    int even = code + (code & 1);
    if (mid - 2 * x != 2 * y - mid || (even & 1))
        return -1;

    /* Probe two sevenths of the signed gap. Solve for the probability
       of the farther endpoint, then check the expectation in seventh units. */
    int target = 7 * x + 2 * direction;
    int p = (target - 7 * x) * direction;
    int q = 7 * (y - x) * direction;
    if (p <= 0 || p >= q || (q - p) * x + p * y != target)
        return -1;
    return snprintf(row, ROW_SIZE, "T\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",
                    f->name, code, code + 1, mid, unit - 1, even, p, q);
}

static int end_status(FILE *fp)
{
    if (fgetc(fp) != EOF) {
        fputs("trailing certificate data\n", stderr);
        return INVALID;
    }
    return ferror(fp) ? FAILURE : VALID;
}

static int verify_lattice(FILE *fp)
{
    char row[ROW_SIZE];
    unsigned codes = 0, intervals = 0;
    for (size_t i = 0; i < sizeof formats / sizeof formats[0]; ++i) {
        const struct format *f = &formats[i];
        int stride = f->sign_bit ? f->sign_bit : 256;
        int count = stride + f->sign_bit;
        for (int code = 0; code < count; ++code) {
            struct value v = decode(f, code);
            int n = snprintf(row, sizeof row, "C\t%s\t%d\t%s\t%d\t%d\n",
                             f->name, code, labels[v.kind], v.mant, v.exp);
            ++codes;
            int status = check_row(fp, codes + intervals, row, n);
            if (status != VALID)
                return status;
        }
        for (int base = 0; base < count; base += stride) {
            for (int m = 0; m < f->last_finite; ++m) {
                int n = interval(row, f, base + m);
                ++intervals;
                int status = check_row(fp, codes + intervals, row, n);
                if (status != VALID)
                    return status;
            }
        }
    }
    int status = end_status(fp);
    if (status == VALID)
        printf("verified %u encodings and %u rounding intervals\n", codes, intervals);
    return status;
}

struct block_format {
    const char *name;
    enum format_id element, scale;
    int size, width;
};

static const struct block_format blocks[] = {
    {"MXFP4",      E2M1, E8M0, 32, 4},
    {"MXFP6-E2M3", E2M3, E8M0, 32, 6},
    {"MXFP6-E3M2", E3M2, E8M0, 32, 6},
    {"MXFP8-E4M3", E4M3, E8M0, 32, 8},
    {"MXFP8-E5M2", E5M2, E8M0, 32, 8},
    {"NVFP4",      E2M1, E4M3, 16, 4}
};

static int block_row(char *row, const struct block_format *spec,
                     const int64_t *levels, int scale_code)
{
    static const int weights[] = {7, 6, 8};
    const struct format *f = &formats[spec->element];
    uint8_t packed[33] = {(uint8_t)scale_code};
    uint64_t high = 0, low = 0;
    const uint64_t radix = 1000000000;
    for (int i = 0; i < spec->size; ++i) {
        /* The common scale factors out. Measure magnitudes in fourteenths
           of the smallest subnormal to keep every probe integral. */
        int64_t x = 14 * levels[f->last_finite];
        int sign = 0;
        if (i) {
            int j = (scale_code * (spec->size - 1) + i - 1) % f->last_finite;
            int u = weights[i % 3];
            x = (14 - u) * levels[j] + u * levels[j + 1];
            if ((i & 1) && j)
                sign = f->sign_bit;
        }

        /* Search the whole finite lattice, including at the pinned peak. */
        int nearest = 0;
        int64_t error = x;
        for (int c = 1; c <= f->last_finite; ++c) {
            int64_t d = llabs(14 * levels[c] - x);
            if (d < error || (d == error && !(c & 1))) {
                nearest = c;
                error = d;
            }
        }
        int raw = nearest | sign;
        for (int bit = 0; bit < spec->width; ++bit) {
            int pos = i * spec->width + bit;
            if (raw & (1 << bit))
                packed[1 + pos / 8] |= (uint8_t)(1u << (pos % 8));
        }

        /* A residual is at most 7 * 2^29. Its square fits uint64_t,
           but the E5M2 sum can require 66 bits. Split in decimal for TSV. */
        if (error > UINT32_MAX)
            return -1;
        uint64_t square = (uint64_t)error * (uint64_t)error;
        low += square % radix;
        high += square / radix + low / radix;
        low %= radix;
    }
    static const char hex[] = "0123456789abcdef";
    char bytes[2 * sizeof packed + 1];
    int size = 1 + spec->size * spec->width / 8;
    for (int i = 0; i < size; ++i) {
        bytes[2 * i] = hex[packed[i] >> 4];
        bytes[2 * i + 1] = hex[packed[i] & 15];
    }
    bytes[2 * size] = '\0';
    if (high)
        return snprintf(row, ROW_SIZE, "B\t%s\t%d\t%s\t%" PRIu64 "%09" PRIu64 "\n",
                        spec->name, scale_code, bytes, high, low);
    return snprintf(row, ROW_SIZE, "B\t%s\t%d\t%s\t%" PRIu64 "\n",
                    spec->name, scale_code, bytes, low);
}

static int verify_blocks(FILE *fp)
{
    unsigned count = 0;
    for (size_t i = 0; i < sizeof blocks / sizeof blocks[0]; ++i) {
        const struct block_format *spec = &blocks[i];
        const struct format *f = &formats[spec->element];
        const struct format *s = &formats[spec->scale];
        int64_t levels[128] = {0};
        int unit = decode(f, 1).exp;
        for (int c = 1; c <= f->last_finite; ++c) {
            struct value v = decode(f, c);
            levels[c] = (int64_t)v.mant << (v.exp - unit);
        }
        /* The first lane equals scale times the maximum finite value.
           Every smaller positive scale would fail to cover this lane. */
        for (int code = 0; code <= s->last_finite; ++code) {
            if (!decode(s, code).mant)
                continue;
            char row[ROW_SIZE];
            int n = block_row(row, spec, levels, code);
            int status = check_row(fp, ++count, row, n);
            if (status != VALID)
                return status;
        }
    }
    int status = end_status(fp);
    if (status == VALID)
        printf("verified %u packed blocks and squared errors\n", count);
    return status;
}

static int check_file(const char *path, int (*verify)(FILE *))
{
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror("open certificate");
        return FAILURE;
    }
    int status = verify(fp);
    if (fclose(fp)) {
        perror("close certificate");
        return FAILURE;
    }
    return status;
}

int main(int argc, char **argv)
{
    if (argc != 2 && argc != 3) {
        fputs("usage: verify LATTICE [BLOCKS]\n", stderr);
        return FAILURE;
    }
    int status = check_file(argv[1], verify_lattice);
    if (status == VALID && argc == 3)
        status = check_file(argv[2], verify_blocks);
    return status;
}
