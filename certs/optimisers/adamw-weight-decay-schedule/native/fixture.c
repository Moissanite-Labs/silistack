#include "fixture.h"

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { COLUMNS = 16 };

static bool between(int64_t value, int64_t bound)
{
    return value >= -bound && value <= bound;
}

static bool allowed(const int64_t *r)
{
    return between(r[0], 1000000) && between(r[1], 1000000) &&
           0 <= r[2] && r[2] <= r[3] && r[3] <= INT64_C(1000000000000) &&
           between(r[4], 1000000) && between(r[5], 1000000) &&
           0 <= r[6] && r[6] <= UINT16_MAX &&
           (r[6] & 32767) > 0 && (r[6] & 32767) < 32640 &&
           between(r[7], 16) && 0 <= r[13] && r[13] <= 10000000 &&
           0 <= r[14] && r[14] <= 1 && 0 <= r[15] && r[15] <= 1;
}

/* A line is one compact JSON integer array. Require canonical tokens
   before any narrowing or arithmetic, including on malformed inputs. */
static bool parse(const char *p, int64_t *r)
{
    if (*p++ != '[')
        return false;
    for (size_t j = 0; j < COLUMNS; ++j) {
        char *end;
        const char *digits = p + (*p == '-');
        if (*digits < '0' || *digits > '9' || (*p == '-' && *digits == '0'))
            return false;
        errno = 0;
        intmax_t value = strtoimax(p, &end, 10);
        if (errno || value < INT64_MIN || value > INT64_MAX ||
            (*digits == '0' && end != digits + 1) ||
            *end != (j + 1 == COLUMNS ? ']' : ','))
            return false;
        r[j] = (int64_t)value;
        p = end + 1;
    }
    return strcmp(p, "\n") == 0 && allowed(r);
}

void read_fixture(const char *path, Batch *x, Result *expected)
{
    FILE *in = fopen(path, "rb");
    if (in == NULL) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    for (size_t i = 0; i < ROWS; ++i) {
        char line[512];
        int64_t r[COLUMNS];
        if (!fgets(line, sizeof line, in) || !parse(line, r) ||
            (i && r[12] != expected->norm2)) {
            fprintf(stderr, "invalid native certificate at row %zu\n", i + 1);
            exit(EXIT_FAILURE);
        }
        x->g[i] = r[0];
        x->m[i] = r[1];
        x->v[i] = r[2];
        x->h[i] = r[3];
        x->w[i] = r[4];
        x->p[i] = r[5];
        x->u[i] = (uint16_t)r[6];
        x->d[i] = (int16_t)r[7];
        expected->m[i] = r[8];
        expected->v[i] = r[9];
        expected->h[i] = r[10];
        expected->w[i] = r[11];
        expected->norm2 = r[12];
        x->tau[i] = r[13];
        expected->clip[i] = r[14];
        expected->stuck[i] = (uint16_t)r[15];
    }
    if (fgetc(in) != EOF || ferror(in) || fclose(in) != 0) {
        fputs("invalid native certificate length or read error\n", stderr);
        exit(EXIT_FAILURE);
    }
}

size_t parser_tests(void)
{
    const char *malformed[] = {
        "[]\n", "[-0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0]\n",
        "[00,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0]\n",
        "[0,0,0,0,0,0,1,0,9223372036854775808,0,0,0,0,0,0,0]\n",
        "[0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0]\n",
        "[0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0]junk\n"
    };
    const struct { size_t column; int64_t value; } invalid[] = {
        {0, -1000001}, {1, 1000001}, {2, -1}, {2, 1}, {3, INT64_MAX},
        {4, INT64_MIN}, {5, -1000001}, {6, 0}, {6, 32768}, {6, 32640},
        {6, 65535}, {6, 65537}, {7, -17}, {7, 17}, {13, 10000001},
        {13, -1}, {14, 2}, {15, 65536}
    };
    int64_t row[COLUMNS];
    size_t count = 0;
    for (size_t i = 0; i < sizeof malformed / sizeof *malformed; ++i) {
        if (parse(malformed[i], row))
            goto fail;
        ++count;
    }
    if (!parse("[0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0]\n", row))
        goto fail;
    for (size_t i = 0; i < sizeof invalid / sizeof *invalid; ++i) {
        size_t j = invalid[i].column;
        int64_t original = row[j];
        row[j] = invalid[i].value;
        if (allowed(row))
            goto fail;
        row[j] = original;
        ++count;
    }
    return count;
fail:
    fputs("parser mutation test failed\n", stderr);
    exit(EXIT_FAILURE);
}
