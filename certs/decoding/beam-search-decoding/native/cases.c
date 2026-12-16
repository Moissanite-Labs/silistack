/* Independent integer oracle and bounded reader for the canonical vector format. */
#include "cases.h"
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

struct candidate {
    int64_t score;
    size_t index;
};

static int compare(const void *a, const void *b)
{
    const struct candidate *u = a, *v = b;
    if (u->score != v->score)
        return u->score > v->score ? -1 : 1;
    return (u->index > v->index) - (u->index < v->index);
}

bool reference(const struct input *x, struct output *y)
{
    struct candidate ranked[CAP];
    if (!x->rows || x->rows > MAX_ROWS || !x->cols || x->cols > MAX_COLS ||
        x->k > x->rows * x->cols || x->theta < 2 || x->theta > INT64_MAX / x->theta ||
        x->num < 0 || x->num > x->den || x->den <= 0 || x->target <= 0)
        return false;
    for (size_t b = 0; b < x->rows; ++b) {
        int64_t peak = 0, total = 0;
        if (x->beam[b] > 0)
            return false;
        size_t base = b * x->cols;
        for (size_t j = base; j < base + x->cols; ++j) {
            int64_t m = x->mass[j];
            if (m < 0 || m > INT64_MAX - total)
                return false;
            total += m;
            if (m > peak)
                peak = m;
        }
        if (peak == 0 || peak > INT64_MAX / x->den)
            return false;
        int64_t remaining = total;
        y->lengths[b] = 1;
        for (size_t j = base; j < base + x->cols; ++j) {
            int64_t z = x->logits[j];
            if (x->repeated[j] != 0 && x->repeated[j] != 1)
                return false;
            int64_t factor = x->theta;
            if (x->repeated[j])
                factor = z < 0 ? factor * factor : 1;
            if (z < INT64_MIN / factor || z > INT64_MAX / factor)
                return false;
            y->penalty[j] = z * factor;
            y->keep[j] = x->mass[j] * x->den >= peak * x->num;
            y->masked[j] = y->keep[j] ? z : INT64_MIN;
            remaining -= x->mass[j];
            y->prefix[j] = total - remaining;
            y->lengths[b] += remaining > total - x->target;
            if (x->token[j] > 0 || x->token[j] < INT64_MIN - x->beam[b])
                return false;
            y->scores[j] = x->beam[b] + x->token[j];
            ranked[j] = (struct candidate){y->scores[j], j};
        }
    }
    qsort(ranked, x->rows * x->cols, sizeof *ranked, compare);
    for (size_t j = 0; j < x->k; ++j)
        y->indices[j] = ranked[j].index;
    return true;
}

/* Accept exactly the fixed-order, compact JSON emitted for these vectors. */
static bool take(const char **p, const char *literal)
{
    size_t n = strlen(literal);
    if (strncmp(*p, literal, n) != 0)
        return false;
    *p += n;
    return true;
}

static bool integer(const char **p, int64_t *result)
{
    const char *digit = *p + (**p == '-');
    if (*digit < '0' || *digit > '9' ||
        (*digit == '0' && (digit != *p || (digit[1] >= '0' && digit[1] <= '9'))))
        return false;
    char *end;
    errno = 0;
    intmax_t v = strtoimax(*p, &end, 10);
    if (errno || v < INT64_MIN || v > INT64_MAX)
        return false;
    *result = v;
    *p = end;
    return true;
}

static bool array(const char **p, const char *key, int64_t *values, size_t n)
{
    if (!take(p, key))
        return false;
    for (size_t i = 0; i < n; ++i)
        if ((i && !take(p, ",")) || !integer(p, &values[i]))
            return false;
    return take(p, "]");
}

static bool sizes(const char **p, const char *key, size_t *values, size_t n)
{
    int64_t tmp[CAP];
    if (!array(p, key, tmp, n))
        return false;
    for (size_t i = 0; i < n; ++i) {
        if (tmp[i] < 0 || (uintmax_t)tmp[i] > SIZE_MAX)
            return false;
        values[i] = (size_t)tmp[i];
    }
    return true;
}

bool decode(const char *p, size_t id, struct input *x, struct output *y)
{
    size_t shape[3];
    int64_t number, filter[4];
    if (!take(&p, "{\"id\":") || !integer(&p, &number) || number != (int64_t)id ||
        !sizes(&p, ",\"shape\":[", shape, 3) ||
        !array(&p, ",\"filter\":[", filter, 4))
        return false;
    x->rows = shape[0];
    x->cols = shape[1];
    x->k = shape[2];
    x->theta = filter[0];
    x->num = filter[1];
    x->den = filter[2];
    x->target = filter[3];
    if (x->rows == 0 || x->rows > MAX_ROWS || x->cols == 0 || x->cols > MAX_COLS)
        return false;
    size_t n = x->rows * x->cols;
    return x->k <= n &&
        array(&p, ",\"logits\":[", x->logits, n) &&
        array(&p, ",\"repeated\":[", x->repeated, n) &&
        array(&p, ",\"mass\":[", x->mass, n) &&
        array(&p, ",\"beam\":[", x->beam, x->rows) &&
        array(&p, ",\"token\":[", x->token, n) &&
        array(&p, ",\"keep\":[", y->keep, n) &&
        array(&p, ",\"masked\":[", y->masked, n) &&
        array(&p, ",\"penalty\":[", y->penalty, n) &&
        array(&p, ",\"prefix\":[", y->prefix, n) &&
        sizes(&p, ",\"lengths\":[", y->lengths, x->rows) &&
        array(&p, ",\"scores\":[", y->scores, n) &&
        sizes(&p, ",\"indices\":[", y->indices, x->k) &&
        take(&p, "}") && *p == '\0';
}
