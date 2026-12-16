/* Independent exact checker for canonical, LF-terminated certificate records.
 * A common positive denominator cancels from each homogeneous identity.
 * All quadratic claims therefore use numerators in units of 1 / scale^2.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

enum { D = 256, LEVELS = 5, MAX_FIELDS = 2 + 3 * D + 5, LIMIT = 1000 };
static const int ladder[LEVELS] = {16, 32, 64, 128, D};

/* The largest field is a tail energy, at most D * (2 * LIMIT)^2.
 * Bound every token before reading its next digit. Together with the
 * field limit and canonical spelling this bounds the work on any line. */
static bool fields(FILE *in, int64_t *v, size_t *n)
{
    *n = 0;
    int ch = fgetc(in);
    while (ch == ' ') {
        if (*n == MAX_FIELDS)
            return false;
        ch = fgetc(in);
        bool negative = ch == '-';
        if (negative)
            ch = fgetc(in);
        if (ch < '0' || ch > '9')
            return false;
        bool zero = ch == '0';
        int64_t value = 0;
        do {
            value = 10 * value + (ch - '0');
            if (value > (int64_t)D * 4 * LIMIT * LIMIT)
                return false;
            ch = fgetc(in);
            if (zero && (negative || (ch >= '0' && ch <= '9')))
                return false;
        } while (ch >= '0' && ch <= '9');
        v[(*n)++] = negative ? -value : value;
    }
    return ch == '\n';
}

static bool in_range(const int64_t *v, int n, int low, int high)
{
    for (int i = 0; i < n; ++i)
        if (v[i] < low || v[i] > high)
            return false;
    return true;
}

static bool energy(const int64_t *x)
{
    if (!in_range(x, D, -LIMIT, LIMIT))
        return false;
    int64_t total = 0;
    int start = 0;
    for (int j = 0; j < LEVELS; ++j) {
        for (int i = start; i < ladder[j]; ++i)
            total += x[i] * x[i];
        if (x[D + j] != total)
            return false;
        start = ladder[j];
    }
    return true;
}

static bool margin(int64_t d, const int64_t *q)
{
    bool on_ladder = false;
    for (int j = 0; j < LEVELS; ++j)
        if (d == ladder[j])
            on_ladder = true;
    if (!on_ladder || !in_range(q, 3 * D, -LIMIT, LIMIT))
        return false;

    const int64_t *x = q + D, *y = x + D, *claim = y + D;
    int64_t delta = 0, qt = 0, dt = 0, tail = 0;
    for (int i = 0; i < D; ++i) {
        int64_t diff = x[i] - y[i];
        if (i < d) {
            delta += q[i] * diff;
        } else {
            qt += q[i] * q[i];
            dt += diff * diff;
            tail += q[i] * diff;
        }
    }

    /* Both squared gaps and qt * dt are at most (256 * 2000000)^2. */
    int64_t full = delta + tail;
    bool certified = delta > 0 && delta * delta > qt * dt;
    return tail * tail <= qt * dt && (!certified || full > 0) &&
           claim[0] == delta && claim[1] == qt && claim[2] == dt &&
           claim[3] == full && claim[4] == certified;
}

static int popcount(uint64_t word)
{
    int count = 0;
    while (word != 0) {
        word &= word - 1;
        ++count;
    }
    return count;
}

static bool signs(const int64_t *x, int d)
{
    for (int i = 0; i < d; ++i)
        if (x[i] != 1 && x[i] != -1)
            return false;
    return true;
}

static bool asymmetric(int d, const int64_t *q)
{
    const int64_t *v = q + d, *claim = v + d;
    if (!in_range(q, d, -128, 127) || !signs(v, d))
        return false;
    int64_t dot = 0, l1 = 0;
    for (int i = 0; i < d; ++i) {
        dot += q[i] * v[i];
        l1 += q[i] < 0 ? -q[i] : q[i];
    }
    return -l1 <= dot && dot <= l1 && claim[0] == dot && claim[1] == l1;
}

static bool bitplanes(int d, const int64_t *x, bool binary)
{
    const int64_t *y = x + d, *claim = y + d;
    if (binary ? !signs(x, 2 * d) : !in_range(x, 2 * d, -1, 1))
        return false;
    int pp = 0, nn = 0, pn = 0, np = 0, hamming = 0;
    int64_t dot = 0;
    for (int base = 0; base < d; base += 64) {
        uint64_t xp = 0, xn = 0, yp = 0, yn = 0;
        for (int i = base; i < d && i < base + 64; ++i) {
            uint64_t bit = UINT64_C(1) << (i - base);
            xp |= x[i] > 0 ? bit : 0;
            xn |= x[i] < 0 ? bit : 0;
            yp |= y[i] > 0 ? bit : 0;
            yn |= y[i] < 0 ? bit : 0;
            dot += x[i] * y[i];
        }
        hamming += popcount(xp ^ yp);
        pp += popcount(xp & yp);
        nn += popcount(xn & yn);
        pn += popcount(xp & yn);
        np += popcount(xn & yp);
    }
    if (binary)
        return dot == d - 2 * hamming && claim[0] == hamming && claim[1] == dot;
    return dot == pp + nn - pn - np && claim[0] == pp && claim[1] == nn &&
           claim[2] == pn && claim[3] == np && claim[4] == dot;
}

static bool hadamard(int d, const int64_t *x)
{
    if ((d != 4 && d != 16 && d != 64 && d != D) ||
        !in_range(x, 2 * d, -LIMIT, LIMIT))
        return false;
    const int64_t *y = x + d, *claim = y + d;
    int raw = 0, rotated = 0;
    int64_t dot = 0, ex = 0, ey = 0, rdot = 0, rx = 0, ry = 0;
    for (int r = 0; r < d; ++r) {
        raw += (x[r] < 0) != (y[r] < 0);
        dot += x[r] * y[r];
        ex += x[r] * x[r];
        ey += y[r] * y[r];

        /* Evaluate each Sylvester row directly. Omitting 1/sqrt(d)
         * preserves signs and multiplies quadratic quantities by d. */
        int64_t hx = 0, hy = 0;
        for (int c = 0; c < d; ++c) {
            int s = (popcount((uint64_t)(r & c)) & 1) ? -1 : 1;
            hx += s * x[c];
            hy += s * y[c];
        }
        rotated += (hx < 0) != (hy < 0);
        rdot += hx * hy;
        rx += hx * hx;
        ry += hy * hy;
    }
    return ex > 0 && ey > 0 && dot == 0 && raw == 0 && rotated > 0 &&
           rdot == d * dot && rx == d * ex && ry == d * ey &&
           claim[0] == raw && claim[1] == rotated && claim[2] == dot &&
           claim[3] == ex && claim[4] == ey;
}

static bool record(int tag, const int64_t *v, size_t n)
{
    if (n < 2)
        return false;
    if (tag == 'E' || tag == 'P' || tag == 'H') {
        if (v[0] < 1 || v[0] > LIMIT)
            return false;
        if (tag == 'E')
            return n == 1 + D + LEVELS && energy(v + 1);
        if (tag == 'P')
            return n == 2 + 3 * D + 5 && margin(v[1], v + 2);
        return v[1] >= 4 && v[1] <= D && n == 2 + 2 * (size_t)v[1] + 5 &&
               hadamard((int)v[1], v + 2);
    }
    if (v[0] < 1 || v[0] > D)
        return false;
    int d = (int)v[0];
    if (n != 1 + 2 * (size_t)d + (tag == 'T' ? 5 : 2))
        return false;
    if (tag == 'A')
        return asymmetric(d, v + 1);
    return (tag == 'B' || tag == 'T') && bitplanes(d, v + 1, tag == 'B');
}

static int verify(FILE *in, size_t *count)
{
    int tag;
    while ((tag = fgetc(in)) != EOF) {
        int64_t v[MAX_FIELDS];
        size_t n;
        if (*count == SIZE_MAX || !fields(in, v, &n) || !record(tag, v, n)) {
            if (ferror(in))
                return 2;
            fprintf(stderr, "invalid certificate at line %zu\n", *count + 1);
            return 1;
        }
        ++*count;
    }
    if (ferror(in))
        return 2;
    if (*count == 0) {
        fputs("empty certificate file\n", stderr);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fputs("usage: verify FILE\n", stderr);
        return 2;
    }
    FILE *in = fopen(argv[1], "rb");
    if (in == NULL) {
        perror("open");
        return 2;
    }
    size_t count = 0;
    int status = verify(in, &count);
    if (fclose(in) != 0 || status == 2) {
        fputs("certificate input error\n", stderr);
        return 2;
    }
    if (status == 0 && (printf("%zu\n", count) < 0 || fflush(stdout) != 0))
        return 2;
    return status;
}
