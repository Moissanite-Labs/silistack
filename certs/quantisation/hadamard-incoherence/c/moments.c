#include "cert.h"

enum { MAX_N = 16 };
typedef int8_t Matrix[256][256];

/* The Walsh spectrum of the histogram counts signed products of all
 * subsets, including every parity pattern in the quartic expansion.
 * Each intermediate is a signed count of at most 65536 masks. */
static void cube(int n, const Matrix h)
{
    int pure[MAX_N] = {0}, pair[MAX_N][MAX_N] = {{0}};
    int count = 1 << n;
    for (int r = 0; r < n; ++r) {
        int32_t spectrum[1 << MAX_N] = {0};
        int row = 0;
        for (int i = 0; i < n; ++i) {
            check(h[r][i] == 1 || h[r][i] == -1, "invalid sign");
            if (h[r][i] < 0)
                row |= 1 << i;
        }
        for (int mask = 0; mask < count; ++mask)
            ++spectrum[row ^ mask];
        for (int step = count / 2; step != 0; step /= 2) {
            for (int start = 0; start < count; start += 2 * step) {
                for (int i = start; i < start + step; ++i) {
                    int a = spectrum[i], b = spectrum[i + step];
                    spectrum[i] = a + b;
                    spectrum[i + step] = a - b;
                }
            }
        }
        check(spectrum[0] == count, "empty character");
        for (int subset = 1; subset < count; ++subset)
            check(spectrum[subset] == 0, "nonempty character");

        /* Only the empty character survives. Tally ordered terms,
         * so the multiplicity of a pair is tested independently. */
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k)
                    for (int l = 0; l < n; ++l) {
                        int parity = (1 << i) ^ (1 << j) ^ (1 << k) ^ (1 << l);
                        if (!spectrum[parity])
                            continue;
                        int other = i == j ? k : j;
                        if (other == i)
                            ++pure[i];
                        else if (other < i)
                            ++pair[other][i];
                        else
                            ++pair[i][other];
                    }
    }
    for (int i = 0; i < n; ++i) {
        check(pure[i] == n, "single coefficient");
        for (int j = i + 1; j < n; ++j)
            check(pair[i][j] == 6 * n, "paired coefficient");
    }
    token("CUBE");
    number(n);
    number(count);
    number(n * (n - 1) / 2);
    number(n * (n - 1) * (n - 2) * (n - 3) / 24);
    number(pure[0]);
    number(pair[0][1]);
    end_record();
}

enum Kind { FLAT, MIXED, SPIKE };

static void mean(int n, const Matrix h, enum Kind kind)
{
    const char *names[] = {"flat", "mixed", "spike"};
    int d = kind == MIXED ? 3 : 1;
    int v[MAX_N];
    wide second = 0, fourth = 0;
    for (int i = 0; i < n; ++i) {
        v[i] = kind == FLAT ? h[1][i] : kind == SPIKE ? (i == 0) : (7 * i) % 13 - 6;
        wide sq = mul(v[i], v[i]);
        second = add(second, sq);
        fourth = add(fourth, mul(sq, sq));
    }

    /* Fresh dense products for each binary pattern. |v_i| <= 6
     * bounds each projection by 96 and its square by 9216. */
    int count = 1 << n;
    wide total = 0, energy = mul(n, second);
    for (int mask = 0; mask < count; ++mask) {
        int sum = 0;
        for (int r = 0; r < n; ++r) {
            int y = 0;
            for (int i = 0; i < n; ++i)
                y += h[r][i] * (mask & (1 << i) ? -v[i] : v[i]);
            int sq = y * y;
            sum += sq;
            total = add(total, mul(sq, sq));
        }
        check(sum == energy, "signed energy");
    }

    wide norm = mul(second, second);
    wide moment = sub(mul(3, norm), mul(2, fourth));
    check(total == mul(mul(count, n), moment), "fourth moment");
    wide num = mul(n, total), den = mul(count, mul(energy, energy));
    wide kappa_num = mul(n, fourth), scale = mul(n, norm);
    wide expected = sub(mul(3, scale), mul(2, kappa_num));
    check(mul(num, scale) == mul(den, expected), "mean kurtosis");
    wide high = mul(3 * n - 2, den);
    check(num >= den && mul(n, num) <= high, "sharp kurtosis interval");
    check((num == den) == (kind == SPIKE) &&
          (mul(n, num) == high) == (kind == FLAT), "kurtosis endpoints");

    token("MEAN");
    number(n);
    token(names[kind]);
    number(d);
    fraction(total, mul(count, d * d * d * d));
    fraction(num, den);
    end_record();
}

void moment_records(void)
{
    Matrix h;
    for (int n = 4; n <= MAX_N; n += 4) {
        fill_matrix(h, n);
        cube(n, h);
        mean(n, h, FLAT);
        mean(n, h, MIXED);
        mean(n, h, SPIKE);
    }
}
