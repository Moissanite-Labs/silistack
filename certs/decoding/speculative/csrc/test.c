#include "fixture.h"
#include "speculative.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "failed at line %d: %s\n", __LINE__, #expr); \
    exit(EXIT_FAILURE); \
} } while (0)

static int advertised(void)
{
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f)
        return -1;
    char line[16384];
    int result = -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "flags", 5) == 0) {
            result = strstr(line, " avx512f ") != NULL ||
                     strstr(line, " avx512f\n") != NULL;
            break;
        }
    }
    CHECK(fclose(f) == 0);
    return result;
}

static size_t cases;

static void check_pair(const uint32_t *p, const uint32_t *q, size_t n, uint32_t d)
{
    /* Exercise unaligned starts. */
    uint32_t *buf = malloc(4 * (n + 1) * sizeof *buf);
    CHECK(buf != NULL);
    uint32_t *r = buf + 1, *s = r + n + 1;
    uint32_t *u = s + n + 1, *v = u + n + 1;
    uint32_t a = sc_scalar(p, q, n, r, s);
    uint32_t b = sc_avx512(p, q, n, u, v);
    CHECK(a == b);
    CHECK(memcmp(r, u, n * sizeof *r) == 0);
    CHECK(memcmp(s, v, n * sizeof *s) == 0);
    CHECK(sc_verify(p, q, n, d, u, v, b));
    CHECK(sc_draw(v, n, d - a) == n);
    CHECK(sc_draw(v, n, UINT32_MAX) == n);
    for (size_t i = 0; i < n; ++i) {
        if (u[i]) {
            CHECK(sc_draw(v, n, v[i] - u[i]) == i);
            CHECK(sc_draw(v, n, v[i] - 1) == i);
        }
    }
    if (d < 256) {
        for (uint32_t t = 0; t < d - a; ++t) {
            size_t i = 0;
            while (i < n && s[i] <= t)
                ++i;
            CHECK(sc_draw(v, n, t) == i);
        }
    }
    ++cases;
    free(buf);
}

static void small_pairs(void)
{
    for (uint32_t d = 1; d <= 8; ++d)
        for (uint32_t x = 0; x <= d; ++x)
            for (uint32_t y = 0; y <= d - x; ++y)
                for (uint32_t a = 0; a <= d; ++a)
                    for (uint32_t b = 0; b <= d - a; ++b) {
                        uint32_t p[] = {x, y, d - x - y};
                        uint32_t q[] = {a, b, d - a - b};
                        check_pair(p, q, 3, d);
                    }
}

static void extreme_pairs(void)
{
    const uint32_t d = UINT32_MAX;
    uint32_t p[65] = {0}, q[65] = {0};
    p[0] = d;
    q[64] = d;
    check_pair(p, q, 65, d);
    check_pair(q, p, 65, d);
    check_pair(p, p, 65, d);
    q[0] = d / 2;
    q[64] -= q[0];
    check_pair(p, q, 65, d);
    q[0] = d - 1;
    q[64] = 1;
    check_pair(p, q, 65, d);
}

static void invalid_inputs(void)
{
    uint32_t p[] = {9, 0}, q[] = {1, 8};
    uint32_t r[] = {8, 0}, s[] = {8, 8};
    CHECK(sc_verify(p, q, 2, 9, r, s, 1));
    CHECK(!sc_verify(p, q, 0, 9, r, s, 1));
    CHECK(!sc_verify(p, q, 2, 0, r, s, 1));
    CHECK(!sc_verify(NULL, q, 2, 9, r, s, 1));
    CHECK(!sc_verify(p, NULL, 2, 9, r, s, 1));
    CHECK(!sc_verify(p, q, 2, 9, NULL, s, 1));
    CHECK(!sc_verify(p, q, 2, 9, r, NULL, 1));
    CHECK(!sc_verify(p, q, 2, 9, r, s, 2));
    CHECK(!sc_verify(p, q, 2, 9, r, s, 10));
    CHECK(!sc_verify(p, q, 2, 8, r, s, 1));
    CHECK(!sc_verify(p, q, 2, 10, r, s, 2));
    CHECK(!sc_verify(p, q, 2, 9, r, r, 1));
    CHECK(!sc_verify(p, q, 2, 9, p, p, 0));
    q[1] = UINT32_MAX;
    CHECK(!sc_verify(p, q, 2, 9, r, s, 1));
    CHECK(sc_draw(NULL, 0, 0) == 0);
}

int main(void)
{
    int flag = advertised();
    int native = sc_has_avx512();
#ifdef SC_FORCE_SCALAR
    CHECK(!native);
#elif defined(__x86_64__)
    if (flag >= 0)
        CHECK(native == flag);
#endif
    small_pairs();
    extreme_pairs();
    invalid_inputs();
    uint32_t a[82], b[82];
    for (size_t n = 1; n <= 81; ++n) {
        uint32_t d = fill_pair(a + 1, b + 1, n);
        check_pair(a + 1, b + 1, n, d);
    }
    for (size_t i = 0; i < sizeof vocab_sizes / sizeof *vocab_sizes; ++i) {
        size_t n = vocab_sizes[i];
        uint32_t *p = malloc(2 * n * sizeof *p);
        CHECK(p != NULL);
        uint32_t d = fill_pair(p, p + n, n);
        check_pair(p, p + n, n, d);
        free(p);
    }
    printf("cpuinfo_avx512f=%d backend=%s pairs=%zu exact=1\n",
           flag, native ? "avx512f" : "scalar", cases);
    return 0;
}
