#include "rope.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "native check failed at line %d (%s)\n", __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

/* Signed half ties, below half, quarter turns and a product beyond int32_t. */
static void known_answers(int isa)
{
    const int32_t q[] = { 1, -1,  3, 4, 32767, -32767, 1, -1};
    const int32_t k[] = {-1,  1, -8, 11, -32767, 32767, -1, 1};
    const int32_t cm[] = {8192, 0, 0, 16384, 16384, 16384, 8191, 0};
    const int32_t cn[] = {8192, 0, -16384, 0, 16384, 16384, 8191, 0};
    const int32_t eq[] = { 1, -1, -4, 3,  65534, 0, 0, 0};
    const int32_t ek[] = {-1,  1,  8, -11, -65534, 0, 0, 0};
    const int64_t es[] = {-2, -65, -4294705156LL, 0};
    int32_t rq[8], rk[8];
    int64_t scores[4];
    CHECK(rope_run(isa, 2, 4, q, k, cm, cn, rq, rk, scores) == ROPE_OK);
    for (size_t i = 0; i < 8; ++i)
        CHECK(rq[i] == eq[i] && rk[i] == ek[i]);
    for (size_t i = 0; i < 4; ++i)
        CHECK(scores[i] == es[i]);
    CHECK(rope_verify(2, 4, q, k, cm, cn, rq, rk, scores) == ROPE_OK);
    scores[3]++;
    CHECK(rope_verify(2, 4, q, k, cm, cn, rq, rk, scores) == ROPE_MISMATCH);
    scores[3]--;
    rk[3] = INT32_MIN;
    CHECK(rope_verify(2, 4, q, k, cm, cn, rq, rk, scores) == ROPE_MISMATCH);
    rk[3] = ek[3];
    rq[1] = INT32_MAX;
    CHECK(rope_verify(2, 4, q, k, cm, cn, rq, rk, scores) == ROPE_MISMATCH);
}

static void boundaries(int isa)
{
    enum { D = 4096, ROWS = 3, N = D * ROWS };
    static int32_t q[N], k[N], cm[N], cn[N], rq[N + 1], rk[N + 1];
    int64_t scores[ROWS + 1];
    for (int i = 0; i < N; ++i) {
        q[i] = (i * 3029) % 65535 - 32767;
        k[i] = (i * 7523) % 65535 - 32767;
        cm[i] = (i * 997) % 32769 - 16384;
        cn[i] = (i * 5471) % 32769 - 16384;
    }
    /* Sweep every SIMD remainder and unaligned row start. */
    for (size_t d = 2; d <= D; d = d == 134 ? D - 2 : d + 2) {
        rq[d * ROWS] = rk[d * ROWS] = INT32_MAX;
        scores[ROWS] = INT64_MAX;
        CHECK(rope_run(isa, d, ROWS, q, k, cm, cn, rq, rk, scores) == ROPE_OK);
        CHECK(rope_verify(d, ROWS, q, k, cm, cn, rq, rk, scores) == ROPE_OK);
        CHECK(rq[d * ROWS] == INT32_MAX && rk[d * ROWS] == INT32_MAX);
        CHECK(scores[ROWS] == INT64_MAX);
    }
    for (int i = 0; i < D; ++i) {
        q[i] = 32767;
        k[i] = -32767;
        cm[i] = cn[i] = 16384;
    }
    CHECK(rope_run(isa, D, 1, q, k, cm, cn, rq, rk, scores) == ROPE_OK);
    CHECK(scores[0] == -4294705156LL * (D / 2));
    CHECK(rope_verify(D, 1, q, k, cm, cn, rq, rk, scores) == ROPE_OK);
}

static void malformed(int isa)
{
    int32_t q[34] = {0}, k[34] = {0}, cm[34] = {0}, cn[34] = {0};
    int32_t rq[34] = {41}, rk[34] = {42};
    int64_t scores[2] = {43, 44};
    CHECK(rope_run(isa, 0, 1, q, k, cm, cn, rq, rk, scores) == ROPE_INVALID);
    CHECK(rope_run(isa, 1, 1, q, k, cm, cn, rq, rk, scores) == ROPE_INVALID);
    CHECK(rope_run(isa, 4098, 1, q, k, cm, cn, rq, rk, scores) == ROPE_INVALID);
    CHECK(rope_run(isa, 2, 0, q, k, cm, cn, rq, rk, scores) == ROPE_INVALID);
    CHECK(rope_run(isa, 2, SIZE_MAX, q, k, cm, cn, rq, rk, scores) == ROPE_INVALID);
    CHECK(rope_run(isa, 2, 1, NULL, k, cm, cn, rq, rk, scores) == ROPE_INVALID);
    CHECK(rope_verify(2, 1, q, k, cm, cn, NULL, rk, scores) == ROPE_INVALID);
    int32_t *inputs[] = {q, k, cm, cn};
    for (int i = 0; i < 4; ++i) {
        int32_t limit = i < 2 ? 32767 : 16384;
        int32_t bad[] = {limit + 1, -limit - 1, INT32_MIN, INT32_MAX};
        for (int j = 0; j < 4; ++j) {
            inputs[i][33] = bad[j];
            CHECK(rope_run(isa, 34, 1, q, k, cm, cn, rq, rk, scores) == ROPE_RANGE);
            CHECK(rope_verify(34, 1, q, k, cm, cn, rq, rk, scores) == ROPE_RANGE);
            CHECK(rq[0] == 41 && rk[0] == 42 && scores[0] == 43);
        }
        inputs[i][33] = 0;
    }
}

int main(void)
{
    int32_t q[2] = {0}, k[2] = {0}, cm[2] = {0}, cn[2] = {0}, rq[2], rk[2];
    int64_t score;
    CHECK(!rope_supported(-1) && !rope_supported(4));
    CHECK(rope_supported(ROPE_SCALAR) && rope_supported(ROPE_AUTO));
#ifdef ROPE_SCALAR_ONLY
    CHECK(!rope_supported(ROPE_AVX2) && !rope_supported(ROPE_AVX512F));
#endif
    CHECK(rope_run(4, 2, 1, q, k, cm, cn, rq, rk, &score) == ROPE_INVALID);
    for (int isa = ROPE_SCALAR; isa <= ROPE_AUTO; ++isa) {
        if (rope_supported(isa)) {
            known_answers(isa);
            boundaries(isa);
            malformed(isa);
        } else {
            CHECK(rope_run(isa, 2, 1, q, k, cm, cn, rq, rk, &score) == ROPE_UNAVAILABLE);
        }
    }
    puts("native checks passed");
    return EXIT_SUCCESS;
}
