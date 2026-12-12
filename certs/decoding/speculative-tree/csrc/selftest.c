#include "kernel.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr) do {                                                     \
    if (!(expr)) {                                                           \
        fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #expr);   \
        exit(EXIT_FAILURE);                                                  \
    }                                                                        \
} while (0)

static void test_mass(int isa)
{
    /* Offset the second row by an odd number of lanes. Both denominators
     * and a valid fallback ticket exceed 32 bits. */
    enum { V = 33 };
    uint32_t p[2 * V], q[2 * V], k[2 * V], r[2 * V];
    uint64_t kept[2], lost[2];
    for (size_t i = 0; i < V; ++i) {
        p[i] = q[i] = UINT32_MAX;
        p[V + i] = i < 16 ? UINT32_MAX : 0;
        q[V + i] = i >= 17 ? UINT32_MAX : 0;
    }
    CHECK(st_mass(isa, 2, V, p, q, k, r, kept, lost) == ST_OK);
    CHECK(kept[0] == UINT64_C(33) * UINT32_MAX && lost[0] == 0);
    CHECK(kept[1] == 0 && lost[1] == UINT64_C(16) * UINT32_MAX);
    for (size_t i = 0; i < V; ++i) {
        CHECK(k[i] == p[i] && r[i] == 0);
        CHECK(k[V + i] == 0 && r[V + i] == p[V + i]);
    }
    uint32_t token, accepted;
    CHECK(st_draw(V, q, k, r, kept[0] - 1, 0, &token, &accepted) == ST_OK);
    CHECK(token == 32 && accepted == 1);
    CHECK(st_draw(V, q + V, k + V, r + V, lost[1] - 1, lost[1] - 1,
                  &token, &accepted) == ST_OK);
    CHECK(token == 15 && accepted == 0);
    CHECK(st_draw(V, q, k, r, 0, 1, &token, &accepted) == ST_INVALID);
    CHECK(st_draw(V, q, k, r, kept[0], 0, &token, &accepted) == ST_INVALID);
    CHECK(st_draw(V, q + V, k + V, r + V, 0, lost[1], &token, &accepted) == ST_INVALID);
    r[0] = 1;
    CHECK(st_draw(V, q, k, r, 0, 0, &token, &accepted) == ST_INVALID);
    --q[2 * V - 1];
    CHECK(st_mass(isa, 2, V, p, q, k, r, kept, lost) == ST_INVALID);
    CHECK(st_mass(isa, 1, 1, p + V + 16, q + V + 16, k, r, kept, lost) == ST_INVALID);
    CHECK(st_mass(isa, 0, V, p, q, k, r, kept, lost) == ST_INVALID);
    CHECK(st_mass(isa, 1, V, NULL, q, k, r, kept, lost) == ST_INVALID);
    CHECK(st_mass(isa, UINT32_MAX, UINT32_MAX, p, q, k, r, kept, lost) == ST_INVALID);
}

static void test_accept(int isa)
{
    /* Include the adjacent offsets on either side of the sign bit. */
    enum { N = 33 };
    uint32_t q[N], k[N], offset[N], kept[N];
    for (size_t i = 0; i < N; ++i) {
        q[i] = UINT32_MAX;
        k[i] = UINT32_C(1) << 31;
        offset[i] = k[i] - (i % 2 == 0);
    }
    CHECK(st_accept(isa, N, q, k, offset, kept) == ST_OK);
    for (size_t i = 0; i < N; ++i)
        CHECK(kept[i] == (i % 2 == 0));
    CHECK(st_accept(isa, 0, q, k, offset, kept) == ST_INVALID);
    CHECK(st_accept(isa, N, q, k, NULL, kept) == ST_INVALID);
    offset[N - 1] = q[N - 1];
    CHECK(st_accept(isa, N, q, k, offset, kept) == ST_INVALID);
    offset[N - 1] = 0;
    offset[15] = UINT32_MAX;
    CHECK(st_accept(isa, N, q, k, offset, kept) == ST_INVALID);
    offset[15] = 0;
    q[15] = 1;
    CHECK(st_accept(isa, N, q, k, offset, kept) == ST_INVALID);
}

static void test_law(int isa)
{
    uint32_t p[] = {1, 4, 0, 2}, q[] = {3, 1, 2, 1};
    uint32_t k[4], r[4], count[4] = {0};
    uint64_t kept, lost;
    CHECK(st_mass(isa, 1, 4, p, q, k, r, &kept, &lost) == ST_OK);
    CHECK(kept == 3 && lost == 4);
    unsigned successes = 0;
    for (uint64_t i = 0; i < 7; ++i) {
        for (uint64_t j = 0; j < lost; ++j) {
            uint32_t token, accepted;
            CHECK(st_draw(4, q, k, r, i, j, &token, &accepted) == ST_OK);
            CHECK(token < 4 && accepted <= 1);
            ++count[token];
            successes += accepted;
        }
    }
    CHECK(successes == kept * lost);
    for (size_t i = 0; i < 4; ++i)
        CHECK(count[i] == p[i] * lost);
}

static void test_masks(int isa)
{
    /* Two vector blocks plus a scalar word. Check a chain and a star. */
    enum { N = 1025, W = (N + 63) / 64 };
    int32_t parents[2 * N];
    uint64_t bits[2 * N * W] = {0};
    for (int i = 0; i < N; ++i) {
        parents[i] = i - 1;
        parents[N + i] = i ? 0 : -1;
        for (int j = 0; j <= i; ++j)
            bits[i * W + j / 64] |= UINT64_C(1) << (j % 64);
        bits[(N + i) * W] = 1;
        bits[(N + i) * W + i / 64] |= UINT64_C(1) << (i % 64);
    }
    CHECK(st_masks(isa, 2, N, parents, bits) == ST_OK);
    for (size_t j = 0; j < W; ++j) {
        size_t pos = (2 * N - 1) * W + j;
        bits[pos] ^= UINT64_C(1) << 63;
        CHECK(st_masks(isa, 2, N, parents, bits) == ST_INVALID);
        bits[pos] ^= UINT64_C(1) << 63;
    }
    parents[N + 1] = -1;
    CHECK(st_masks(isa, 2, N, parents, bits) == ST_INVALID);
    parents[N + 1] = INT32_MAX;
    CHECK(st_masks(isa, 2, N, parents, bits) == ST_INVALID);
    CHECK(st_masks(isa, 0, N, parents, bits) == ST_INVALID);
    CHECK(st_masks(isa, 1, N, parents, NULL) == ST_INVALID);
    CHECK(st_masks(isa, UINT32_MAX, INT32_MAX, parents, bits) == ST_INVALID);
}

int main(void)
{
    CHECK(st_available(ST_AUTO) && st_available(ST_SCALAR));
    CHECK(!st_available(99));
    CHECK(st_mass(99, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL) == ST_UNSUPPORTED);
    CHECK(st_accept(99, 0, NULL, NULL, NULL, NULL) == ST_UNSUPPORTED);
    CHECK(st_masks(99, 0, 0, NULL, NULL) == ST_UNSUPPORTED);
    for (int isa = ST_AUTO; isa <= ST_AVX512F; ++isa) {
        if (st_available(isa)) {
            test_mass(isa);
            test_accept(isa);
            test_law(isa);
            test_masks(isa);
        } else {
            CHECK(st_masks(isa, 0, 0, NULL, NULL) == ST_UNSUPPORTED);
        }
    }
    puts("C self-test passed");
    return EXIT_SUCCESS;
}
