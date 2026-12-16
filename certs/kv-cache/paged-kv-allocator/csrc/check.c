/* Dense reference, layout permutations, arithmetic boundaries and invalid calls. */
#include "kv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #condition); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static uint32_t state = UINT32_C(367501);
static size_t cases, calls, copies, rejected;

static uint32_t next_u32(void)
{
    state = UINT32_C(1664525) * state + UINT32_C(1013904223);
    return state;
}

static void *allocate(size_t n)
{
    void *p = malloc(n ? n : 1);
    CHECK(p);
    return p;
}

enum pattern { MIXED, MINIMUM, OPPOSITE };

static void fill(void *buffer, size_t n, int bits, enum pattern pat)
{
    int bias = 1 << (bits - 1);
    for (size_t i = 0; i < n; ++i) {
        int value = pat == MINIMUM ? -bias : bias - 1;
        if (pat == MIXED)
            value = (int)(next_u32() >> (32 - bits)) - bias;
        if (bits == 8)
            ((int8_t *)buffer)[i] = (int8_t)value;
        else
            ((int16_t *)buffer)[i] = (int16_t)value;
    }
}

static int64_t elem(const void *data, int bits, size_t i)
{
    return bits == 8 ? ((const int8_t *)data)[i] : ((const int16_t *)data)[i];
}

static void reference(int bits, size_t length, size_t heads, size_t dim,
                      const void *q, const void *keys, const void *values,
                      int64_t *scores, int64_t *out)
{
    for (size_t h = 0; h < heads; ++h) {
        for (size_t t = 0; t < length; ++t) {
            size_t row = t * heads + h;
            int64_t s = 0;
            for (size_t j = 0; j < dim; ++j)
                s += elem(q, bits, h * dim + j) * elem(keys, bits, row * dim + j);
            scores[row] = s;
        }
        for (size_t j = 0; j < dim; ++j) {
            int64_t total = 0;
            for (size_t t = 0; t < length; ++t) {
                size_t row = t * heads + h;
                total += scores[row] * elem(values, bits, row * dim + j);
            }
            out[h * dim + j] = total;
        }
    }
}

static void run_case(int bits, size_t B, size_t M, size_t L, size_t H, size_t D,
                     enum pattern pat)
{
    size_t row = H * D * (bits / 8);
    size_t sb = L * H * sizeof(int64_t), ob = H * D * sizeof(int64_t);
    uint32_t *table = allocate(M * sizeof *table);
    void *q = allocate(row);
    unsigned char *k = allocate(row * L), *v = allocate(row * L);
    unsigned char *pk = allocate(row * B * M), *pv = allocate(row * B * M);
    int64_t *raw = allocate(sb), *expected = allocate(ob);
    int64_t *scores = allocate(sb), *out = allocate(ob);

    fill(q, H * D, bits, pat == OPPOSITE ? MINIMUM : pat);
    fill(k, L * H * D, bits, pat);
    fill(v, L * H * D, bits, pat);
    reference(bits, L, H, D, q, k, v, raw, expected);
    for (size_t i = 0; i < M; ++i)
        table[i] = (uint32_t)i;

    for (int shuffled = 0; shuffled <= 1; ++shuffled) {
        if (shuffled) {
            for (size_t i = M; i > 1; --i) {
                size_t j = next_u32() % i;
                uint32_t tmp = table[j];
                table[j] = table[i - 1];
                table[i - 1] = tmp;
            }
        }
        memset(pk, 0x7f, row * B * M);
        memset(pv, 0xa5, row * B * M);
        for (size_t t = 0; t < L; ++t) {
            size_t slot = B * table[t / B] + t % B;
            memcpy(pk + slot * row, k + t * row, row);
            memcpy(pv + slot * row, v + t * row, row);
        }
        for (int isa = KV_SCALAR; isa <= KV_AUTO; ++isa) {
            if (!kv_supported(isa))
                continue;
            memset(scores, 0x5a, sb);
            memset(out, 0x5a, ob);
            int rc = kv_attention(isa, bits, B, M, L, H, D, table, q, pk, pv, scores, out);
            if (rc || memcmp(raw, scores, sb) || memcmp(expected, out, ob)) {
                fprintf(stderr, "mismatch: isa=%d bits=%d B=%zu L=%zu D=%zu shuffle=%d\n",
                        isa, bits, B, L, D, shuffled);
                exit(EXIT_FAILURE);
            }
            ++calls;
        }
    }
    ++cases;
    free(table);
    free(q);
    free(k);
    free(v);
    free(pk);
    free(pv);
    free(raw);
    free(expected);
    free(scores);
    free(out);
}

static void check_copy(void)
{
    unsigned char src[264], dst[264];
    for (size_t i = 0; i < sizeof src; ++i)
        src[i] = (unsigned char)next_u32();
    for (int isa = KV_SCALAR; isa <= KV_AUTO; ++isa) {
        if (!kv_supported(isa))
            continue;
        for (size_t n = 0; n <= 257; ++n) {
            memset(dst, 0x55, sizeof dst);
            CHECK(!kv_copy(isa, dst + 3, src + 1, n));
            CHECK(!memcmp(dst + 3, src + 1, n));
            CHECK(dst[2] == 0x55 && dst[n + 3] == 0x55);
            ++copies;
        }
        CHECK(!kv_copy(isa, src, src, sizeof src));
    }
}

#define REJECT(call) do { CHECK((call) == -1); ++rejected; } while (0)

static void check_errors(void)
{
    uint32_t table[] = {0, 1};
    int16_t data[4097 * 4] = {0};
    int64_t scores[8] = {7}, out[4] = {9};
    CHECK(kv_supported(KV_AUTO) && kv_supported(KV_SCALAR));
    CHECK(!kv_supported(-1) && !kv_supported(4));
    REJECT(kv_copy(4, data, data, 2));
    REJECT(kv_copy(KV_AUTO, NULL, data, 2));
    REJECT(kv_copy(KV_AUTO, data, data + 1, 4));
    REJECT(kv_copy(KV_AUTO, data + 1, data, 4));
    REJECT(kv_copy(KV_AUTO, data, data, SIZE_MAX));

#define TRY(isa,bits,B,M,L,H,D) \
    kv_attention(isa,bits,B,M,L,H,D,table,data,data,data,scores,out)
    REJECT(TRY(-1, 16, 4, 2, 7, 1, 1));
    REJECT(TRY(0, 32, 4, 2, 7, 1, 1));
    REJECT(TRY(0, 16, 3, 2, 5, 1, 1));
    REJECT(TRY(0, 16, 4, 0, 7, 1, 1));
    REJECT(TRY(0, 16, 4, 1, 7, 1, 1));
    REJECT(TRY(0, 16, 4, 2, 7, 0, 1));
    REJECT(TRY(0, 16, 4, 2, 7, 1, 0));
    REJECT(TRY(0, 16, 4, SIZE_MAX, 7, 1, 1));
    REJECT(TRY(0, 16, 4, 2, SIZE_MAX, 1, 1));
    REJECT(TRY(0, 16, 4, 2, 7, SIZE_MAX, 1));
    REJECT(TRY(0, 16, 4, 2, 7, 1, SIZE_MAX));
    REJECT(TRY(0, 16, 4, 2, 4, 1, 65536));
    REJECT(kv_attention(0, 16, 4, 2, 7, 1, 1, NULL, data, data, data, scores, out));
    REJECT(kv_attention(0, 16, 4, 2, 7, 1, 1, table, data, data, data, scores, scores));
    for (int isa = KV_SCALAR; isa <= KV_AUTO; ++isa) {
        if (!kv_supported(isa))
            REJECT(TRY(isa, 16, 4, 2, 7, 1, 1));
    }
    table[1] = 0;
    REJECT(TRY(0, 16, 4, 2, 7, 1, 1));
    REJECT(TRY(0, 16, 4, 4097, 7, 1, 1));
    table[1] = UINT32_MAX;
    REJECT(TRY(0, 16, 4, 2, 7, 1, 1));
    REJECT(TRY(0, 16, 4, 4097, 7, 1, 1));
#undef TRY
    CHECK(out[0] == 9 && scores[0] == 7);
}

int main(void)
{
    const size_t dims[] = {1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129};
    for (int bits = 8; bits <= 16; bits += 8) {
        for (size_t B = 4; B <= 32; B *= 2) {
            const size_t lengths[] = {0, 1, B - 1, B, B + 1, 3 * B, 5 * B - 1};
            for (size_t i = 0; i < sizeof dims / sizeof *dims; ++i)
                for (size_t j = 0; j < sizeof lengths / sizeof *lengths; ++j)
                    run_case(bits, B, 7, lengths[j], 3, dims[i], MIXED);
            run_case(bits, B, 7, 3 * B + 1, 2, 65, MINIMUM);
            run_case(bits, B, 7, 3 * B + 1, 2, 65, OPPOSITE);
        }
    }
    run_case(16, 4, 4097, 7, 1, 7, MIXED);
    run_case(16, 4, 257, 1028, 1, 255, MINIMUM);
    run_case(8, 4, 1, 1, 1, 131073, MINIMUM);
    check_copy();
    check_errors();
    printf("native: %zu cases, %zu attention calls, %zu copy cases, %zu rejections, "
           "0 mismatches (avx2=%d avx512f=%d)\n", cases, calls, copies, rejected,
           kv_supported(KV_AVX2), kv_supported(KV_AVX512F));
    return EXIT_SUCCESS;
}
