#include "engine.h"

#if defined(__AVX512F__)
#include <immintrin.h>
typedef __m512i word;
#define NAME(k) avx512f_##k
#define load(p) _mm512_loadu_si512(p)
#define store(p, v) _mm512_storeu_si512(p, v)
#define broadcast _mm512_set1_epi32
#define add _mm512_add_epi32
#define sub _mm512_sub_epi32
#define mul _mm512_mullo_epi32
#elif defined(__AVX2__)
#include <immintrin.h>
typedef __m256i word;
#define NAME(k) avx2_##k
#define load(p) _mm256_loadu_si256((const __m256i_u *)(p))
#define store(p, v) _mm256_storeu_si256((__m256i_u *)(p), v)
#define broadcast _mm256_set1_epi32
#define add _mm256_add_epi32
#define sub _mm256_sub_epi32
#define mul _mm256_mullo_epi32
#else
typedef int32_t word;
#define NAME(k) scalar_##k
#define load(p) (*(p))
#define store(p, v) (*(p) = (v))
#define broadcast(v) (v)
#define add(a, b) ((a) + (b))
#define sub(a, b) ((a) - (b))
#define mul(a, b) ((a) * (b))
#endif

enum { WIDTH = sizeof(word) / sizeof(int32_t) };
_Static_assert(BATCH % WIDTH == 0, "incomplete vector");
typedef struct { word e[N][N]; } block;

static inline block read_block(const matrix *a, int offset)
{
    block v;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            v.e[i][j] = load(&a->e[i][j][offset]);
    return v;
}

static inline void write_block(matrix *a, int offset, block v)
{
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            store(&a->e[i][j][offset], v.e[i][j]);
}

static inline block transpose(block a)
{
    block t;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            t.e[i][j] = a.e[j][i];
    return t;
}

static inline block product(block a, block b)
{
    block p;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            word s = mul(a.e[i][0], b.e[0][j]);
            for (int k = 1; k < N; ++k)
                s = add(s, mul(a.e[i][k], b.e[k][j]));
            p.e[i][j] = s;
        }
    return p;
}

void NAME(axb)(const inputs *in, outputs *out)
{
    for (int offset = 0; offset < BATCH; offset += WIDTH) {
        block a = read_block(&in->a, offset);
        block x = read_block(&in->x, offset);
        block b = read_block(&in->b, offset);
        block ax = injected == SWAP_AX ? product(x, a) : product(a, x);
        if (injected == TRANSPOSE_B)
            b = transpose(b);
        write_block(&out->axb, offset, product(ax, b));
    }
}

void NAME(step)(const inputs *in, outputs *out)
{
    for (int offset = 0; offset < BATCH; offset += WIDTH) {
        block g = read_block(&in->g, offset);
        block y = injected == RIGHT_GRAM ? product(transpose(g), g)
                                         : product(g, transpose(g));
        block z;
        for (int i = 0; i < N; ++i) {
            if (injected != OMIT_DAMPING)
                y.e[i][i] = add(y.e[i][i], broadcast(DAMPING));
            for (int j = 0; j < N; ++j)
                z.e[i][j] = mul(load(&in->h[i][offset]), load(&in->h[j][offset]));
            z.e[i][i] = add(z.e[i][i], broadcast(Q));
        }

        /* T has denominator 2Q². The two updated states have denominator 2Q³. */
        block zy = injected == REVERSE_ZY ? product(y, z) : product(z, y);
        block t;
        int c = injected == WRONG_COEFFICIENT ? 2 : 3;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                t.e[i][j] = sub(broadcast(i == j ? c * Q * Q : 0), zy.e[i][j]);
        write_block(&out->y, offset, injected == REVERSE_YT ? product(t, y) : product(y, t));
        write_block(&out->z, offset, injected == REVERSE_TZ ? product(z, t) : product(t, z));
    }
}
