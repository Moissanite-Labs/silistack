#ifndef MLA_ENGINE_H
#define MLA_ENGINE_H

#include <stdint.h>

/* Each cache column is shared by all heads. Positions are synthetic and
   repeat, covering all signed offsets without unbounded denominators. */
enum {
    HEADS = 5, WIDTH = 8, LATENT = 3, TOKENS = 259, POSITIONS = 5,
    ROWS = HEADS * TOKENS, DEN = 3125, SCALE = 65536
};

typedef struct {
    int64_t q[WIDTH], w[WIDTH][LATENT], qr[2];
} Head;

typedef struct {
    int64_t c, s;
} Rotation;

typedef struct {
    int64_t c[TOKENS], s[TOKENS];
} Series;

typedef int64_t Row[ROWS];

typedef struct {
    Head head[HEADS];
    int64_t latent[LATENT][TOKENS], kr[2][TOKENS];
    Rotation query, moved_query;
    Series key, moved_key, delta;

    /* Independent 2x2 blocks and cache geometries, one per score lane. */
    Row a, b, c, d, cosine, sine;
    Row heads, groups, width, dc, dr, bytes, mha_floor, gqa_floor;
} Batch;

enum Field {
    MATERIAL, ABSORBED, DIRECT, RELATIVE, SHIFTED, COSINE, SINE,
    NORM, DEFECT, MHA_LOW, MHA_HIGH, GQA_LOW, GQA_HIGH, FIELDS
};

typedef struct {
    Row field[FIELDS];
} Results;

void generate(Batch *, int);
void reference(const Batch *, int, Results *);

typedef void Kernel(const Batch *, Results *);
void scalar(const Batch *, Results *);

#if defined(__x86_64__) || defined(__i386__)
#define X86_SIMD 1
void avx2(const Batch *, Results *);
void avx512f(const Batch *, Results *);
#else
#define X86_SIMD 0
#endif

#endif
