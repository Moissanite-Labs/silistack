// SPDX-License-Identifier: Apache-2.0
// Modified for direct shifted and parity-coset codes. No indexed memory
// reads (or register tables) in the weight decoder. GFNI applies a byte
// rotation independently to each of 64 lanes.
#define ROT(x, bits) _mm512_gf2p8affine_epi64_epi8((x), _mm512_set1_epi64(bits), 0)
#define RIGHT1(x) ROT(x,0x0204081020408001)
#define RIGHT2(x) ROT(x,0x0408102040800102)
#define LEFT1(x) ROT(x,0x8001020408102040)
#define LEFT2(x) ROT(x,0x4080010204081020)

// A rank with 0..4 or 8 bits marks sixes. A rank with 6..7 bits has
// complementary ones marking tens. Exactly 56 ranks remain, one for
// each ordered pair of distinct positions (six,ten). See README.
static inline __attribute__((always_inline)) void magnitudes(
        __m512i rank,__m512i *six,__m512i *ten) {
    __m512i t=_mm512_xor_si512(rank,_mm512_set1_epi8(-1));
    __m512i n=_mm512_popcnt_epi8(t);
    __mmask64 pair=_mm512_cmpeq_epi8_mask(n,_mm512_set1_epi8(3));
    __mmask64 plain=_mm512_cmpgt_epi8_mask(n,_mm512_set1_epi8(3))
                  | _mm512_cmpeq_epi8_mask(n,_mm512_setzero_si512());
    // Pick the start of an adjacent pair, or of a pair at distance two.
    __m512i x=_mm512_ternarylogic_epi32(t,RIGHT1(t),LEFT1(t),0x40);
    __m512i z=_mm512_ternarylogic_epi32(t,RIGHT2(t),LEFT2(t),0x40);
    __mmask64 adjacent=_mm512_test_epi8_mask(x,x);
    __m512i a=_mm512_mask_blend_epi8(adjacent,z,x);
    __m512i left_over=_mm512_ternarylogic_epi32(t,x,LEFT1(x),0x96);
    __mmask64 opposite=_mm512_test_epi8_mask(t,ROT(z,0x1020408001020408));
    __m512i nonadjacent=_mm512_mask_blend_epi8(opposite,RIGHT1(z),LEFT1(z));
    __m512i b=_mm512_mask_blend_epi8(adjacent,nonadjacent,left_over);
    *six=_mm512_mask_mov_epi8(_mm512_maskz_mov_epi8(plain,rank),pair,a);
    *ten=_mm512_mask_mov_epi8(_mm512_maskz_mov_epi8(~plain,t),pair,b);
}

// The activation transposition is shared over all rows in this tile.
static inline __attribute__((always_inline)) void plane_groups(
        const Matrix *w,const int8_t *q,double *out,int first,int rows,int g,int direct) {
    int k=(int)w->cols, n=k/g;
    int bias[48]={0};
    unsigned char qt[1536];
    for (int i=0;i<n;++i)
        for (int j=0;j<g;++j) bias[i]+=16*q[i*g+j];
    for (int i=0;i<k;i+=64) {
        __m512i idx=_mm512_setr_epi64(0x1911090118100800,0x1b130b031a120a02,
                        0x1d150d051c140c04,0x1f170f071e160e06,
                        0x3931292138302820,0x3b332b233a322a22,
                        0x3d352d253c342c24,0x3f372f273e362e26);
        _mm512_storeu_si512(qt+i,_mm512_permutexvar_epi8(idx,_mm512_loadu_si512(q+i)));
    }
    const uint8_t *p=w->data+first*(k/8)*(direct?3:2), *s=w->scale+first*n*2;
    for (int r=0;r<rows;r+=16) {
        __m512d y0=_mm512_setzero_pd(),y1=y0;
        for (int i=0;i<n;++i) {
            __m512i total=_mm512_setzero_si512();
            for (int t=0;t<g;t+=32) {
                __m512i signs=_mm512_loadu_si512(p);
                __m512i u,v,f;
                if (direct) {
                    // First plane: seven low bits plus coset in the MSB.
                    // Even parity restores the last low bit. The inverted
                    // top plane allows the shared VNNI loop below.
                    __m512i parity=_mm512_and_si512(_mm512_popcnt_epi8(signs),_mm512_set1_epi8(1));
                    u=_mm512_xor_si512(signs,_mm512_slli_epi16(parity,7));
                    v=_mm512_loadu_si512(p+64);
                    f=_mm512_loadu_si512(p+128);
                    p+=192;
                } else {
                    __m512i a,b;
                    magnitudes(_mm512_loadu_si512(p+64),&a,&b);
                    __m512i cnt=_mm512_popcnt_epi8(_mm512_xor_si512(a,signs));
                    __m512i odd=_mm512_slli_epi16(_mm512_and_si512(cnt,_mm512_set1_epi8(1)),7);
                    f=_mm512_xor_si512(odd,signs);
                    u=_mm512_xor_si512(a,f);
                    v=_mm512_xor_si512(b,f);
                    p+=128;
                }
                __mmask64 plus=_mm512_movepi8_mask(signs);
                __m512i d=_mm512_mask_blend_epi8(plus,_mm512_set1_epi8(1),_mm512_set1_epi8(3));
                // Direct: 1 + 2c + 4n, where n is in [0,7].
                // Shifted: 16 + (2s-1) + (-1)^f * (2+4a+8b)
                // = 1 + 2s + 4(a xor f) + 8(b xor f) + 16(1-f).
                #pragma GCC unroll 8
                for (int j=0;j<8;++j) {
                    __m512i z=_mm512_ternarylogic_epi32(_mm512_rol_epi32(u,(2-j)&31),
                                                     _mm512_set1_epi8(4),d,0xea);
                    z=_mm512_ternarylogic_epi32(_mm512_rol_epi32(v,(3-j)&31),
                                                 _mm512_set1_epi8(8),z,0xea);
                    z=_mm512_ternarylogic_epi32(_mm512_rol_epi32(f,(4-j)&31),
                                                 _mm512_set1_epi8(16),z,0xae);
                    int col;
                    memcpy(&col,qt+i*g+t+4*j,4);
                    total=_mm512_dpbusd_epi32(total,z,_mm512_set1_epi32(col));
                }
            }
            total=_mm512_sub_epi32(total,_mm512_set1_epi32(bias[i]));
            __m512d a=_mm512_cvtps_pd(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)s)));
            __m512d b=_mm512_cvtps_pd(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(s+16))));
            s+=32;
            y0=_mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(total)),a,y0);
            y1=_mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(total,1)),b,y1);
        }
        _mm512_storeu_pd(out+r,_mm512_mul_pd(y0,_mm512_set1_pd(0x1p-5)));
        _mm512_storeu_pd(out+r+8,_mm512_mul_pd(y1,_mm512_set1_pd(0x1p-5)));
    }
}

typedef void (*Kernel)(const Matrix *,const int8_t *,double *,int,int);
typedef struct { const Matrix *matrix; Kernel apply; } Bound;

static void half_tile(const Matrix *w,const int8_t *q,double *out,int first,int rows) {
    plane_groups(w,q,out,first,rows,w->cols/2,0);
}

static void group_tile(const Matrix *w,const int8_t *q,double *out,int first,int rows) {
    plane_groups(w,q,out,first,rows,64,0);
}

static void direct_tile(const Matrix *w,const int8_t *q,double *out,int first,int rows) {
    plane_groups(w,q,out,first,rows,64,1);
}

static void baseline_tile(const Matrix *w,const int8_t *q,double *out,int first,int rows) {
    size_t stride=base_stride(w->bits,w->cols);
    base_gemv(w->bits,w->cols,rows,w->data+first*stride,q,out);
}

static bool bind_kernel(Bound *bound,const Matrix *w) {
    if (!w->data || (!w->scale && w->bits>=HALF_ROW)) return false;
    bound->matrix=w;
    switch(w->bits) {
        case HALF_ROW: bound->apply=half_tile; break;
        case GROUP64: bound->apply=group_tile; break;
        case E8_DIRECT: bound->apply=direct_tile; break;
        case BASE_INT2:
        case BASE_Q2_K: bound->apply=baseline_tile; break;
        default: return false;
    }
    return true;
}
