/* Included once per instruction set. Vector loads require no alignment. */
#if WIDTH > 1
static ATTR inline V OP(add)(V x, V y) {
    V z = ADD32(x, y);
    return MIN32(z, SUB32(z, SPLAT(PRIME)));
}

static ATTR inline V OP(sub)(V x, V y) {
    V z = SUB32(x, y);
    return MIN32(z, ADD32(z, SPLAT(PRIME)));
}

static ATTR inline V OP(reduce)(V t) {
    V m = MUL64(t, SPLAT(PRIME - 2u));
    return ADD64(t, MUL64(m, SPLAT(PRIME)));
}

static ATTR inline V OP(mul)(V x, V y) {
    /* Widen the even and odd words separately. Each reduced sum has
       32 zero low bits, so the odd half is already in the right place. */
    V even = OP(reduce)(MUL64(x, y));
    V odd = OP(reduce)(MUL64(SHIFT(x, 32), SHIFT(y, 32)));
    V z = MERGE(SHIFT(even, 32), odd);
    return MIN32(z, SUB32(z, SPLAT(PRIME)));
}
#endif

static ATTR void OP(scale)(Word *dst, const Word *src, Word factor, size_t n) {
    size_t i = 0;
    for (; i + WIDTH <= n; i += WIDTH)
        STORE(dst + i, OP(mul)(LOAD(src + i), SPLAT(factor)));
#if WIDTH > 1
    for (; i < n; ++i) dst[i] = scalar_mul(src[i], factor);
#endif
}

static ATTR void OP(product)(Word *x, const Word *y, size_t n) {
    size_t i = 0;
    for (; i + WIDTH <= n; i += WIDTH) {
        V xy = OP(mul)(LOAD(x + i), LOAD(y + i));
        STORE(x + i, OP(mul)(xy, SPLAT(R2_MOD_P)));
    }
#if WIDTH > 1
    if (i < n) scalar_product(x + i, y + i, n - i);
#endif
}

static ATTR void OP(ntt)(const Plan *plan, Word *x, bool inverse) {
    size_t n = plan->n;
#if WIDTH > 1
    if (n < WIDTH) {
        scalar_ntt(plan, x, inverse);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        size_t j = plan->reverse[i];
        if (i < j) {
            Word t = x[i];
            x[i] = x[j];
            x[j] = t;
        }
    }
    const Word *w = plan->roots[inverse];
    size_t h = 1;
    /* In the first log2(WIDTH) stages each butterfly fits inside
       one register. Clearing or setting bit h selects its two inputs.
       Load just h roots and repeat them across the vector. */
#if WIDTH == 8
    {
        V index = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
        for (; h < WIDTH; h *= 2) {
            V lo = _mm256_andnot_si256(SPLAT(h), index);
            V hi = _mm256_or_si256(SPLAT(h), index);
            V odd = _mm256_cmpgt_epi32(index, lo);
            V roots = _mm256_maskload_epi32((const int *)(w + h),
                                             _mm256_cmpgt_epi32(SPLAT(h), index));
            roots = _mm256_permutevar8x32_epi32(roots, _mm256_and_si256(index, SPLAT(h-1)));
            for (size_t i = 0; i < n; i += WIDTH) {
                V block = LOAD(x + i);
                V a = _mm256_permutevar8x32_epi32(block, lo);
                V b = OP(mul)(_mm256_permutevar8x32_epi32(block, hi), roots);
                STORE(x + i, _mm256_blendv_epi8(OP(add)(a,b), OP(sub)(a,b), odd));
            }
        }
    }
#elif WIDTH == 16
    {
        V index = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
        for (; h < WIDTH; h *= 2) {
            V lo = _mm512_andnot_si512(SPLAT(h), index);
            V hi = _mm512_or_si512(SPLAT(h), index);
            __mmask16 odd = _mm512_test_epi32_mask(SPLAT(h), index);
            V roots = _mm512_maskz_loadu_epi32((1u << h) - 1, w + h);
            roots = _mm512_permutexvar_epi32(_mm512_and_si512(index, SPLAT(h-1)), roots);
            for (size_t i = 0; i < n; i += WIDTH) {
                V block = LOAD(x + i);
                V a = _mm512_permutexvar_epi32(lo, block);
                V b = OP(mul)(_mm512_permutexvar_epi32(hi, block), roots);
                STORE(x + i, _mm512_mask_blend_epi32(odd, OP(add)(a,b), OP(sub)(a,b)));
            }
        }
    }
#endif
    for (; h < n; h *= 2) {
        for (size_t base = 0; base < n; base += 2*h) {
            for (size_t j = 0; j < h; j += WIDTH) {
                Word *p = x + base + j;
                V a = LOAD(p), b = OP(mul)(LOAD(p + h), LOAD(w + h + j));
                STORE(p, OP(add)(a, b));
                STORE(p + h, OP(sub)(a, b));
            }
        }
    }
    if (inverse) OP(scale)(x, x, plan->scale, n);
}

/* Compute next after prefix. Slopes in the tree carry one factor R,
   offsets stay unscaled. The inclusive pass takes plain input slopes
   so the returned composed slopes are also plain. */
static ATTR inline void OP(node)(Maps prefix, Maps next, size_t lanes, enum Step step) {
    Maps dst = step == UP ? next : prefix;
    size_t i = 0;
    for (; i + WIDTH <= lanes; i += WIDTH) {
        V a = LOAD(prefix.a + i), b = LOAD(prefix.b + i);
        V c = LOAD(next.a + i), d = LOAD(next.b + i);
        if (step == DOWN) {
            STORE(next.a + i, a);
            STORE(next.b + i, b);
        }
        STORE(dst.a + i, OP(mul)(a, c));
        if (step == INCLUSIVE) c = OP(mul)(c, SPLAT(R2_MOD_P));
        STORE(dst.b + i, OP(add)(OP(mul)(b, c), d));
    }
#if WIDTH > 1
    if (i < lanes) scalar_node(offset(prefix, i), offset(next, i), lanes - i, step);
#endif
}

static ATTR void OP(scan)(Maps input, Maps out, size_t length, size_t lanes) {
    size_t n = ceil_pow2(length);
    OP(scale)(out.a, input.a, R2_MOD_P, length * lanes);
    memcpy(out.b, input.b, length * lanes * sizeof(Word));
    for (size_t i = length * lanes; i < n * lanes; ++i) {
        out.a[i] = R_MOD_P;
        out.b[i] = 0;
    }
    for (size_t h = 1; h < n; h *= 2) {
        for (size_t r = 2*h - 1; r < n; r += 2*h)
            OP(node)(offset(out, (r-h)*lanes), offset(out, r*lanes), lanes, UP);
    }
    for (size_t i = (n-1)*lanes; i < n*lanes; ++i) {
        out.a[i] = R_MOD_P;
        out.b[i] = 0;
    }
    /* Left child receives the parent prefix, right child receives
       the left subtree total composed after the parent prefix. */
    for (size_t h = n/2; h; h /= 2) {
        for (size_t r = 2*h - 1; r < n; r += 2*h)
            OP(node)(offset(out, r*lanes), offset(out, (r-h)*lanes), lanes, DOWN);
    }
    OP(node)(out, input, length * lanes, INCLUSIVE);
}

#if WIDTH == 1
#define LABEL "scalar"
#elif WIDTH == 8
#define LABEL "avx2"
#else
#define LABEL "avx512f"
#endif
static const Engine OP(engine) = { LABEL, OP(ntt), OP(product), OP(scan) };

#undef ATTR
#undef WIDTH
#undef V
#undef OP
#undef LOAD
#undef STORE
#undef SPLAT
#undef ADD32
#undef SUB32
#undef MIN32
#undef ADD64
#undef MUL64
#undef SHIFT
#undef MERGE
#undef LABEL
