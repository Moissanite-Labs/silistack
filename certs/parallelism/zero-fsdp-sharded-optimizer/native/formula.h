/* Instantiated once per instruction set. Each alternate expression replaces
   a single output formula in the mutation run. Normal runs fold these away. */
#define GET(field) LOAD(&in->col[field][i])
#define PUT(field, correct, mutant) \
    STORE(&out->col[field][i], (fault == (field) ? (mutant) : (correct)))

static inline TARGET __attribute__((always_inline))
void EVALUATE(const struct inputs *in, struct outputs *out, size_t size, enum output fault)
{
    for (size_t i = 0; i < size; i += LANES) {
        const WORD p = GET(P), n = GET(N), k = GET(K);
        const WORD pn = WIDE_MUL(p, n);
        const WORD m1 = ADD(SHL(pn, 2), ADD(SHL(p, 3), SHL(p, 2)));
        const WORD m2 = ADD(SHL(pn, 1), SUB(SHL(p, 4), SHL(p, 1)));

        /* Replicated bytes are scaled by n, sharded bytes by one. */
        PUT(M0, SHL(pn, 4), SHL(pn, 3));
        PUT(M1, m1, ADD(SHL(pn, 2), SHL(p, 3)));
        PUT(M2, m2, m1);
        PUT(M3, SHL(p, 4), SHL(pn, 4));

        /* One ring phase sends p(n-1)/n elements. */
        const WORD phase = SUB(pn, p);
        const WORD once = SHL(phase, 1), full = ADD(once, phase);
        const WORD repeated = WIDE_MUL(phase, k);
        const WORD twice = SHL(repeated, 1), naive = ADD(twice, repeated);
        PUT(ONCE, once, SHL(pn, 1));
        PUT(FULL, full, once);
        PUT(NAIVE, naive, full);
        PUT(DEFERRED, ADD(twice, phase), naive);

        /* Two bytes per element. 6K*phase > n*C*W + 4*phase is strict.
           n=1 has zero denominator and can never cross. */
        const WORD bw = GET(BW);
        const WORD budget = MUL32(GET(NS), bw);
        const WORD num = ADD(WIDE_MUL(budget, n), SHL(once, 1));
        const WORD den = SHL(full, 1);
        const WORD traffic = SHL(naive, 1);
        PUT(NUM, num, ADD(budget, SHL(once, 1)));
        PUT(DEN, den, SHL(once, 1));
        PUT(EXCESS, GT(traffic, num), SUB(ONE, GT(num, traffic)));

        /* Overlap permits equality. Compare 3 B L W >= F. */
        const WORD lw = MUL32(GET(LENGTH), bw);
        const WORD scale = ADD(lw, SHL(lw, 1));
        const WORD work = MUL32(scale, GET(BATCH)), rate = GET(RATE);
        PUT(SCALE, scale, SHL(lw, 1));
        PUT(HIDES, SUB(ONE, GT(rate, work)), GT(work, rate));

        /* Distinct intermediate stores keep the compiler from merging the
           two orders. The loader bounds the magnitude of every partial sum. */
        const WORD a = GET(A), b = GET(B), c = GET(C), d = GET(D);
        volatile WORD prefix = ADD(ADD(a, b), c);
        volatile WORD pair = ADD(a, c);
        PUT(RING, ADD(prefix, d), SUB(prefix, d));
        PUT(TREE, ADD(pair, ADD(b, d)), ADD(pair, b));
    }
}

static TARGET void RUN(const struct inputs *in, struct outputs *out, size_t size, enum output fault)
{
    if (fault == NO_FAULT)
        EVALUATE(in, out, size, NO_FAULT);
    else
        EVALUATE(in, out, size, fault);
}

#undef GET
#undef PUT
#undef TARGET
#undef EVALUATE
#undef RUN
#undef LANES
#undef WORD
#undef LOAD
#undef STORE
#undef ONE
#undef ADD
#undef SUB
#undef SHL
#undef MUL32
#undef WIDE_MUL
#undef GT
