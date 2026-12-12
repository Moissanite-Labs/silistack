/* Instantiate once per instruction set. Each comparison is an all-ones
   or zero mask. Keep the stable rank and the submitted order test separate. */
#if LANES == 1
static void RUN(int n, const Batch *b, const Certificate *p,
                Certificate *a, Row faults, int k)
#else
ATTR static void RUN(int n, const Batch *b, const Certificate *p,
                     Certificate *a, Row faults)
#endif
{
#if LANES > 1
    int k = 0;
#endif
    const V zero = SET(0), one = SET(1), t = SET(n);
    for (; k + LANES <= WIDTH; k += LANES) {
        const V c = LOAD(b->capacity[k]);
        V bad = zero, flips = zero, leaks = zero;
        for (int s = 0; s < 2; ++s) {
            V count = zero, order = zero, context = one, past = one;
            for (int i = 0; i < n; ++i) {
                const V r = LOAD(b->score[s][i][k]);
                const V m = LOAD(p->mask[s][i][k]);
                const V x = LOAD(b->x[i][k]);
                V rank = zero;
                for (int j = 0; j < n; ++j) {
                    const V q = LOAD(b->score[s][j][k]);
                    const V other = LOAD(p->mask[s][j][k]);
                    /* An earlier position wins on equality. */
                    const V wins = j < i ? INV(GT(r, q)) : GT(q, r);
                    rank = ADD(rank, AND(wins, one));
                    order = OR(order, AND(wins, GT(m, other)));
                }
                const V top = GT(c, rank), on = GT(r, zero);
                const V pick = AND(top, one), active = AND(on, one);
                context = ADD(context, AND(top, x));
                past = ADD(past, AND(on, x));
                const V y = ADD(x, AND(top, MUL(r, context)));
                const V z = ADD(x, AND(on, MUL(r, past)));
                STORE(a->mask[s][i][k], pick);
                STORE(a->active[s][i][k], active);
                STORE(a->out[s][i][k], y);
                STORE(a->causal[s][i][k], z);

                count = ADD(count, AND(EQ(m, one), one));
                FLAG(INV(OR(EQ(m, zero), EQ(m, one))), NON_BINARY);
                FLAG(NE(m, pick), RANK);
                const V wrong = NE(y, LOAD(p->out[s][i][k]));
                FLAG(AND(INV(top), wrong), BYPASS);
                FLAG(AND(top, wrong), GATE);
                FLAG(NE(active, LOAD(p->active[s][i][k])), THRESHOLD);
                FLAG(NE(z, LOAD(p->causal[s][i][k])), CAUSAL_OUT);

                if (s == 1 && i + 1 == n)
                    FLAG(EQ(r, LOAD(b->score[0][i][k])), FUTURE_ONLY);
                if (s == 1 && i + 1 < n) {
                    FLAG(NE(r, LOAD(b->score[0][i][k])), FUTURE_ONLY);
                    flips = ADD(flips, AND(NE(pick, LOAD(a->mask[0][i][k])), one));
                    leaks = ADD(leaks, AND(NE(y, LOAD(a->out[0][i][k])), one));
                    FLAG(NE(active, LOAD(a->active[0][i][k])), PREFIX);
                    FLAG(NE(z, LOAD(a->causal[0][i][k])), PREFIX);
                    FLAG(NE(LOAD(p->active[0][i][k]), LOAD(p->active[1][i][k])), PREFIX);
                    FLAG(NE(LOAD(p->causal[0][i][k]), LOAD(p->causal[1][i][k])), PREFIX);
                }
            }
            FLAG(NE(count, c), CAPACITY);
            FLAG(order, ORDER);
        }
        STORE(a->flips[k], flips);
        STORE(a->leaks[k], leaks);
        FLAG(NE(flips, LOAD(p->flips[k])), FLIPS);
        FLAG(NE(leaks, LOAD(p->leaks[k])), LEAKS);

        /* Phi(u)=4du(ff+u). Check rho^2 <= routed/dense <= rho
           by bounded cross products, strict for c<t. Reject untrusted
           costs outside [1,2^48] before using them in arithmetic. */
        const V ff = LOAD(b->ff[k]), scale = MUL(LOAD(b->d[k]), SET(4));
        const V dense = MUL(MUL(scale, t), ADD(ff, t));
        const V routed = MUL(MUL(scale, c), ADD(ff, c));
        STORE(a->dense[k], dense);
        STORE(a->routed[k], routed);
        const V d0 = LOAD(p->dense[k]), r0 = LOAD(p->routed[k]);
        FLAG(OR(NE(dense, d0), NE(routed, r0)), COST);
        const V limit = SET(INT64_C(1) << 48);
        const V valid = AND(AND(GT(d0, zero), GT(r0, zero)),
                            INV(OR(GT(d0, limit), GT(r0, limit))));
        const V rt = MUL(AND(valid, r0), t), dc = MUL(AND(valid, d0), c);
        const V strict = AND(GT(dc, rt), GT(MUL(rt, t), MUL(dc, c)));
        const V equal = AND(EQ(c, t), EQ(r0, d0));
        FLAG(INV(AND(valid, OR(strict, equal))), BOUNDS);
        STORE(faults[k], bad);
    }
#if LANES > 1
    scalar_tail(n, b, p, a, faults, k);
#endif
}
