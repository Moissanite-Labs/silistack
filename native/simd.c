#include "lanes.h"

/* Each 32-bit lane is one string. Mark byte equality without borrowing
   between neighbours, then gather the four high bits into a nibble. */
static inline V nibble(V word, int byte)
{
    V x = different(word, splat(0x01010101 * byte));
    V low = splat(0x7f7f7f7f);
    V nz = either(x, add(both(x, low), low));
    V ones = shr(without(nz, splat(-2139062144)), 7); /* 0x80808080 */
    return shr(mul(ones, splat(0x01020408)), 24);
}

static inline V positions(V lo, V hi, int byte)
{
    return either(nibble(lo, byte), shl(nibble(hi, byte), 4));
}

static inline V count8(V x)
{
    x = sub(x, both(shr(x, 1), splat(0x55)));
    x = add(both(x, splat(0x33)), both(shr(x, 2), splat(0x33)));
    return both(add(x, shr(x, 4)), splat(15));
}

/* A start survives iff there is no surviving start one constituent
   earlier. Each iteration fixes at least one more position from the left. */
static inline V disjoint(V starts, int distance, int iterations)
{
    V live = starts;
    for (int i = 0; i < iterations; ++i)
        live = without(shl(live, distance), starts);
    return live;
}

typedef struct { V bc, ab, cd, aa, aaaa, abab; } Matches;

static inline V greedy(V n, Matches m, const V *price, V *ranks, V *quads, V *cost)
{
    V bc = m.bc;
    V ab = without(shr(bc, 1), m.ab);
    V cd = without(shl(bc, 1), m.cd);
    V aa = disjoint(without(shr(ab, 1), m.aa), 1, 6);
    V top_a = disjoint(both(aa, shr(aa, 2)), 2, 2);
    V top_b = disjoint(both(ab, shr(ab, 2)), 2, 2);
    V centres = shl(either(top_a, top_b), 1);
    *ranks = either(either(bc, shl(ab, 8)), either(shl(cd, 16), shl(aa, 24)));
    *quads = either(shl(top_a, 1), shl(top_b, 9));

    V pairs = either(either(bc, ab), either(cd, aa));
    V singles = sub(n, shl(count8(pairs), 1));
    V left_ab = sub(count8(ab), shl(count8(top_b), 1));
    V left_aa = sub(count8(aa), shl(count8(top_a), 1));
    V sum = add(mul(singles, price[0]), mul(count8(bc), price[1]));
    sum = add(sum, add(mul(left_ab, price[2]), mul(count8(cd), price[3])));
    sum = add(sum, add(mul(left_aa, price[4]), mul(count8(top_a), price[5])));
    *cost = add(sum, mul(count8(top_b), price[6]));
    V all = sub(shift(splat(1), n), splat(1));
    return without(either(pairs, centres), all);
}

typedef struct {
    V exact, ways, ends;
    V rounded, true_cost, float_ends;
} State;

static inline V fee(V starts, int at, V price)
{
    return keep(gt(both(starts, splat(1 << at)), splat(0)), price);
}

/* Visit lengths in ascending order. On equality the longer last edge
   supplies the parent, while both sets of optimal paths contribute. */
static inline void relax(State *s, V *parent, V *fp, State prev, V price, int length)
{
    V charge = pick(eq(price, splat(0)), splat(1 << 29), price);
    V alt = add(prev.exact, charge);
    Pred worse = gt(alt, s->exact);
    V ways = pick(eq(alt, s->exact), add(s->ways, prev.ways), prev.ways);
    s->ways = pick(worse, s->ways, ways);
    s->exact = pick(worse, s->exact, alt);
    s->ends = pick(worse, s->ends, prev.ends);
    *parent = pick(worse, *parent, splat(length));

    V approx = rounded_sum(prev.rounded, charge);
    Pred lose = gt(approx, s->rounded);
    s->rounded = pick(lose, s->rounded, approx);
    s->true_cost = pick(lose, s->true_cost, add(prev.true_cost, charge));
    s->float_ends = pick(lose, s->float_ends, prev.float_ends);
    *fp = pick(lose, *fp, splat(length));
}

void KERNEL(const uint32_t *in, uint32_t *out, size_t count, size_t stride)
{
    for (size_t row = 0; row < count; row += WIDTH) {
        Pred lanes = first(count - row < WIDTH ? (unsigned)(count - row) : WIDTH);
        const uint32_t *src = in + row;
        uint32_t *dst = out + row;
        V n = load(src, lanes);
        V lo = load(src + stride, lanes), hi = load(src + 2 * stride, lanes);
        V price[7];
        for (int j = 0; j < 7; ++j)
            price[j] = load(src + (3 + j) * stride, lanes);

        V a = positions(lo, hi, 'a'), b = positions(lo, hi, 'b');
        V c = positions(lo, hi, 'c'), d = positions(lo, hi, 'd');
        Matches m;
        m.bc = both(b, shr(c, 1));
        m.ab = both(a, shr(b, 1));
        m.cd = both(c, shr(d, 1));
        m.aa = both(a, shr(a, 1));
        m.aaaa = both(m.aa, shr(m.aa, 2));
        m.abab = both(m.ab, shr(m.ab, 2));
        V ranks, quads, cost;
        V ends = greedy(n, m, price, &ranks, &quads, &cost);
        save(dst, lanes, ranks);
        save(dst + stride, lanes, quads);
        save(dst + 14 * stride, lanes, cost);

        V zero = splat(0), parents = zero, floats = zero;
        State dp[9];
        dp[0] = (State){zero, splat(1), zero, zero, zero, zero};
        for (int i = 0; i < 8; ++i) {
            Pred active = gt(n, splat(i));
            V one = keep(active, price[0]);
            V p = keep(active, splat(1)), fp = p;
            State s = dp[i];
            s.exact = add(s.exact, one);
            s.rounded = rounded_sum(s.rounded, one);
            s.true_cost = add(s.true_cost, one);
            if (i >= 1) {
                V two = either(fee(m.bc, i - 1, price[1]), fee(m.ab, i - 1, price[2]));
                two = either(two, either(fee(m.cd, i - 1, price[3]), fee(m.aa, i - 1, price[4])));
                relax(&s, &p, &fp, dp[i - 1], two, 2);
            }
            if (i >= 3) {
                V four = either(fee(m.aaaa, i - 3, price[5]), fee(m.abab, i - 3, price[6]));
                relax(&s, &p, &fp, dp[i - 3], four, 4);
            }
            V bit = keep(active, splat(1 << i));
            s.ends = either(s.ends, bit);
            s.float_ends = either(s.float_ends, bit);
            parents = either(parents, shl(p, 3 * i));
            floats = either(floats, shl(fp, 3 * i));
            save(dst + (4 + i) * stride, lanes, keep(active, s.exact));
            dp[i + 1] = s;
        }
        V paths = either(ends, either(shl(dp[8].ends, 8), shl(dp[8].float_ends, 16)));
        paths = either(paths, either(shl(count8(ends), 24), shl(count8(dp[8].ends), 28)));
        save(dst + 2 * stride, lanes, paths);
        save(dst + 3 * stride, lanes, parents);
        save(dst + 12 * stride, lanes, dp[8].rounded);
        save(dst + 13 * stride, lanes, floats);
        save(dst + 15 * stride, lanes, dp[8].true_cost);
        save(dst + 16 * stride, lanes, dp[8].ways);
    }
}
