/* Fixed-size copies allow unaligned vector loads without aliasing casts.
   The comparison masks of these vector types are all ones or all zeros. */
#define VECTOR typedef int64_t Vec __attribute__((vector_size(WIDTH * sizeof(int64_t))))
#define LOAD(name) Vec name; memcpy(&name, s->name + r, sizeof(Vec))
#define STORE(name) memcpy(out->name + r, &name, sizeof(Vec))

__attribute__((target(ISA)))
static void SCHEDULE(const Job *job, const Tile *tile, Report *out)
{
    VECTOR;
    const Vec zero = {0};
    const Vec span = zero + job->span;
    const Vec attached = zero - job->attached;
    for (size_t r = 0; r < tile->lanes; r += WIDTH) {
        Vec finish = zero, live = zero, peak = zero, busy = zero, invalid = zero;
        for (size_t i = 0; i < job->length; ++i) {
            const Step *s = tile->steps + i;
            LOAD(start);
            LOAD(end);
            LOAD(local);
            LOAD(remote);
            LOAD(duration);
            LOAD(delta);
            invalid |= (finish > start) | (local > start) | (remote > start);
            invalid |= end - start != duration;
            invalid |= attached & (delta < zero) & (local != start);
            finish = end;
            busy += duration;
            live += delta;
            invalid |= live < zero;
            Vec higher = live > peak;
            peak = (higher & live) | (~higher & peak);
        }
        Vec expected;
        memcpy(&expected, tile->expected + r, sizeof(Vec));
        const Vec idle = span - busy;
        const Vec left = idle * job->denominator;
        const Vec right = span * job->numerator;
        invalid |= (live != zero) | (peak != expected) | (finish > span) | (left != right);
        STORE(finish);
        STORE(peak);
        STORE(idle);
        STORE(left);
        STORE(right);
        STORE(invalid);
    }
}

__attribute__((target(ISA)))
static Sums GRADIENT(const Job *job)
{
    VECTOR;
    Vec a = {0}, b = {0};
    for (size_t i = 0; i < job->m; i += WIDTH) {
        Vec x, y;
        memcpy(&x, job->natural + i, sizeof(Vec));
        memcpy(&y, job->ordered + i, sizeof(Vec));
        a += x;
        b += y;
    }
    /* Reduce in a tree. Each level adds disjoint lane groups. */
    typedef int64_t Pair __attribute__((vector_size(16)));
    Pair x[WIDTH / 2], y[WIDTH / 2];
    memcpy(x, &a, sizeof(x));
    memcpy(y, &b, sizeof(y));
    for (size_t half = WIDTH / 4; half; half /= 2)
        for (size_t i = 0; i < half; ++i) {
            x[i] += x[i + half];
            y[i] += y[i + half];
        }
    return (Sums){x[0][0] + x[0][1], y[0][0] + y[0][1]};
}

#undef STORE
#undef LOAD
#undef VECTOR
#undef GRADIENT
#undef SCHEDULE
#undef ISA
#undef WIDTH
