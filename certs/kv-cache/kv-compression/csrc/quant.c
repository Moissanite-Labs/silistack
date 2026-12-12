#include "rat.h"

static Rat square(Rat x) {
    return mul(x, x);
}

/* The affine zero point is added after ties-to-even rounding. Clip the
 * signed displacement first so even a saturated code cannot overflow. */
static Rat encode(Rat x, Rat step, int64_t z, int64_t lo, int64_t hi) {
    Rat scaled = mul(x, rat(step.d, step.n));
    if (!valid_rat(scaled)) return INVALID_RAT;
    int64_t n = magnitude(scaled.n);
    int64_t q = n / scaled.d;
    int64_t rem = n % scaled.d;
    if (rem > scaled.d - rem || (rem == scaled.d - rem && q % 2)) ++q;
    if (scaled.n < 0) q = -q;
    if (q < lo - z) q = lo - z;
    if (q > hi - z) q = hi - z;
    return rat(q + z, 1);
}

static Rat project(const Rat *row, const Rat *rotation, size_t d, size_t j) {
    Rat dot = ZERO;
    for (size_t k = 0; k < d; ++k)
        dot = add(dot, mul(row[k], rotation[k*d+j]));
    return dot;
}

/* One key or value matrix per call. Compute the four squared errors
 * directly in rotated coordinates and check reconstruction in both bases. */
int check_quant(size_t length, size_t d, unsigned bits, const Rat *data, size_t count) {
    if (!data || length == 0 || length > 32 || d == 0 || d > 32
            || (bits != 2 && bits != 4 && bits != 8)
            || count != 4*length*d + d*d + 4*d + 8) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!eq(data[i], rat(data[i].n, data[i].d))) return 0;
    const Rat *rows = data;
    const Rat *rotation = rows + length*d;
    const Rat *step = rotation + d*d;
    const Rat *zero = step + d;
    const Rat *mean = zero + d;
    const Rat *codes = mean + d;
    const Rat *reconstruction = codes + length*d;
    const Rat *raw_codes = reconstruction + length*d;
    const Rat *sse = raw_codes + length*d;
    const Rat *fitted = sse + 8;

    int64_t lo = -(1 << (bits-1)), hi = -lo - 1;
    Rat tokens = rat((int64_t)length, 1);
    Rat raw = ZERO, omitted = ZERO, centered = ZERO, calibrated = ZERO;
    Rat cross = ZERO, offset = ZERO, original = ZERO;
    for (size_t j = 0; j < d; ++j) {
        int64_t z = zero[j].n;
        if (step[j].n <= 0 || fitted[j].n <= 0 || zero[j].d != 1 || z <= lo || z >= hi)
            return 0;
        for (size_t i = 0; i <= j; ++i) {
            Rat dot = ZERO;
            for (size_t k = 0; k < d; ++k)
                dot = add(dot, mul(rotation[k*d+i], rotation[k*d+j]));
            if (!eq(dot, i == j ? ONE : ZERO)) return 0;
        }
        Rat mu = project(mean, rotation, d, j);
        Rat peak = ZERO, sum = ZERO;
        for (size_t t = 0; t < length; ++t) {
            size_t at = t*d + j;
            sum = add(sum, rows[at]);
            original = add(original, square(sub(rows[at], reconstruction[at])));
            Rat x = project(rows + t*d, rotation, d, j);
            Rat residual = sub(x, mu);
            if (!eq(encode(residual, step[j], z, lo, hi), codes[at])
                    || !eq(encode(x, step[j], z, lo, hi), raw_codes[at])) return 0;
            Rat decoded = mul(step[j], sub(codes[at], zero[j]));
            if (!eq(project(reconstruction + t*d, rotation, d, j), add(mu, decoded)))
                return 0;
            Rat uncentered = mul(step[j], sub(raw_codes[at], zero[j]));
            Rat fitted_code = encode(x, fitted[j], z, lo, hi);
            Rat adjusted = mul(fitted[j], sub(fitted_code, zero[j]));
            Rat error = sub(residual, decoded);
            raw = add(raw, square(sub(x, uncentered)));
            omitted = add(omitted, square(sub(x, decoded)));
            centered = add(centered, square(error));
            calibrated = add(calibrated, square(sub(x, adjusted)));
            cross = add(cross, mul(mu, error));

            Rat absolute = rat(magnitude(x.n), x.d);
            Rat difference = sub(absolute, peak);
            if (!valid_rat(difference)) return 0;
            if (difference.n > 0) peak = absolute;
        }
        int64_t radius = hi - z < z - lo ? hi - z : z - lo;
        Rat expected = peak.n ? mul(peak, rat(1, radius)) : ONE;
        if (!eq(fitted[j], expected) || !eq(sum, mul(tokens, mean[j]))) return 0;
        offset = add(offset, mul(tokens, square(mean[j])));
    }
    cross = add(cross, cross);
    return eq(raw, sse[0]) && eq(omitted, sse[1]) && eq(centered, sse[2])
        && eq(calibrated, sse[3]) && eq(offset, sse[4]) && eq(cross, sse[5])
        && eq(sub(raw, centered), mul(tokens, sse[6])) && eq(sub(raw, omitted), sse[7])
        && eq(sub(omitted, centered), add(offset, cross)) && eq(original, centered);
}

/* Contract the two reconstructions checked above in the original basis.
 * This avoids moving the rotation onto the query or pooling encoded values. */
int check_head(size_t length, size_t d, const Rat *data, size_t count) {
    if (!data || length == 0 || length > 32 || d == 0 || d > 32
            || count != 4*length*d + 3*d + 3*length) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!eq(data[i], rat(data[i].n, data[i].d))) return 0;
    const Rat *keys = data;
    const Rat *values = keys + length*d;
    const Rat *khat = values + length*d;
    const Rat *vhat = khat + length*d;
    const Rat *query = vhat + length*d;
    const Rat *alpha = query + d;
    const Rat *exact = alpha + length;
    const Rat *scores = exact + length;
    const Rat *value = scores + length;
    const Rat *error = value + d;

    Rat mass = ZERO;
    for (size_t t = 0; t < length; ++t) {
        if (alpha[t].n < 0) return 0;
        mass = add(mass, alpha[t]);
        Rat full = ZERO, centered = ZERO;
        for (size_t j = 0; j < d; ++j) {
            full = add(full, mul(query[j], keys[t*d+j]));
            centered = add(centered, mul(query[j], khat[t*d+j]));
        }
        if (!eq(full, exact[t]) || !eq(centered, scores[t])) return 0;
    }
    if (!eq(mass, ONE)) return 0;
    for (size_t j = 0; j < d; ++j) {
        Rat output = ZERO, residual = ZERO;
        for (size_t t = 0; t < length; ++t) {
            size_t at = t*d + j;
            output = add(output, mul(alpha[t], vhat[at]));
            residual = add(residual, mul(alpha[t], sub(values[at], vhat[at])));
        }
        if (!eq(output, value[j]) || !eq(residual, error[j])) return 0;
    }
    return 1;
}

/* Every nonzero Rat lies in the normal exponent range of bf16. Normalize
 * n/d to [1,2), then take seven more quotient bits one at a time. This
 * avoids multiplying a large numerator by 128 and avoids double rounding. */
static Rat round_bf16(Rat x) {
    if (!valid_rat(x) || !x.n) return x;
    uint64_t n = (uint64_t)magnitude(x.n), d = (uint64_t)x.d;
    int exponent = -7;
    while (n < d) {
        n *= 2;
        --exponent;
    }
    while (n >= 2*d) {
        d *= 2;
        ++exponent;
    }
    int64_t q = 1;
    uint64_t rem = n - d;
    for (int i = 0; i < 7; ++i) {
        rem *= 2;
        q = 2*q + (rem >= d);
        if (rem >= d) rem -= d;
    }
    if (rem > d - rem || (rem == d - rem && q % 2)) ++q;
    Rat rounded = rat(x.n < 0 ? -q : q, 1);
    for (int i = 0; i < exponent; ++i) rounded = mul(rounded, rat(2, 1));
    for (int i = 0; i > exponent; --i) rounded = mul(rounded, rat(1, 2));
    return rounded;
}

static Rat quantized(Rat x, Rat step, Rat z, int64_t lo, int64_t hi) {
    return mul(step, sub(encode(x, step, z.n, lo, hi), z));
}

/* Replay five score arrays and their relative errors. The group rotation,
 * mean and fitted step have already been verified by check_quant. */
int check_diagnostics(size_t length, size_t d, unsigned bits, const Rat *data, size_t count) {
    if (!data || length == 0 || length > 32 || d == 0 || d > 32
            || (bits != 2 && bits != 4 && bits != 8)
            || count != length*d + d*d + 5*d + 11*length) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!eq(data[i], rat(data[i].n, data[i].d))) return 0;
    const Rat *keys = data;
    const Rat *rotation = keys + length*d;
    const Rat *step = rotation + d*d;
    const Rat *zero = step + d;
    const Rat *mean = zero + d;
    const Rat *fitted = mean + d;
    const Rat *query = fitted + d;
    const Rat *exact = query + d;
    const Rat *scores = exact + length;
    const Rat *relative = scores + 5*length;

    int64_t lo = -(1 << (bits-1)), hi = -lo - 1;
    Rat rq[32], mu[32];
    for (size_t j = 0; j < d; ++j) {
        if (step[j].n <= 0 || fitted[j].n <= 0 || zero[j].d != 1
                || zero[j].n <= lo || zero[j].n >= hi) return 0;
        rq[j] = project(query, rotation, d, j);
        mu[j] = project(mean, rotation, d, j);
    }
    for (size_t t = 0; t < length; ++t) {
        const Rat *row = keys + t*d;
        Rat full = ZERO, centered = ZERO, raw = ZERO, calibrated = ZERO;
        Rat bf16 = ZERO, restored = ZERO;
        for (size_t j = 0; j < d; ++j) {
            Rat x = project(row, rotation, d, j);
            Rat delta = quantized(sub(x, mu[j]), step[j], zero[j], lo, hi);
            full = add(full, mul(query[j], row[j]));
            centered = add(centered, mul(rq[j], add(mu[j], delta)));
            raw = add(raw, mul(rq[j], quantized(x, step[j], zero[j], lo, hi)));
            calibrated = add(calibrated, mul(rq[j], quantized(x, fitted[j], zero[j], lo, hi)));
            bf16 = add(bf16, mul(query[j], round_bf16(row[j])));
            Rat residual = round_bf16(sub(row[j], mean[j]));
            restored = add(restored, mul(query[j], add(mean[j], residual)));
        }
        if (!eq(full, exact[t])) return 0;
        Rat result[] = {centered, raw, calibrated, bf16, restored};
        for (size_t i = 0; i < 5; ++i) {
            size_t at = i*length + t;
            if (!eq(result[i], scores[at])) return 0;
            if (!full.n) {
                /* The wire value -1 encodes undefined relative error. */
                if (!eq(relative[at], rat(-1, 1))) return 0;
            } else {
                Rat difference = sub(full, result[i]);
                Rat error = rat(magnitude(difference.n), difference.d);
                if (!eq(error, mul(relative[at], rat(magnitude(full.n), full.d)))) return 0;
            }
        }
    }
    return 1;
}
