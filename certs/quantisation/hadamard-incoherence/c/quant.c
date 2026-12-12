#include "cert.h"

enum { WIDTH = 256 };

static wide square(wide x) {
    return mul(x, x);
}

/* Return L Q(v), keeping the common denominator L outside the vector. */
static wide rtn(wide v, wide scale, wide limit) {
    check(scale >= mag(v) && limit > 0, "invalid symmetric quantizer");
    if (scale == 0)
        return 0;
    wide scaled = mul(mag(v), limit);
    wide code = scaled / scale;
    wide remainder = scaled % scale;
    if (mul(2, remainder) >= scale)
        code = add(code, 1);
    check(code <= limit, "RTN code outside symmetric range");
    return mul(v < 0 ? sub(0, code) : code, scale);
}

typedef int32_t Vec[WIDTH];

typedef struct {
    wide peak, energy, fourth;
} Moments;

static Moments measure(const Vec v) {
    Moments m = {0};
    for (size_t i = 0; i < WIDTH; ++i) {
        wide p = mag(v[i]);
        if (p > m.peak)
            m.peak = p;
        m.energy = add(m.energy, square(p));
        m.fourth = add(m.fourth, square(square(p)));
    }
    check(m.energy > 0, "zero witness energy");
    return m;
}

static wide dot(const Vec a, const Vec b) {
    wide acc = 0;
    for (size_t i = 0; i < WIDTH; ++i)
        acc = add(acc, mul(a[i], b[i]));
    return acc;
}

/* The returned squared error is scaled by L^2, for L = limit. */
static wide quantize(const Vec v, wide peak, wide limit, wide *q) {
    wide sse = 0;
    for (size_t i = 0; i < WIDTH; ++i) {
        q[i] = rtn(v[i], peak, limit);
        wide residual = sub(q[i], mul(v[i], limit));
        check(mul(2, mag(residual)) <= peak, "RTN half-step bound");
        sse = add(sse, square(residual));
    }
    check(mul(4, sse) <= mul(WIDTH, square(peak)), "RTN squared-error bound");
    return sse;
}

typedef struct {
    Moments before, after;
    wide raw, rotated; /* Unnormalized SSE times L^2. */
} Trial;

static void bounded_moments(Moments m) {
    wide norm = square(m.energy);
    check(norm <= mul(WIDTH, m.fourth) &&
          m.fourth <= mul(square(m.peak), m.energy) &&
          square(m.peak) <= m.energy, "expected 1 <= kappa <= mu <= n");
}

/* Independently count the errors for this family of sparse inputs.
 * There are WIDTH/m outputs of magnitude b and equal numbers of
 * magnitudes ma+b and ma-b elsewhere. Only the last group can round
 * to an interior nonzero level, one step short of the endpoint. */
static void check_levels(Trial t, int m, int a, int b, wide limit) {
    wide peak = add(mul(m, a), b);
    wide tail = mul(limit, b);
    wide gap = mul(2, tail);
    check(gap <= peak && t.after.peak == peak, "invalid witness scale");
    wide nearest = gap < sub(peak, gap) ? gap : sub(peak, gap);
    int small = WIDTH / m;
    wide raw = add(mul(m - 1, square(a)), square(b));
    wide rotated = add(mul(small, square(tail)),
                       mul((WIDTH - small) / 2, square(nearest)));
    check(t.raw == mul(raw, square(limit)) && t.rotated == rotated,
          "inconsistent RTN level counts");
}

static Trial evaluate(const Vec w, const Vec signs, wide limit, Vec rotated, wide *q) {
    for (size_t i = 0; i < WIDTH; ++i)
        rotated[i] = w[i];
    transform(rotated, signs, WIDTH);
    Trial t = {.before = measure(w), .after = measure(rotated)};
    bounded_moments(t.before);
    bounded_moments(t.after);
    check(t.after.energy == mul(WIDTH, t.before.energy), "rotation energy");
    check(mul(WIDTH, t.before.fourth) > mul(180, square(t.before.energy)),
          "weak outlier");
    check(mul(WIDTH, t.after.fourth) < mul(3, square(t.after.energy)),
          "insufficient kurtosis reduction");
    t.raw = quantize(w, t.before.peak, limit, q);
    t.rotated = quantize(rotated, t.after.peak, limit, q);
    check(t.rotated > 0, "zero denominator for MSE ratio");
    return t;
}

static void errors(wide raw, wide rotated, int rows, wide limit) {
    wide denominator = mul(rows * WIDTH, square(limit));
    fraction(raw, denominator);
    fraction(rotated, mul(denominator, WIDTH));
    fraction(mul(WIDTH, raw), rotated);
}

static void product(int bits, wide limit) {
    Vec w, signs, rotated;
    wide q[WIDTH];
    make_signs(signs, WIDTH, 3513);
    for (int i = 0; i < WIDTH; ++i) {
        int gate = i == 0 ? 15 : i < 16 ? 4 : i == 16 ? 2 : 0;
        int up = i == 0 ? 16 : i < 16 ? 4 : i == 16 ? 5 : 0;
        w[i] = gate * up;
    }
    Trial t = evaluate(w, signs, limit, rotated, q);
    check_levels(t, 16, 16, 10, limit);
    check(mul(WIDTH, t.raw) > mul(20, t.rotated), "product MSE ratio");
    token("PRODUCT");
    number(WIDTH);
    number(bits);
    number(3513);
    fraction(mul(WIDTH, square(t.before.peak)), t.before.energy);
    fraction(mul(WIDTH, square(t.after.peak)), t.after.energy);
    fraction(mul(WIDTH, t.before.fourth), square(t.before.energy));
    fraction(mul(WIDTH, t.after.fourth), square(t.after.energy));
    errors(t.raw, t.rotated, 1, limit);
    end_record();
}

static void matrix_ratio(wide raw, wide rotated) {
    wide numerator = mul(WIDTH, raw);
    check(numerator >= mul(10, rotated) && numerator <= mul(100, rotated),
          "matrix MSE ratio");
}

static void matrix(int t, int bits, wide limit) {
    Vec x, rx, signs;
    uint32_t seed = 100 + t;
    make_signs(signs, WIDTH, seed);
    for (int i = 0; i < WIDTH; ++i)
        x[i] = rx[i] = (17 * i + 3 * t) % 23 - 11;
    transform(rx, signs, WIDTH);
    wide energy = dot(x, x);
    check(dot(rx, rx) == mul(WIDTH, energy), "activation energy");

    const int a = 32 + t;
    const int offsets[] = {2 * a / 3 + 1, a / 2 + 2, 2 * a / 3 + 3, a + 4};
    wide dots[4], deltas[4], raw = 0, rotated = 0;
    for (int row = 0; row < 4; ++row) {
        Vec w = {0}, y;
        wide q[WIDTH];
        int m = 16 << row;
        int b = offsets[row];
        int j = (47 * t + 53 * row) % WIDTH;
        /* All entries are bounded by 127 * 47. */
        w[j] = signs[j] * (m - 1) * a;
        for (int k = 1; k < m; ++k)
            w[j ^ k] = -signs[j ^ k] * a;
        w[j ^ m] = signs[j ^ m] * b;
        Trial trial = evaluate(w, signs, limit, y, q);
        check_levels(trial, m, a, b, limit);
        matrix_ratio(trial.raw, trial.rotated);
        raw = add(raw, trial.raw);
        rotated = add(rotated, trial.rotated);

        dots[row] = dot(w, x);
        check(dot(y, rx) == mul(WIDTH, dots[row]), "signed dot invariance");
        wide qdot = 0;
        for (int i = 0; i < WIDTH; ++i)
            qdot = add(qdot, mul(q[i], rx[i]));
        deltas[row] = sub(qdot, mul(mul(limit, WIDTH), dots[row]));
        check(square(deltas[row]) <= mul(trial.rotated, mul(WIDTH, energy)),
              "dot error exceeds Cauchy bound");
    }
    matrix_ratio(raw, rotated);
    token("QUANT");
    number(t);
    number(bits);
    number(seed);
    errors(raw, rotated, 4, limit);
    for (int i = 0; i < 4; ++i) {
        number(dots[i]);
        fraction(deltas[i], mul(limit, WIDTH));
    }
    end_record();
}

static wide levels(int bits) {
    wide limit = (1 << (bits - 1)) - 1;
    return limit;
}

void quant_records(void) {
    check(rtn(0, 0, 1) == 0 && rtn(-8, 8, 7) == -56 && rtn(8, 8, 7) == 56,
          "zero and endpoints");
    check(rtn(-1, 2, 1) == -2 && rtn(1, 2, 1) == 2 &&
          rtn(1, 2, 7) == 8 && rtn(1, 3, 7) == 6, "RTN ties and interior");
    for (int bits = 2; bits <= 4; bits += 2)
        product(bits, levels(bits));
    for (int t = 0; t < 16; ++t)
        for (int bits = 2; bits <= 4; bits += 2)
            matrix(t, bits, levels(bits));
}
