/* Exact replay of one multi-head query using bounded rational arithmetic.
 * All matrices are contiguous in row-major order. The flat input contains
 * hidden, cache, each head (wq, uk, uv, wo, alpha), optional positions
 * (query rotation, key rotations, queries, keys), then claims (logits,
 * output, absorbed keys, fused values, content fraction, total fraction,
 * optionally coupled scores, naive scores, gaps and decoupled scores).
 */
#include "rat.h"

enum { LIMIT = 32 };

/* Multiply a row by a row (stride 1) or a column (stride = row width). */
static Rat dot(size_t n, const Rat *x, const Rat *y, size_t stride) {
    Rat sum = ZERO;
    for (size_t i = 0; i < n; ++i)
        sum = add(sum, mul(x[i], y[i * stride]));
    return sum;
}

/* A rotation is the pair (cosine, sine). Rotate both row vectors directly. */
static Rat rotated_dot(const Rat *q, const Rat *k, const Rat *rq, const Rat *rk) {
    Rat x = add(mul(q[0], rq[0]), mul(q[1], rq[1]));
    Rat y = sub(mul(q[1], rq[0]), mul(q[0], rq[1]));
    Rat u = add(mul(k[0], rk[0]), mul(k[1], rk[1]));
    Rat v = sub(mul(k[1], rk[0]), mul(k[0], rk[1]));
    return add(mul(x, u), mul(y, v));
}

static bool dimension(size_t x) {
    return x > 0 && x <= LIMIT;
}

int check_mla(size_t H, size_t din, size_t d, size_t r, size_t dout,
              size_t L, int rope, const Rat *data, size_t count) {
    if (!data || !dimension(H) || !dimension(din) || !dimension(d) ||
        !dimension(r) || !dimension(dout) || !dimension(L)) return 0;
    if (rope && (rope != 1 || d != 2 || r != 2)) return 0;

    size_t head_size = din * d + 2 * r * d + d * dout + L;
    size_t position_size = rope ? 2 + 4 * L + 2 * H : 0;
    size_t inputs = din + L * r + H * head_size + position_size;
    size_t claims = H * L + dout + H * (din + dout) * r + 2;
    if (count != inputs + claims + (rope ? 4 * H * L : 0)) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!eq(data[i], rat(data[i].n, data[i].d))) return 0;

    const Rat *cache = data + din;
    const Rat *heads = cache + L * r;
    const Rat *position = heads + H * head_size;
    const Rat *logits = data + inputs;
    const Rat *output = logits + H * L;
    const Rat *absorbed_keys = output + dout;
    const Rat *fused_values = absorbed_keys + H * din * r;
    const Rat *fractions = fused_values + H * r * dout;
    const Rat *scores = fractions + 2;
    size_t extra = rope ? 2 : 0;
    if (!eq(fractions[0], rat(r, 2 * H * d)) ||
        !eq(fractions[1], rat(r + extra, 2 * H * d + extra))) return 0;
    if (rope) {
        for (size_t i = 0; i <= L; ++i) {
            const Rat *rotation = position + 2 * i;
            if (!eq(dot(2, rotation, rotation, 1), ONE)) return 0;
        }
    }

    bool witness = false;
    Rat result[LIMIT];
    for (size_t j = 0; j < dout; ++j) result[j] = ZERO;
    for (size_t h = 0; h < H; ++h) {
        const Rat *wq = heads + h * head_size;
        const Rat *uk = wq + din * d;
        const Rat *uv = uk + r * d;
        const Rat *wo = uv + r * d;
        const Rat *alpha = wo + d * dout;
        const Rat *ak = absorbed_keys + h * din * r;
        const Rat *fv = fused_values + h * r * dout;
        for (size_t i = 0; i < din; ++i)
            for (size_t j = 0; j < r; ++j)
                if (!eq(ak[i * r + j], dot(d, wq + i * d, uk + j * d, 1))) return 0;
        for (size_t i = 0; i < r; ++i)
            for (size_t j = 0; j < dout; ++j)
                if (!eq(fv[i * dout + j], dot(d, uv + i * d, wo + j, dout))) return 0;

        Rat query[LIMIT], absorbed[LIMIT], values[LIMIT], latent[LIMIT];
        for (size_t j = 0; j < d; ++j) {
            query[j] = dot(din, data, wq + j, d);
            values[j] = ZERO;
        }
        for (size_t j = 0; j < r; ++j) {
            absorbed[j] = dot(din, data, ak + j, r);
            latent[j] = ZERO;
        }

        Rat mass = ZERO;
        for (size_t t = 0; t < L; ++t) {
            if (alpha[t].n < 0) return 0;
            mass = add(mass, alpha[t]);
            const Rat *c = cache + t * r;
            Rat key[LIMIT];
            for (size_t j = 0; j < d; ++j) {
                key[j] = dot(r, c, uk + j, d);
                Rat value = dot(r, c, uv + j, d);
                values[j] = add(values[j], mul(alpha[t], value));
            }
            for (size_t j = 0; j < r; ++j)
                latent[j] = add(latent[j], mul(alpha[t], c[j]));
            size_t index = h * L + t;
            Rat exact = dot(d, query, key, 1);
            if (!eq(exact, logits[index]) || !eq(exact, dot(r, absorbed, c, 1))) return 0;
            if (rope) {
                const Rat *rk = position + 2 + 2 * t;
                const Rat *qp = position + 2 + 2 * L;
                const Rat *kp = qp + 2 * H;
                Rat coupled = rotated_dot(query, key, position, rk);
                Rat naive = rotated_dot(absorbed, c, position, rk);
                Rat gap = sub(coupled, naive);
                Rat separate = rotated_dot(qp + 2 * h, kp + 2 * t, position, rk);
                if (!eq(coupled, scores[index]) || !eq(naive, scores[H * L + index]) ||
                    !eq(gap, scores[2 * H * L + index]) ||
                    !eq(add(exact, separate), scores[3 * H * L + index])) return 0;
                if (gap.n) witness = true;
            }
        }
        if (!eq(mass, ONE)) return 0;
        for (size_t j = 0; j < dout; ++j) {
            Rat expanded = dot(d, values, wo + j, dout);
            if (!eq(expanded, dot(r, latent, fv + j, dout))) return 0;
            result[j] = add(result[j], expanded);
        }
    }
    for (size_t j = 0; j < dout; ++j)
        if (!eq(output[j], result[j])) return 0;
    return !rope || witness;
}
