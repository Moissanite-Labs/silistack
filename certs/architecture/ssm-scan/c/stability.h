#ifndef STABILITY_H
#define STABILITY_H

#include "exact.h"

enum { ST_MAX = 8 };
typedef Rat StMatrix[ST_MAX][ST_MAX];

static void st_legs(int n, StMatrix a) {
    require(n == 2 || n == 4 || n == 6 || n == 8, "LegS order");
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) a[i][j] = ri(j < i ? -(2*i + 1) : 0);
        a[i][i] = ri(-(i + 1));
    }
}

/* i <= 7, so the largest binomial argument is 14. */
static Wide st_choose(int n, int k) {
    Wide value = 1;
    for (int j = 1; j <= k; ++j)
        value = checked_mul(value, n - j + 1) / j;
    return value;
}

static Rat hippo(int n) {
    StMatrix a, polynomial;
    st_legs(n, a);
    for (int i = 0; i < n; ++i) {
        require(eq(a[i][i], ri(-1 - i)) && positive(neg(a[i][i])), "LegS pole");
        for (int j = i + 1; j < n; ++j)
            require(eq(a[i][j], ri(0)), "LegS triangularity");
        for (int j = 0; j <= i; ++j) {
            /* Coefficient of s^j in P_i(2s-1). */
            Wide c = checked_mul(st_choose(i, j), st_choose(i+j, j));
            polynomial[i][j] = ri((i-j) % 2 ? -c : c);
        }
    }
    Rat z[ST_MAX];
    for (int m = 0; m <= 2*n; ++m) {
        for (int i = 0; i < n; ++i) {
            Rat u = ri(0);
            for (int j = 0; j <= i; ++j)
                u = add(u, divide(polynomial[i][j], ri(m+j+1)));
            Rat weight = ri(2*i+1);
            z[i] = mul(weight, u);

            /* Divide the normalized equation by sqrt(2i+1) first. */
            Rat raw = sub(ri(1), mul(ri(i+1), u));
            for (int k = 0; k < i; ++k) raw = sub(raw, z[k]);
            Rat scaled = weight;
            for (int k = 0; k <= i; ++k) scaled = add(scaled, mul(a[i][k], z[k]));
            require(eq(scaled, mul(weight, raw)), "LegS diagonal similarity");
            require(eq(scaled, mul(ri(m), z[i])), "LegS moment derivative");
        }
    }
    return z[n-1];
}

static void st_product(int n, const StMatrix a, const StMatrix b, int transpose_a,
                       StMatrix out) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            Rat value = ri(0);
            for (int k = 0; k < n; ++k)
                value = add(value, mul(transpose_a ? a[k][i] : a[i][k], b[k][j]));
            out[i][j] = value;
        }
    }
}

/* Symmetric elimination stores each multiplier below the pivot and
 * updates the trailing lower triangle by a rank-one correction. */
static int st_ldlt(int n, const StMatrix a, Rat *last) {
    StMatrix factors;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            if (!eq(a[i][j], a[j][i])) return 0;
            factors[i][j] = a[i][j];
        }
    }
    for (int k = 0; k < n; ++k) {
        Rat pivot = factors[k][k];
        if (pivot.n <= 0) return 0;
        for (int i = k + 1; i < n; ++i) {
            factors[i][k] = divide(factors[i][k], pivot);
            Rat dli = mul(pivot, factors[i][k]);
            for (int j = k + 1; j <= i; ++j)
                factors[i][j] = sub(factors[i][j], mul(dli, factors[j][k]));
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            Rat value = ri(0);
            for (int k = 0; k <= j; ++k) {
                Rat li = i == k ? ri(1) : factors[i][k];
                Rat lj = j == k ? ri(1) : factors[j][k];
                value = add(value, mul(mul(li, factors[k][k]), lj));
            }
            require(eq(value, a[i][j]), "LDL reconstruction");
        }
    }
    *last = factors[n-1][n-1];
    return 1;
}

static Rat tustin(int n, int num, int den) {
    StMatrix a, left, right, t, p, q, work, out;
    st_legs(n, a);
    require(num > 0 && den > 0, "Tustin step");
    Rat step = rat(num, den);
    Rat half = divide(step, ri(2));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            Rat offset = mul(half, a[i][j]);
            left[i][j] = sub(ri(i == j), offset);
            right[i][j] = add(ri(i == j), offset);
            p[i][j] = rat(i == j, 2*i+1);
        }
        /* Solve left * T = right one row at a time. */
        for (int j = 0; j < n; ++j) {
            Rat value = right[i][j];
            for (int k = 0; k < i; ++k)
                value = sub(value, mul(left[i][k], t[k][j]));
            t[i][j] = divide(value, left[i][i]);
            if (j > i) require(eq(t[i][j], ri(0)), "Cayley triangularity");
        }
        Rat factor = mul(ri(i+1), half);
        Rat pole = divide(sub(ri(1), factor), add(ri(1), factor));
        require(eq(t[i][i], pole), "Cayley pole");
        require(magnitude(pole.n) < pole.d, "Tustin Schur condition");
    }

    st_product(n, left, t, 0, out);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            require(eq(out[i][j], right[i][j]), "Cayley residual");

    /* Q = P - T^T P T, checked against an independent congruence. */
    st_product(n, p, t, 0, work);
    st_product(n, t, work, 1, out);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            q[i][j] = sub(p[i][j], out[i][j]);
    st_product(n, q, left, 0, work);
    st_product(n, left, work, 1, out);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            require(eq(out[i][j], mul(step, add(ri(1), p[i][j]))),
                    "Lyapunov congruence");

    Rat last;
    work[0][0] = work[1][1] = work[0][1] = work[1][0] = ri(1);
    require(!st_ldlt(2, work, &last), "LDL accepted a zero pivot");
    work[0][1] = work[1][0] = ri(2);
    require(!st_ldlt(2, work, &last), "LDL accepted a negative pivot");
    require(st_ldlt(n, p, &last), "Lyapunov P not positive definite");
    require(st_ldlt(n, q, &last), "Lyapunov Q not positive definite");
    return last;
}

static Rat euler(int n, int steps) {
    require(n == 6 && steps >= 1 && steps <= 64, "Euler domain");
    StMatrix a;
    st_legs(n, a);
    Rat state[ST_MAX], expected = ri(1);
    for (int i = 0; i < n; ++i) state[i] = ri(i == n-1);
    Rat pole = add(ri(1), divide(a[n-1][n-1], ri(2)));
    require(eq(pole, ri(-2)) && magnitude(pole.n) > pole.d, "Euler instability");
    for (int t = 1; t <= steps; ++t) {
        /* Descending rows preserve the old values for this lower triangle. */
        for (int i = n - 1; i >= 0; --i) {
            Rat slope = ri(0);
            for (int j = 0; j <= i; ++j)
                slope = add(slope, mul(a[i][j], state[j]));
            state[i] = add(state[i], divide(slope, ri(2)));
            if (i != n-1) require(eq(state[i], ri(0)), "Euler eigenvector");
        }
        expected = mul(expected, ri(-2));
        require(eq(state[n-1], expected) && magnitude(expected.n) == ((Wide)1 << t),
                "Euler exponential growth");
    }
    return state[n-1];
}

static Rat st_output(Rat x, Rat y) {
    return add(mul(rat(-2, 3), x), mul(rat(3, 5), y));
}

static Rat lti(int length, int kind) {
    require(length == 8 || length == 16 || length == 32 || length == 64, "LTI length");
    require(kind >= 0 && kind < 3, "LTI input");
    Rat u[64], taps[64];
    Rat b0 = rat(1, 2), b1 = rat(-1, 4), feed = rat(1, 7);
    Rat x = b0, y = b1;
    for (int k = 0; k < length; ++k) {
        u[k] = ri(kind == 0 ? k == 0 : kind == 1 || k % 2 == 0 ? 1 : -1);
        taps[k] = st_output(x, y);
        Rat next = sub(mul(rat(3, 2), x), mul(ri(2), y));
        y = sub(x, mul(rat(3, 2), y));
        x = next;
    }

    Rat state[2] = {ri(0), ri(0)}, output = ri(0);
    Rat a[2][2] = {{rat(3, 2), ri(-2)}, {ri(1), rat(-3, 2)}};
    for (int t = 0; t < length; ++t) {
        Rat next[2] = {mul(b0, u[t]), mul(b1, u[t])};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                next[i] = add(next[i], mul(a[i][j], state[j]));
        state[0] = next[0];
        state[1] = next[1];
        output = add(st_output(state[0], state[1]), mul(feed, u[t]));
        Rat convolution = mul(feed, u[t]);
        for (int j = 0; j <= t; ++j)
            convolution = add(convolution, mul(taps[t-j], u[j]));
        require(eq(output, convolution), "LTI convolution versus recurrence");
    }
    return output;
}

#endif
