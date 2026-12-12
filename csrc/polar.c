#include "records.h"

#include <float.h>
#include <math.h>

struct polynomial { z linear, cubic, fifth, scale; };

static const struct polynomial polynomials[] = {
    {3, -1, 0, 2}, {15, -10, 3, 8}, {6889, -9550, 4063, 2000}
};

static void scalar(int k, z i) {
    struct polynomial p = polynomials[k];
    z n = p.linear*i*4096 + p.cubic*i*i*i*64 + p.fifth*i*i*i*i*i;
    z d = 32768*p.scale;
    begin(10+k);
    field(i);
    field(8);
    rational(n, d);
    if (!k) {
        z defect = d*d - n*n;
        z e = 64 - i*i;
        require(defect == e*e*(256 - i*i)*4096, "Gram defect");
        if (i*i < 192 && i != 8) {
            z magnitude = e < 0 ? -e : e;
            require(n > 0 && n <= d && defect < magnitude*(d*d/64), "contraction");
        }
        if (i == 14) require(n*128 == -7*d, "reversed polar direction");
        if (i == 20) require(-8*n == 13*d*i/8, "alternating growth");
        rational(defect, d*d);
    }
    finish();
}

static void dense(int k, z i, z j) {
    const z u[3][2] = {{1,2},{2,1},{2,-2}}, v[2][2] = {{3,-4},{4,3}};
    z a[3][2], gram[3][3] = {{0}}, cube[3][2] = {{0}};
    struct polynomial p = polynomials[k];
    begin(13);
    field(10+k);
    field(i);
    field(j);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 2; ++c) {
            a[r][c] = i*u[r][0]*v[c][0] + j*u[r][1]*v[c][1];
            field(a[r][c]);
        }
    }
    /* Use the left Gram matrix. A=60X has spectral norm <=90, so even
     * 9550 * 60^2 * ||A||^3 and 4063 * ||A||^5 fit in int64_t. */
    for (int r = 0; r < 3; ++r)
        for (int s = 0; s < 3; ++s)
            for (int c = 0; c < 2; ++c)
                gram[r][s] += a[r][c]*a[s][c];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 2; ++c)
            for (int s = 0; s < 3; ++s)
                cube[r][c] += gram[r][s]*a[s][c];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 2; ++c) {
            z fifth = 0;
            for (int s = 0; s < 3; ++s) fifth += gram[r][s]*cube[s][c];
            z n = p.linear*a[r][c]*12960000 + p.cubic*cube[r][c]*3600 + p.fifth*fifth;
            require(n % 50625 == 0, "nonintegral dense output");
            field(n / 50625);  /* 60^5 / (15 * 4^5) = 15^4 */
        }
    }
    finish();
}

void polar_cases(void) {
    for (int k = 0; k < 3; ++k)
        for (z i = 1; i <= (k ? 14 : 20); ++i) scalar(k, i);
    for (int k = 0; k < 3; ++k)
        for (z i = 1; i <= 6; ++i)
            for (z j = 1; j <= 6; ++j) dense(k, i, j);
}

/* Only the rounding contrasts use floating arithmetic. Products of two
 * 24-bit significands are exact here. Each step rounds the square before
 * the subtraction. A square too small to align exactly in double is also
 * below half an ulp at 3 in either target precision. */
#if FLT_RADIX != 2 || DBL_MANT_DIG < 53
#error "rounding witnesses require binary double with at least 53 bits"
#endif

static double quantize(double x, int bits) {
    int exponent;
    double fraction = frexp(x, &exponent);
    return ldexp(nearbyint(ldexp(fraction, bits)), exponent - bits);
}

static double step(double x, int bits) {
    double factor = quantize(3 - quantize(x*x, bits), bits);
    return quantize(x*factor/2, bits);
}

static void dyadic(double x) {
    double n = ldexp(x, 48);
    require(n == trunc(n) && fabs(n) < 0x1p52, "dyadic out of range");
    rational((z)n, INT64_C(1) << 48);
}

void rounding_cases(void) {
    for (int bits = 8; bits <= 24; bits += 16) {
        z unit = INT64_C(1) << (bits-1);
        z nearest = (4330127*unit + 1250000) / 2500000;
        double x = (double)nearest/unit, y = 0x1p-16;
        begin(14);
        field(bits);
        dyadic(x);
        dyadic(step(x, bits));
        for (int i = 0; i < 60; ++i) {
            x = step(x, bits);
            y = step(y, bits);
        }
        require(x == step(x,bits) && y == step(y,bits), "unstable limit");
        dyadic(x);
        dyadic(y);
        dyadic(fmax(fabs(x*x-1), fabs(y*y-1)));
        dyadic(fmax(fabs(x-1), fabs(y-1)));
        double a = quantize(0.6,bits), b = quantize(0.8,bits);
        double gram = quantize(quantize(a*a, bits) + quantize(b*b, bits), bits);
        require(gram == 1 && a*a+b*b != 1, "hidden rotation defect");
        dyadic(fabs(a*a + b*b - 1));
        finish();
        for (z m = 1; m <= 3; m += 2) {
            z scale = 4*unit;
            z det = (z)((quantize(1.0 + (double)m/scale, bits) - 1)*scale);
            begin(15);
            field(bits);
            field(m);
            rational(m, scale);
            rational(det, scale);
            if (det) rational(m, det);
            else { field(0); field(0); } /* Singular, inverse unavailable. */
            finish();
        }
    }
}
