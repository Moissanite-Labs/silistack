#include "records.h"

/* Independent cofactor calculation for matrices of order at most four.
 * Each term in the Leibniz formula has magnitude at most 25^4. */
static z determinant(z a[4][4], int n) {
    if (n == 1) return a[0][0];
    z result = 0;
    for (int c = 0; c < n; ++c) {
        z minor[4][4];
        for (int i = 1; i < n; ++i)
            for (int j = 0; j < n-1; ++j)
                minor[i-1][j] = a[i][j + (j >= c)];
        result += (c%2 ? -1 : 1)*a[0][c]*determinant(minor, n-1);
    }
    return result;
}

static z adjugate(z h[4][4], int r, int c) {
    z minor[4][4];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            minor[i][j] = h[i + (i >= c)][j + (j >= r)];
    return ((r+c)%2 ? -1 : 1)*determinant(minor, 3);
}

static void product(const z *l, const z *r, const z *g) {
    z h[4][4], inv[4][4];
    z dl = l[0]*l[2] - l[1]*l[1];
    z dr = r[0]*r[2] - r[1]*r[1];
    z scale = dl*dr;
    require(l[0] > 0 && r[0] > 0 && dl > 0 && dr > 0, "factors");
    begin(20);
    for (int i = 0; i < 3; ++i) field(l[i]);
    for (int i = 0; i < 3; ++i) field(r[i]);
    for (int i = 0; i < 4; ++i) field(g[i]);
    field(dl);
    field(dr);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            h[i][j] = l[i/2 + j/2]*r[i%2 + j%2];
    for (int n = 1; n <= 4; ++n) {
        z minor = determinant(h, n);
        require(minor > 0, "leading principal minor");
        field(minor);
    }
    for (int i = 0; i < 4; ++i) {
        z y = 0;
        for (int j = 0; j < 4; ++j) y += h[i][j]*g[j];
        field(y);
    }
    field(scale);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            z cofactor = adjugate(h, i, j);
            require(cofactor % scale == 0, "cofactor scaling");
            inv[i][j] = cofactor / scale;
            if (j >= i) field(inv[i][j]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            z y = 0;
            for (int k = 0; k < 4; ++k) y += inv[i][k]*h[k][j];
            require(y == (i == j ? scale : 0), "identity residual");
        }
    }
    field(1);
    finish();
}

static void obstruction(z p, z q) {
    /* The active block of the rearrangement is [[p,q],[q,p]].
     * The trace and determinant of its Gram matrix fix both singular values. */
    z a = p+q, b = p-q;
    z sq = 2*(p*p + q*q), det = p*p - q*q;
    require(b > 0 && a > b && a*a + b*b == sq && a*b == det, "singular gap");
    z norm = 1;
    while (norm*norm < sq) ++norm;
    require(norm*norm == sq && a%2 == 0, "rational norm and center");
    z center = a/2;
    require(2*((p-center)*(p-center) + (q-center)*(q-center)) == b*b, "distance");
    require((norm+b)*q <= (norm-b)*p, "condition floor");
    begin(21);
    field(p); field(q);
    field(a); field(b);
    field(norm); field(center);
    rational(norm+b, norm-b);
    rational(p, q);
    finish();
}

void product_cases(void) {
    const z factors[][3] = {{2,1,3}, {4,-1,2}, {1,0,5}, {3,2,4}};
    const z gradients[][4] = {{1,2,-3,4}, {-2,0,5,1}};
    const z pairs[][2] = {{7,1}, {17,7}, {23,7}, {31,17}};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 2; ++k)
                product(factors[i], factors[j], gradients[k]);
    for (int i = 0; i < 4; ++i) obstruction(pairs[i][0], pairs[i][1]);
}
