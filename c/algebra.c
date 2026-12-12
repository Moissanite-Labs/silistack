#include "cert.h"
#include <string.h>

typedef int8_t Matrix[256][256];

/* Polynomial convolution followed by t^3 = t+1. All coefficients stay
 * below 32 before reduction modulo 3. */
static int square27(int a)
{
    int c[5] = {0};
    int d[] = {a % 3, a / 3 % 3, a / 9};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            c[i+j] += d[i] * d[j];
    for (int k = 4; k >= 3; --k) {
        c[k-3] += c[k];
        c[k-2] += c[k];
    }
    return c[0] % 3 + 3 * (c[1] % 3) + 9 * (c[2] % 3);
}

static int plus27(int a, int b)
{
    int total = 0;
    for (int unit = 1; unit <= 9; unit *= 3) {
        total += ((a%3 + b%3) % 3) * unit;
        a /= 3;
        b /= 3;
    }
    return total;
}

void fill_matrix(Matrix h, int n)
{
    check(n >= 2 && n <= 256, "matrix size");
    if ((n & (n-1)) == 0) {
        h[0][0] = 1;
        for (int k = 1; k < n; k *= 2)
            for (int i = 0; i < k; ++i)
                for (int j = 0; j < k; ++j) {
                    h[i+k][j] = h[i][j+k] = h[i][j];
                    h[i+k][j+k] = -h[i][j];
                }
        return;
    }
    check(n == 12 || n == 20 || n == 28, "Paley size");
    int q = n - 1, count = 0;
    bool residue[27] = {false};
    for (int a = 1; a < q; ++a) {
        int b = q == 27 ? square27(a) : a*a % q;
        count += !residue[b];
        residue[b] = true;
    }
    check(!residue[0] && count == (q-1)/2, "quadratic residues");
    for (int i = 0; i < n; ++i) {
        h[i][0] = 1;
        h[0][i] = 1;
    }
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            int b = q == 27 ? plus27(i,j) : (i+j)%q;
            h[i+1][j+1] = residue[b] ? 1 : -1;
        }
}

static void gram(Matrix h, int n)
{
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            check((h[i][j] == 1 || h[i][j] == -1) && h[i][j] == h[j][i],
                  "symmetric signs");
            int sum = 0;
            for (int k = 0; k < n; ++k)
                sum += h[k][i] * h[k][j];
            check(sum == (i == j ? n : 0), "column orthogonality");
        }
}

static wide dot(const int32_t *x, const int32_t *y, int n)
{
    wide sum = 0;
    for (int i = 0; i < n; ++i)
        sum = add(sum, mul(x[i], y[i]));
    return sum;
}

/* Our dense probes have entries of magnitude <= 21. */
static void dense(Matrix h, int n, const int32_t *v, int32_t *out)
{
    for (int i = 0; i < n; ++i) {
        int sum = 0;
        for (int j = 0; j < n; ++j)
            sum += h[i][j] * v[j];
        out[i] = sum;
    }
}

static void pair(int32_t *x, int32_t *y, int n)
{
    for (int i = 0; i < n; ++i) {
        x[i] = (i*17+n) % 43 - 21;
        y[i] = (i*i+5*i+11) % 37 - 18;
    }
}

static void pair_record(Matrix h, int n, int seed)
{
    int32_t x[256], y[256], signs[256], hx[256], hy[256], v[256];
    pair(x,y,n);
    wide before = dot(x,y,n);
    make_signs(signs,n,seed);
    for (int j = 0; j < 2; ++j) {
        int32_t *arg = j ? y : x, *out = j ? hy : hx;
        for (int i = 0; i < n; ++i)
            v[i] = seed ? signs[i] * arg[i] : arg[i];
        dense(h,n,v,out);
        if ((n & (n-1)) == 0) {
            transform(arg, seed ? signs : NULL, n);
            check(!memcmp(arg, out, n * sizeof(*arg)), "dense butterfly");
        }
    }
    wide after = dot(hx,hy,n);
    check(after == mul(n,before), "bilinear invariance");
    token("PAIR");
    number(n);
    number(seed);
    number(before);
    number(after);
    for (int i = 0; i < n; ++i)
        number(hx[i]);
    for (int i = 0; i < n; ++i)
        number(hy[i]);
    end_record();
}

static void shape(const int32_t *v, int n, int target)
{
    wide energy = dot(v,v,n), fourth = 0, peak = 0;
    for (int i = 0; i < n; ++i) {
        wide sq = mul(v[i],v[i]);
        fourth = add(fourth, mul(sq,sq));
        if (sq > peak)
            peak = sq;
    }
    check(energy > 0 && mul(n,peak) == mul(target,energy), "coherence");
    check(mul(n,fourth) == mul(target,mul(energy,energy)), "kurtosis");
    number(target);
    number(target);
}

static void spike_record(Matrix h, int n)
{
    int32_t v[256] = {1}, out[256] = {0};
    token("SPIKE");
    number(n);
    shape(v,n,n);
    dense(h,n,v,out);
    shape(out,n,1);
    int j = n == 2 ? 1 : n/2 + 1;
    number(j);
    for (int i = 0; i < n; ++i)
        v[i] = h[i][j];
    shape(v,n,1);
    dense(h,n,v,out);
    for (int i = 0; i < n; ++i)
        check(out[i] == (j == i ? n : 0), "dual spike");
    shape(out,n,n);
    end_record();
    if (n == 256) {
        int32_t signs[256], signed_column[256];
        make_signs(signs,n,42);
        for (int i = 0; i < n; ++i)
            signed_column[i] = v[i]*signs[i];
        transform(v,signs,n);
        dense(h,n,signed_column,out);
        check(!memcmp(v,out,sizeof v), "signed Walsh column");
        wide energy = dot(v,v,n), fourth = 0, peak = 0;
        for (int i = 0; i < n; ++i) {
            wide sq = mul(v[i],v[i]);
            fourth = add(fourth,mul(sq,sq));
            if (sq > peak)
                peak = sq;
        }
        check(mul(n,fourth) < mul(3,mul(energy,energy)), "signed Walsh kurtosis");
        token("WALSH");
        number(n);
        number(j);
        number(42);
        fraction(mul(n,peak),energy);
        fraction(mul(n,fourth),mul(energy,energy));
        end_record();
    }
}

static void base_records(int n)
{
    Matrix h;
    fill_matrix(h,n);
    gram(h,n);
    token("MATRIX");
    number(n);
    number(n*n);
    end_record();
    for (int i = 0; i < n; ++i) {
        char row[257];
        for (int j = 0; j < n; ++j)
            row[j] = h[i][j] == 1 ? '+' : '-';
        row[n] = 0;
        token("ROW");
        number(n);
        number(i);
        token(row);
        end_record();
        if ((n & (n-1)) == 0) {
            int32_t basis[256] = {0};
            basis[i] = 1;
            transform(basis, NULL, n);
            for (int j = 0; j < n; ++j)
                check(basis[j] == h[j][i], "butterfly columns");
        }
    }
    pair_record(h,n,0);
    pair_record(h,n,19);
    pair_record(h,n,2026);
    spike_record(h,n);
}

/* Evaluate the tensor on bounded probes by transforming each Sylvester
 * block, then applying the outer factor across blocks. */
static void tensor(Matrix a, int p, int k, const int32_t *v, int32_t *out)
{
    int32_t tmp[3584];
    memcpy(tmp, v, p*k*sizeof(*v));
    for (int i = 0; i < p; ++i)
        transform(tmp+i*k,NULL,k);
    for (int i = 0; i < p; ++i)
        for (int j = 0; j < k; ++j) {
            int sum = 0;
            for (int r = 0; r < p; ++r)
                sum += a[i][r] * tmp[r*k+j];
            out[i*k+j] = sum;
        }
}

static void tensor_record(int p, int k)
{
    int n = p*k;
    Matrix a, b;
    fill_matrix(a,p);
    fill_matrix(b,k);
    gram(a,p);
    gram(b,k);
    int32_t x[3584], y[3584], hx[3584], hy[3584], back[3584];
    pair(x,y,n);
    tensor(a,p,k,x,hx);
    tensor(a,p,k,y,hy);
    tensor(a,p,k,hx,back);
    for (int i = 0; i < n; ++i) {
        check(back[i] == n*x[i], "tensor inverse");
        /* Independently sum the explicit Kronecker entries. */
        int sx = 0, sy = 0;
        for (int j = 0; j < n; ++j) {
            int sign = a[i/k][j/k] * b[i%k][j%k];
            sx += sign * x[j];
            sy += sign * y[j];
        }
        check(hx[i] == sx && hy[i] == sy, "tensor action");
    }
    wide before = dot(x,y,n), after = dot(hx,hy,n);
    check(after == mul(n,before), "tensor bilinear identity");
    token("TENSOR");
    number(p);
    number(k);
    number(n*n);
    number(before);
    number(after);
    number(dot(hx,hx,n));
    end_record();
}

void structural_records(void)
{
    const int sizes[] = {2,4,8,16,32,64,128,256,12,20,28};
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i)
        base_records(sizes[i]);
    tensor_record(12,16);
    tensor_record(12,32);
    tensor_record(12,128);
    tensor_record(20,128);
    tensor_record(28,128);
}
