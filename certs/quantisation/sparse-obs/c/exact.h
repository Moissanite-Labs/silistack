#ifndef EXACT_H
#define EXACT_H

/* All signed intermediates stay within [-(2^127 - 1), 2^127 - 1].
 * Excluding the most negative value makes abs and sign changes safe. */
typedef __int128 Int;
static const Int limit = (Int)(((unsigned __int128)1 << 127) - 1);

static Int checked_add(Int a, Int b) {
    Int result;
    require(!__builtin_add_overflow(a, b, &result) && result >= -limit, "addition overflow");
    return result;
}

static Int checked_mul(Int a, Int b) {
    Int result;
    require(!__builtin_mul_overflow(a, b, &result) && result >= -limit, "multiplication overflow");
    return result;
}

static Int gcd(Int a, Int b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b) {
        Int r = a % b;
        a = b;
        b = r;
    }
    return a;
}

/* Every stored rational has a positive denominator and is reduced. */
typedef struct { Int n, d; } Q;
static const Q zero = {0, 1}, one = {1, 1}, half = {1, 2};

static bool eq(Q a, Q b) { return a.n == b.n && a.d == b.d; }
static Q neg(Q a) { return (Q){-a.n, a.d}; }

static Q add(Q a, Q b) {
    Int g = gcd(a.d, b.d);
    Int n = checked_add(checked_mul(a.n, b.d / g), checked_mul(b.n, a.d / g));
    Int r = gcd(n, g);
    return (Q){n / r, checked_mul(a.d / g, b.d / r)};
}

static Q sub(Q a, Q b) { return add(a, neg(b)); }

static Q mul(Q a, Q b) {
    Int g = gcd(a.n, b.d), h = gcd(b.n, a.d);
    return (Q){checked_mul(a.n / g, b.n / h), checked_mul(a.d / h, b.d / g)};
}

static Q divide(Q a, Q b) {
    require(b.n != 0, "division by zero");
    return mul(a, b.n < 0 ? (Q){-b.d, -b.n} : (Q){b.d, b.n});
}

enum { DIM = 8 };
typedef struct {
    int rows, cols;
    Q e[DIM][DIM];
} Mat;

static Mat zeros(int rows, int cols) {
    require(rows >= 0 && cols >= 0 && rows <= DIM && cols <= DIM, "matrix dimensions");
    Mat a = {.rows = rows, .cols = cols};
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            a.e[i][j] = zero;
    return a;
}

static Mat identity(int n) {
    Mat a = zeros(n, n);
    for (int i = 0; i < n; ++i) a.e[i][i] = one;
    return a;
}

static Mat transpose(Mat a) {
    Mat t = zeros(a.cols, a.rows);
    for (int i = 0; i < a.rows; ++i)
        for (int j = 0; j < a.cols; ++j)
            t.e[j][i] = a.e[i][j];
    return t;
}

static bool equal(Mat a, Mat b) {
    if (a.rows != b.rows || a.cols != b.cols) return false;
    for (int i = 0; i < a.rows; ++i)
        for (int j = 0; j < a.cols; ++j)
            if (!eq(a.e[i][j], b.e[i][j])) return false;
    return true;
}

static Mat product(Mat a, Mat b) {
    require(a.cols == b.rows, "matrix product dimensions");
    Mat t = zeros(a.rows, b.cols);
    for (int i = 0; i < t.rows; ++i)
        for (int j = 0; j < t.cols; ++j)
            for (int k = 0; k < a.cols; ++k)
                t.e[i][j] = add(t.e[i][j], mul(a.e[i][k], b.e[k][j]));
    return t;
}

static Mat difference(Mat a, Mat b) {
    require(a.rows == b.rows && a.cols == b.cols, "matrix difference dimensions");
    for (int i = 0; i < a.rows; ++i)
        for (int j = 0; j < a.cols; ++j)
            a.e[i][j] = sub(a.e[i][j], b.e[i][j]);
    return a;
}

static Mat scale(Q s, Mat a) {
    for (int i = 0; i < a.rows; ++i)
        for (int j = 0; j < a.cols; ++j)
            a.e[i][j] = mul(s, a.e[i][j]);
    return a;
}

static Q loss(Mat h, Mat v) {
    return mul(half, product(transpose(v), product(h, v)).e[0][0]);
}

/* Independently reconstruct A = L D L^T and require all positive pivots.
 * Empty principal blocks are allowed. */
static Mat ldl(Mat a, Mat *diag) {
    require(equal(a, transpose(a)), "asymmetric matrix");
    Mat l = identity(a.rows);
    *diag = zeros(a.rows, a.rows);
    for (int j = 0; j < a.rows; ++j) {
        for (int i = j; i < a.rows; ++i) {
            Q x = a.e[i][j];
            for (int k = 0; k < j; ++k)
                x = sub(x, mul(mul(l.e[i][k], diag->e[k][k]), l.e[j][k]));
            if (i == j) {
                require(x.n > 0, "nonpositive LDL pivot");
                diag->e[j][j] = x;
            } else {
                l.e[i][j] = divide(x, diag->e[j][j]);
            }
        }
    }
    require(equal(product(product(l, *diag), transpose(l)), a), "LDL residual");
    return l;
}

/* Solve L Z = I, D Y = Z, L^T X = Y column by column. */
static Mat inverse(Mat a) {
    Mat d, l = ldl(a, &d);
    Mat x = identity(a.rows);
    for (int j = 0; j < a.rows; ++j) {
        for (int i = 0; i < a.rows; ++i)
            for (int k = 0; k < i; ++k)
                x.e[i][j] = sub(x.e[i][j], mul(l.e[i][k], x.e[k][j]));
        for (int i = a.rows - 1; i >= 0; --i) {
            x.e[i][j] = divide(x.e[i][j], d.e[i][i]);
            for (int k = i + 1; k < a.rows; ++k)
                x.e[i][j] = sub(x.e[i][j], mul(l.e[k][i], x.e[k][j]));
        }
    }
    require(equal(product(a, x), identity(a.rows)), "inverse residual");
    return x;
}
#endif
