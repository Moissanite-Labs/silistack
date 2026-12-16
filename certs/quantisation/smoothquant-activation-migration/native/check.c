#include "engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static GaugeInput input;
static Channel values[D];
static Gauge expected_gauge, result_gauge;
static Errors expected_errors, result_errors;
static size_t optimum, strict, uniform, improved, worse;

static void require(int valid, const char *reason)
{
    if (!valid) {
        fprintf(stderr, "native failure: %s\n", reason);
        exit(EXIT_FAILURE);
    }
}

static unsigned draw(unsigned bound)
{
    static uint32_t state = UINT32_C(201);
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    return (state >> 8) % bound;
}

static int64_t signed_value(int64_t magnitude)
{
    return draw(2) ? magnitude : -magnitude;
}

/*
 * Plant positive peaks a = f*u^2, b = f*v^2, so s* = u/v. Only the
 * kernels form transformed row and column entries. Reference values use
 * the planted peaks and unscaled matrix product directly.
 *
 * |entry| <= 20*60^2, |factor| <= 60^2. Even the conservative bound
 * 13*(20*60^4)^2 fits int64_t. Each scaled entry fits int32_t.
 */
static void gauge_case(size_t i)
{
    static const int divisors[] = {1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60};
    for (size_t j = 0; j < D; ++j) {
        int64_t u = divisors[draw(12)], v = divisors[draw(12)];
        int64_t f = 1 + draw(20), a = f*u*u, b = f*v*v;
        int64_t p = u, q = v;
        if ((i+j) % 2) {
            p = divisors[draw(12)];
            q = divisors[draw(12)];
            if (p*v == q*u)
                p = p == 1 ? 2 : 1;
        }
        require(p > 0 && q > 0 && CLEAR % p == 0 && CLEAR % q == 0,
                "scale does not clear");
        input.left[j][i] = (CLEAR / p) * q;
        input.right[j][i] = (CLEAR / q) * p;

        Channel *c = &input.data[j];
        unsigned t = draw(2), k = draw(2);
        c->x[t][i] = signed_value(a);
        c->w[k][i] = signed_value(b);
        c->x[1-t][i] = signed_value(draw((unsigned)a));
        c->w[1-k][i] = signed_value(draw((unsigned)b));
        for (size_t e = 0; e < 4; ++e)
            expected_gauge.dot[e][i] += c->x[e/2][i] * c->w[e%2][i];

        int64_t x = CLEAR*a*q / p, w = CLEAR*b*p / q;
        int64_t worst = x > w ? x : w;
        expected_gauge.product[j][i] = a*b;
        expected_gauge.moved[j][i] = CLEAR*CLEAR*a*b;
        expected_gauge.worst[j][i] = worst;
        if (p*v == q*u) {
            require(x == w && worst == CLEAR*f*u*v, "unequal optimum");
            ++optimum;
        } else {
            require(worst > CLEAR*f*u*v, "minimax strictness");
            ++strict;
        }
    }
    for (size_t e = 0; e < 4; ++e)
        expected_gauge.migrated[e][i] = CLEAR*CLEAR*expected_gauge.dot[e][i];
}

/* Exact nearest integer with ties to even, using a remainder test. */
static int64_t encode(int64_t v, int64_t peak)
{
    int64_t n = llabs(v)*LEVELS, q = n/peak, twice = 2*(n % peak);
    q += twice > peak || (twice == peak && q % 2);
    require(q <= LEVELS, "range exceeded");
    return v < 0 ? -q : q;
}

/*
 * X and W units are 1/32 and 1/16. The outlier scale relative to ordinary
 * channels is 1,16,256. The oracle multiplies X/s by 256 to clear fractions,
 * scans both actual tensor peaks and restores the original product units.
 */
static void quant_case(size_t i)
{
    int canonical = i % 4 == 0;
    int64_t exact[4] = {0};
    for (size_t j = 0; j < D; ++j) {
        Channel *c = &values[j];
        int64_t a = j ? 16 : 4096;
        if (canonical) {
            c->x[0][i] = a;
            c->x[1][i] = -a;
            c->w[0][i] = -16;
            c->w[1][i] = 16;
        } else {
            unsigned r = draw(2), k = draw(2);
            c->x[r][i] = signed_value(a);
            c->x[1-r][i] = signed_value(1 + draw((unsigned)a));
            c->w[k][i] = signed_value(16);
            c->w[1-k][i] = signed_value(1 + draw(16));
        }
        for (size_t e = 0; e < 4; ++e)
            exact[e] += c->x[e/2][i] * c->w[e%2][i];
    }
    int64_t total[3] = {0};
    for (size_t h = 0; h < 3; ++h) {
        Quantized *z = &expected_errors.at[h];
        int64_t a = 0, b = 0, x[2][D], w[D][2];
        for (size_t j = 0; j < D; ++j) {
            int64_t s = j ? 1 : (h == 0 ? 1 : h == 1 ? 16 : 256);
            for (size_t r = 0; r < 2; ++r) {
                x[r][j] = 256 * values[j].x[r][i] / s;
                w[j][r] = values[j].w[r][i] * s;
                if (llabs(x[r][j]) > a)
                    a = llabs(x[r][j]);
                if (llabs(w[j][r]) > b)
                    b = llabs(w[j][r]);
            }
        }
        require(a*b == PEAK*256, "peak product");
        for (size_t j = 1; j < D; ++j) {
            for (size_t r = 0; r < 2; ++r) {
                z->lost_x[i] += 2*LEVELS*llabs(x[r][j]) < a;
                z->lost_w[i] += 2*LEVELS*llabs(w[j][r]) < b;
            }
        }
        if (h == 0)
            require(z->lost_x[i] == 2*(D-1) && !z->lost_w[i], "X collapse");
        if (h == 2)
            require(z->lost_w[i] == 2*(D-1) && !z->lost_x[i], "W collapse");
        if (h == 1 && canonical)
            require(!z->lost_x[i] && !z->lost_w[i], "recovery");
        for (size_t e = 0; e < 4; ++e) {
            for (size_t j = 0; j < D; ++j)
                z->dot[e][i] += encode(x[e/2][j], a) * encode(w[j][e%2], b);
            int64_t diff = z->dot[e][i] * (a*b/256) - exact[e]*LEVELS*LEVELS;
            /* Each normalized product has error <= 127 + 1/4 in code units.
             * Hence |diff| < 13*65536*128 and four squares fit int64_t. */
            require(llabs(diff) < D*PEAK*128, "error bound");
            z->squared[e][i] = diff*diff;
            total[h] += z->squared[e][i];
        }
    }
    int better = total[1] < total[0] && total[1] < total[2];
    require(!canonical || better, "balanced squared error");
    uniform += canonical;
    improved += better;
    worse += total[1] > total[0] && total[1] > total[2];
}

static int gauge_matches(void)
{
    return memcmp(&expected_gauge, &result_gauge, sizeof result_gauge) == 0;
}

static int quant_matches(void)
{
    return memcmp(&expected_errors, &result_errors, sizeof result_errors) == 0;
}

static void check_length(const Engine *engine, size_t n)
{
    /* The entire unused suffix is zero in the incrementally built oracle. */
    memset(&result_gauge, 0, sizeof result_gauge);
    memset(&result_errors, 0, sizeof result_errors);
    engine->gauge(&input, &result_gauge, n);
    engine->quant(values, &result_errors, n);
    require(gauge_matches(), "gauge bit mismatch");
    require(quant_matches(), "W8A8 bit mismatch");
}

static size_t inject(Row row, int (*matches)(void))
{
    static const size_t positions[] = {0, N/2, N-1};
    for (size_t i = 0; i < sizeof positions / sizeof *positions; ++i) {
        int64_t *x = &row[positions[i]];
        int64_t fault = INT64_C(1) << (i*21);
        *x ^= fault;
        require(!matches(), "undetected output corruption");
        *x ^= fault;
    }
    return sizeof positions / sizeof *positions;
}

static size_t mutations(const Engine *engine)
{
    check_length(engine, N);
    size_t count = 0;
    for (size_t j = 0; j < D; ++j) {
        count += inject(result_gauge.product[j], gauge_matches);
        count += inject(result_gauge.moved[j], gauge_matches);
        count += inject(result_gauge.worst[j], gauge_matches);
    }
    for (size_t e = 0; e < 4; ++e) {
        count += inject(result_gauge.dot[e], gauge_matches);
        count += inject(result_gauge.migrated[e], gauge_matches);
    }
    for (size_t h = 0; h < 3; ++h) {
        Quantized *z = &result_errors.at[h];
        count += inject(z->lost_x, quant_matches);
        count += inject(z->lost_w, quant_matches);
        for (size_t e = 0; e < 4; ++e) {
            count += inject(z->dot[e], quant_matches);
            count += inject(z->squared[e], quant_matches);
        }
    }
    /* Break one side of a scale pair, then push a recovered value into
     * the dead zone. Both perturbations must reach the actual kernels. */
    input.left[0][0] *= -1;
    engine->gauge(&input, &result_gauge, N);
    require(!gauge_matches(), "sign fault");
    input.left[0][0] *= -1;
    values[1].x[0][0] = 1;
    engine->quant(values, &result_errors, N);
    require(!quant_matches() && result_errors.at[1].lost_x[0] == 1, "erasure fault");
    values[1].x[0][0] = 16;
    check_length(engine, N);
    return count + 2;
}

static void benchmark(const Engine *all, size_t count, int quant)
{
    enum { TRIALS = 7, REPEATS = 128 };
    double samples[3][TRIALS];
    for (size_t r = 0; r < TRIALS; ++r) {
        for (size_t t = 0; t < count; ++t) {
            size_t k = (r+t) % count;
            clock_t start = clock();
            if (quant) {
                for (unsigned j = 0; j < REPEATS; ++j)
                    all[k].quant(values, &result_errors, N);
            } else {
                for (unsigned j = 0; j < REPEATS; ++j)
                    all[k].gauge(&input, &result_gauge, N);
            }
            clock_t end = clock();
            require(start != (clock_t)-1 && end > start, "timer");
            require(quant ? quant_matches() : gauge_matches(), "timed kernel");
            double ns = 1e9 * (end-start) / CLOCKS_PER_SEC / REPEATS / N;
            size_t pos = r;
            while (pos && samples[k][pos-1] > ns) {
                samples[k][pos] = samples[k][pos-1];
                --pos;
            }
            samples[k][pos] = ns;
        }
    }
    for (size_t k = 0; k < count; ++k) {
        double ns = samples[k][TRIALS/2];
        printf("bench %s %s %.2f ns/matrix %.2fx\n", quant ? "w8a8" : "gauge",
               all[k].name, ns, samples[0][TRIALS/2] / ns);
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench"))) {
        fputs("usage: verifier [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    Engine all[3];
    size_t count = engines(all), lengths = 0;
    for (size_t n = 0; n <= N; ++n) {
        if (n) {
            gauge_case(n-1);
            quant_case(n-1);
        }
        if (n <= 9 || n >= N-7) {
            for (size_t k = 0; k < count; ++k)
                check_length(&all[k], n);
            ++lengths;
        }
    }
    printf("native gauge matrices=%d entries=%d balanced=%zu strict=%zu\n",
           N, 4*N, optimum, strict);
    require(worse > 0, "missing signed counterexample");
    printf("native w8a8 matrices=%d uniform=%zu improved=%zu worse=%zu squared_errors=%d\n",
           N, uniform, improved, worse, 3*4*N);
    for (size_t k = 0; k < count; ++k) {
        size_t killed = mutations(&all[k]);
        printf("native %s lengths=%zu differing_bits=0 mutations_rejected=%zu\n",
               all[k].name, lengths, killed);
    }
    const Engine *selected = &all[count-1];
    check_length(selected, N);
    printf("native dispatch=%s PASS\n", selected->name);
    if (argc == 2) {
        benchmark(all, count, 0);
        benchmark(all, count, 1);
    }
    return EXIT_SUCCESS;
}
