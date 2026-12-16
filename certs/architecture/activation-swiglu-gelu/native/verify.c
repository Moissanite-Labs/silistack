#define _POSIX_C_SOURCE 200809L
#include "gates.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* All storage is private to a single-threaded run. */
static struct inputs original, scaled;
static struct results oracle, scaled_oracle, actual, transformed;
static struct engine engines[3];
static size_t nengine, cases, comparisons, mutations;
static const char *const names[KIND_COUNT] = {"bilinear", "reglu", "hardswish"};
static int64_t lg[MAX_H], lu[MAX_H];
enum { DEN = 144 };

static void require(int ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "FAIL %s (case %zu, mutation %zu)\n", what, cases, mutations);
        exit(EXIT_FAILURE);
    }
}

/* Deterministic signed samples. The recurrence is modulo 2^32. */
static int64_t sample(uint32_t *state, uint32_t radius)
{
    *state = UINT32_C(1664525) * *state + UINT32_C(1013904223);
    return (int64_t)((*state >> 8) % (2 * radius + 1)) - radius;
}

static void generate(size_t b, size_t d, size_t h, size_t o, uint32_t seed)
{
    struct inputs *p = &original;
    p->b = b;
    p->d = d;
    p->h = h;
    p->o = o;
    for (size_t i = 0; i < b * d; ++i)
        p->x[i] = sample(&seed, 8);
    for (size_t i = 0; i < d * h; ++i) {
        p->wg[i] = sample(&seed, 128);
        p->wu[i] = sample(&seed, 128);
    }
    for (size_t i = 0; i < o * h; ++i)
        p->dt[i] = sample(&seed, 128);
}

/* Independent oracle, computing whole projection rows before the contraction.
   Use explicit polynomial branches, including both HardSwish breakpoints. */
static void reference(const struct inputs *p, enum kind k, struct results *r)
{
    for (size_t b = 0; b < p->b; ++b) {
        int64_t g[MAX_H] = {0}, u[MAX_H] = {0};
        for (size_t i = 0; i < p->d; ++i) {
            for (size_t j = 0; j < p->h; ++j) {
                g[j] += p->wg[i * p->h + j] * p->x[b * p->d + i];
                u[j] += p->wu[i * p->h + j] * p->x[b * p->d + i];
            }
        }
        int64_t *y = r->y + b * p->o;
        memset(y, 0, p->o * sizeof(*y));
        for (size_t j = 0; j < p->h; ++j) {
            int64_t v = g[j], z = v * u[j];
            if (k == REGLU && v <= 0)
                z = 0;
            if (k == HARDSWISH) {
                if (v <= -3)
                    z = 0;
                else if (v >= 3)
                    z *= 6;
                else
                    z = (v * v + 3 * v) * u[j];
            }
            r->z[b * p->h + j] = z;
            for (size_t t = 0; t < p->o; ++t)
                y[t] += p->dt[t * p->h + j] * z;
        }
    }
}

static void diagonals(enum kind k)
{
    for (size_t j = 0; j < original.h; ++j) {
        lg[j] = k == HARDSWISH ? 1 : 4 - (int64_t)(j % 4);
        lu[j] = 4 - (int64_t)((j / 4) % 4);
    }
}

static int rescale(enum kind k)
{
    const struct inputs *p = &original;
    struct inputs *q = &scaled;
    q->b = p->b;
    q->d = p->d;
    q->h = p->h;
    q->o = p->o;
    memcpy(q->x, p->x, p->b * p->d * sizeof(*p->x));
    for (size_t j = 0; j < p->h; ++j) {
        if (lg[j] < 1 || lg[j] > 4 || lu[j] < 1 || lu[j] > 4 ||
            (k == HARDSWISH && lg[j] != 1))
            return 0;
        for (size_t i = 0; i < p->d; ++i) {
            size_t pos = i * p->h + j;
            q->wg[pos] = p->wg[pos] * lg[j];
            q->wu[pos] = p->wu[pos] * lu[j];
        }
        for (size_t t = 0; t < p->o; ++t) {
            size_t pos = t * p->h + j;
            q->dt[pos] = (DEN * p->dt[pos]) / (lg[j] * lu[j]);
        }
    }
    return 1;
}

static int same(const struct results *r, const struct results *s)
{
    size_t bytes = sizeof(int64_t) * original.b;
    return memcmp(r->z, s->z, bytes * original.h) == 0 &&
           memcmp(r->y, s->y, bytes * original.o) == 0;
}

static int equivalent(const struct results *r, const struct results *s)
{
    for (size_t b = 0; b < original.b; ++b) {
        for (size_t j = 0; j < original.h; ++j) {
            size_t pos = b * original.h + j;
            if (s->z[pos] != r->z[pos] * lg[j] * lu[j])
                return 0;
        }
    }
    for (size_t i = 0; i < original.b * original.o; ++i)
        if (s->y[i] != DEN * r->y[i])
            return 0;
    return 1;
}

static void verify_case(enum kind k)
{
    ++cases;
    diagonals(k);
    require(rescale(k), "valid diagonal rejected");
    reference(&original, k, &oracle);
    reference(&scaled, k, &scaled_oracle);
    require(equivalent(&oracle, &scaled_oracle), "reference gauge");
    for (size_t e = 0; e < nengine; ++e) {
        /* Missing stores must never inherit a previous kernel's answers. */
        memset(&actual, 0x80, sizeof actual);
        memset(&transformed, 0x80, sizeof transformed);
        engines[e].run(&original, k, &actual);
        engines[e].run(&scaled, k, &transformed);
        require(same(&oracle, &actual), engines[e].name);
        require(same(&scaled_oracle, &transformed), engines[e].name);
        require(equivalent(&actual, &transformed), "kernel gauge");
        comparisons += 2 * original.b * (original.h + original.o);
    }
}

/* First row gives g = -4,...,4. Second row exercises wide down products. */
static void fixture(void)
{
    generate(4, 8, 13, 5, 89);
    struct inputs *p = &original;
    for (size_t i = 0; i < p->d; ++i) {
        p->x[i] = i == 0;
        p->x[p->d + i] = 8;
        p->wg[i * p->h + 10] = 128;
        p->wu[i * p->h + 10] = 128;
    }
    for (size_t j = 0; j < p->h; ++j) {
        if (j <= 8)
            p->wg[j] = (int64_t)j - 4;
        p->dt[j] = j == 10 ? 128 : 0;
    }
    p->wu[5] = 5;
    p->dt[5] = 3;
}

static void matrix(const char *name, const int64_t *a, size_t rows, size_t cols, int transpose)
{
    printf(",\"%s\":[", name);
    for (size_t i = 0; i < rows; ++i) {
        printf("%s[", i ? "," : "");
        for (size_t j = 0; j < cols; ++j)
            printf("%s%" PRId64, j ? "," : "", a[transpose ? j * rows + i : i * cols + j]);
        putchar(']');
    }
    putchar(']');
}

static void emit_fixture(void)
{
    fixture();
    const struct inputs *p = &original;
    for (enum kind k = BILINEAR; k < KIND_COUNT; ++k) {
        engines[nengine - 1].run(p, k, &actual);
        printf("{\"kind\":\"%s\",\"divisor\":%d", names[k], k == HARDSWISH ? 6 : 1);
        matrix("x", p->x, p->b, p->d, 0);
        matrix("wg", p->wg, p->d, p->h, 0);
        matrix("wu", p->wu, p->d, p->h, 0);
        matrix("wd", p->dt, p->h, p->o, 1);
        matrix("z", actual.z, p->b, p->h, 0);
        matrix("y", actual.y, p->b, p->o, 0);
        puts("}");
    }
}

static void killed(int rejected, const char *name)
{
    ++mutations;
    require(rejected, name);
}

/* Mutate individual lanes, then inject faults before the forward pass. */
static void mutate(enum kind k)
{
    fixture();
    verify_case(k);
    for (size_t e = 0; e < nengine; ++e) {
        engines[e].run(&original, k, &actual);
        engines[e].run(&scaled, k, &transformed);
        for (size_t i = 0; i < original.b * original.h; ++i) {
            transformed.z[i] ^= INT64_C(1) << 49;
            killed(!same(&scaled_oracle, &transformed) && !equivalent(&actual, &transformed),
                   "hidden lane corruption");
            transformed.z[i] ^= INT64_C(1) << 49;
        }
        for (size_t i = 0; i < original.b * original.o; ++i) {
            transformed.y[i] ^= 1;
            killed(!same(&scaled_oracle, &transformed) && !equivalent(&actual, &transformed),
                   "output lane corruption");
            transformed.y[i] ^= 1;
        }
        transformed.y[original.o] &= UINT32_MAX;
        killed(!same(&scaled_oracle, &transformed) && !equivalent(&actual, &transformed),
               "truncated down projection");
        engines[e].run(&original, k == REGLU ? BILINEAR : REGLU, &transformed);
        killed(!same(&oracle, &transformed), "wrong activation");
        int64_t *weights[] = {&scaled.wg[5], &scaled.wu[5], &scaled.dt[5]};
        for (size_t i = 0; i < sizeof(weights) / sizeof(*weights); ++i) {
            ++*weights[i];
            engines[e].run(&scaled, k, &transformed);
            killed(!same(&scaled_oracle, &transformed) && !equivalent(&actual, &transformed),
                   "transformed coefficient changed");
            --*weights[i];
        }
        scaled.dt[5] = DEN * original.dt[5];
        engines[e].run(&scaled, k, &transformed);
        killed(!same(&scaled_oracle, &transformed) && !equivalent(&actual, &transformed),
               "missing inverse diagonal");
        require(rescale(k), "reset diagonal");
        if (k == HARDSWISH) {
            /* Bypass validation and compensate a doubled gate at g=1. */
            for (size_t i = 0; i < original.d; ++i)
                scaled.wg[i * original.h + 5] *= 2;
            for (size_t t = 0; t < original.o; ++t)
                scaled.dt[t * original.h + 5] /= 2;
            engines[e].run(&scaled, k, &transformed);
            killed(transformed.y[0] != DEN * actual.y[0], "false HardSwish homogeneity");
            require(rescale(k), "reset HardSwish diagonal");
        }
    }
    lg[1] = 0;
    killed(!rescale(k), "zero gate scale");
    diagonals(k);
    lu[1] = -1;
    killed(!rescale(k), "negative up scale");
    diagonals(k);
    lu[1] = 5;
    killed(!rescale(k), "scale out of range");
    if (k == HARDSWISH) {
        diagonals(k);
        lg[5] = 2;
        killed(!rescale(k), "HardSwish gate scale");
    }
}

static void verify(void)
{
    const size_t widths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                             15, 16, 17, 31, 32, 45, 64, 127, 511};
    for (size_t i = 0; i < sizeof(widths) / sizeof(*widths); ++i) {
        generate(1 + i % 8, 1 + (7 * i) % MAX_D, widths[i], 1 + (5 * i) % MAX_O,
                 (uint32_t)i);
        for (enum kind k = BILINEAR; k < KIND_COUNT; ++k)
            verify_case(k);
    }

    /* Both positive and negative z exceed 32 bits, even before projection. */
    generate(MAX_B, MAX_D, MAX_H, MAX_O, 373);
    for (size_t i = 0; i < MAX_D; ++i) {
        original.x[i] = 8;
        original.wg[i * MAX_H] = 127;
        original.wg[i * MAX_H + 1] = 127;
        original.wu[i * MAX_H] = 125;
        original.wu[i * MAX_H + 1] = -125;
    }
    original.dt[0] = 123;
    original.dt[1] = -123;
    for (enum kind k = BILINEAR; k < KIND_COUNT; ++k) {
        verify_case(k);
        require(scaled_oracle.z[0] > UINT32_MAX &&
                scaled_oracle.z[1] < -(int64_t)UINT32_MAX, "wide products");
    }
    for (enum kind k = BILINEAR; k < KIND_COUNT; ++k)
        mutate(k);
    /* 10 invalid diagonals, plus 3 gates x 78 faults and one gate-scale
       counterexample per engine. Count comparisons independently of target ISA. */
    require(cases == 75 && comparisons == nengine * 246876, "case coverage");
    require(mutations == 10 + nengine * 235, "mutation coverage");
    printf("native paths=");
    for (size_t e = 0; e < nengine; ++e)
        printf("%s%s", e ? "," : "", engines[e].name);
    printf(" cases=%zu int64_comparisons=%zu differing_bits=0 mutations_rejected=%zu PASS\n",
           cases, comparisons, mutations);
}

static int64_t now_ns(void)
{
    struct timespec t;
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "clock");
    return t.tv_sec * INT64_C(1000000000) + t.tv_nsec;
}

static int compare_ns(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static void benchmark(void)
{
    enum { SAMPLES = 9, REPEAT = 16 };
    generate(32, 24, 504, 24, 528);
    printf("forward batch=%zu in=%zu hidden=%zu out=%zu samples=%d repeats=%d\n",
           original.b, original.d, original.h, original.o, SAMPLES, REPEAT);
    for (enum kind k = BILINEAR; k < KIND_COUNT; ++k) {
        verify_case(k);
        int64_t ns[3][SAMPLES];
        for (size_t s = 0; s < SAMPLES; ++s) {
            for (size_t t = 0; t < nengine; ++t) {
                size_t e = (s + t) % nengine;
                int64_t start = now_ns();
                for (size_t r = 0; r < REPEAT; ++r)
                    engines[e].run(&original, k, &actual);
                ns[e][s] = now_ns() - start;
                require(ns[e][s] > 0 && same(&actual, &oracle), "benchmark output or timer");
            }
        }
        printf("%-10s", names[k]);
        for (size_t e = 0; e < nengine; ++e) {
            qsort(ns[e], SAMPLES, sizeof(int64_t), compare_ns);
            double median = (double)ns[e][SAMPLES / 2];
            printf(" %s=%.2fus (%.2fx)", engines[e].name, median / (1000 * REPEAT),
                   ns[0][SAMPLES / 2] / median);
        }
        putchar('\n');
    }
}

int main(int argc, char **argv)
{
    nengine = discover(engines);
    if (argc == 1)
        verify();
    else if (argc == 2 && strcmp(argv[1], "--bench") == 0)
        benchmark();
    else if (argc == 2 && strcmp(argv[1], "--fixture") == 0)
        emit_fixture();
    else {
        fputs("usage: verifier [--bench | --fixture]\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
