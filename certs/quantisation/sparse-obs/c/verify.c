/* Standalone exact verifier. Input order and dimensions are part of the format.
 * A SHA-256 digest is emitted only after the last constraint and EOF pass. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sha256.h"
#include "spmv.h"

static unsigned line_number;

static void require(bool ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "record %u: %s\n", line_number, why);
        exit(EXIT_FAILURE);
    }
}

#include "exact.h"

static const unsigned char *cursor, *end;
static bool scalar_only;

/* The cursor starts immediately after the tag, then after each number. */
static Int decimal(void) {
    const unsigned char *start = cursor;
    Int x = 0;
    while (cursor < end && *cursor >= '0' && *cursor <= '9') {
        /* x <= INT64_MAX before processing a digit, so this fits in Int. */
        x = x * 10 + (*cursor++ - '0');
        require(x <= INT64_MAX, "component outside 63-bit magnitude");
    }
    require(start != cursor, "missing digits");
    require(cursor - start == 1 || *start != '0', "leading zero");
    return x;
}

static Q read_q(void) {
    require(cursor < end && *cursor == ' ', "missing field or separator");
    ++cursor;
    bool negative = cursor < end && *cursor == '-';
    if (negative) ++cursor;
    Int n = decimal(), d = 1;
    require(!negative || n != 0, "negative zero");
    if (cursor < end && *cursor == '/') {
        ++cursor;
        d = decimal();
        require(d > 1 && gcd(n, d) == 1, "noncanonical rational");
    }
    return (Q){negative ? -n : n, d};
}

static int64_t integer(int64_t lo, int64_t hi) {
    Q x = read_q();
    require(x.d == 1 && lo <= x.n && x.n <= hi, "integer out of range");
    return (int64_t)x.n;
}

static Mat read_matrix(int rows, int cols) {
    Mat a = zeros(rows, cols);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            a.e[i][j] = read_q();
    return a;
}

static void check_pivots(Mat h) {
    Mat d;
    ldl(h, &d);
    for (int i = 0; i < h.rows; ++i)
        require(eq(read_q(), d.e[i][i]), "LDL pivot mismatch");
}

static int all(int n) { return (1 << n) - 1; }

static int count(int mask) {
    int n = 0;
    for (; mask; mask &= mask - 1) ++n;
    return n;
}

/* Row and column bit sets preserve their ambient order. */
static Mat select_block(Mat a, int rows, int cols) {
    require(!(rows & ~all(a.rows)) && !(cols & ~all(a.cols)), "invalid submatrix");
    Mat b = zeros(count(rows), count(cols));
    int r = 0;
    for (int i = 0; i < a.rows; ++i) {
        if (!(rows & (1 << i))) continue;
        int c = 0;
        for (int j = 0; j < a.cols; ++j)
            if (cols & (1 << j)) b.e[r][c++] = a.e[i][j];
        ++r;
    }
    return b;
}

typedef struct { Mat delta, schur; Q cost; } Solution;

/* For OBS records test the supplied update directly against the constraints.
 * For exhaustive enumeration derive an update by the inverse formula, then
 * subject it to the same primal, stationarity and energy checks. */
static Solution joint(Mat h, Mat g, Mat w, int m, const Mat *claimed) {
    int universe = all(h.rows), k = universe ^ m;
    Mat wm = select_block(w, m, 1);
    Mat km = select_block(h, k, m);
    Mat restricted = product(inverse(select_block(h, k, k)), km);
    Mat schur = difference(select_block(h, m, m), product(transpose(km), restricted));
    Mat dual = inverse(select_block(g, m, m));
    require(equal(schur, dual), "Schur identity");

    Mat from_g = scale(neg(one), product(select_block(g, universe, m), product(dual, wm)));
    Mat delta = claimed ? *claimed : from_g;
    require(equal(select_block(delta, m, 1), scale(neg(one), wm)), "pruned coordinate residual");
    Mat gradient = product(h, delta);
    require(equal(select_block(gradient, k, 1), zeros(count(k), 1)), "KKT gradient");
    require(equal(select_block(delta, k, 1), product(restricted, wm)), "restricted OBS");
    require(equal(delta, from_g), "inverse OBS");

    Q cost = loss(h, delta);
    require(eq(cost, loss(schur, wm)) && eq(cost, loss(dual, wm)), "OBS loss identity");
    return (Solution){delta, schur, cost};
}

static Q saliency(Mat w, Mat g, int i) {
    Q v = w.e[i][0];
    return mul(half, divide(mul(v, v), g.e[i][i]));
}

/* Select by increasing score, then by original coordinate index. */
static int choose(Mat w, const Mat *g, int candidates) {
    int best = -1;
    Q low = zero;
    for (int i = 0; i < w.rows; ++i) {
        if (!(candidates & (1 << i))) continue;
        Q v = w.e[i][0];
        Q score = g ? saliency(w, *g, i) : (v.n < 0 ? neg(v) : v);
        if (best < 0 || sub(score, low).n < 0) {
            low = score;
            best = i;
        }
    }
    require(best >= 0, "no eligible coordinates");
    return best;
}

static void obs(bool magnitude) {
    int n = (int)integer(1, DIM);
    int mask = (int)integer(0, all(n));
    Mat h = read_matrix(n, n);
    Mat w = read_matrix(n, 1);
    check_pivots(h);
    Mat delta = read_matrix(n, 1);
    Mat s = read_matrix(count(mask), count(mask));
    Q claimed = read_q();

    Mat g = inverse(h);
    Solution result = joint(h, g, w, mask, &delta);
    require(equal(s, result.schur), "serialized Schur complement");
    require(eq(claimed, result.cost), "serialized OBS loss");
    if (magnitude) {
        require(n == 4, "MAG dimension");
        int best = choose(w, &g, all(n));
        int small = choose(w, NULL, all(n));
        require(best != small && mask == (1 << best), "magnitude and OBS indices");
        require(eq(result.cost, saliency(w, g, best)), "minimum saliency");
        Q threshold = mul((Q){100, 1}, result.cost);
        Mat naive = zeros(n, 1);
        naive.e[small][0] = neg(w.e[small][0]);
        Q compensated = joint(h, g, w, 1 << small, NULL).cost;
        require(threshold.n > 0 && sub(compensated, threshold).n > 0 &&
                sub(loss(h, naive), threshold).n > 0, "magnitude separation");
    }
}

/* Keep eliminated rows and columns in their original slots, as zeros. */
typedef struct {
    Mat w, g;
    int active;
    Q spent;
} State;

static void eliminate(Mat h, State *state, int j) {
    int bit = 1 << j;
    require((state->active & bit) != 0, "repeated deletion");
    Mat g = state->g, w = state->w;
    Q pivot = g.e[j][j];
    require(pivot.n > 0, "nonpositive inverse pivot");
    state->spent = add(state->spent, saliency(w, g, j));
    Mat column = select_block(g, all(g.rows), bit);
    Mat normalized = scale(divide(one, pivot), column);
    state->w = difference(w, scale(w.e[j][0], normalized));
    state->g = difference(g, product(normalized, transpose(column)));
    state->active ^= bit;

    int active = state->active, removed = all(h.rows) ^ active;
    require(equal(select_block(state->w, removed, 1), zeros(count(removed), 1)), "sequential zeroing");
    require(equal(select_block(state->g, removed, all(h.rows)), zeros(count(removed), h.rows)) &&
            equal(state->g, transpose(state->g)), "eliminated inverse entries");
    Mat fresh = inverse(select_block(h, active, active));
    require(equal(select_block(state->g, active, active), fresh), "inverse downdate");
}

static void compare_sequence(State final, Solution joint_result, Mat original) {
    require(eq(final.spent, joint_result.cost), "sequential loss mismatch");
    require(equal(difference(final.w, original), joint_result.delta), "sequential update mismatch");
}

static void check_optimal_sequence(Mat h, Mat g, Mat w, int mask) {
    Solution result = joint(h, g, w, mask, NULL);
    for (int i = 0; i < h.rows; ++i) {
        if (mask & (1 << i)) continue;
        require(add(w.e[i][0], result.delta.e[i][0]).n != 0, "zero retained weight");
    }
    for (int reverse = 0; reverse < 2; ++reverse) {
        State sequential = {w, g, all(h.rows), zero};
        for (int i = 0; i < h.rows; ++i) {
            int j = reverse ? h.rows - 1 - i : i;
            if (mask & (1 << j)) eliminate(h, &sequential, j);
        }
        compare_sequence(sequential, result, w);
    }
}

static const int pairs[6] = {3, 5, 9, 6, 10, 12};  /* 01 02 03 12 13 23 */

static int minimum(const Q *costs, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (sub(costs[i], costs[best]).n < 0) best = i;
    return best;
}

static void pair_record(bool gap, bool ill) {
    Mat h = read_matrix(4, 4);
    Mat w = read_matrix(4, 1);
    check_pivots(h);
    Mat g = inverse(h);
    if (ill) {
        Mat d;
        ldl(h, &d);
        Q low = d.e[0][0], high = low;
        for (int i = 1; i < 4; ++i) {
            Q x = d.e[i][i];
            if (sub(x, low).n < 0) low = x;
            if (sub(x, high).n > 0) high = x;
        }
        Q ratio = divide(high, low);
        /* Strictly greater than 2^50, avoiding a large cross product. */
        require((ratio.n - 1) / ratio.d >= ((Int)1 << 50), "LDL pivot spread");
    }

    Q costs[6];
    for (int i = 0; i < 6; ++i) {
        Solution result = joint(h, g, w, pairs[i], NULL);
        require(eq(read_q(), result.cost), "pair loss");
        costs[i] = result.cost;
    }
    int best = minimum(costs, 6);
    require(integer(0, 15) == pairs[best], "best pair");

    check_optimal_sequence(h, g, w, pairs[best]);
    State greedy = {w, g, all(4), zero};
    for (int step = 0; step < 2; ++step) {
        int j = choose(greedy.w, &greedy.g, greedy.active);
        require(integer(0, 3) == j, "greedy index");
        eliminate(h, &greedy, j);
    }
    require(eq(read_q(), greedy.spent), "serialized greedy loss");
    compare_sequence(greedy, joint(h, g, w, all(4) ^ greedy.active, NULL), w);
    if (gap) {
        int mag = 1 << choose(w, NULL, all(4));
        mag |= 1 << choose(w, NULL, all(4) ^ mag);
        Q mag_loss = joint(h, g, w, mag, NULL).cost;
        require(sub(mag_loss, costs[best]).n > 0, "magnitude pair gap");
        require(sub(greedy.spent, costs[best]).n > 0, "greedy pair gap");
    }
}

static void block_record(void) {
    Mat h = read_matrix(8, 8);
    Mat w = read_matrix(8, 1);
    check_pivots(h);
    require(equal(select_block(h, 15, 240), zeros(4, 4)), "inter-block coupling");
    Mat g = inverse(h);

    Q local[2][6];
    int mask = 0;
    for (int side = 0; side < 2; ++side) {
        int bits = 15 << (4 * side);
        Mat sub_h = select_block(h, bits, bits);
        Mat sub_w = select_block(w, bits, 1);
        Mat sub_g = inverse(sub_h);
        for (int i = 0; i < 6; ++i)
            local[side][i] = joint(sub_h, sub_g, sub_w, pairs[i], NULL).cost;
        mask |= pairs[minimum(local[side], 6)] << (4 * side);
    }

    Q costs[36];
    int masks[36];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            int index = 6 * i + j;
            masks[index] = pairs[i] | (pairs[j] << 4);
            Q cost = joint(h, g, w, masks[index], NULL).cost;
            require(eq(cost, add(local[0][i], local[1][j])), "block separability");
            require(eq(read_q(), cost), "joint block loss");
            costs[index] = cost;
        }
    }
    int best = minimum(costs, 36);
    require(mask == masks[best], "independent block optimum");
    require(integer(0, 255) == mask && eq(read_q(), costs[best]), "global block optimum");

    check_optimal_sequence(h, g, w, mask);
}

static Mat damp(Mat h, Q ridge) {
    for (int i = 0; i < h.rows; ++i)
        h.e[i][i] = add(h.e[i][i], ridge);
    return h;
}

static void ridge_record(void) {
    Mat x = read_matrix(2, 4);
    Mat h = read_matrix(4, 4);
    Mat v = read_matrix(4, 1);
    require(equal(h, product(transpose(x), x)), "empirical covariance");
    require(!equal(v, zeros(4, 1)) && equal(product(h, v), zeros(4, 1)), "null vector");
    Q a = read_q();
    Q b = read_q();
    require(a.n > 0 && sub(b, a).n > 0, "ridge order");
    Mat ha = damp(h, a), hb = damp(h, b);
    check_pivots(ha);
    check_pivots(hb);
    Mat ga = read_matrix(4, 4);
    Mat gb = read_matrix(4, 4);
    require(equal(ga, inverse(ha)), "ridge inverse A");
    require(equal(gb, inverse(hb)), "ridge inverse B");

    Mat diff = difference(ga, gb), d;
    require(equal(diff, scale(sub(b, a), product(ga, gb))), "resolvent identity");
    ldl(diff, &d);
    Mat aa = product(ga, ga), bb = product(gb, gb);
    for (int i = 0; i < 4; ++i) {
        require(diff.e[i][i].n > 0, "inverse diagonal decrease");
        require(aa.e[i][i].n > 0 && bb.e[i][i].n > 0, "inverse diagonal derivative");
    }
}

static void pack_record(void) {
    enum { M = 4, K = 128 };
    size_t m = (size_t)integer(1, M);
    size_t k = (size_t)integer(4, K);
    require(k % 4 == 0, "incomplete group");
    size_t bytes = m * ((k + 7) / 8);
    int16_t w[M * K], decoded[M * K], vals[M * K / 2], encoded[M * K / 2], x[K];
    uint8_t meta[M * K / 8], codes[M * K / 8];
    int64_t y[M], dense[M], sparse[M];

    for (size_t i = 0; i < m * k; ++i) w[i] = (int16_t)integer(INT16_MIN, INT16_MAX);
    for (size_t i = 0; i < bytes; ++i) meta[i] = (uint8_t)integer(0, UINT8_MAX);
    for (size_t i = 0; i < m * k / 2; ++i) vals[i] = (int16_t)integer(INT16_MIN, INT16_MAX);
    for (size_t i = 0; i < k; ++i) x[i] = (int16_t)integer(INT16_MIN, INT16_MAX);
    for (size_t i = 0; i < m; ++i) y[i] = integer(-INT64_MAX, INT64_MAX);

    require(s24_unpack(m, k, meta, vals, decoded), "invalid packed indices, values or padding");
    require(memcmp(w, decoded, m * k * sizeof(*w)) == 0, "unpack mismatch");
    require(s24_pack(m, k, w, codes, encoded), "invalid 2:4 weights");
    require(memcmp(meta, codes, bytes) == 0, "metadata mismatch");
    require(memcmp(vals, encoded, m * k / 2 * sizeof(*vals)) == 0, "packed value mismatch");
    for (int mode = 0; mode < (scalar_only ? 1 : 2); ++mode) {
        require(s24_dense(m, k, decoded, x, dense, mode == 0), "dense kernel");
        require(s24_spmv(m, k, meta, vals, x, sparse, mode == 0), "sparse kernel");
        require(memcmp(dense, y, m * sizeof(*y)) == 0, "dense output");
        require(memcmp(sparse, y, m * sizeof(*y)) == 0, "sparse output");
    }
}

enum Kind { OBS, MAG, PAIR, GAP, ILL, BLOCK, RIDGE, PACK };
static const struct { enum Kind kind; const char *tag; int repetitions; } layout[] = {
    {OBS, "OBS", 12}, {MAG, "MAG", 1}, {PAIR, "PAIR", 12}, {GAP, "GAP", 1},
    {ILL, "ILL", 1}, {BLOCK, "BLOCK", 2}, {RIDGE, "RIDGE", 3}, {PACK, "PACK", 4}
};

static void record(enum Kind kind) {
    switch (kind) {
        case OBS: case MAG: obs(kind == MAG); break;
        case PAIR: case GAP: case ILL: pair_record(kind == GAP, kind == ILL); break;
        case BLOCK: block_record(); break;
        case RIDGE: ridge_record(); break;
        case PACK: pack_record(); break;
    }
}

int main(int argc, char **argv) {
    bool single = argc > 1 && strcmp(argv[1], "--one") == 0;
    int file_index = single ? 2 : 1;
    if (argc != file_index + 1 &&
        !(argc == file_index + 2 && strcmp(argv[file_index + 1], "--scalar") == 0)) {
        fputs("usage: verify [--one] FILE [--scalar]\n", stderr);
        return EXIT_FAILURE;
    }
    scalar_only = argc == file_index + 2;
    enum { RECORD_LIMIT = 8192, RECORDS = 36 };
    static unsigned char input[RECORDS * RECORD_LIMIT + 1];
    FILE *fp = fopen(argv[file_index], "rb");
    if (!fp) {
        perror(argv[file_index]);
        return EXIT_FAILURE;
    }
    size_t len = fread(input, 1, sizeof(input), fp);
    bool ok = !ferror(fp);
    require(fclose(fp) == 0 && ok, "input error");
    require(len < sizeof(input), "oversized corpus");

    const unsigned char *finish = input + len;
    cursor = input;
    for (size_t i = 0; i < sizeof(layout) / sizeof(layout[0]); ++i) {
        const char *tag = layout[i].tag;
        size_t size = strlen(tag);
        if (single && (len <= size || input[size] != ' ' || memcmp(input, tag, size)))
            continue;
        int repetitions = single ? 1 : layout[i].repetitions;
        for (int j = 0; j < repetitions; ++j) {
            ++line_number;
            end = memchr(cursor, '\n', (size_t)(finish - cursor));
            require(end != NULL && end - cursor < RECORD_LIMIT, "missing LF or oversized record");
            require((size_t)(end - cursor) >= size && !memcmp(cursor, tag, size), "unexpected tag");
            cursor += size;
            record(layout[i].kind);
            require(cursor == end, "trailing field or invalid character");
            ++cursor;
        }
    }
    require(line_number != 0, "unknown record type");
    require(cursor == finish, "trailing records");
    print_sha256(input, len);
    return EXIT_SUCCESS;
}
