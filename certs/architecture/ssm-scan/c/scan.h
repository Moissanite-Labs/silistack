#ifndef SCAN_H
#define SCAN_H

#include "exact.h"

/* The serialized fixtures have two channels. Store columns so that
 * matrix products are two independent matrix-vector products. */
enum { SCAN_LIMIT = 64 };
typedef struct { Rat x, y; } ScanVec;
typedef struct { ScanVec left, right; } ScanMat;
typedef struct { ScanMat linear; ScanVec bias; } ScanMap;

static ScanVec scan_plus(ScanVec v, ScanVec w) {
    return (ScanVec){add(v.x, w.x), add(v.y, w.y)};
}

static ScanVec scan_times(Rat a, ScanVec v) {
    return (ScanVec){mul(a, v.x), mul(a, v.y)};
}

static Rat scan_dot(ScanVec v, ScanVec w) {
    return add(mul(v.x, w.x), mul(v.y, w.y));
}

static ScanVec scan_mv(ScanMat a, ScanVec v) {
    return scan_plus(scan_times(v.x, a.left), scan_times(v.y, a.right));
}

static ScanMat scan_mm(ScanMat a, ScanMat b) {
    return (ScanMat){scan_mv(a, b.left), scan_mv(a, b.right)};
}

static ScanMat scan_scalar(Rat a) {
    return (ScanMat){{a, ri(0)}, {ri(0), a}};
}

static ScanMap scan_unit(void) {
    return (ScanMap){scan_scalar(ri(1)), {ri(0), ri(0)}};
}

static ScanMap scan_compose(ScanMap later, ScanMap earlier) {
    ScanVec shift = scan_mv(later.linear, earlier.bias);
    return (ScanMap){scan_mm(later.linear, earlier.linear), scan_plus(shift, later.bias)};
}

static int scan_vec_eq(ScanVec a, ScanVec b) {
    return eq(a.x, b.x) && eq(a.y, b.y);
}

static int scan_mat_eq(ScanMat a, ScanMat b) {
    return scan_vec_eq(a.left, b.left) && scan_vec_eq(a.right, b.right);
}

static int scan_map_eq(ScanMap a, ScanMap b) {
    return scan_mat_eq(a.linear, b.linear) && scan_vec_eq(a.bias, b.bias);
}

/* In-place Blelloch exclusive scan. Fill the right padding with identities.
 * During descent a right child receives the left reduction AFTER the parent
 * carry because the input maps act on column vectors. */
static void scan_exclusive(ScanMap nodes[SCAN_LIMIT], int count) {
    require(count >= 1 && count <= SCAN_LIMIT, "invalid scan length");
    int size = 1;
    while (size < count) size *= 2;
    for (int i = count; i < size; ++i) nodes[i] = scan_unit();
    for (int step = 1; step < size; step *= 2) {
        for (int r = 2 * step - 1; r < size; r += 2 * step)
            nodes[r] = scan_compose(nodes[r], nodes[r - step]);
    }
    nodes[size - 1] = scan_unit();
    for (int step = size / 2; step; step /= 2) {
        for (int r = 2 * step - 1; r < size; r += 2 * step) {
            ScanMap left = nodes[r - step];
            nodes[r - step] = nodes[r];
            nodes[r] = scan_compose(left, nodes[r]);
        }
    }
}

static void scan_check_blocks(const ScanMap events[], const ScanMap prefixes[],
                              int length, int block, int mixed) {
    const int widths[] = {3, 4, 7, 8, 16};
    ScanMap local[SCAN_LIMIT], blocks[SCAN_LIMIT];
    int owner[SCAN_LIMIT];
    int k = 0, count = 0;
    while (k < 5 && widths[k] != block) ++k;
    require(k < 5, "unknown width");
    for (int start = 0; start < length; ) {
        int width = block;
        if (mixed) {
            if (count == 0) width = 1;
            else {
                width = widths[k];
                k = (k + 1) % 5;
            }
        }
        ScanMap summary = scan_unit();
        for (int j = start; j < start + width && j < length; ++j) {
            summary = scan_compose(events[j], summary);
            local[j] = summary;
            owner[j] = count;
        }
        blocks[count++] = summary;
        start += width;
    }
    scan_exclusive(blocks, count);
    for (int j = 0; j < length; ++j) {
        ScanMap actual = scan_compose(local[j], blocks[owner[j]]);
        require(scan_map_eq(actual, prefixes[j]), "chunk composition mismatch");
    }
}

static Rat affine(int length, int dense, int block, int seed) {
    require(length == 8 || length == 16 || length == 32 || length == 64, "affine length");
    require(dense == 0 || dense == 1, "affine kind");
    require(block == 3 || block == 4 || block == 7 || block == 8 || block == 16, "block");
    require(seed >= 0 && seed <= 10000, "affine seed");
    ScanMap events[SCAN_LIMIT], prefixes[SCAN_LIMIT];
    ScanMap unit = scan_unit();
    int noncommuting = 0;
    for (int t = 0; t < length; ++t) {
        int q = seed + t;
        ScanMat a;
        if (dense) {
            Rat p = rat(1, 2), m = neg(p);
            a = (ScanMat){{p, q % 3 == 2 ? p : m}, {q % 3 == 1 ? m : p, q % 3 ? m : p}};
        } else {
            const int num[] = {1, -2, 0, 1, 1, -1, 3};
            const int den[] = {2, 3, 1, 1, 3, 2, 2};
            a = scan_scalar(rat(num[q % 7], den[q % 7]));
        }
        ScanVec b = {rat(7 * q % 17 - 8, 3), rat((3 * q + 5) % 19 - 9, 5)};
        ScanMap e = {a, b};
        events[t] = prefixes[t] = e;
        require(scan_map_eq(scan_compose(e, unit), e) &&
                scan_map_eq(scan_compose(unit, e), e), "affine identity");
        if (t >= 2) {
            ScanMap mid = events[t - 1], first = events[t - 2];
            ScanMap lhs = scan_compose(scan_compose(e, mid), first);
            ScanMap rhs = scan_compose(e, scan_compose(mid, first));
            require(scan_map_eq(lhs, rhs), "affine associativity");
            if (dense && !scan_mat_eq(scan_mm(a, mid.linear), scan_mm(mid.linear, a)))
                noncommuting = 1;
        }
    }
    require(!dense || noncommuting, "dense fixture lost noncommutativity");
    scan_exclusive(prefixes, length);

    ScanVec initial = {rat(2, 3), rat(-1, 7)};
    ScanVec h = initial;
    Rat result = ri(0);
    for (int t = 0; t < length; ++t) {
        ScanMap e = events[t];
        h = scan_plus(scan_mv(e.linear, h), e.bias);
        ScanMap p = scan_compose(e, prefixes[t]);
        prefixes[t] = p;
        require(scan_vec_eq(scan_plus(scan_mv(p.linear, initial), p.bias), h),
                "tree recurrence mismatch");
        result = add(result, mul(ri(t + 1), add(h.x, mul(ri(2), h.y))));
    }
    scan_check_blocks(events, prefixes, length, block, 0);
    scan_check_blocks(events, prefixes, length, block, 1);
    return result;
}

typedef struct {
    Rat a, x;
    ScanVec b, c;
} ScanToken;

/* Replay every basis input after changing coordinates. Column j is a
 * unit impulse at time j, propagated by actual conjugated transitions. */
static void scan_basis(const ScanToken input[], int length, ScanMat s, int orthogonal,
                       const Rat reference[SCAN_LIMIT][SCAN_LIMIT]) {
    Rat det = sub(mul(s.left.x, s.right.y), mul(s.left.y, s.right.x));
    require(det.n != 0, "singular basis");
    Rat factor = divide(ri(1), det);
    ScanMat inv = {
        scan_times(factor, (ScanVec){s.right.y, neg(s.left.y)}),
        scan_times(factor, (ScanVec){neg(s.right.x), s.left.x})
    };
    ScanMat inv_t = {{inv.left.x, inv.right.x}, {inv.left.y, inv.right.y}};
    ScanMat eye = scan_scalar(ri(1));
    require(scan_mat_eq(scan_mm(s, inv), eye) && scan_mat_eq(scan_mm(inv, s), eye),
            "basis inverse");
    require(scan_mat_eq(s, inv_t) == orthogonal, "basis class");

    ScanMat a[SCAN_LIMIT];
    ScanVec b[SCAN_LIMIT], c[SCAN_LIMIT];
    for (int t = 0; t < length; ++t) {
        ScanMat transition = scan_scalar(input[t].a);
        a[t] = scan_mm(scan_mm(s, transition), inv);
        require(scan_mat_eq(a[t], transition), "basis conjugation");
        b[t] = scan_mv(s, input[t].b);
        c[t] = scan_mv(inv_t, input[t].c);
    }
    for (int j = 0; j < length; ++j) {
        ScanVec state = {ri(0), ri(0)};
        for (int i = 0; i < length; ++i) {
            if (i == j) state = b[j];
            if (i > j) state = scan_mv(a[i], state);
            require(eq(reference[i][j], scan_dot(c[i], state)), "basis map mismatch");
        }
    }
}

static void scan_ssd_blocks(const ScanToken input[], const Rat y[], int length, int chunk) {
    ScanMap summaries[SCAN_LIMIT];
    Rat intra[SCAN_LIMIT];
    for (int start = 0; start < length; start += chunk) {
        ScanMap total = scan_unit();
        for (int j = start; j < start + chunk; ++j) {
            ScanToken v = input[j];
            ScanMap e = {scan_scalar(v.a), scan_times(v.x, v.b)};
            total = scan_compose(e, total);
            /* Quadratic intra-block attention, one input column at a time. */
            Rat weight = v.x;
            for (int i = j; i < start + chunk; ++i) {
                if (i > j) weight = mul(weight, input[i].a);
                Rat term = mul(weight, scan_dot(input[i].c, v.b));
                intra[i] = j == start ? term : add(intra[i], term);
            }
        }
        summaries[start / chunk] = total;
    }
    scan_exclusive(summaries, length / chunk);
    for (int start = 0; start < length; start += chunk) {
        ScanVec boundary = summaries[start / chunk].bias;
        for (int t = start; t < start + chunk; ++t) {
            boundary = scan_times(input[t].a, boundary);
            Rat carry = scan_dot(input[t].c, boundary);
            require(eq(y[t], add(intra[t], carry)), "SSD boundary mismatch");
        }
    }
}

static Rat ssd(int length, int chunk, int seed) {
    require(length == 8 || length == 16 || length == 32 || length == 64, "SSD length");
    require(chunk > 0 && length % chunk == 0, "SSD chunk width");
    require(seed >= 0 && seed <= 10000, "SSD seed");
    ScanToken input[SCAN_LIMIT];
    Rat reference[SCAN_LIMIT][SCAN_LIMIT], y[SCAN_LIMIT];
    for (int t = 0; t < length; ++t) {
        int q = seed + t;
        Rat a = q % 3 == 0 ? rat(1, 2) : rat(3 - q % 3, 3);
        require(positive(a) && positive(sub(ri(1), a)), "SSD gate");
        input[t] = (ScanToken){
            a, rat((11 * q + 4) % 17 - 8, 7),
            {rat((7 * q + 1) % 13 - 6, 2), rat((5 * q + 2) % 11 - 5, 3)},
            {rat((3 * q + 2) % 7 - 3, 5), rat((q + 6) % 13 - 6, 2)}
        };
    }
    for (int j = 0; j < length; ++j) {
        Rat product = ri(1);
        for (int i = 0; i < length; ++i) {
            if (i > j) product = mul(product, input[i].a);
            reference[i][j] = i < j ? ri(0) : mul(product, scan_dot(input[i].c, input[j].b));
        }
    }
    if (seed == 17) {
        Rat diag = mul(reference[2][0], reference[3][1]);
        Rat off = mul(reference[2][1], reference[3][0]);
        require(eq(sub(diag, off), rat(17, 45)), "SSD rank witness");
    }
    ScanVec h = {ri(0), ri(0)};
    Rat result = ri(0);
    for (int i = 0; i < length; ++i) {
        ScanToken v = input[i];
        h = scan_plus(scan_times(v.a, h), scan_times(v.x, v.b));
        y[i] = scan_dot(v.c, h);
        Rat dot = ri(0);
        for (int j = 0; j < length; ++j)
            dot = add(dot, mul(reference[i][j], input[j].x));
        require(eq(y[i], dot), "SSD recurrence mismatch");
        result = add(result, mul(ri(i + 1), y[i]));
    }
    scan_ssd_blocks(input, y, length, chunk);
    ScanMat rotation = {{rat(3, 5), rat(4, 5)}, {rat(-4, 5), rat(3, 5)}};
    ScanMat general = {{ri(2), ri(-1)}, {ri(1), ri(1)}};
    scan_basis(input, length, rotation, 1, reference);
    scan_basis(input, length, general, 0, reference);
    return result;
}

#endif
