/*
 * Exact checker for a fixed top-1 instance. Each offset is measured in
 * signed 64-bit fields, independent of structure packing and byte order.
 * Probability units are 1/100. Scores, biases and objectives use 1/200.
 */
#include <stddef.h>
#include <stdint.h>

typedef __int128 cert_wide;

enum {
    CERT_T = 16, CERT_E = 8, CERT_C = (CERT_T + CERT_E - 1) / CERT_E,
    CHOICE = 0,
    LOADS = CHOICE + CERT_T,
    SUBSET = LOADS + CERT_E,
    DEGREES = SUBSET + CERT_T,
    ACCEPTED = DEGREES + CERT_E,
    DROPS = ACCEPTED + CERT_T,
    MASS = DROPS + 1,
    AUX_NUM = MASS + CERT_E,
    AUX_DEN = AUX_NUM + 1,
    BIAS = AUX_DEN + 1,
    ASSIGNMENT = BIAS + CERT_E,
    BALANCED = ASSIGNMENT + CERT_T,
    ALPHA = BALANCED + CERT_E,
    PRIMAL = ALPHA + CERT_T,
    DUAL = PRIMAL + 1,
    EXPERT_CHOICE = DUAL + 1,
    COVERAGE = EXPERT_CHOICE + CERT_E * CERT_C,
    STARVED = COVERAGE + CERT_T,
    CERT_FIELDS = STARVED + 1
};

struct cert_instance {
    int score[CERT_T][CERT_E];
    int mass[CERT_E];
};

static int cert_build(struct cert_instance *q)
{
    for (int t = 0; t < CERT_T; ++t) {
        int total = 0;
        for (int e = 0; e < CERT_E; ++e) {
            int p = 1;
            if (t < 10) {
                if (e == 0)
                    p = 21;
                if (e >= 4)
                    p = 19;
                if (t >= 2) {
                    int j = (t - 2) / 2;
                    p += (e == 4 + j) - (e == 4 + (j + 1) % 4);
                }
            } else if (e >= 4) {
                p = 18;
            } else if (e == 1 + (t - 10) / 2) {
                p = 25;
            }
            total += p;
            q->mass[e] += p;
            q->score[t][e] = 200 * (CERT_T - t) + 2 * p;
        }
        if (total != 100)
            return 0;
    }
    return 1;
}

/* Prefix admission gives a feasible flow. U bounds every such flow from
 * above by T - |U| + sum_e min(C, deg_U(e)) in the fixed-choice graph. */
static int cert_hall(const struct cert_instance *q, const int64_t *f)
{
    int load[CERT_E] = {0}, degree[CERT_E] = {0};
    cert_wide excess = 0, drops = 0, deficit = 0;
    for (int t = 0; t < CERT_T; ++t) {
        int best = 0;
        for (int e = 1; e < CERT_E; ++e)
            if (q->score[t][e] > q->score[t][best])
                best = e;
        if (f[CHOICE + t] != best)
            return 0;
        int accepted = ++load[best] <= CERT_C;
        if (f[ACCEPTED + t] != (accepted ? best : -1))
            return 0;
        drops += !accepted;
        if (f[SUBSET + t] == 1) {
            ++degree[best];
            ++deficit;
        } else if (f[SUBSET + t] != 0) {
            return 0;
        }
    }
    for (int e = 0; e < CERT_E; ++e) {
        if (f[LOADS + e] != load[e] || f[DEGREES + e] != degree[e])
            return 0;
        if (load[e] > CERT_C)
            excess += load[e] - CERT_C;
        deficit -= degree[e] < CERT_C ? degree[e] : CERT_C;
    }
    return deficit == drops && excess == drops && drops == f[DROPS]
        && 2 * drops >= CERT_T;
}

static int cert_auxiliary(const struct cert_instance *q, const int64_t *f)
{
    cert_wide dot = 0, centered = 0;
    for (int e = 0; e < CERT_E; ++e) {
        if (q->mass[e] != f[MASS + e])
            return 0;
        cert_wide load = f[LOADS + e], mass = q->mass[e];
        dot += load * mass;
        centered += (CERT_E * load - CERT_T) * (CERT_E * mass - 100 * CERT_T);
    }
    cert_wide num = CERT_E * dot, den = 100 * CERT_T * CERT_T;
    if (centered >= 0 || num >= den || f[AUX_NUM] <= 0 || f[AUX_DEN] <= 0
        || num * f[AUX_DEN] != den * f[AUX_NUM])
        return 0;
    int64_t a = f[AUX_NUM], b = f[AUX_DEN];
    while (b != 0) {
        int64_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return a == 1;
}

/* At k = 1, alpha_t >= S_te + b_e and b_e <= 0 give an upper bound
 * sum_t alpha_t - C sum_e b_e. The chosen edges must attain it strictly
 * in the sense of having no competing maximizers. */
static int cert_equilibrium(const struct cert_instance *q, const int64_t *f)
{
    int load[CERT_E] = {0};
    cert_wide primal = 0, dual = 0;
    for (int t = 0; t < CERT_T; ++t) {
        int64_t pick = f[ASSIGNMENT + t];
        if (pick < 0 || pick >= CERT_E)
            return 0;
        cert_wide alpha = f[ALPHA + t];
        for (int e = 0; e < CERT_E; ++e) {
            cert_wide shifted = (cert_wide)q->score[t][e] + f[BIAS + e];
            if (e == pick ? shifted != alpha : shifted >= alpha)
                return 0;
        }
        ++load[pick];
        primal += q->score[t][pick];
        dual += alpha;
    }
    for (int e = 0; e < CERT_E; ++e) {
        cert_wide b = f[BIAS + e];
        if (b > 0 || load[e] > CERT_C || f[BALANCED + e] != load[e]
            || b * (CERT_C - load[e]) != 0)
            return 0;
        dual -= CERT_C * b;
    }
    return f[PRIMAL] == primal && f[DUAL] == dual && primal == dual;
}

static int cert_expert_choice(const struct cert_instance *q, const int64_t *f)
{
    int coverage[CERT_T] = {0};
    for (int e = 0; e < CERT_E; ++e) {
        int used[CERT_T] = {0};
        for (int r = 0; r < CERT_C; ++r) {
            int best = -1;
            for (int t = 0; t < CERT_T; ++t) {
                if (!used[t] && (best < 0 || q->score[t][e] > q->score[best][e]))
                    best = t;
            }
            if (best < 0 || f[EXPERT_CHOICE + e * CERT_C + r] != best)
                return 0;
            used[best] = 1;
            ++coverage[best];
        }
    }
    int starved = 0, hubs = 0;
    for (int t = 0; t < CERT_T; ++t) {
        if (f[COVERAGE + t] != coverage[t])
            return 0;
        starved += coverage[t] == 0;
        hubs += coverage[t] > 1;
    }
    return starved > 0 && hubs > 0 && starved == f[STARVED];
}

int moe_verify(const int64_t *fields, size_t n)
{
    if (!fields || n != CERT_FIELDS)
        return 0;
    /* Bound every operand before doing arithmetic on untrusted data.
     * Even products of two inputs summed over all edges fit in 48 bits. */
    for (size_t i = 0; i < n; ++i)
        if (fields[i] < -1000000 || fields[i] > 1000000)
            return 0;
    struct cert_instance q = {0};
    return cert_build(&q)
        && cert_hall(&q, fields)
        && cert_auxiliary(&q, fields)
        && cert_equilibrium(&q, fields)
        && cert_expert_choice(&q, fields);
}
