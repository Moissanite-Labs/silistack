#include "engine.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A bounded whitespace protocol keeps the native verifier independent of
   the certificate serialiser. Reject overflow and trailing fields. */
static const char separators[] = " \t\r\n";

static void invalid(void)
{
    fputs("invalid cross-check input or inconsistent native results\n", stderr);
    exit(EXIT_FAILURE);
}

static uint64_t number(uint64_t low, uint64_t high)
{
    const char *s = strtok(NULL, separators);
    if (!s || s[0] < '0' || s[0] > '9')
        invalid();
    char *end;
    errno = 0;
    uintmax_t v = strtoumax(s, &end, 10);
    if (errno || *end || v < low || v > high)
        invalid();
    return (uint64_t)v;
}

static int64_t embedding(void)
{
    const char *s = strtok(NULL, separators);
    if (!s)
        invalid();
    char *end;
    errno = 0;
    intmax_t v = strtoimax(s, &end, 10);
    if (errno || *end || end == s || v < -64 || v > 64)
        invalid();
    return (int64_t)v;
}

static void read_pair(bool wide)
{
    Pair p = {0};
    p.block = (size_t)number(1, 32);
    if (p.block != 1 && p.block != 4 && p.block != 8 && p.block != 16 && p.block != 32)
        invalid();
    p.nx = (size_t)number(0, PACKED);
    p.ny = (size_t)number(0, PACKED);
    uint64_t ids[PACKED*2];
    uint32_t narrow[PACKED*2];
    for (size_t i = 0; i < p.nx + p.ny; ++i) {
        ids[i] = number(0, wide ? UINT64_MAX : UINT32_MAX);
        narrow[i] = (uint32_t)ids[i];
    }
    Match m[MAX_ENGINES];
    for (int j = 0; j < count; ++j) {
        if (wide)
            engines[j]->match64(ids, ids + p.nx, &p, 1, &m[j]);
        else
            engines[j]->match32(narrow, narrow + p.nx, &p, 1, &m[j]);
        if (m[j].lcp != m[0].lcp || m[j].aligned != m[0].aligned)
            invalid();
    }
    printf("%zu %zu\n", m[count-1].lcp, m[count-1].aligned);
}

static void read_kv(void)
{
    Tokens in = {.n = (int)number(1, LENGTH)};
    for (int i = 0; i < in.n; ++i) {
        int64_t x = embedding();
        for (int lane = 0; lane < LANES; ++lane)
            in.x[i][lane] = x;
    }
    States states[MAX_ENGINES] = {0};
    for (int j = 0; j < count; ++j) {
        engines[j]->prefill(&in, &states[j]);
        if (memcmp(&states[j], &states[0], sizeof(States)))
            invalid();
    }
    const States *s = &states[count-1];
    for (int l = 0; l < LAYERS; ++l)
        for (int i = 0; i < in.n; ++i)
            printf("%" PRId64 " %" PRId64 " %" PRId64 "%c",
                   s->key[l][i][0], s->value[l][i][0], s->hidden[l][i][0],
                   l+1 == LAYERS && i+1 == in.n ? '\n' : ' ');
}

static void read_trace(void)
{
    Trace in = {0};
    in.capacity = (int)number(1, LENGTH);
    in.requests = (int)number(1, REQUESTS);
    for (int r = 0; r < in.requests; ++r) {
        int n = (int)number(1, (uint64_t)in.capacity);
        for (int lane = 0; lane < LANES; ++lane)
            in.length[r][lane] = n;
        for (int i = 0; i < n; ++i) {
            int64_t id = (int64_t)number(0, 255);
            for (int lane = 0; lane < LANES; ++lane)
                in.token[r][i][lane] = id;
        }
    }
    Ledger ledger[MAX_ENGINES] = {0};
    for (int j = 0; j < count; ++j) {
        engines[j]->replay(&in, &ledger[j]);
        if (memcmp(&ledger[j], &ledger[0], sizeof(Ledger)))
            invalid();
    }
    const Ledger *out = &ledger[count-1];
    for (int r = 0; r < in.requests; ++r)
        printf("%" PRId64 " %" PRId64 "%c",
               out->hits[r][0], out->live[r][0], r+1 == in.requests ? '\n' : ' ');
}

int cross(void)
{
    char line[32768];
    bool any = false;
    while (fgets(line, sizeof(line), stdin)) {
        if (!strchr(line, '\n'))
            invalid();
        const char *kind = strtok(line, separators);
        if (!kind)
            invalid();
        else if (!strcmp(kind, "32") || !strcmp(kind, "64"))
            read_pair(kind[0] == '6');
        else if (!strcmp(kind, "kv"))
            read_kv();
        else if (!strcmp(kind, "lru"))
            read_trace();
        else
            invalid();
        if (strtok(NULL, separators))
            invalid();
        any = true;
    }
    return any && !ferror(stdin) && !fflush(stdout) ? EXIT_SUCCESS : EXIT_FAILURE;
}
