#ifndef CASES_H
#define CASES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { MAX_ROWS = 8, MAX_COLS = 128, CAP = MAX_ROWS * MAX_COLS, RECORDS = 32 };

struct input {
    size_t rows, cols, k;
    int64_t theta, num, den, target;
    int64_t logits[CAP], repeated[CAP], mass[CAP], beam[MAX_ROWS], token[CAP];
};

struct output {
    int64_t keep[CAP], masked[CAP], penalty[CAP], prefix[CAP], scores[CAP];
    size_t lengths[MAX_ROWS], indices[CAP];
};

bool reference(const struct input *x, struct output *y);
bool decode(const char *line, size_t id, struct input *x, struct output *y);

#endif
