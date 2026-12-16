#ifndef GATES_H
#define GATES_H

#include <stddef.h>
#include <stdint.h>

enum { MAX_B = 32, MAX_D = 32, MAX_H = 1024, MAX_O = 32 };
enum kind { BILINEAR, REGLU, HARDSWISH, KIND_COUNT };

/* Internal bounded test matrices. Store the transpose of Wd for unit-stride dots. */
struct inputs {
    size_t b, d, h, o;
    int64_t x[MAX_B * MAX_D];
    int64_t wg[MAX_D * MAX_H], wu[MAX_D * MAX_H], dt[MAX_O * MAX_H];
};

struct results {
    int64_t z[MAX_B * MAX_H], y[MAX_B * MAX_O];
};

struct engine {
    const char *name;
    void (*run)(const struct inputs *, enum kind, struct results *);
};

/* Always return scalar first and the widest available instruction set last. */
size_t discover(struct engine engines[3]);

#endif
