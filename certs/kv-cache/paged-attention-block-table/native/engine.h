#ifndef ENGINE_H
#define ENGINE_H

#include <stdbool.h>
#include <stdint.h>

/* Fixed fixture bounds. At most 65536 * 512 table entries and
   65536 * 31 wasted slots, even on completely full batches. */
enum { MAX_ROWS = 65536, MAX_LENGTH = 2048, MAX_DIM = 128, MAX_COORD = 7 };

typedef struct {
    uint32_t rows, blocks, entries, block_size, free_count;
    uint32_t *length, *start, *page;   /* ragged rows, start[rows] == entries */
    uint32_t *refs, *is_free;
} Table;

typedef struct {
    uint32_t *counts, *waste;
    int64_t total;
} Audit;

typedef struct {
    uint32_t dim;
    int32_t *q, *k, *v;              /* query per row and KV per physical slot */
} Input;

typedef struct {
    int32_t *score;                  /* packed in logical token order */
    int64_t *numerator, *denominator;
} Output;

typedef struct {
    const char *name;
    bool (*audit)(const Table *, Audit *);
    int32_t (*token)(const int32_t *, const int32_t *, const int32_t *,
                     int64_t *, uint32_t);
} Engine;

/* The last entry is the preferred implementation on this machine. */
unsigned engines(Engine available[3]);

/* Precondition: audited table with the original fixture lengths, buffered
   inputs and outputs of matching sizes, |q|, |k|, |v| <= MAX_COORD. */
void attend(const Engine *, const Table *, const Input *, Output *);

#endif
