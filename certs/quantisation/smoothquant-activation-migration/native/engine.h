#ifndef ENGINE_H
#define ENGINE_H

#include <stddef.h>
#include <stdint.h>

/* Each lane is an independent (2 x D) times (D x 2) projection. */
enum { N = 263, D = 13, CLEAR = 60, LEVELS = 127, PEAK = 4096 * 16 };
typedef int64_t Row[N];

typedef struct {
    Row x[2], w[2];
} Channel;

typedef struct {
    Channel data[D];
    Row left[D], right[D];  /* CLEAR/s, CLEAR*s */
} GaugeInput;

typedef struct {
    Row dot[4], migrated[4];
    Row product[D], moved[D], worst[D];
} Gauge;

typedef struct {
    Row lost_x, lost_w, dot[4], squared[4];
} Quantized;

typedef struct {
    Quantized at[3];        /* alpha = 0, 1/2, 1 */
} Errors;

typedef struct {
    const char *name;
    void (*gauge)(const GaugeInput *, Gauge *, size_t);
    void (*quant)(const Channel *, Errors *, size_t);
} Engine;

/* All supported implementations in preference order, fastest candidate last. */
size_t engines(Engine available[3]);

#endif
