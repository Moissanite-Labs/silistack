#ifndef ATTENTION_BOUNDS_H
#define ATTENTION_BOUNDS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool bounds_verify(const int64_t *fields, size_t count);

#endif
