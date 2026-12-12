#ifndef ATTENTION_ONLINE_H
#define ATTENTION_ONLINE_H
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
bool online_verify(char tag, const int64_t *fields, size_t count);
#endif
