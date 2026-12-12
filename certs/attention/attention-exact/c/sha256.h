#ifndef ATTENTION_SHA256_H
#define ATTENTION_SHA256_H
#include <stddef.h>
#include <stdint.h>
typedef struct {
    uint32_t h[8];
    uint64_t bytes;
    uint8_t data[64];
} Sha256;
void sha_init(Sha256 *s);
void sha_update(Sha256 *s, const void *data, size_t n);
void sha_hex(Sha256 *s, char hex[65]);
#endif
