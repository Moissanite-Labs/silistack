#ifndef SHA256_H
#define SHA256_H
#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint32_t state[8];
    uint64_t bytes;
    unsigned char block[64];
} sha256;

void sha_init(sha256 *s);
void sha_update(sha256 *s, const void *data, size_t len);
void sha_finish(sha256 *s, unsigned char digest[32]);
#endif
