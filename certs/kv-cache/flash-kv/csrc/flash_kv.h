#ifndef FLASH_KV_H
#define FLASH_KV_H

/*
 * Preconditions for these allocation-free kernels:
 *   n = 1..8192, d = 64 or 128, tile = 32 or 64, bits = 2 or 4.
 *   Inputs are finite binary32, matrices are contiguous and row-major,
 *   and buffers do not overlap. Use magnitudes that avoid overflow in
 *   unnormalized sums and products. Caller provides all output storage.
 *   vec = 0 forces scalar. Nonzero requests AVX-512F if available.
 */
int kv_avx512(void);

/* Read n scores and n*d values. Return d weighted averages. */
void kv_attention(int vec, int n, int d, int tile, const float *scores,
                  const float *values, float *out);

/* Unnormalized Sylvester transform of d entries in place. */
void kv_fwht(int vec, int d, float *x);

/* Pack n*d keys into n*d/32 scales and n*d*bits/8 bytes.
 * For q = 2^(bits-1)-1, offset signed levels -q..q by q.
 * Within each byte, the earliest channel occupies the low bits. */
void kv_pack(int vec, int n, int d, int bits, const float *keys,
             float *scales, unsigned char *codes);

/* Multiply the packed matrix by a length-d query, yielding n dot products. */
void kv_dot(int vec, int n, int d, int bits, const float *query,
            const float *scales, const unsigned char *codes, float *out);

#endif
