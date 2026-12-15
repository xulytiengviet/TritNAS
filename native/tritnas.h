#ifndef TRITNAS_H
#define TRITNAS_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* TNAS1 packed row-major weights: five trits/byte, least significant first.
 * Caller owns buffers. Return 0 on success, -1 invalid input.
 * Independent reference ABI: not TritCore/TCW1, VNN1, ggml or BitNet.
 */
uint32_t tnas_abi_version(void);
int tnas_matvec(const uint8_t *packed, size_t bytes, const float *scales,
               const float *x, float *y, size_t rows, size_t cols);
#ifdef __cplusplus
}
#endif
#endif
