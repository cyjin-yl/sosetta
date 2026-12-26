// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#ifndef SOSETTA_ACCEL_H
#define SOSETTA_ACCEL_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Row-major physical arrays, strides in elements. Transpose flags are 0/1.
 * Provide full aligned spans, including padding. C cannot overlap inputs.
 * Returns 0 on success, -1 for invalid arguments. When alpha or k is zero
 * A/B may be null. When beta is zero C need not be initialized. */
typedef struct sosetta_accel_shape {
    size_t m, n, k, lda, ldb, ldc;
    uint32_t ta, tb;
} sosetta_accel_shape;

typedef struct sosetta_accel_offload_ops {
    uint64_t min_macs;
    void *context;
    /* Synchronous. Return 0 if handled, otherwise leave C unchanged. */
    int32_t (*sgemm)(void *, sosetta_accel_shape, const float *, const float *, float *, float, float);
} sosetta_accel_offload_ops;

int32_t sosetta_accel_sgemm(sosetta_accel_shape, const float *, const float *, float *, float alpha, float beta, const sosetta_accel_offload_ops *);
int32_t sosetta_accel_hgemm(sosetta_accel_shape, const uint16_t *, const uint16_t *, uint16_t *, float alpha, float beta, uint32_t accumulate_f32);

/* Optional per-column bias[n]. With requant=1, clamp((sum+bias)*mul >> shift,min,max).
 * Pass NULL for zero points 0 and no epilogue. */
typedef struct sosetta_accel_quant {
    const int32_t *bias;
    int32_t za, zb, mul, min, max;
    uint32_t shift, requant;
} sosetta_accel_quant;
int32_t sosetta_accel_igemm_s8(sosetta_accel_shape, const int8_t *, const int8_t *, int32_t *, const sosetta_accel_quant *);
int32_t sosetta_accel_igemm_u8(sosetta_accel_shape, const uint8_t *, const uint8_t *, int32_t *, const sosetta_accel_quant *);

/* CBLAS integer ABI: 101 row, 102 column, 111 N, 112 T, 113 conjugate T.
 * Invalid arguments leave C unchanged. */
void sosetta_accel_cblas_sgemm(int32_t order, int32_t ta, int32_t tb, int32_t m, int32_t n, int32_t k, float alpha, const float *a, int32_t lda, const float *b, int32_t ldb, float beta, float *c, int32_t ldc);
/* Adapter for dense BNNS-style inference, computes A*B + column bias. */
int32_t sosetta_accel_bnns_matmul(sosetta_accel_shape, const float *, const float *, const float *bias, float *, const sosetta_accel_offload_ops *);
#ifdef __cplusplus
}
#endif
#endif
