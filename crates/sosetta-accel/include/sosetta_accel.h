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

/* SM8250 W4A16 & W4A8 fused register-dequantization kernels (QK4_0 = 32).
 * All matrix ops compute C[m, n] = A[m, k] * W[n, k]^T with k % 32 == 0.
 * C must not overlap inputs. C need not be initialized on entry.
 * Allocate ceil(n/4) panels using sm8250_w4_bytes. Align the byte buffer
 * to 64 bytes for best performance. Strides count elements, including
 * Q8 blocks for lda_blocks. Supply n*(k/32) raw blocks and m rows of
 * k activations (or k/32 Q8 blocks), with n output floats per row.
 * A zero m or n accesses nothing. Zero k writes zeros. Pack/quantize
 * outputs must be exclusive. For prequantized blocks sum_q = sum(qs).
 * Returns 0 on success, -1 on invalid arguments. */
#define SOSETTA_ACCEL_W4_CAP_FP16    (1u << 0)
#define SOSETTA_ACCEL_W4_CAP_DOTPROD (1u << 1)

/* GGUF Q4_0-compatible 18-byte block: low nibbles = 0..15, high = 16..31. */
typedef struct sosetta_accel_block_q4_0 {
    uint16_t scale;
    uint8_t qs[16];
} sosetta_accel_block_q4_0;

/* 32-element activation quantization block for W4A8_SDOT (40 bytes). */
typedef struct sosetta_accel_block_q8_0 {
    float scale;
    int32_t sum_q;
    int8_t qs[32];
} sosetta_accel_block_q8_0;

uint32_t sosetta_accel_w4_caps(void);
size_t sosetta_accel_sm8250_w4_bytes(size_t n, size_t k);

int32_t sosetta_accel_pack_f32_to_q4_0(const float *src, size_t n, size_t k, sosetta_accel_block_q4_0 *dst);
int32_t sosetta_accel_repack_q4_0_to_sm8250_w4(const sosetta_accel_block_q4_0 *src, size_t n, size_t k, uint8_t *dst, size_t dst_bytes);
int32_t sosetta_accel_pack_f32_to_w4a16(const float *src, size_t n, size_t k, uint8_t *dst, size_t dst_bytes);
int32_t sosetta_accel_quantize_f16_to_q8_0(const uint16_t *src, size_t len, sosetta_accel_block_q8_0 *dst);

/* Path 1 (W4A16_FP16): exact FP16 activations, fused nibble->FP16 + FP32 accumulation. */
int32_t sosetta_accel_gemm_w4a16_q4_0(size_t m, size_t n, size_t k, const uint16_t *a_f16, size_t lda, const sosetta_accel_block_q4_0 *w, float *c_f32, size_t ldc);
int32_t sosetta_accel_gemm_w4a16_sm8250(size_t m, size_t n, size_t k, const uint16_t *a_f16, size_t lda, const uint8_t *w_repacked, size_t w_bytes, float *c_f32, size_t ldc);

/* Path 2 (W4A8_SDOT): on-the-fly FP16->Q8_0 (or pre-quantized Q8_0) + NEON SDOT. */
int32_t sosetta_accel_gemm_w4a8_sdot_q4_0(size_t m, size_t n, size_t k, const uint16_t *a_f16, size_t lda, const sosetta_accel_block_q4_0 *w, float *c_f32, size_t ldc);
int32_t sosetta_accel_gemm_w4a8_sdot_sm8250(size_t m, size_t n, size_t k, const uint16_t *a_f16, size_t lda, const uint8_t *w_repacked, size_t w_bytes, float *c_f32, size_t ldc);
int32_t sosetta_accel_gemm_w4a8_sm8250_q8_0(size_t m, size_t n, size_t k, const sosetta_accel_block_q8_0 *a_q8, size_t lda_blocks, const uint8_t *w_repacked, size_t w_bytes, float *c_f32, size_t ldc);

#ifdef __cplusplus
}
#endif
#endif
