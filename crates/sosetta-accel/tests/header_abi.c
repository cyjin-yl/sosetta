// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#include "sosetta_accel.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static int32_t dispatch(void *ctx, sosetta_accel_shape d, const float *a, const float *b, float *c, float alpha, float beta) {
    int *count = ctx;
    assert(d.m == 1 && d.n == 1 && d.k == 2 && alpha == 1 && beta == 0);
    if (++*count == 1) return 1;
    *c = a[0] * b[0] + a[1] * b[1];
    return 0;
}

_Static_assert(sizeof(sosetta_accel_block_q4_0) == 18, "Q4 stride");
_Static_assert(sizeof(sosetta_accel_block_q8_0) == 40, "Q8 stride");
static void smoke_w4(void) {
    const size_t m = 2;
    const size_t n = 5;
    const size_t k = 64;
    const size_t nb = k / 32;

    float w_f32[5 * 64];
    uint16_t a_f16[2 * 64];
    for (size_t j = 0; j < n; ++j) {
        for (size_t p = 0; p < k; ++p) {
            int v = (int)((j * 17 + p * 7) % 15) - 8;
            w_f32[j * k + p] = (float)v * 0.25f;
        }
    }
    /* Encode exact small integers/halves in IEEE binary16: +1.0 = 0x3c00, -0.5 = 0xb800, +0.5 = 0x3800 */
    for (size_t i = 0; i < m; ++i) {
        for (size_t p = 0; p < k; ++p) {
            uint16_t vals[4] = {0x3c00u, 0xb800u, 0x3800u, 0xbc00u};
            a_f16[i * k + p] = vals[(i + p) & 3u];
        }
    }

    sosetta_accel_block_q4_0 q4[5 * 2];
    assert(sosetta_accel_pack_f32_to_q4_0(w_f32, n, k, q4) == 0);

    size_t w_bytes = sosetta_accel_sm8250_w4_bytes(n, k);
    assert(w_bytes > 0 && w_bytes <= 1024);
    _Alignas(64) uint8_t w_sm[1024];
    _Alignas(64) uint8_t w_sm_direct[1024];
    assert(sosetta_accel_repack_q4_0_to_sm8250_w4(q4, n, k, w_sm, w_bytes) == 0);
    assert(sosetta_accel_pack_f32_to_w4a16(w_f32, n, k, w_sm_direct, w_bytes) == 0);
    assert(memcmp(w_sm, w_sm_direct, w_bytes) == 0);

    float c_p1_q4[2 * 5];
    float c_p1_sm[2 * 5];
    float c_p2_q4[2 * 5];
    float c_p2_sm[2 * 5];
    float c_p2_pre[2 * 5];

    assert(sosetta_accel_gemm_w4a16_q4_0(m, n, k, a_f16, k, q4, c_p1_q4, n) == 0);
    assert(sosetta_accel_gemm_w4a16_sm8250(m, n, k, a_f16, k, w_sm, w_bytes, c_p1_sm, n) == 0);
    assert(sosetta_accel_gemm_w4a8_sdot_q4_0(m, n, k, a_f16, k, q4, c_p2_q4, n) == 0);
    assert(sosetta_accel_gemm_w4a8_sdot_sm8250(m, n, k, a_f16, k, w_sm, w_bytes, c_p2_sm, n) == 0);

    sosetta_accel_block_q8_0 a_q8[2 * 2];
    for (size_t i = 0; i < m; ++i) {
        assert(sosetta_accel_quantize_f16_to_q8_0(a_f16 + i * k, k, a_q8 + i * nb) == 0);
    }
    assert(sosetta_accel_gemm_w4a8_sm8250_q8_0(m, n, k, a_q8, nb, w_sm, w_bytes, c_p2_pre, n) == 0);

    /* Compare against C scalar reference over the original exact weights. */
    const float a_vals[4] = {1.0f, -0.5f, 0.5f, -1.0f};
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            float ref = 0.0f;
            for (size_t p = 0; p < k; ++p) {
                ref += a_vals[(i + p) & 3u] * w_f32[j * k + p];
            }
            size_t idx = i * n + j;
            assert(fabsf(c_p1_q4[idx] - c_p1_sm[idx]) <= 1e-5f);
            assert(fabsf(c_p2_q4[idx] - c_p2_sm[idx]) <= 1e-5f);
            assert(fabsf(c_p2_sm[idx] - c_p2_pre[idx]) <= 1e-5f);
            assert(fabsf(c_p1_sm[idx] - ref) <= 1e-5f);
            assert(fabsf(c_p2_sm[idx] - ref) <= 0.51f);
        }
    }

    /* Validate error returns and zero-dimension NULL acceptance. */
    uint32_t caps = sosetta_accel_w4_caps();
    (void)caps;
    assert(sosetta_accel_sm8250_w4_bytes(n, 31) == 0);
    assert(sosetta_accel_gemm_w4a16_sm8250(0, n, k, NULL, k, NULL, 0, NULL, n) == 0);
    float zc[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    assert(sosetta_accel_gemm_w4a8_sdot_sm8250(1, n, 0, NULL, 0, NULL, 0, zc, n) == 0);
    for (size_t j = 0; j < n; ++j) assert(zc[j] == 0.0f);
    assert(sosetta_accel_gemm_w4a16_sm8250(m, n, 30, a_f16, 30, w_sm, w_bytes, c_p1_sm, n) == -1);
    assert(sosetta_accel_gemm_w4a16_sm8250(m, n, k, a_f16, k, w_sm, w_bytes - 1, c_p1_sm, n) == -1);
    assert(sosetta_accel_gemm_w4a8_sdot_q4_0(m, n, k, NULL, k, q4, c_p2_q4, n) == -1);
}

void smoke(void) {
    sosetta_accel_shape d = {1, 1, 2, 2, 1, 1, 0, 0};
    const float a[] = {1, 2}, b[] = {3, 4};
    float c[4];
    int count = 0;
    sosetta_accel_offload_ops ops = {3, &count, dispatch};
    assert(sosetta_accel_sgemm(d, a, b, c, 1, 0, &ops) == 0 && c[0] == 11 && count == 0);
    ops.min_macs = 2;
    assert(sosetta_accel_sgemm(d, a, b, c, 1, 0, &ops) == 0 && c[0] == 11 && count == 1);
    assert(sosetta_accel_bnns_matmul(d, a, b, b, c, &ops) == 0 && c[0] == 14 && count == 2);
    assert(sosetta_accel_sgemm(d, NULL, NULL, c, 0, 2, &ops) == 0 && c[0] == 28 && count == 2);
    assert(sosetta_accel_sgemm(d, NULL, b, c, 1, 0, NULL) == -1 && c[0] == 28);
    const uint16_t h[] = {0x3c00, 0x4000};
    uint16_t out;
    assert(sosetta_accel_hgemm(d, h, h, &out, 1, 0, 1) == 0 && out == 0x4500);
    int32_t v, bias = 9;
    const int8_t x[] = {-2, 3};
    const uint8_t y[] = {7, 8};
    sosetta_accel_quant q = {&bias, 1, 2, 3, -128, 127, 1, 1};
    assert(sosetta_accel_igemm_s8(d, x, x, &v, &q) == 0 && v == 34);
    assert(sosetta_accel_igemm_u8(d, y, y, &v, NULL) == 0 && v == 113);
    sosetta_accel_cblas_sgemm(102, 111, 111, 2, 2, 1, 1, a, 2, b, 1, 0, c, 2);
    assert(c[0] == 3 && c[1] == 6 && c[2] == 4 && c[3] == 8);
    sosetta_accel_cblas_sgemm(101, 112, 111, 1, 1, 2, 1, a, 1, b, 1, 0, c, 1);
    assert(c[0] == 11);
    smoke_w4();
}
