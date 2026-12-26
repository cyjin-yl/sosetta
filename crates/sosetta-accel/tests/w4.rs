// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use sosetta_accel::{
    float::{narrow, widen},
    w4::*,
    Error,
};

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f32) * (1.0 / (u32::MAX as f32));
        (u * 2.0 - 1.0) * scale
    }
}

fn ref_w4_f32(
    m: usize,
    n: usize,
    k: usize,
    a_f16: &[u16],
    lda: usize,
    w: &[BlockQ4_0],
) -> Vec<f32> {
    let nb = k / QK4_0;
    let mut deq = vec![0.0f32; n * k];
    for j in 0..n {
        dequantize_q4_0(&w[j * nb..(j + 1) * nb], &mut deq[j * k..(j + 1) * k]).unwrap();
    }
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for p in 0..k {
                sum += widen(a_f16[i * lda + p]) as f64 * deq[j * k + p] as f64;
            }
            out[i * n + j] = sum as f32;
        }
    }
    out
}

#[test]
fn pack_repack_and_layout_invariants() {
    assert_eq!(sm8250_w4_panel_bytes(0), Some(0));
    assert_eq!(sm8250_w4_panel_bytes(31), None);
    assert_eq!(sm8250_w4_panel_bytes(32), Some(128)); // 72 rounded to 64
    assert_eq!(sm8250_w4_panel_bytes(256), Some(576)); // 8 * 72 = 576, exact multiple of 64
    assert_eq!(sm8250_w4_panel_bytes(2048), Some(4608)); // 64 * 72, 0 padding
    assert_eq!(sm8250_w4_panel_bytes(4096), Some(9216)); // 128 * 72, 0 padding
    assert_eq!(sm8250_w4_bytes(0, 256), Some(0));
    assert_eq!(sm8250_w4_bytes(4, 256), Some(576));
    assert_eq!(sm8250_w4_bytes(5, 256), Some(1152));

    let mut rng = Lcg(0x505e_77a0_1234_5678);
    for (n, k) in [(1, 32), (3, 64), (5, 96), (13, 256), (33, 512)] {
        let src: Vec<f32> = (0..n * k).map(|_| rng.next_f32(2.5)).collect();
        let mut q4 = vec![BlockQ4_0::default(); n * (k / QK4_0)];
        pack_f32_to_q4_0(&src, n, k, &mut q4).unwrap();

        let bytes = sm8250_w4_bytes(n, k).unwrap();
        let mut repacked = vec![0xAAu8; bytes];
        repack_q4_0_to_sm8250_w4(&q4, n, k, &mut repacked).unwrap();

        let mut direct = vec![0x55u8; bytes];
        pack_f32_to_w4a16(&src, n, k, &mut direct).unwrap();
        assert_eq!(repacked, direct, "direct pack != repack for ({n}, {k})");

        // Verify dequantization accuracy against original f32 weights.
        let mut deq = vec![0.0f32; n * k];
        dequantize_q4_0(&q4, &mut deq).unwrap();
        for b in 0..(n * (k / QK4_0)) {
            let base = b * QK4_0;
            let amax = src[base..base + QK4_0]
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()));
            // Max 4-bit quantization step is amax / 8, half-step = amax / 16 (+ f16 scale rounding).
            let bound = amax * 0.13 + 1e-3;
            for t in 0..QK4_0 {
                let err = (deq[base + t] - src[base + t]).abs();
                assert!(
                    err <= bound,
                    "deq err {err} > bound {bound} at block {b} elem {t}"
                );
            }
        }
    }
}

#[test]
fn w4_gemm_parity_and_accuracy_across_shapes() {
    let mut rng = Lcg(0xfeed_face_caf0_beef);
    let shapes = [
        (1, 1, 32),
        (1, 3, 64),
        (1, 5, 96),
        (1, 7, 128),
        (1, 31, 256),
        (1, 33, 256),
        (1, 65, 512),
        (2, 13, 128),
        (3, 19, 96),
        (4, 33, 256),
        (5, 17, 160),
        (8, 29, 128),
        (4, 7, 4096),
        (8, 9, 2048),
        // K > 4096 exercises multi-chunk stack-tiled Q8_0 activation quantization.
        (1, 9, 4128),
        (2, 7, 4128),
    ];

    for (m, n, k) in shapes {
        let lda = k + 5;
        let ldc = n + 3;
        let a_f16: Vec<u16> = (0..m * lda).map(|_| narrow(rng.next_f32(1.5))).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|_| rng.next_f32(1.2)).collect();
        let nb = k / QK4_0;
        let mut q4 = vec![BlockQ4_0::default(); n * nb];
        pack_f32_to_q4_0(&w_f32, n, k, &mut q4).unwrap();
        let mut w_sm = vec![0u8; sm8250_w4_bytes(n, k).unwrap()];
        repack_q4_0_to_sm8250_w4(&q4, n, k, &mut w_sm).unwrap();

        let reference = ref_w4_f32(m, n, k, &a_f16, lda, &q4);
        let sentinel = -9999.25f32;

        // Path 1: W4A16_FP16 (both Q4_0 and SM8250-W4, scalar & native)
        let mut c_p1_q4_sc = vec![sentinel; m * ldc];
        let mut c_p1_q4_na = vec![sentinel; m * ldc];
        let mut c_p1_sm_sc = vec![sentinel; m * ldc];
        let mut c_p1_sm_na = vec![sentinel; m * ldc];

        Projection { m, n, k, lda, ldc }
            .run(
                Activation::Half(&a_f16),
                Weights::Raw(&q4),
                &mut c_p1_q4_sc,
                Kernel::Scalar,
            )
            .unwrap();
        Projection { m, n, k, lda, ldc }
            .run(
                Activation::Half(&a_f16),
                Weights::Raw(&q4),
                &mut c_p1_q4_na,
                Kernel::Auto,
            )
            .unwrap();
        Projection { m, n, k, lda, ldc }
            .run(
                Activation::Half(&a_f16),
                Weights::Packed(&w_sm),
                &mut c_p1_sm_sc,
                Kernel::Scalar,
            )
            .unwrap();
        Projection { m, n, k, lda, ldc }
            .run(
                Activation::Half(&a_f16),
                Weights::Packed(&w_sm),
                &mut c_p1_sm_na,
                Kernel::Auto,
            )
            .unwrap();

        // Path 2: W4A8_SDOT (both Q4_0 and SM8250-W4, plus pre-quantized Q8_0)
        let mut c_p2_q4_sc = vec![sentinel; m * ldc];
        let mut c_p2_q4_na = vec![sentinel; m * ldc];
        let mut c_p2_sm_sc = vec![sentinel; m * ldc];
        let mut c_p2_sm_na = vec![sentinel; m * ldc];
        let mut c_p2_pre_na = vec![sentinel; m * ldc];

        Projection { m, n, k, lda, ldc }
            .run(
                Activation::Quantize(&a_f16),
                Weights::Raw(&q4),
                &mut c_p2_q4_sc,
                Kernel::Scalar,
            )
            .unwrap();
        Projection { m, n, k, lda, ldc }
            .run(
                Activation::Quantize(&a_f16),
                Weights::Raw(&q4),
                &mut c_p2_q4_na,
                Kernel::Auto,
            )
            .unwrap();
        Projection { m, n, k, lda, ldc }
            .run(
                Activation::Quantize(&a_f16),
                Weights::Packed(&w_sm),
                &mut c_p2_sm_sc,
                Kernel::Scalar,
            )
            .unwrap();
        Projection { m, n, k, lda, ldc }
            .run(
                Activation::Quantize(&a_f16),
                Weights::Packed(&w_sm),
                &mut c_p2_sm_na,
                Kernel::Auto,
            )
            .unwrap();

        let lda_b = nb + 2;
        let mut a_q8 = vec![BlockQ8_0::default(); m * lda_b];
        for i in 0..m {
            quantize_f16_to_q8_0(
                &a_f16[i * lda..i * lda + k],
                &mut a_q8[i * lda_b..i * lda_b + nb],
            )
            .unwrap();
        }
        Projection {
            m,
            n,
            k,
            lda: lda_b,
            ldc,
        }
        .run(
            Activation::Q8(&a_q8),
            Weights::Packed(&w_sm),
            &mut c_p2_pre_na,
            Kernel::Auto,
        )
        .unwrap();

        for (a, mode, expected) in [
            (Activation::Half(&a_f16), Kernel::Convert, &c_p1_sm_na),
            (Activation::Half(&a_f16), Kernel::Exponent, &c_p1_sm_na),
            (Activation::Quantize(&a_f16), Kernel::Subtract, &c_p2_sm_sc),
            (Activation::Quantize(&a_f16), Kernel::Fold, &c_p2_sm_sc),
        ] {
            for weights in [Weights::Raw(&q4), Weights::Packed(&w_sm)] {
                let mut result = vec![sentinel; m * ldc];
                Projection { m, n, k, lda, ldc }
                    .run(a, weights, &mut result, mode)
                    .unwrap();
                assert_eq!(result, *expected, "alternate kernel {m}x{n}x{k}");
            }
        }
        for i in 0..m {
            // Check stride padding columns were untouched.
            for pad in n..ldc {
                assert_eq!(c_p1_q4_na[i * ldc + pad], sentinel);
                assert_eq!(c_p1_sm_na[i * ldc + pad], sentinel);
                assert_eq!(c_p2_q4_na[i * ldc + pad], sentinel);
                assert_eq!(c_p2_sm_na[i * ldc + pad], sentinel);
                assert_eq!(c_p2_pre_na[i * ldc + pad], sentinel);
            }
            for j in 0..n {
                let idx = i * ldc + j;
                let r = reference[i * n + j];
                let scale_tol = r.abs().max(1.0);

                // Scalar Q4_0 and SM8250-W4 must be bit-identical.
                assert_eq!(c_p1_q4_sc[idx].to_bits(), c_p1_sm_sc[idx].to_bits());
                assert_eq!(c_p2_q4_sc[idx].to_bits(), c_p2_sm_sc[idx].to_bits());

                // Scalar Path 1 vs f64 reference: tight FP32 rounding bound.
                assert!(
                    (c_p1_q4_sc[idx] - r).abs() <= 1e-4 * scale_tol,
                    "p1 scalar drift at ({m},{n},{k}) [{i},{j}]: got {}, ref {r}",
                    c_p1_q4_sc[idx]
                );

                // Native Path 1 (FP16 block FMA + FP32 acc) vs f64 reference.
                assert_eq!(c_p1_q4_na[idx].to_bits(), c_p1_sm_na[idx].to_bits());
                assert!(
                    (c_p1_sm_na[idx] - r).abs() <= 0.02 * scale_tol + 0.05,
                    "p1 native drift at ({m},{n},{k}) [{i},{j}]: got {}, ref {r}",
                    c_p1_sm_na[idx]
                );

                // Native Path 2 (SDOT) must be bit-exact vs scalar Path 2!
                assert_eq!(
                    c_p2_q4_na[idx].to_bits(),
                    c_p2_q4_sc[idx].to_bits(),
                    "p2 q4_0 native != scalar at ({m},{n},{k}) [{i},{j}]"
                );
                assert_eq!(
                    c_p2_sm_na[idx].to_bits(),
                    c_p2_sm_sc[idx].to_bits(),
                    "p2 sm8250 native != scalar at ({m},{n},{k}) [{i},{j}]"
                );
                assert_eq!(
                    c_p2_pre_na[idx].to_bits(),
                    c_p2_sm_na[idx].to_bits(),
                    "p2 pre-q8 != on-the-fly at ({m},{n},{k}) [{i},{j}]"
                );

                // Path 2 Q8_0 activation quantization accuracy vs FP32 reference.
                let q8_tol = 0.03 * scale_tol + 0.02 * (k as f32).sqrt();
                assert!(
                    (c_p2_sm_na[idx] - r).abs() <= q8_tol,
                    "p2 accuracy drift at ({m},{n},{k}) [{i},{j}]: got {}, ref {r}, tol {q8_tol}",
                    c_p2_sm_na[idx]
                );
            }
        }
    }
}

#[test]
fn w4_edge_cases_and_error_handling() {
    // 1. Negative scales, zero scales, subnormal scales, saturating nibbles (-8 / +7).
    let k = 128;
    let n = 5;
    let nb = k / QK4_0;
    let mut w = vec![BlockQ4_0::default(); n * nb];
    // Row 0: all zero scales
    for b in 0..nb {
        w[b] = BlockQ4_0 {
            scale: 0x0000,
            qs: [0xFF; 16],
        };
    }
    // Row 1: negative scale, saturating -8 (0x00) and +7 (0xFF)
    for b in 0..nb {
        w[nb + b] = BlockQ4_0 {
            scale: narrow(-0.5),
            qs: if b % 2 == 0 { [0x00; 16] } else { [0xFF; 16] },
        };
    }
    // Row 2: positive & negative subnormal f16 scales (0x0001, 0x8001)
    for b in 0..nb {
        w[2 * nb + b] = BlockQ4_0 {
            scale: if b % 2 == 0 { 0x0001 } else { 0x8001 },
            qs: [0xF0; 16], // lo = -8, hi = +7
        };
    }
    // Row 3: negative zero scale (-0.0 = 0x8000)
    for b in 0..nb {
        w[3 * nb + b] = BlockQ4_0 {
            scale: 0x8000,
            qs: [0x12; 16],
        };
    }
    // Row 4: mixed nibbles with alternating scales
    for b in 0..nb {
        let mut qs = [0u8; 16];
        for (idx, q) in qs.iter_mut().enumerate() {
            *q = ((idx as u8) & 0x0F) | (((15 - idx) as u8) << 4);
        }
        w[4 * nb + b] = BlockQ4_0 {
            scale: narrow(if b % 2 == 0 { 0.25 } else { -0.125 }),
            qs,
        };
    }

    let mut w_sm = vec![0u8; sm8250_w4_bytes(n, k).unwrap()];
    repack_q4_0_to_sm8250_w4(&w, n, k, &mut w_sm).unwrap();

    // Activation row 0: all zeros; row 1: saturating pattern; row 2: subnormals
    let mut a = vec![0u16; 3 * k];
    for p in 0..k {
        a[k + p] = narrow(if p % 2 == 0 { 1.0 } else { -0.5 });
        a[2 * k + p] = if p % 2 == 0 { 0x0001 } else { 0x8002 };
    }

    let reference = ref_w4_f32(3, n, k, &a, k, &w);
    let mut c1 = vec![0.0f32; 3 * n];
    let mut c2 = vec![0.0f32; 3 * n];
    Projection {
        m: 3,
        n,
        k,
        lda: k,
        ldc: n,
    }
    .run(
        Activation::Half(&a),
        Weights::Packed(&w_sm),
        &mut c1,
        Kernel::Auto,
    )
    .unwrap();
    Projection {
        m: 3,
        n,
        k,
        lda: k,
        ldc: n,
    }
    .run(
        Activation::Quantize(&a),
        Weights::Packed(&w_sm),
        &mut c2,
        Kernel::Auto,
    )
    .unwrap();

    for idx in 0..3 * n {
        assert!(c1[idx].is_finite(), "non-finite p1 at {idx}");
        assert!(c2[idx].is_finite(), "non-finite p2 at {idx}");
        let r = reference[idx];
        assert!(
            (c1[idx] - r).abs() <= 1e-2 * r.abs().max(1.0),
            "edge p1 mismatch at {idx}: {} vs {r}",
            c1[idx]
        );
        assert!(
            (c2[idx] - r).abs() <= 5e-2 * r.abs().max(1.0) + 1e-4,
            "edge p2 mismatch at {idx}: {} vs {r}",
            c2[idx]
        );
    }
    // Zero-activation row must produce exact zeros.
    for j in 0..n {
        assert_eq!(c1[j], 0.0);
        assert_eq!(c2[j], 0.0);
    }

    // 2. Zero dimensions & error conditions must leave C untouched on failure.
    let mut c = [42.0f32; 4];
    Projection {
        m: 0,
        n: 4,
        k: 32,
        lda: 32,
        ldc: 4,
    }
    .run(
        Activation::Half(&[]),
        Weights::Packed(&[]),
        &mut c,
        Kernel::Auto,
    )
    .unwrap();
    assert_eq!(c, [42.0; 4]);
    Projection {
        m: 1,
        n: 4,
        k: 0,
        lda: 0,
        ldc: 4,
    }
    .run(
        Activation::Half(&[]),
        Weights::Packed(&[]),
        &mut c,
        Kernel::Auto,
    )
    .unwrap();
    assert_eq!(c, [0.0; 4]);

    c = [7.5; 4];
    assert_eq!(
        Projection {
            m: 1,
            n: 4,
            k: 30,
            lda: 30,
            ldc: 4
        }
        .run(
            Activation::Half(&a),
            Weights::Packed(&w_sm),
            &mut c,
            Kernel::Auto
        ),
        Err(Error::InvalidLayout)
    );
    assert_eq!(
        Projection {
            m: 1,
            n: 4,
            k: 32,
            lda: 32,
            ldc: 4
        }
        .run(
            Activation::Quantize(&a[..16]),
            Weights::Packed(&w_sm),
            &mut c,
            Kernel::Auto
        ),
        Err(Error::ShortBuffer)
    );
    assert_eq!(
        Projection {
            m: 1,
            n: 4,
            k: 32,
            lda: 32,
            ldc: 4
        }
        .run(
            Activation::Quantize(&a[..32]),
            Weights::Packed(&w_sm[..10]),
            &mut c,
            Kernel::Auto
        ),
        Err(Error::ShortBuffer)
    );
    assert_eq!(c, [7.5; 4]);
}

#[test]
fn full_range_and_bias() {
    let d = Projection {
        m: 4,
        n: 5,
        k: 32,
        lda: 32,
        ldc: 5,
    };
    let mut w = [BlockQ4_0 {
        scale: narrow(-1.),
        qs: [0; 16],
    }; 5];
    w[1].scale = 0;
    w[2].qs.fill(255);
    let mut c = [0.; 20];
    let x = [0x7bff; 128];
    d.run(Activation::Half(&x), Weights::Raw(&w), &mut c, Kernel::Auto)
        .unwrap();
    assert_eq!(c[..3], [65504. * 256., 0., -65504. * 224.]);
    let mut q = [BlockQ8_0::default(); 4];
    quantize_f16_to_q8_0(&x, &mut q).unwrap();
    assert_eq!(q[0].qs, [127; 32]);
    assert_eq!(q[0].sum_q, 4064);
    q[1].qs.fill(-128);
    q[1].sum_q = -4096;
    q[1].scale = 1.;
    for method in [Kernel::Subtract, Kernel::Fold, Kernel::Scalar] {
        Projection { lda: 1, ..d }
            .run(Activation::Q8(&q), Weights::Raw(&w), &mut c, method)
            .unwrap();
        assert_eq!(c[5..8], [-32768., 0., 28672.]);
    }
    let mut x = [0.; 32];
    x[0] = f32::MAX;
    x[1] = -f32::MAX;
    quantize_f32_to_q8_0(&x, &mut q).unwrap();
    assert_eq!(q[0].qs[..2], [127, -127]);
    assert_eq!(sm8250_w4_bytes(usize::MAX, 32), None);
}
