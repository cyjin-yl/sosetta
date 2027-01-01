// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#[path = "support/matrices.rs"]
mod matrices;
use sosetta_accel::{float::*, *};
#[test]
fn differentials() {
    matrices::verify()
}
#[test]
fn conversion_and_ties() {
    for h in 0..=65535u16 {
        let x = widen(h);
        if x.is_nan() {
            assert!(widen(narrow(x)).is_nan())
        } else {
            assert_eq!(narrow(x), h)
        }
    }
    assert_eq!(narrow(65520.), 0x7c00);
    assert_eq!(narrow(65504.), 0x7bff);
    assert_eq!(narrow(1. / 33554432.), 0);
    assert_eq!(narrow(3. / 33554432.), 2);
    assert_eq!(narrow(1. + 1. / 2048.), 0x3c00);
    let mut state = 157u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        f32::from_bits(state)
    };
    for _ in 0..100000 {
        let (a, b, c) = (random(), random(), random());
        let v = a.mul_add(b, c);
        if !v.is_nan() {
            assert_eq!(v.to_bits(), fma32(a, b, c).to_bits())
        }
    }
}
#[test]
fn blas_and_spans() {
    let mut c = [f32::NAN];
    let s = Shape::dense(1, 1, 1);
    sgemm(s, &[], &[], &mut c, 0., 0., false).unwrap();
    assert_eq!(c, [0.]);
    sgemm(s, &[f32::NAN], &[f32::NAN], &mut c, 0., 1., false).unwrap();
    assert_eq!(c, [0.]);
    c[0] = f32::NAN;
    sgemm(s, &[2.], &[3.], &mut c, 1., 0., false).unwrap();
    assert_eq!(c, [6.]);
    sgemm(Shape::dense(1, 1, 0), &[], &[], &mut c, f32::NAN, 2., false).unwrap();
    assert_eq!(c, [12.]);
    sgemm(
        Shape::dense(usize::MAX, 0, 0),
        &[],
        &[],
        &mut [],
        1.,
        0.,
        false,
    )
    .unwrap();
    for bad in [
        Shape { lda: 0, ..s },
        Shape {
            m: 2,
            lda: usize::MAX,
            ..s
        },
        Shape { ldc: 0, ..s },
    ] {
        assert_eq!(
            sgemm(bad, &[1.], &[1.], &mut c, 1., 0., false),
            Err(Error::InvalidLayout)
        )
    }
    assert_eq!(
        sgemm(s, &[], &[1.], &mut c, 1., 0., false),
        Err(Error::ShortBuffer)
    );
    assert_eq!(c, [12.]);
    let mut v = [123];
    assert!(igemm(
        s,
        &[1u8],
        &[0],
        &mut v,
        Quant {
            za: -1,
            ..Default::default()
        },
        false
    )
    .is_err());
    assert_eq!(v, [123]);
    let mut h = [0x7e00];
    hgemm(s, &[], &[], &mut h, 0., 0., false, false).unwrap();
    assert_eq!(h, [0]);
}

#[test]
fn half_projection_c_abi_matches_ordered_dots() {
    // Exact final spans, poisoned padding, subnormals, tail columns and
    // both input orientations. Accumulate across the 32-column boundary.
    use sosetta_accel::ffi::{sosetta_accel_hgemm, Layout};
    let values = [0, 0x8000, 1, 0x803f, 0x0400, 0x3456, 0xbcdc, 0x3f13, 0x3c00];
    for m in 1..=7 {
        for (n, k) in [(8, 1), (9, 7), (35, 33)] {
            for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
                let lda = if ta { m } else { k } + 1;
                let ldb = if tb { k } else { n } + 2;
                let ldc = n + 3;
                let s = Shape {
                    m,
                    n,
                    k,
                    lda,
                    ldb,
                    ldc,
                    ta,
                    tb,
                };
                let mut a = vec![0x7e00; (if ta { k } else { m }) * lda - 1];
                let mut b = vec![0x7e00; (if tb { n } else { k }) * ldb - 2];
                for p in 0..k {
                    for i in 0..m {
                        a[if ta { p * lda + i } else { i * lda + p }] =
                            values[(i + 5 * p) % values.len()];
                    }
                    for j in 0..n {
                        b[if tb { j * ldb + p } else { p * ldb + j }] =
                            values[(2 * j + 7 * p) % values.len()];
                    }
                }
                let layout = Layout {
                    m,
                    n,
                    k,
                    lda,
                    ldb,
                    ldc,
                    ta: ta as u32,
                    tb: tb as u32,
                };
                for (alpha, beta) in [(1., 0.), (-0.5, 0.25)] {
                    let mut out = vec![0x3c01; m * ldc];
                    let mut reference = out.clone();
                    hgemm(s, &a, &b, &mut reference, alpha, beta, false, true).unwrap();
                    let rc = unsafe {
                        sosetta_accel_hgemm(
                            layout,
                            a.as_ptr(),
                            b.as_ptr(),
                            out.as_mut_ptr(),
                            alpha,
                            beta,
                            0,
                        )
                    };
                    assert_eq!(rc, 0);
                    assert_eq!(out, reference, "{s:?}");
                }
            }
        }
    }
}

#[test]
fn single_accumulation_handles_short_row_tiles() {
    // No spare final row or column. NaN in the unused input padding catches
    // accidental use; an output canary catches stores into row padding.
    for m in 1..=7 {
        for (n, k) in [(4, 1), (5, 19), (35, 33)] {
            for ta in [false, true] {
                let lda = if ta { m } else { k } + 1;
                let ldb = n + 2;
                let ldc = n + 3;
                let s = Shape {
                    m,
                    n,
                    k,
                    lda,
                    ldb,
                    ldc,
                    ta,
                    tb: false,
                };
                let mut a = vec![f32::NAN; (if ta { k } else { m }) * lda - 1];
                let mut b = vec![f32::NAN; k * ldb - 2];
                for p in 0..k {
                    for i in 0..m {
                        a[if ta { p * lda + i } else { i * lda + p }] =
                            ((i * 17 + p * 13) % 127) as f32 / 64. - 1.;
                    }
                    for j in 0..n {
                        b[p * ldb + j] = ((j * 23 + p * 19) % 113) as f32 / 64. - 1.;
                    }
                }
                let ah: Vec<_> = a.iter().copied().map(narrow).collect();
                let bh: Vec<_> = b.iter().copied().map(narrow).collect();
                for (alpha, beta) in [(1., 0.), (-0.75, 0.25)] {
                    let mut out = vec![0.375; m * ldc];
                    let mut reference = out.clone();
                    sgemm(s, &a, &b, &mut out, alpha, beta, false).unwrap();
                    sgemm(s, &a, &b, &mut reference, alpha, beta, true).unwrap();
                    assert_eq!(out, reference, "{s:?}");

                    let mut out = vec![narrow(0.375); m * ldc];
                    let mut reference = out.clone();
                    hgemm(s, &ah, &bh, &mut out, alpha, beta, true, false).unwrap();
                    hgemm(s, &ah, &bh, &mut reference, alpha, beta, true, true).unwrap();
                    assert_eq!(out, reference, "{s:?}");
                }
            }
        }
    }
}
