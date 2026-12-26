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
