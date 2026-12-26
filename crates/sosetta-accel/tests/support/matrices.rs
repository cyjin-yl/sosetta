// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use sosetta_accel::{float::*, *};

pub fn verify() {
    for (m, n, k) in [
        (1, 1, 1),
        (7, 13, 19),
        (64, 64, 64),
        (128, 128, 128),
        (9, 9, 137),
    ] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            if m >= 64 && (ta || tb) {
                continue;
            }
            let s = Shape {
                ta,
                tb,
                lda: if ta { m + 1 } else { k + 1 },
                ldb: if tb { k + 2 } else { n + 2 },
                ldc: n + 3,
                m,
                n,
                k,
            };
            let mut a = vec![0.; s.lda * if ta { k } else { m }];
            let mut b = vec![0.; s.ldb * if tb { n } else { k }];
            let mut expected = vec![0.75f32; m * s.ldc];
            let mut half = [vec![narrow(0.75); m * s.ldc], vec![narrow(0.75); m * s.ldc]];
            let mut signed = vec![7; m * s.ldc];
            let mut unsigned = signed.clone();
            let av = |i: usize, p: usize| ((i * 233 + p * 47 + 24) % 256) as u8;
            let bv = |p: usize, j: usize| ((p * 17 + j * 233 + 173) % 256) as u8;
            for i in 0..m {
                for p in 0..k {
                    a[if ta { p * s.lda + i } else { i * s.lda + p }] = av(i, p) as f32
                }
            }
            for j in 0..n {
                for p in 0..k {
                    b[if tb { j * s.ldb + p } else { p * s.ldb + j }] = bv(p, j) as f32
                }
            }
            let bias: Vec<_> = (0..n).map(|j| j as i32 - 127).collect();
            let au: Vec<_> = a.iter().map(|&v| v as u8).collect();
            let bu: Vec<_> = b.iter().map(|&v| v as u8).collect();
            let ai: Vec<_> = au.iter().map(|&v| v as i8).collect();
            let bi: Vec<_> = bu.iter().map(|&v| v as i8).collect();
            let f = |v: u8| (v as f32 - 127.0) / 107.0;
            for x in a.iter_mut().chain(b.iter_mut()) {
                *x = f(*x as u8)
            }
            let ah: Vec<_> = a.iter().copied().map(narrow).collect();
            let bh: Vec<_> = b.iter().copied().map(narrow).collect();
            for i in 0..m {
                for j in 0..n {
                    let mut z = 0.0;
                    let mut h = 0;
                    let mut w = 0.0;
                    let mut si = bias[j];
                    let mut u = 0;
                    for p in 0..k {
                        let (x, y) = (av(i, p), bv(p, j));
                        z = f(x).mul_add(f(y), z);
                        h = fma16(narrow(f(x)), narrow(f(y)), h);
                        w = widen(narrow(f(x))).mul_add(widen(narrow(f(y))), w);
                        si += (x as i8 as i32 + 7) * (y as i8 as i32 - 11);
                        u += (x as i32 - 123) * (y as i32 - 77);
                    }
                    let o = i * s.ldc + j;
                    expected[o] = 0.5 * z - 0.375;
                    half[0][o] = narrow(0.5 * widen(h) - 0.375);
                    half[1][o] = narrow(0.5 * w - 0.375);
                    signed[o] = (si * 3 >> 5).clamp(-50000, 50000);
                    unsigned[o] = u;
                }
            }
            for scalar in [true, false] {
                let mut c = vec![0.75; m * s.ldc];
                sgemm(s, &a, &b, &mut c, 0.5, -0.5, scalar).unwrap();
                assert_eq!(c, expected);
                for mode in [false, true] {
                    let mut c = vec![narrow(0.75); m * s.ldc];
                    hgemm(s, &ah, &bh, &mut c, 0.5, -0.5, mode, scalar).unwrap();
                    assert_eq!(c, half[mode as usize]);
                }
                let mut t = vec![7; m * s.ldc];
                igemm(
                    s,
                    &ai,
                    &bi,
                    &mut t,
                    Quant {
                        za: -7,
                        zb: 11,
                        bias: Some(&bias),
                        requant: Some((3, 5, -50000, 50000)),
                    },
                    scalar,
                )
                .unwrap();
                assert_eq!(t, signed);
                igemm(
                    s,
                    &au,
                    &bu,
                    &mut t,
                    Quant {
                        za: 123,
                        zb: 77,
                        ..Quant::default()
                    },
                    scalar,
                )
                .unwrap();
                assert_eq!(t, unsigned);
            }
        }
    }
}
