// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#[path = "../tests/support/matrices.rs"]
mod matrices;
#[path = "../tests/support/mod.rs"]
mod support;
use sosetta_accel::{float::narrow, *};
use std::{hint::black_box, time::Instant};
fn bench(name: &str, ops: usize, reps: usize, mut run: impl FnMut(bool)) {
    let mut rate = [0.; 2];
    for (i, scalar) in [true, false].into_iter().enumerate() {
        run(scalar);
        let start = Instant::now();
        for _ in 0..reps {
            run(black_box(scalar))
        }
        rate[i] = (ops * reps) as f64 / start.elapsed().as_secs_f64() / 1e9;
    }
    println!(
        "{name} scalar={:.6} native={:.6} speedup={:.4}x",
        rate[0],
        rate[1],
        rate[1] / rate[0]
    );
}
fn main() {
    matrices::verify();
    support::verify_amx();
    println!("FP32/FP16 exact, s8/u8 diff=0, AMX FP32/FP16/MAC16 bit-exact");
    if std::env::args().any(|a| a == "--verify") {
        return;
    }
    let n = 128;
    let s = Shape::dense(n, n, n);
    let ops = 2 * n * n * n;
    let a: Vec<_> = (0..n * n)
        .map(|i| ((i * 47 % 127) as f32 - 63.) / 64.)
        .collect();
    let b: Vec<_> = (0..n * n)
        .map(|i| ((i * 19 % 113) as f32 - 56.) / 64.)
        .collect();
    let mut c = vec![0.; n * n];
    bench("sgemm", ops, 12, |scalar| {
        sgemm(s, &a, &b, &mut c, 1., 0., scalar).unwrap();
        black_box(&c);
    });
    let h: Vec<_> = a.iter().copied().map(narrow).collect();
    let g: Vec<_> = b.iter().copied().map(narrow).collect();
    let mut z = vec![0; n * n];
    bench("hgemm", ops, 4, |scalar| {
        hgemm(s, &h, &g, &mut z, 1., 0., false, scalar).unwrap();
        black_box(&z);
    });
    let mut v = vec![0; n * n];
    macro_rules! int {
        ($name:literal,$ty:ty) => {{
            let x: Vec<_> = (0..n * n).map(|i| (i * 107) as $ty).collect();
            let y: Vec<_> = (0..n * n).map(|i| (i * 13) as $ty).collect();
            bench($name, ops, 12, |scalar| {
                igemm(
                    s,
                    &x,
                    &y,
                    &mut v,
                    Quant {
                        za: 17,
                        zb: 13,
                        ..Default::default()
                    },
                    scalar,
                )
                .unwrap();
                black_box(&v);
            });
        }};
    }
    int!("igemm_s8", i8);
    int!("igemm_u8", u8);
    let mut f = support::Fixture::new(12);
    let regs = f.regs;
    bench("amx32", 2 * 16 * 16 * 12, 4096, |scalar| {
        f.regs = regs;
        if scalar {
            f.interpret()
        } else {
            f.lower()
        }
        black_box(&f.mem);
    });
}
