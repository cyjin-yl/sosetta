// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Isolated ordered FP32 GEMM, including partial four-row tiles.
use sosetta_accel::{sgemm, Shape};
use std::{hint::black_box, time::Instant};

fn main() {
    for m in [1, 2, 3, 4, 7] {
        let (n, k) = (131, 257);
        let s = Shape::dense(m, n, k);
        let a: Vec<_> = (0..m * k)
            .map(|i| ((i * 47 % 127) as f32 - 63.) / 64.)
            .collect();
        let b: Vec<_> = (0..n * k)
            .map(|i| ((i * 19 % 113) as f32 - 56.) / 64.)
            .collect();
        let mut c = vec![0.; m * n];
        let mut expected = c.clone();
        sgemm(s, &a, &b, &mut expected, 1., 0., true).unwrap();
        let mut run = || {
            sgemm(s, black_box(&a), black_box(&b), &mut c, 1., 0., false).unwrap();
            black_box(&c);
        };
        run();
        let reps = 24 / m;
        let start = Instant::now();
        for _ in 0..reps {
            run();
        }
        let nanos = start.elapsed().as_nanos() / reps as u128;
        assert_eq!(c, expected);
        println!("m={m},n={n},k={k} {nanos}");
    }
}
