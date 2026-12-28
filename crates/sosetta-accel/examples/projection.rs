// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Small batch projections. Check every result against K-ordered scalar FMA.
use sosetta_accel::{float::narrow, hgemm, Shape};
use std::{hint::black_box, time::Instant};

fn main() {
    for (m, n, k) in [
        (1, 128, 256),
        (2, 128, 256),
        (3, 131, 257),
        (4, 128, 256),
        (7, 128, 256),
    ] {
        for tb in [false, true] {
            let mut s = Shape::dense(m, n, k);
            s.tb = tb;
            s.ldb = if tb { k } else { n };
            let a: Vec<_> = (0..m * k)
                .map(|i| narrow(((i * 47 % 127) as f32 - 63.) / 64.))
                .collect();
            let b: Vec<_> = (0..n * k)
                .map(|i| narrow(((i * 19 % 113) as f32 - 56.) / 64.))
                .collect();
            let mut c = vec![0; m * n];
            let mut expected = c.clone();
            hgemm(s, &a, &b, &mut expected, 1., 0., false, true).unwrap();
            let mut run = || {
                hgemm(
                    s,
                    black_box(&a),
                    black_box(&b),
                    &mut c,
                    1.,
                    0.,
                    false,
                    false,
                )
                .unwrap();
                black_box(&c);
            };
            run();
            let reps = 12 / m;
            let start = Instant::now();
            for _ in 0..reps {
                run();
            }
            let nanos = start.elapsed().as_nanos() / reps as u128;
            assert_eq!(c, expected);
            println!("m={m},n={n},k={k},tb={tb} {nanos}");
        }
    }
}
