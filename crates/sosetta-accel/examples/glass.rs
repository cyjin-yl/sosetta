// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2027 Chenye Jin and UniXNU / Sosetta contributors
//! Paired CPU timing for the Linux probe's RGBA8 backdrop, including tint.
use sosetta_accel::blur::{glass_rgba8, BlurLayout, Rgba8};
use std::{hint::black_box, time::Instant};

fn blur(a: Rgba8, b: Rgba8, c: Rgba8) -> Rgba8 {
    core::array::from_fn(|i| {
        ((u16::from(a[i]) + 2 * u16::from(b[i]) + u16::from(c[i]) + 2) / 4) as u8
    })
}

// Dense CPU baseline. Materialize each axis but charge neither route for
// packing into accelerator tiles, device transfers, or buffer allocation.
fn staged(
    width: usize,
    input: &[Rgba8],
    horizontal: &mut [Rgba8],
    vertical: &mut [Rgba8],
    output: &mut [Rgba8],
) {
    for (row, dst) in input
        .chunks_exact(width)
        .zip(horizontal.chunks_exact_mut(width))
    {
        let last = width - 1;
        for x in 0..width {
            dst[x] = blur(row[x.saturating_sub(1)], row[x], row[(x + 1).min(last)]);
        }
    }
    for (y, dst) in vertical.chunks_exact_mut(width).enumerate() {
        let top = y.saturating_sub(1) * width;
        let bottom = ((y + 1) * width).min(horizontal.len() - width);
        let a = &horizontal[top..top + width];
        let b = &horizontal[y * width..(y + 1) * width];
        let c = &horizontal[bottom..bottom + width];
        for x in 0..width {
            dst[x] = blur(a[x], b[x], c[x]);
        }
    }
    for (dst, src) in output.iter_mut().zip(vertical) {
        *dst = core::array::from_fn(|i| {
            [12, 28, 40, 64][i] + ((u16::from(src[i]) * 191 + 127) / 255) as u8
        });
    }
}

fn report(name: &str, pixels: usize, samples: &mut [f64]) {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let percentile = |p: usize| samples[(p * n).div_ceil(100) - 1];
    let mpixels_s = pixels as f64 * n as f64 / (1000.0 * samples.iter().sum::<f64>());
    println!(
        "{name} p50_ms={:.4} p99_ms={:.4} MPixels/s={mpixels_s:.2}",
        percentile(50),
        percentile(99)
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut parse = |default: usize| args.next().map(|s| s.parse().unwrap()).unwrap_or(default);
    let (width, height, pairs) = (parse(512), parse(64), parse(201));
    assert!(width > 0 && height > 0 && pairs > 0);
    let pixels = width.checked_mul(height).unwrap();
    let layout = BlurLayout {
        width,
        height,
        input_stride: width,
        output_stride: width,
    };
    let mut seed = 8250u32;
    let input: Vec<_> = (0..pixels)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let [r, g, b, a] = seed.to_le_bytes();
            [r.min(a), g.min(a), b.min(a), a]
        })
        .collect();
    let mut horizontal = vec![[0; 4]; pixels];
    let mut vertical = vec![[0; 4]; pixels];
    let mut baseline = vec![[0; 4]; pixels];
    let mut output = vec![[0; 4]; pixels];
    let mut scratch = vec![[0; 4]; 3 * width];
    let mut staged_ms = Vec::with_capacity(pairs);
    let mut rolling_ms = Vec::with_capacity(pairs);
    for pair in 0..pairs + 5 {
        for run_staged in [pair % 2 == 0, pair % 2 != 0] {
            let start = Instant::now();
            let samples = if run_staged {
                staged(
                    width,
                    black_box(&input),
                    &mut horizontal,
                    &mut vertical,
                    &mut baseline,
                );
                black_box(&baseline);
                &mut staged_ms
            } else {
                glass_rgba8(layout, black_box(&input), &mut output, &mut scratch).unwrap();
                black_box(&output);
                &mut rolling_ms
            };
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            if pair >= 5 {
                samples.push(ms);
            }
        }
        assert_eq!(output, baseline, "pair {pair}");
    }
    println!(
        "{width}x{height} pairs={pairs} exact=true arch={} neon={} staged_scratch={} rolling_scratch={}",
        std::env::consts::ARCH,
        cfg!(all(target_arch = "aarch64", target_feature = "neon")),
        8 * pixels,
        4 * scratch.len()
    );
    report("staged", pixels, &mut staged_ms);
    report("rolling", pixels, &mut rolling_ms);
}
