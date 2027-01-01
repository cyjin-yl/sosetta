// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Standalone synthetic filter comparison, not compositor or device timing.
use sosetta_accel::blur::{box_blur_rgba8, BlurColumn, BlurLayout, Rgba8};
use std::{hint::black_box, time::Instant};

fn separable(
    l: BlurLayout,
    r: usize,
    input: &[Rgba8],
    output: &mut [Rgba8],
    sums: &mut [BlurColumn],
) {
    let (w, h) = (l.width, l.height);
    let d = 2 * r + 1;
    let area = (d * d) as u32;
    for y in 0..h {
        for x in 0..w {
            let mut a = [0u32; 4];
            for i in 0..d {
                let xx = (x + i).saturating_sub(r).min(w - 1);
                let pixel = input[y * w + xx];
                for c in 0..4 {
                    a[c] += u32::from(pixel[c]);
                }
            }
            sums[y * w + x] = a;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut a = [0u32; 4];
            for i in 0..d {
                let yy = (y + i).saturating_sub(r).min(h - 1);
                let column = sums[yy * w + x];
                for c in 0..4 {
                    a[c] += column[c];
                }
            }
            output[y * w + x] = a.map(|s| ((s + area / 2) / area) as u8);
        }
    }
}

fn median_ms(n: usize, mut run: impl FnMut()) -> f64 {
    let mut times = Vec::with_capacity(n);
    for _ in 0..n {
        let start = Instant::now();
        run();
        times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut parse = |default: usize| args.next().map(|s| s.parse().unwrap()).unwrap_or(default);
    let (w, h, r, n) = (parse(1920), parse(1080), parse(12), parse(7));
    assert!(w > 0 && h > 0 && r > 0 && n > 0 && n % 2 == 1);
    assert!(r <= sosetta_accel::blur::MAX_BOX_RADIUS);
    let l = BlurLayout {
        width: w,
        height: h,
        input_stride: w,
        output_stride: w,
    };
    let mut state = 0x62a9_b161_u32;
    let input: Vec<_> = (0..w * h)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()
        })
        .collect();
    let mut output = vec![[0; 4]; w * h];
    let mut baseline = output.clone();
    let mut intermediate = vec![[0; 4]; w * h];
    let mut cols = vec![[0; 4]; w];
    separable(l, r, &input, &mut baseline, &mut intermediate);
    box_blur_rgba8(l, r, &input, &mut output, &mut cols).unwrap();
    assert_eq!(output, baseline);

    // Interleave timing so neither filter monopolizes a warm/cold CPU period.
    let mut pairs = Vec::with_capacity(n);
    for i in 0..n {
        let mut a = || {
            median_ms(1, || {
                separable(l, r, black_box(&input), &mut baseline, &mut intermediate);
                black_box(&baseline);
            })
        };
        let mut b = || {
            median_ms(1, || {
                box_blur_rgba8(l, r, black_box(&input), &mut output, &mut cols).unwrap();
                black_box(&output);
            })
        };
        pairs.push(if i % 2 == 0 {
            (a(), b())
        } else {
            let t = b();
            (a(), t)
        });
    }
    assert_eq!(output, baseline);
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[n / 2]
    };
    let r_ms = median(pairs.iter().map(|p| p.0).collect());
    let o_ms = median(pairs.iter().map(|p| p.1).collect());
    let ratio = median(pairs.iter().map(|p| p.0 / p.1).collect());

    // Host-only copy probe. This does NOT measure GPU/NPU DMA, mapping,
    // synchronization, format conversion, or an accelerator's compute time.
    let copy_ms = median_ms(n, || {
        baseline.copy_from_slice(black_box(&input));
        output.copy_from_slice(black_box(&baseline));
        black_box(&output);
    });
    assert_eq!(output, input);
    let bytes = 2 * w * h * std::mem::size_of::<Rgba8>();
    println!("width={w} height={h} radius={r} repetitions={n} exact=true");
    println!("separable_ms={r_ms:.3} rolling_ms={o_ms:.3} paired_ratio={ratio:.3}");
    println!(
        "separable_scratch_bytes={} rolling_scratch_bytes={}",
        16 * w * h,
        16 * w
    );
    println!("host_two_copy_ms={copy_ms:.3} payload_bytes={bytes} payload_GBps_at_144={:.3} frame_budget_ms={:.3}",
        bytes as f64 * 144.0 / 1e9, 1000.0 / 144.0);
}
