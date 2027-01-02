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

fn checksum(image: &[Rgba8]) -> u64 {
    // FNV-1a over the final RGBA bytes, independent of host endianness.
    image
        .iter()
        .flatten()
        .fold(0xcbf29ce484222325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
}

fn report(name: &str, image: &[Rgba8], samples: &mut [f64]) {
    samples.sort_unstable_by(f64::total_cmp);
    let n = samples.len();
    let percentile = |p: usize| samples[(p * n).div_ceil(100) - 1];
    let mpixels_s = image.len() as f64 * n as f64 / (1000.0 * samples.iter().sum::<f64>());
    println!(
        "{name} p50_ms={:.4} p99_ms={:.4} MPixels/s={mpixels_s:.2} fnv1a64={:016x}",
        percentile(50),
        percentile(99),
        checksum(image)
    );
}

#[cfg(feature = "std")]
fn compare_workers(layout: BlurLayout, input: &[Rgba8], rounds: usize) -> Result<(), &'static str> {
    use sosetta_accel::blur::GlassPool;

    let mut pool = GlassPool::new(layout, 4).map_err(|_| "could not start glass workers")?;
    let count = pool.capacity();
    let pixels = input.len();
    let mut reference = vec![[0; 4]; pixels];
    staged(
        layout.width,
        input,
        &mut vec![[0; 4]; pixels],
        &mut vec![[0; 4]; pixels],
        &mut reference,
    );
    let mut outputs: Vec<_> = (0..count).map(|_| vec![[0; 4]; pixels]).collect();
    let mut times: Vec<_> = (0..count).map(|_| Vec::with_capacity(rounds)).collect();
    for round in 0..rounds + 5 {
        // Rotate who runs first. Include dispatch, the caller's stripe and
        // the wait for all other stripes in each wall-clock measurement.
        for offset in 0..count {
            let index = (round + offset) % count;
            let workers = index + 1;
            let output = &mut outputs[index];
            let start = Instant::now();
            let used = pool.filter(black_box(input), output, workers).unwrap();
            black_box(&output);
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(used, workers);
            assert!(
                *output == reference,
                "RGBA8 mismatch at round {round}, workers={workers}"
            );
            if round >= 5 {
                times[index].push(ms);
            }
        }
    }
    println!(
        "{}x{} samples={rounds} exact=true arch={} neon={} max_workers={count} scratch_bytes={}",
        layout.width,
        layout.height,
        std::env::consts::ARCH,
        cfg!(all(target_arch = "aarch64", target_feature = "neon")),
        12 * layout.width * count,
    );
    for (index, samples) in times.iter_mut().enumerate() {
        report(&format!("workers={}", index + 1), &outputs[index], samples);
    }
    Ok(())
}

fn run(width: usize, height: usize, pairs: usize, workers: bool) -> Result<(), &'static str> {
    if width == 0 || height == 0 || pairs == 0 {
        return Err("width, height and pairs must be positive");
    }
    let pixels = width.checked_mul(height).ok_or("image size overflow")?;
    // Budget the peak before allocating. The worker comparison releases
    // the two reference intermediates before allocating up to four outputs.
    let buffer_bytes = if workers {
        24 * pixels as u128 + 48 * width as u128 + 32 * pairs as u128
    } else {
        20 * pixels as u128 + 12 * width as u128 + 16 * pairs as u128
    };
    if buffer_bytes > 4 * 1024 * 1024 * 1024 {
        return Err("benchmark buffers exceed 4 GiB");
    }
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
    #[cfg(feature = "std")]
    if workers {
        return compare_workers(layout, &input, pairs);
    }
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
        assert!(output == baseline, "RGBA8 mismatch at pair {pair}");
    }
    println!(
        "{width}x{height} pairs={pairs} exact=true arch={} neon={} staged_scratch={} rolling_scratch={} buffer_bytes={buffer_bytes}",
        std::env::consts::ARCH,
        cfg!(all(target_arch = "aarch64", target_feature = "neon")),
        8 * pixels,
        4 * scratch.len()
    );
    report("staged", &baseline, &mut staged_ms);
    report("rolling", &output, &mut rolling_ms);
    Ok(())
}

fn main() -> Result<(), &'static str> {
    const USAGE: &str = "usage: glass [--workers] [width [height [samples]] | --tb371fc]";
    let mut args = std::env::args().skip(1).peekable();
    let workers = args.next_if(|arg| arg == "--workers").is_some();
    if workers && !cfg!(feature = "std") {
        return Err("build with --features std to enable --workers");
    }
    if args.peek().is_some_and(|arg| arg == "--tb371fc") {
        if args.len() != 1 {
            return Err(USAGE);
        }
        for (width, height, pairs) in [(512, 64, 501), (1920, 1080, 101), (2944, 1840, 101)] {
            run(width, height, pairs, workers)?;
        }
        return Ok(());
    }
    let mut dimensions = if workers {
        [2944, 1840, 101]
    } else {
        [512, 64, 201]
    };
    if args.len() > dimensions.len() {
        return Err(USAGE);
    }
    for (slot, arg) in dimensions.iter_mut().zip(args) {
        *slot = arg.parse().map_err(|_| USAGE)?;
    }
    let [width, height, pairs] = dimensions;
    run(width, height, pairs, workers)
}
