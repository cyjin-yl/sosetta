// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2027 Chenye Jin and UniXNU / Sosetta contributors
use sosetta_accel::{
    blur::{glass_rgba8, glass_rgba8_rows, BlurLayout, Rgba8},
    Error,
};

fn layout(width: usize, height: usize) -> BlurLayout {
    BlurLayout {
        width,
        height,
        input_stride: width,
        output_stride: width,
    }
}

fn tint(pixel: Rgba8) -> Rgba8 {
    core::array::from_fn(|i| [12, 28, 40, 64][i] + ((191 * u16::from(pixel[i]) + 127) / 255) as u8)
}

// Evaluate each 3x3 neighborhood independently in image coordinates.
fn reference(l: BlurLayout, input: &[Rgba8], output: &mut [Rgba8]) {
    let taps = |p: usize, size: usize| [p.saturating_sub(1), p, (p + 1).min(size - 1)];
    let round = |[a, b, c]: [u32; 3]| (a + 2 * b + c + 2) / 4;
    for y in 0..l.height {
        for x in 0..l.width {
            let blurred = core::array::from_fn(|ch| {
                round(taps(y, l.height).map(|row| {
                    round(
                        taps(x, l.width)
                            .map(|col| u32::from(input[row * l.input_stride + col][ch])),
                    )
                })) as u8
            });
            output[y * l.output_stride + x] = tint(blurred);
        }
    }
}

fn backdrop(l: BlurLayout, mut seed: u32) -> Vec<Rgba8> {
    let mut pixels = vec![[0xab; 4]; (l.height - 1) * l.input_stride + l.width];
    for row in pixels.chunks_mut(l.input_stride) {
        for (x, pixel) in row[..l.width].iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let [r, g, b, a] = seed.to_le_bytes();
            *pixel = match x % 64 {
                63 => [255, 0, 0, 255],
                0 if x != 0 => [0; 4],
                _ => [r.min(a), g.min(a), b.min(a), a],
            };
        }
    }
    pixels
}

#[test]
fn edges_seams_vector_tails_and_reused_scratch() {
    for (width, height) in [
        (1, 1),
        (1, 8),
        (2, 2),
        (3, 4),
        (4, 1),
        (5, 2),
        (6, 3),
        (7, 5),
        (8, 9),
        (9, 7),
        (65, 3),
        (129, 71),
        (512, 64),
    ] {
        let l = BlurLayout {
            width,
            height,
            input_stride: width + 1,
            output_stride: width + 3,
        };
        let mut scratch = vec![[0xde; 4]; 3 * width + 1];
        for seed in [8250, 42] {
            let input = backdrop(l, seed);
            let mut expected = vec![[0xcd; 4]; (height - 1) * l.output_stride + width];
            let mut actual = expected.clone();
            reference(l, &input, &mut expected);
            glass_rgba8(l, &input, &mut actual, &mut scratch).unwrap();
            assert_eq!(actual, expected, "{width}x{height}, seed {seed}");
            assert_eq!(scratch[3 * width], [0xde; 4]);
        }
    }
}

#[test]
fn stripes_read_both_neighbors_and_write_only_local_rows() {
    let l = BlurLayout {
        input_stride: 16,
        output_stride: 19,
        ..layout(13, 11)
    };
    let input = backdrop(l, 8250);
    let mut expected = vec![[0xcc; 4]; l.output_stride * l.height];
    reference(l, &input, &mut expected);
    let mut scratch = vec![[0; 4]; 3 * l.width];
    for rows in [4..5, 0..1, 10..11, 1..10, 3..7, 0..11] {
        let start = rows.start * l.output_stride;
        let len = (rows.len() - 1) * l.output_stride + l.width;
        let mut out = vec![[0xcc; 4]; len];
        glass_rgba8_rows(l, rows, &input, &mut out, &mut scratch).unwrap();
        assert_eq!(out, &expected[start..start + len]);
    }
    let mut out = [[0x55; 4]; 13];
    for rows in [std::ops::Range { start: 4, end: 3 }, 10..12] {
        assert_eq!(
            glass_rgba8_rows(l, rows, &input, &mut out, &mut scratch),
            Err(Error::InvalidLayout)
        );
    }
    assert_eq!(
        glass_rgba8_rows(l, 4..6, &input, &mut out, &mut scratch),
        Err(Error::ShortBuffer)
    );
    assert_eq!(out, [[0x55; 4]; 13]);
    glass_rgba8_rows(l, 11..11, &[], &mut [], &mut []).unwrap();
}

#[cfg(feature = "std")]
#[test]
fn pool_reuses_workers_for_changing_frames_and_uneven_stripes() {
    use sosetta_accel::blur::GlassPool;

    let l = BlurLayout {
        input_stride: 1031,
        output_stride: 1035,
        ..layout(1027, 263)
    };
    let mut pool = GlassPool::new(l, 4).unwrap();
    assert_eq!(pool.capacity(), 4);
    let len = (l.height - 1) * l.output_stride + l.width;
    let mut out = vec![[0x55; 4]; len];
    let mut expected = out.clone();
    for (seed, workers) in [4, 2, 1, 3, 4, 1, 4, 3, 2].into_iter().enumerate() {
        let input = backdrop(l, seed as u32 + 1);
        reference(l, &input, &mut expected);
        assert_eq!(pool.filter(&input, &mut out, workers), Ok(workers));
        assert!(out == expected, "frame {seed}, workers={workers}");
    }
    let input = backdrop(l, 42);
    assert_eq!(pool.filter(&input, &mut out, 0), Err(Error::InvalidMode));
    assert_eq!(
        pool.filter(&input[..input.len() - 1], &mut out, 4),
        Err(Error::ShortBuffer)
    );
    assert_eq!(
        pool.filter(&input, &mut out[..len - 1], 4),
        Err(Error::ShortBuffer)
    );
    assert!(out == expected);
    reference(l, &input, &mut expected);
    assert_eq!(pool.filter(&input, &mut out, 9), Ok(4));
    assert!(out == expected);
}

#[cfg(feature = "std")]
#[test]
fn small_frames_run_on_the_caller_and_bad_layouts_fail_early() {
    use sosetta_accel::blur::GlassPool;

    let l = layout(512, 64);
    let input = backdrop(l, 8250);
    let mut pool = GlassPool::new(l, 4).unwrap();
    assert_eq!(pool.capacity(), 1);
    let mut out = vec![[0; 4]; input.len()];
    let mut expected = out.clone();
    reference(l, &input, &mut expected);
    assert_eq!(pool.filter(&input, &mut out, 4), Ok(1));
    assert!(out == expected);
    assert!(GlassPool::new(l, 0).is_err());
    assert!(GlassPool::new(layout(usize::MAX, 2), 4).is_err());
    let mut empty = GlassPool::new(layout(0, usize::MAX), 4).unwrap();
    assert_eq!(empty.filter(&[], &mut [], 4), Ok(1));
}

#[test]
fn every_tint_value_in_vector_and_scalar_lanes() {
    for value in 0..=255 {
        let input = [[value; 4]; 7];
        let mut out = [[0; 4]; 7];
        glass_rgba8(layout(7, 1), &input, &mut out, &mut [[0; 4]; 21]).unwrap();
        assert_eq!(out, [tint([value; 4]); 7]);
    }
}

#[test]
fn validation_precedes_writes() {
    let valid = layout(4, 2);
    for (l, ni, no, ns, err) in [
        (valid, 7, 8, 12, Error::ShortBuffer),
        (valid, 8, 7, 12, Error::ShortBuffer),
        (valid, 8, 8, 11, Error::ShortBuffer),
        (
            BlurLayout {
                input_stride: 3,
                ..valid
            },
            8,
            8,
            12,
            Error::InvalidLayout,
        ),
        (
            BlurLayout {
                output_stride: 3,
                ..valid
            },
            8,
            8,
            12,
            Error::InvalidLayout,
        ),
        (layout(4, usize::MAX), 8, 8, 12, Error::InvalidLayout),
        (layout(usize::MAX, 1), 8, 8, 12, Error::InvalidLayout),
    ] {
        let mut dst = [[7; 4]; 8];
        let mut rows = [[5; 4]; 12];
        assert_eq!(
            glass_rgba8(l, &[[0; 4]; 8][..ni], &mut dst[..no], &mut rows[..ns]),
            Err(err)
        );
        assert_eq!(dst, [[7; 4]; 8]);
        assert_eq!(rows, [[5; 4]; 12]);
    }
    for empty in [layout(0, usize::MAX), layout(usize::MAX, 0)] {
        glass_rgba8(empty, &[], &mut [], &mut []).unwrap();
    }
}

#[test]
#[ignore = "set GLASS_BLUR_REFERENCE to the Linux compiler's glass_blur example"]
fn linux_strip_matches() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let l = layout(512, 64);
    let input = backdrop(l, 8250);
    let mut packed = Vec::with_capacity(66 * 66 * 32);
    for y in 0..66usize {
        let row = (y.clamp(1, 64) - 1) * 512;
        for x in 0..66 {
            for tile in 0..8 {
                let col = (64 * tile + x).clamp(1, 512) - 1;
                packed.extend_from_slice(&input[row + col]);
            }
        }
    }
    let mut child = Command::new(std::env::var_os("GLASS_BLUR_REFERENCE").unwrap())
        .args(["--strip", "reference"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&packed).unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success());
    assert_eq!(result.stdout.len(), 64 * 512 * 4);
    let mut out = vec![[0; 4]; 64 * 512];
    glass_rgba8(l, &input, &mut out, &mut [[0; 4]; 3 * 512]).unwrap();
    for (i, actual) in out.into_iter().enumerate() {
        let tile = (i / 64) % 8;
        let offset = ((i / 512 * 64 + i % 64) * 8 + tile) * 4;
        let blurred = result.stdout[offset..offset + 4].try_into().unwrap();
        assert_eq!(actual, tint(blurred), "strip pixel {i}");
    }
}
