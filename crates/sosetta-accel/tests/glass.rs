// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2027 Chenye Jin and UniXNU / Sosetta contributors
use sosetta_accel::{
    blur::{glass_rgba8, glass_rgba8_damage, glass_rgba8_rows, BlurLayout, GlassRect, Rgba8},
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

fn rect(x: usize, y: usize, width: usize, height: usize) -> GlassRect {
    GlassRect {
        x,
        y,
        width,
        height,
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

#[test]
fn retained_frames_match_every_small_damage_rectangle() {
    for (width, height) in [(1, 1), (1, 7), (11, 1), (2, 2), (9, 6)] {
        let l = BlurLayout {
            input_stride: width + 3,
            output_stride: width + 5,
            ..layout(width, height)
        };
        let mut input = backdrop(l, 8250);
        let mut retained = vec![[0xcc; 4]; (height - 1) * l.output_stride + width];
        let mut expected = retained.clone();
        let mut scratch = vec![[0; 4]; 3 * width];
        glass_rgba8(l, &input, &mut retained, &mut scratch).unwrap();
        for y in 0..height {
            for x in 0..width {
                for bottom in y + 1..=height {
                    for right in x + 1..=width {
                        let damage = rect(x, y, right - x, bottom - y);
                        for row in y..bottom {
                            let start = row * l.input_stride;
                            for pixel in &mut input[start + x..start + right] {
                                let [r, g, b, a] = *pixel;
                                *pixel = [a - r, a - g, a - b, a];
                            }
                        }
                        let left = x.saturating_sub(1);
                        let top = y.saturating_sub(1);
                        let area = rect(
                            left,
                            top,
                            (right + 1).min(width) - left,
                            (bottom + 1).min(height) - top,
                        );
                        assert_eq!(damage.affected_output(l), Ok(Some(area)));
                        let rows = &mut scratch[..3 * area.width];
                        glass_rgba8_damage(l, &[damage], &input, &mut retained, rows).unwrap();
                        reference(l, &input, &mut expected);
                        assert_eq!(retained, expected, "{width}x{height} {damage:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn damage_reads_a_second_halo_and_writes_only_the_union() {
    let l = BlurLayout {
        input_stride: 77,
        output_stride: 83,
        ..layout(73, 9)
    };
    let mut input = backdrop(l, 42);
    // The upper left output neighbor of (64, 4) depends on (62, 2).
    input[2 * l.input_stride + 62] = [255; 4];
    let mut full = vec![[0xcc; 4]; l.height * l.output_stride];
    let mut actual = full.clone();
    let mut scratch = vec![[0; 4]; 3 * l.width];
    glass_rgba8(l, &input, &mut full, &mut scratch).unwrap();
    let damage = [
        rect(64, 4, 1, 1),
        rect(0, 8, 3, 1),
        rect(71, 0, 2, 2),
        rect(65, 5, 2, 1),
        rect(1, 3, 0, 2),
    ];
    let mut rows = [[0xdd; 4]; 3 * 4 + 1];
    glass_rgba8_damage(l, &damage, &input, &mut actual, &mut rows).unwrap();
    assert_eq!(rows[12], [0xdd; 4]);
    for y in 0..l.height {
        for x in 0..l.output_stride {
            let touched = (63..66).contains(&x) && (3..6).contains(&y)
                || x < 4 && y >= 7
                || (70..73).contains(&x) && y < 3
                || (64..68).contains(&x) && (4..7).contains(&y);
            let i = y * l.output_stride + x;
            assert_eq!(
                actual[i],
                if touched { full[i] } else { [0xcc; 4] },
                "{x},{y}"
            );
        }
    }
}

#[test]
fn empty_damage_and_validation_are_atomic() {
    let l = layout(5, 4);
    let empty = [rect(5, 0, 0, 4), rect(0, 4, 5, 0)];
    glass_rgba8_damage(l, &empty, &[], &mut [], &mut []).unwrap();
    glass_rgba8_damage(l, &[], &[], &mut [], &mut []).unwrap();
    for image in [layout(0, usize::MAX), layout(usize::MAX, 0)] {
        let all = rect(0, 0, image.width, image.height);
        glass_rgba8_damage(image, &[all], &[], &mut [], &mut []).unwrap();
    }
    let first = rect(0, 0, 1, 1);
    let last = rect(1, 1, 3, 2);
    let mut dst = [[7; 4]; 20];
    let mut rows = [[5; 4]; 15];
    for (image, second, ni, no, ns, err) in [
        (l, last, 19, 20, 15, Error::ShortBuffer),
        (l, last, 20, 19, 15, Error::ShortBuffer),
        (l, last, 20, 20, 14, Error::ShortBuffer),
        (l, rect(4, 0, 2, 1), 20, 20, 15, Error::InvalidLayout),
        (l, rect(0, 4, 1, 1), 20, 20, 15, Error::InvalidLayout),
        (
            l,
            rect(1, 0, usize::MAX, 1),
            20,
            20,
            15,
            Error::InvalidLayout,
        ),
        (
            l,
            rect(0, 1, 1, usize::MAX),
            20,
            20,
            15,
            Error::InvalidLayout,
        ),
        (
            BlurLayout {
                input_stride: 4,
                ..l
            },
            last,
            20,
            20,
            15,
            Error::InvalidLayout,
        ),
        (
            BlurLayout {
                output_stride: usize::MAX,
                ..l
            },
            last,
            20,
            20,
            15,
            Error::InvalidLayout,
        ),
        (
            layout(usize::MAX, 1),
            rect(0, 0, usize::MAX, 1),
            20,
            20,
            15,
            Error::InvalidLayout,
        ),
    ] {
        assert_eq!(
            glass_rgba8_damage(
                image,
                &[first, second],
                &[[0; 4]; 20][..ni],
                &mut dst[..no],
                &mut rows[..ns]
            ),
            Err(err)
        );
        assert_eq!(dst, [[7; 4]; 20]);
        assert_eq!(rows, [[5; 4]; 15]);
    }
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
