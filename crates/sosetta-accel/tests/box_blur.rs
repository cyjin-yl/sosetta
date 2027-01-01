// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use sosetta_accel::{
    blur::{box_blur_rgba8, BlurColumn, BlurLayout, Rgba8, MAX_BOX_RADIUS},
    Error,
};

fn reference(l: BlurLayout, radius: usize, input: &[Rgba8], output: &mut [Rgba8]) {
    let r = radius as isize;
    let area = (2 * radius + 1).pow(2) as u64;
    for y in 0..l.height {
        for x in 0..l.width {
            let mut sums = [0u64; 4];
            for dy in -r..=r {
                for dx in -r..=r {
                    let yy = (y as isize + dy).clamp(0, l.height as isize - 1) as usize;
                    let xx = (x as isize + dx).clamp(0, l.width as isize - 1) as usize;
                    for (sum, px) in sums.iter_mut().zip(input[yy * l.input_stride + xx]) {
                        *sum += u64::from(px);
                    }
                }
            }
            output[y * l.output_stride + x] = sums.map(|s| ((s + area / 2) / area) as u8);
        }
    }
}

#[test]
fn exact_edges_rounding_rectangles_and_padding() {
    for (w, h) in [(1, 1), (1, 8), (9, 1), (2, 3), (7, 5), (11, 13)] {
        for radius in [0, 1, 2, 3, 11, 23] {
            for extra in [0, 3] {
                let layout = BlurLayout {
                    width: w,
                    height: h,
                    input_stride: w + extra,
                    output_stride: w + extra + 2,
                };
                let input: Vec<Rgba8> = (0..h * layout.input_stride)
                    .map(|i| {
                        [
                            (i * 53 + 17) as u8,
                            (i * 93 + 1) as u8,
                            (i * 23 + 127) as u8,
                            (i * 21 + 201) as u8,
                        ]
                    })
                    .collect();
                let mut expected = vec![[0x5d; 4]; h * layout.output_stride];
                let mut actual = expected.clone();
                let mut scratch = vec![[u32::MAX; 4]; w + 1];
                reference(layout, radius, &input, &mut expected);
                let n = if radius == 0 { 0 } else { w };
                box_blur_rgba8(layout, radius, &input, &mut actual, &mut scratch[..n]).unwrap();
                assert_eq!(actual, expected, "{w}x{h}, radius={radius}, extra={extra}");
                assert_eq!(scratch[w], [u32::MAX; 4]);
            }
        }
    }
}

#[test]
fn largest_radius_is_bounded_and_preserves_single_pixel() {
    let layout = BlurLayout {
        width: 1,
        height: 1,
        input_stride: 1,
        output_stride: 1,
    };
    let input = [[255, 254, 127, 0]];
    let mut out = [[0; 4]];
    let mut cols = [[0u32; 4]];
    box_blur_rgba8(layout, MAX_BOX_RADIUS, &input, &mut out, &mut cols).unwrap();
    assert_eq!(input, out);
}

#[test]
fn invalid_parameters_do_not_mutate_buffers() {
    let mut output = [[77; 4]; 8];
    let mut scratch: [BlurColumn; 2] = [[15; 4]; 2];
    let input = [[0; 4]; 8];
    let valid = BlurLayout {
        width: 2,
        height: 4,
        input_stride: 2,
        output_stride: 2,
    };
    let bad = [
        (
            BlurLayout {
                input_stride: 1,
                ..valid
            },
            1,
            8,
            8,
            2,
            Error::InvalidLayout,
        ),
        (
            BlurLayout {
                height: usize::MAX,
                ..valid
            },
            1,
            8,
            8,
            2,
            Error::InvalidLayout,
        ),
        (valid, MAX_BOX_RADIUS + 1, 8, 8, 2, Error::InvalidLayout),
        (valid, 1, 7, 8, 2, Error::ShortBuffer),
        (valid, 1, 8, 7, 2, Error::ShortBuffer),
        (valid, 1, 8, 8, 1, Error::ShortBuffer),
    ];
    for (layout, radius, ni, no, ns, err) in bad {
        assert_eq!(
            box_blur_rgba8(
                layout,
                radius,
                &input[..ni],
                &mut output[..no],
                &mut scratch[..ns]
            ),
            Err(err)
        );
        assert_eq!(output, [[77; 4]; 8]);
        assert_eq!(scratch, [[15; 4]; 2]);
    }
    let empty = BlurLayout {
        width: 0,
        height: usize::MAX,
        input_stride: 0,
        output_stride: 0,
    };
    assert_eq!(box_blur_rgba8(empty, 2, &[], &mut [], &mut []), Ok(()));
}
