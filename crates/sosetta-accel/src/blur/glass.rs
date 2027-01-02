// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2027 Chenye Jin and UniXNU / Sosetta contributors
use super::{span, BlurLayout, Rgba8};
use crate::Error;
use core::ops::Range;

const TINT: Rgba8 = [12, 28, 40, 64];

/// Apply the Linux glass probe's three-tap backdrop and premultiplied tint.
///
/// Supply premultiplied RGBA8 in the desired color space. Each axis replicates
/// image edges and rounds [1, 2, 1] / 4 to a byte, horizontal first. The final
/// source-over operation adds `[12, 28, 40, 64]` to round(191 * blurred / 255).
/// All four channels, including alpha, use the same integer arithmetic.
///
/// Strides count pixels. Pass three rows (`3 * width` pixels) of reusable
/// scratch. Empty images are a no-op. Validation precedes writes, and output
/// padding is preserved. AArch64 builds with NEON vectorize complete groups
/// of four pixels. Edges and tails use the same scalar arithmetic.
pub fn glass_rgba8(
    layout: BlurLayout,
    input: &[Rgba8],
    output: &mut [Rgba8],
    scratch: &mut [Rgba8],
) -> Result<(), Error> {
    glass_rgba8_rows(layout, 0..layout.height, input, output, scratch)
}

/// Filter a horizontal stripe with the same rounding and edges as [`glass_rgba8`].
///
/// `layout` and `input` describe the whole image. `output` starts at the first
/// pixel of `rows.start` and covers only the requested rows. The filter reads
/// one extra input row on either side where available. Each concurrent caller
/// needs its own three scratch rows and a disjoint destination.
pub fn glass_rgba8_rows(
    layout: BlurLayout,
    rows: Range<usize>,
    input: &[Rgba8],
    output: &mut [Rgba8],
    scratch: &mut [Rgba8],
) -> Result<(), Error> {
    let BlurLayout {
        width,
        height,
        input_stride,
        output_stride,
    } = layout;
    if rows.start > rows.end || rows.end > height {
        return Err(Error::InvalidLayout);
    }
    if width == 0 || rows.is_empty() {
        return Ok(());
    }
    let ni = span(width, height, input_stride)?;
    let no = span(width, rows.len(), output_stride)?;
    let needed = width.checked_mul(3).ok_or(Error::InvalidLayout)?;
    if input.len() < ni || output.len() < no || scratch.len() < needed {
        return Err(Error::ShortBuffer);
    }

    let (mut above, remaining) = scratch[..needed].split_at_mut(width);
    let (mut center, mut below) = remaining.split_at_mut(width);
    if rows.start > 0 {
        let start = (rows.start - 1) * input_stride;
        horizontal(&input[start..start + width], above);
    }
    let first = rows.start * input_stride;
    horizontal(&input[first..first + width], center);
    for (local_y, y) in rows.enumerate() {
        if y + 1 < height {
            let start = (y + 1) * input_stride;
            horizontal(&input[start..start + width], below);
        }
        let start = local_y * output_stride;
        filter::<true>(
            if y == 0 { center } else { above },
            center,
            if y + 1 == height { center } else { below },
            &mut output[start..start + width],
        );
        (above, center, below) = (center, below, above);
    }
    Ok(())
}

fn horizontal(row: &[Rgba8], dst: &mut [Rgba8]) {
    let last = row.len() - 1;
    dst[0] = pixel::<false>(row[0], row[0], row[1.min(last)]);
    if last > 0 {
        filter::<false>(
            &row[..last - 1],
            &row[1..last],
            &row[2..],
            &mut dst[1..last],
        );
        dst[last] = pixel::<false>(row[last - 1], row[last], row[last]);
    }
}

#[inline]
fn pixel<const COMPOSITE: bool>(a: Rgba8, b: Rgba8, c: Rgba8) -> Rgba8 {
    let [left, mid, right] = [a, b, c].map(u32::from_ne_bytes);
    // Integer averages in four independent byte lanes. The mask blocks
    // cross-byte shifts. Both averages stay between their two inputs, so
    // neither addition nor subtraction carries or borrows across lanes.
    let half = |bits: u32| (bits >> 1) & 0x7f7f_7f7f;
    let sides = (left & right) + half(left ^ right); // floor((a+c)/2)
    let v = (sides | mid) - half(sides ^ mid); // ceil((sides+b)/2)
    if COMPOSITE {
        // 191/255 = 3/4 - 1/1020. For bytes this rounds to v - round(v/4).
        // Take the rounding bit separately so 254 and 255 cannot overflow.
        let quarter = ((v >> 2) & 0x3f3f_3f3f) + ((v >> 1) & 0x0101_0101);
        (v - quarter + u32::from_ne_bytes(TINT)).to_ne_bytes()
    } else {
        v.to_ne_bytes()
    }
}

#[inline]
fn filter<const COMPOSITE: bool>(a: &[Rgba8], b: &[Rgba8], c: &[Rgba8], dst: &mut [Rgba8]) {
    let n = dst.len();
    let (a, b, c) = (&a[..n], &b[..n], &c[..n]);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let start = {
        use core::arch::aarch64::*;
        let end = n / 4 * 4;
        // SAFETY: NEON is enabled at compile time. Each load and store
        // covers four complete RGBA pixels within the checked row slices.
        unsafe {
            let tint = vdupq_n_u32(u32::from_ne_bytes(TINT));
            for x in (0..end).step_by(4) {
                let left = vld1q_u8(a.as_ptr().add(x).cast());
                let mid = vld1q_u8(b.as_ptr().add(x).cast());
                let right = vld1q_u8(c.as_ptr().add(x).cast());
                // floor((a+c)/2) followed by a rounded average with b
                // equals floor((a+2*b+c+2)/4), even for odd a+c.
                let v = vrhaddq_u8(vhaddq_u8(left, right), mid);
                let result = if COMPOSITE {
                    let scaled = vsubq_u8(v, vrshrq_n_u8::<2>(v));
                    vaddq_u8(scaled, vreinterpretq_u8_u32(tint))
                } else {
                    v
                };
                vst1q_u8(dst.as_mut_ptr().add(x).cast(), result);
            }
        }
        end
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let start = 0;
    for x in start..n {
        dst[x] = pixel::<COMPOSITE>(a[x], b[x], c[x]);
    }
}
