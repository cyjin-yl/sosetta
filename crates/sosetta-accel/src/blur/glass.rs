// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2027 Chenye Jin and UniXNU / Sosetta contributors
use super::{span, BlurLayout, Rgba8};
use crate::Error;
use core::ops::Range;

const TINT: Rgba8 = [12, 28, 40, 64];

/// A rectangle in full-image pixel coordinates, starting at the top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlassRect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl GlassRect {
    /// Output affected by these changed input pixels, including the one-pixel
    /// blur radius on all sides. Empty rectangles affect no pixels.
    pub fn affected_output(self, layout: BlurLayout) -> Result<Option<Self>, Error> {
        let right = self.x.checked_add(self.width).ok_or(Error::InvalidLayout)?;
        let bottom = self
            .y
            .checked_add(self.height)
            .ok_or(Error::InvalidLayout)?;
        if right > layout.width || bottom > layout.height {
            return Err(Error::InvalidLayout);
        }
        if self.width == 0 || self.height == 0 {
            return Ok(None);
        }
        let x = self.x.saturating_sub(1);
        let y = self.y.saturating_sub(1);
        Ok(Some(Self {
            x,
            y,
            width: right.saturating_add(1).min(layout.width) - x,
            height: bottom.saturating_add(1).min(layout.height) - y,
        }))
    }
}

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

/// Update a retained [`glass_rgba8`] result after known input changes.
///
/// Supply the complete current input, the previous output for the same layout,
/// and every changed input rectangle (including both positions of a moved
/// object). For unknown damage or a new destination, filter the full image.
///
/// Each in-bounds rectangle expands by one pixel for output. Computing that
/// output reads one further pixel on each side, clamped at the image edges.
/// Scratch holds three rows of the widest [`GlassRect::affected_output`].
/// Overlapping regions are safe and may repeat work. Empty damage is a no-op.
/// All rectangles and buffers are validated before any writes.
pub fn glass_rgba8_damage(
    layout: BlurLayout,
    damage: &[GlassRect],
    input: &[Rgba8],
    output: &mut [Rgba8],
    scratch: &mut [Rgba8],
) -> Result<(), Error> {
    let mut widest = 0;
    for rect in damage {
        if let Some(area) = rect.affected_output(layout)? {
            widest = widest.max(area.width);
        }
    }
    if widest == 0 {
        return Ok(());
    }
    validate_buffers(layout, layout.height, widest, input, output, scratch)?;
    for rect in damage {
        if let Some(area) = rect.affected_output(layout)? {
            let start = area.y * layout.output_stride + area.x;
            filter_region(layout, area, input, &mut output[start..], scratch);
        }
    }
    Ok(())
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
    if rows.start > rows.end || rows.end > layout.height {
        return Err(Error::InvalidLayout);
    }
    if layout.width == 0 || rows.is_empty() {
        return Ok(());
    }
    let area = GlassRect {
        x: 0,
        y: rows.start,
        width: layout.width,
        height: rows.len(),
    };
    validate_buffers(layout, area.height, area.width, input, output, scratch)?;
    filter_region(layout, area, input, output, scratch);
    Ok(())
}

fn validate_buffers(
    layout: BlurLayout,
    output_rows: usize,
    scratch_width: usize,
    input: &[Rgba8],
    output: &[Rgba8],
    scratch: &[Rgba8],
) -> Result<(), Error> {
    let ni = span(layout.width, layout.height, layout.input_stride)?;
    let no = span(layout.width, output_rows, layout.output_stride)?;
    let needed = scratch_width.checked_mul(3).ok_or(Error::InvalidLayout)?;
    if input.len() < ni || output.len() < no || scratch.len() < needed {
        return Err(Error::ShortBuffer);
    }
    Ok(())
}

// Input uses full-image coordinates. Output begins at the top left of the
// validated area, so a stripe may still own just its local destination rows.
fn filter_region(
    layout: BlurLayout,
    area: GlassRect,
    input: &[Rgba8],
    output: &mut [Rgba8],
    scratch: &mut [Rgba8],
) {
    let width = area.width;
    let blur_row = |y: usize, dst: &mut [Rgba8]| {
        let start = y * layout.input_stride;
        horizontal(&input[start..start + layout.width], area.x, dst);
    };
    let (mut above, remaining) = scratch[..3 * width].split_at_mut(width);
    let (mut center, mut below) = remaining.split_at_mut(width);
    if area.y > 0 {
        blur_row(area.y - 1, above);
    }
    blur_row(area.y, center);
    for local_y in 0..area.height {
        let y = area.y + local_y;
        if y + 1 < layout.height {
            blur_row(y + 1, below);
        }
        let start = local_y * layout.output_stride;
        filter::<true>(
            if y == 0 { center } else { above },
            center,
            if y + 1 == layout.height {
                center
            } else {
                below
            },
            &mut output[start..start + width],
        );
        (above, center, below) = (center, below, above);
    }
}

fn horizontal(row: &[Rgba8], x: usize, dst: &mut [Rgba8]) {
    let last = row.len() - 1;
    let end = x + dst.len();
    if x == 0 {
        dst[0] = pixel::<false>(row[0], row[0], row[1.min(last)]);
    }
    // Only true image edges replicate. Interior spans use their neighbors
    // outside the output rectangle, including across vector boundaries.
    let left = x.max(1);
    let right = end.min(last);
    if left < right {
        filter::<false>(
            &row[left - 1..right - 1],
            &row[left..right],
            &row[left + 1..right + 1],
            &mut dst[left - x..right - x],
        );
    }
    if end == row.len() && last > 0 {
        dst[last - x] = pixel::<false>(row[last - 1], row[last], row[last]);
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
