// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Standalone RGBA8 filters with caller-owned rolling scratch.
use crate::Error;

mod glass;
pub use glass::{glass_rgba8, glass_rgba8_damage, glass_rgba8_rows, GlassRect};

#[cfg(all(feature = "std", not(target_os = "none")))]
mod glass_pool;
#[cfg(all(feature = "std", not(target_os = "none")))]
pub use glass_pool::GlassPool;

pub type Rgba8 = [u8; 4];
pub type BlurColumn = [u32; 4];

/// Bound both the intermediate sum and the rounded numerator to u32.
pub const MAX_BOX_RADIUS: usize = 1024;

#[derive(Clone, Copy, Debug)]
pub struct BlurLayout {
    pub width: usize,
    pub height: usize,
    /// Input and output row strides, respectively, in pixels.
    pub input_stride: usize,
    pub output_stride: usize,
}

fn span(width: usize, height: usize, stride: usize) -> Result<usize, Error> {
    if stride < width {
        return Err(Error::InvalidLayout);
    }
    (height - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(width))
        .ok_or(Error::InvalidLayout)
}

#[inline]
fn add_pixel(sum: &mut BlurColumn, pixel: Rgba8, copies: u32) {
    for c in 0..4 {
        sum[c] += u32::from(pixel[c]) * copies;
    }
}

#[inline]
fn shift_pixel(sum: &mut BlurColumn, outgoing: Rgba8, incoming: Rgba8) {
    for c in 0..4 {
        sum[c] = sum[c] - u32::from(outgoing[c]) + u32::from(incoming[c]);
    }
}

#[inline]
fn add_column(sum: &mut BlurColumn, column: BlurColumn, copies: u32) {
    for c in 0..4 {
        sum[c] += column[c] * copies;
    }
}

#[inline]
fn shift_column(sum: &mut BlurColumn, outgoing: BlurColumn, incoming: BlurColumn) {
    for c in 0..4 {
        sum[c] = sum[c] - outgoing[c] + incoming[c];
    }
}

// One reciprocal per image, rather than a variable integer division per
// output channel. For n < 2^32, ceil(2^32 / d) overestimates n/d
// by less than one. The single correction makes the quotient exact.
#[derive(Clone, Copy)]
struct Normalize {
    area: u32,
    rounding: u32,
    reciprocal: u64,
}

impl Normalize {
    fn new(area: u32) -> Self {
        Self {
            area,
            rounding: area / 2,
            reciprocal: (1u64 << 32).div_ceil(u64::from(area)),
        }
    }

    #[inline]
    fn channel(self, sum: u32) -> u8 {
        let n = sum + self.rounding;
        let q = ((u64::from(n) * self.reciprocal) >> 32) as u32;
        // The numerator comes from at most 255 * area (plus rounding).
        // q <= 256, hence q * area fits u32 for MAX_BOX_RADIUS.
        (q - u32::from(q * self.area > n)) as u8
    }
}
/// Replicate the nearest edge at every coordinate outside the image. All four
/// channels are filtered independently; use premultiplied, linear-light input
/// when the caller requires alpha-correct linear-light compositing. Quantize
/// only once, at the end, with round-to-nearest (odd divisor, no half ties).
/// Radius zero is a copy and needs no scratch; positive radii need width
/// columns (16 * width bytes). All validation precedes mutation.
/// Empty images are a no-op. The output row padding remains unchanged.
pub fn box_blur_rgba8(
    layout: BlurLayout,
    radius: usize,
    input: &[Rgba8],
    output: &mut [Rgba8],
    scratch: &mut [BlurColumn],
) -> Result<(), Error> {
    if radius > MAX_BOX_RADIUS {
        return Err(Error::InvalidLayout);
    }
    let BlurLayout {
        width,
        height,
        input_stride,
        output_stride,
    } = layout;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let ni = span(width, height, input_stride)?;
    let no = span(width, height, output_stride)?;
    if input.len() < ni || output.len() < no || (radius != 0 && scratch.len() < width) {
        return Err(Error::ShortBuffer);
    }
    if radius == 0 {
        for y in 0..height {
            let i = y * input_stride;
            let o = y * output_stride;
            output[o..o + width].copy_from_slice(&input[i..i + width]);
        }
        return Ok(());
    }

    // Initialize the vertical window at y=0. Add repeated edge pixels by
    // multiplication: work stays bounded by image size for overlarge radii.
    let cols = &mut scratch[..width];
    for (sum, &pixel) in cols.iter_mut().zip(&input[..width]) {
        *sum = pixel.map(|v| u32::from(v) * (radius + 1) as u32);
    }
    let initial_last = radius.min(height - 1);
    for y in 1..=initial_last {
        let i = y * input_stride;
        for (sum, &pixel) in cols.iter_mut().zip(&input[i..i + width]) {
            add_pixel(sum, pixel, 1);
        }
    }
    if radius > initial_last {
        let i = (height - 1) * input_stride;
        for (sum, &pixel) in cols.iter_mut().zip(&input[i..i + width]) {
            add_pixel(sum, pixel, (radius - initial_last) as u32);
        }
    }

    let diameter = (radius * 2 + 1) as u32;
    let normalize = Normalize::new(diameter * diameter);
    let initial_last = radius.min(width - 1);
    for y in 0..height {
        let mut sum = cols[0].map(|s| s * (radius + 1) as u32);
        for &column in &cols[1..initial_last + 1] {
            add_column(&mut sum, column, 1);
        }
        if radius > initial_last {
            add_column(&mut sum, cols[width - 1], (radius - initial_last) as u32);
        }
        let o = y * output_stride;
        for (x, dst) in output[o..o + width].iter_mut().enumerate() {
            *dst = sum.map(|s| normalize.channel(s));
            if x + 1 < width {
                let outgoing = x.saturating_sub(radius);
                let incoming = x.saturating_add(radius + 1).min(width - 1);
                shift_column(&mut sum, cols[outgoing], cols[incoming]);
            }
        }
        if y + 1 < height {
            let outgoing = y.saturating_sub(radius) * input_stride;
            let incoming = y.saturating_add(radius + 1).min(height - 1) * input_stride;
            for ((sum, &old), &new) in cols
                .iter_mut()
                .zip(&input[outgoing..outgoing + width])
                .zip(&input[incoming..incoming + width])
            {
                shift_pixel(sum, old, new);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_is_exact_around_every_rounding_boundary() {
        for radius in 1..=MAX_BOX_RADIUS as u32 {
            let area = (2 * radius + 1).pow(2);
            let normalize = Normalize::new(area);
            for value in 0..=255 {
                let center = (value * area).saturating_sub(area / 2);
                for sum in [center.saturating_sub(1), center, center + 1, value * area] {
                    if sum <= 255 * area {
                        assert_eq!(normalize.channel(sum), ((sum + area / 2) / area) as u8);
                    }
                }
            }
        }
    }
}
