// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! SM8250 W4A16 & W4A8 fused register-dequantization matrix kernels.
//!
//! Computes `C[M, N] = A[M, K] * W[N, K]^T` where weights `W` are 4-bit
//! group-quantized (`QK4_0 = 32`) in either:
//! - GGUF-compatible [`BlockQ4_0`] (18 bytes / 32 weights = 0.5625 B/weight), or
//! - SM8250 4-row-interleaved, 64-byte cache-line aligned panels (`sm8250_w4`).
//!
//! Choose a kernel with [Projection::run]. The optional std feature enables
//! runtime feature detection. Freestanding builds use target features only.

use crate::{
    float::{fma32, narrow, widen},
    gemm::output,
    Error,
};
use core::mem::MaybeUninit;

/// Group size (weights per quantization block), matching GGUF `Q4_0`.
pub const QK4_0: usize = 32;
/// Number of output rows interleaved per aligned panel in `sm8250_w4` layout.
pub const SM8250_W4_PANEL_ROWS: usize = 4;
/// Panel alignment in bytes (one Kryo 585 / Cortex-A77 L1D cache line).
pub const SM8250_W4_PANEL_ALIGN: usize = 64;
/// Capability flag bit: `FEAT_FP16` (`fphp`/`asimdhp`).
pub const W4_CAP_FP16: u32 = 1 << 0;
/// Capability flag bit: `FEAT_DOTPROD` (`asimddp`).
pub const W4_CAP_DOTPROD: u32 = 1 << 1;

/// Detected AArch64 SIMD capabilities for W4 kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W4Caps {
    pub fp16: bool,
    pub dotprod: bool,
}

impl W4Caps {
    /// Compile-time target features enabled for this build.
    #[inline]
    pub const fn compile_time() -> Self {
        Self {
            fp16: cfg!(all(target_arch = "aarch64", target_feature = "fp16")),
            dotprod: cfg!(all(target_arch = "aarch64", target_feature = "dotprod")),
        }
    }

    /// Detect runtime hardware capabilities when `std` is enabled; otherwise
    /// falls back to [`Self::compile_time`].
    #[inline]
    pub fn detect() -> Self {
        #[cfg(all(target_arch = "aarch64", feature = "std", not(target_os = "none")))]
        {
            Self {
                fp16: std::arch::is_aarch64_feature_detected!("fp16"),
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "std", not(target_os = "none"))))]
        {
            Self::compile_time()
        }
    }

    /// Convert to bitmask (`W4_CAP_FP16 | W4_CAP_DOTPROD`).
    #[inline]
    pub const fn bits(self) -> u32 {
        (if self.fp16 { W4_CAP_FP16 } else { 0 }) | (if self.dotprod { W4_CAP_DOTPROD } else { 0 })
    }
}

/// GGUF `Q4_0`-compatible 32-weight 4-bit block (18 bytes, 0.5625 B/weight).
///
/// Low nibbles (`qs[j] & 0x0F`) encode weights `0..16`; high nibbles
/// (`qs[j] >> 4`) encode weights `16..32`. Each unsigned nibble `u in 0..=15`
/// represents signed integer `u - 8` in `[-8, +7]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockQ4_0 {
    pub scale: u16,
    pub qs: [u8; 16],
}

const _: () = assert!(core::mem::size_of::<BlockQ4_0>() == 18);
const _: () = assert!(core::mem::align_of::<BlockQ4_0>() == 2);

/// 32-element signed int8 activation block for the `W4A8_SDOT` path.
///
/// Stores `sum_q = sum_{t=0..31} qs[t]` alongside `scale` so the NEON `SDOT`
/// microkernel folds the `-8` nibble bias via a single vector subtraction
/// (`dots - 8 * sum_q`) instead of 8 per-row byte subtractions.
#[repr(C, align(4))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlockQ8_0 {
    pub scale: f32,
    pub sum_q: i32,
    pub qs: [i8; 32],
}

const _: () = assert!(core::mem::size_of::<BlockQ8_0>() == 40);
const _: () = assert!(core::mem::align_of::<BlockQ8_0>() == 4);

/// Byte stride of one 4-row panel in `sm8250_w4` layout for row width `k`.
///
/// Layout per 4-row panel (`nb = k / 32`):
/// - `[0 .. nb * 64)`: 64-byte cache-line blocks of `[[u8; 16]; 4]` nibbles
/// - `[nb * 64 .. nb * 64 + nb * 8)`: contiguous `[u16; 4]` f16 scales per block
/// - Zero-padded to a 64-byte boundary (0 padding whenever `k % 256 == 0`).
#[inline]
pub const fn sm8250_w4_panel_bytes(k: usize) -> Option<usize> {
    if !k.is_multiple_of(QK4_0) {
        return None;
    }
    let nb = k / QK4_0;
    let raw = match nb.checked_mul(72) {
        Some(v) => v,
        None => return None,
    };
    let rem = raw % SM8250_W4_PANEL_ALIGN;
    if rem == 0 {
        Some(raw)
    } else {
        raw.checked_add(SM8250_W4_PANEL_ALIGN - rem)
    }
}

/// Total byte size of a repacked `sm8250_w4` weight buffer for shape `[n, k]`.
#[inline]
pub const fn sm8250_w4_bytes(n: usize, k: usize) -> Option<usize> {
    let panel = match sm8250_w4_panel_bytes(k) {
        Some(v) => v,
        None => return None,
    };
    if n == 0 {
        return Some(0);
    }
    let panels = match n.checked_add(SM8250_W4_PANEL_ROWS - 1) {
        Some(v) => v / SM8250_W4_PANEL_ROWS,
        None => return None,
    };
    panels.checked_mul(panel)
}

#[inline]
pub(crate) fn span_2d(rows: usize, cols: usize, ld: usize) -> Result<usize, Error> {
    if rows == 0 || cols == 0 {
        return Ok(0);
    }
    if ld < cols {
        return Err(Error::InvalidLayout);
    }
    (rows - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(cols))
        .ok_or(Error::InvalidLayout)
}

/// Deterministic `no_std` round-to-nearest, ties-to-even for bounded floats
/// returning an `i32`.
#[inline]
pub(crate) fn round_ties_even_i32(x: f32) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let clamped = x.clamp(-2_147_483_520.0, 2_147_483_520.0);
    let neg = clamped < 0.0;
    let a = if neg { -clamped } else { clamped };
    let floor = a as u32;
    let frac = a - (floor as f32);
    let rounded = if frac > 0.5 || (frac == 0.5 && (floor & 1) != 0) {
        floor.saturating_add(1)
    } else {
        floor
    };
    if neg {
        -(rounded as i32)
    } else {
        rounded as i32
    }
}

#[inline]
fn quantize_q4_0_block(src: &[f32; QK4_0]) -> BlockQ4_0 {
    let mut amax = 0.0f32;
    let mut max_signed = 0.0f32;
    for &v in src {
        if !v.is_finite() {
            continue;
        }
        let av = if v < 0.0 { -v } else { v };
        if av > amax {
            amax = av;
            max_signed = v;
        }
    }
    let scale = narrow((max_signed / -8.0).clamp(-65504., 65504.));
    let d = widen(scale);
    if !d.is_finite() || d == 0.0 {
        return BlockQ4_0 {
            scale: 0,
            qs: [0x88; 16],
        };
    }
    let inv_d = 1.0 / d;
    let mut qs = [0u8; 16];
    for j in 0..16 {
        let q0 = (round_ties_even_i32(src[j] * inv_d).clamp(-8, 7) + 8) as u8;
        let q1 = (round_ties_even_i32(src[j + 16] * inv_d).clamp(-8, 7) + 8) as u8;
        qs[j] = (q0 & 0x0F) | (q1 << 4);
    }
    BlockQ4_0 { scale, qs }
}

pub(crate) fn pack_f32_to_q4_0_uninit(
    src: &[f32],
    n: usize,
    k: usize,
    dst: &mut [MaybeUninit<BlockQ4_0>],
) -> Result<(), Error> {
    if !k.is_multiple_of(QK4_0) {
        return Err(Error::InvalidLayout);
    }
    let need_src = n.checked_mul(k).ok_or(Error::InvalidLayout)?;
    let nb = k / QK4_0;
    let need_dst = n.checked_mul(nb).ok_or(Error::InvalidLayout)?;
    if src.len() < need_src || dst.len() < need_dst {
        return Err(Error::ShortBuffer);
    }
    for (out, x) in dst.iter_mut().zip(src[..need_src].chunks_exact(32)) {
        out.write(quantize_q4_0_block(x.try_into().unwrap()));
    }
    Ok(())
}
/// Pack row-major FP32 weights `[n, k]` into GGUF-compatible [`BlockQ4_0`] blocks.
pub fn pack_f32_to_q4_0(
    src: &[f32],
    n: usize,
    k: usize,
    dst: &mut [BlockQ4_0],
) -> Result<(), Error> {
    pack_f32_to_q4_0_uninit(src, n, k, output(dst))
}

#[inline]
fn write_bytes_uninit(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
    for (d, &b) in dst.iter_mut().zip(src.iter()) {
        d.write(b);
    }
}

#[inline]
fn fill_bytes_uninit(dst: &mut [MaybeUninit<u8>], val: u8) {
    for d in dst.iter_mut() {
        d.write(val);
    }
}

fn pack_panels(
    n: usize,
    k: usize,
    dst: &mut [MaybeUninit<u8>],
    mut block: impl FnMut(usize) -> BlockQ4_0,
) -> Result<(), Error> {
    let panel_bytes = sm8250_w4_panel_bytes(k).ok_or(Error::InvalidLayout)?;
    let need = sm8250_w4_bytes(n, k).ok_or(Error::InvalidLayout)?;
    if dst.len() < need {
        return Err(Error::ShortBuffer);
    }
    if k == 0 {
        return Ok(());
    }
    let nb = k / 32;
    for (p, panel) in dst[..need].chunks_exact_mut(panel_bytes).enumerate() {
        for b in 0..nb {
            for r in 0..4 {
                let row = p * 4 + r;
                let q = if row < n {
                    block(row * nb + b)
                } else {
                    BlockQ4_0 {
                        scale: 0,
                        qs: [0x88; 16],
                    }
                };
                let off = b * 64 + r * 16;
                let s = nb * 64 + b * 8 + r * 2;
                write_bytes_uninit(&mut panel[off..off + 16], &q.qs);
                write_bytes_uninit(&mut panel[s..s + 2], &q.scale.to_le_bytes());
            }
        }
        fill_bytes_uninit(&mut panel[nb * 72..], 0);
    }
    Ok(())
}
pub(crate) fn repack_q4_0_to_sm8250_w4_uninit(
    src: &[BlockQ4_0],
    n: usize,
    k: usize,
    dst: &mut [MaybeUninit<u8>],
) -> Result<(), Error> {
    if src.len() < n.checked_mul(k / 32).ok_or(Error::InvalidLayout)? {
        return Err(Error::ShortBuffer);
    }
    pack_panels(n, k, dst, |i| src[i])
}
/// Repack GGUF [`BlockQ4_0`] weights `[n, k]` into the 4-row-interleaved,
/// 64-byte-aligned `sm8250_w4` panel layout.
pub fn repack_q4_0_to_sm8250_w4(
    src: &[BlockQ4_0],
    n: usize,
    k: usize,
    dst: &mut [u8],
) -> Result<(), Error> {
    repack_q4_0_to_sm8250_w4_uninit(src, n, k, output(dst))
}

pub(crate) fn pack_f32_to_w4a16_uninit(
    src: &[f32],
    n: usize,
    k: usize,
    dst: &mut [MaybeUninit<u8>],
) -> Result<(), Error> {
    if src.len() < n.checked_mul(k).ok_or(Error::InvalidLayout)? {
        return Err(Error::ShortBuffer);
    }
    pack_panels(n, k, dst, |i| {
        quantize_q4_0_block(src[i * 32..][..32].try_into().unwrap())
    })
}
/// Directly pack row-major FP32 weights `[n, k]` into the `sm8250_w4` layout
/// in one pass without intermediate heap allocation.
pub fn pack_f32_to_w4a16(src: &[f32], n: usize, k: usize, dst: &mut [u8]) -> Result<(), Error> {
    pack_f32_to_w4a16_uninit(src, n, k, output(dst))
}

/// Dequantize a row of [`BlockQ4_0`] blocks to FP32.
pub fn dequantize_q4_0(src: &[BlockQ4_0], dst: &mut [f32]) -> Result<(), Error> {
    let need = src.len().checked_mul(QK4_0).ok_or(Error::InvalidLayout)?;
    if dst.len() < need {
        return Err(Error::ShortBuffer);
    }
    for (b, blk) in src.iter().enumerate() {
        let d = widen(blk.scale);
        let base = b * QK4_0;
        for j in 0..16 {
            let byte = blk.qs[j];
            dst[base + j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
            dst[base + j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn quantize_f32_block_q8_0(src: &[f32; QK4_0]) -> BlockQ8_0 {
    let mut amax = 0.0f32;
    for &v in src {
        if !v.is_finite() {
            continue;
        }
        let av = if v < 0.0 { -v } else { v };
        if av > amax {
            amax = av;
        }
    }
    if amax == 0.0 {
        return BlockQ8_0::default();
    }
    let scale = amax / 127.0;
    let inv = 127.0 / amax;
    let mut qs = [0i8; QK4_0];
    let mut sum_q = 0i32;
    for t in 0..QK4_0 {
        let v = if src[t].is_finite() { src[t] } else { 0.0 };
        let q = round_ties_even_i32(if inv.is_finite() {
            v * inv
        } else {
            (v / amax) * 127.
        })
        .clamp(-127, 127);
        qs[t] = q as i8;
        sum_q += q;
    }
    BlockQ8_0 { scale, sum_q, qs }
}

/// Quantize a contiguous slice of FP32 activations (length multiple of 32) to [`BlockQ8_0`].
pub fn quantize_f32_to_q8_0(src: &[f32], dst: &mut [BlockQ8_0]) -> Result<(), Error> {
    if !src.len().is_multiple_of(QK4_0) {
        return Err(Error::InvalidLayout);
    }
    let nb = src.len() / QK4_0;
    if dst.len() < nb {
        return Err(Error::ShortBuffer);
    }
    for (out, x) in dst.iter_mut().zip(src.chunks_exact(32)) {
        *out = quantize_f32_block_q8_0(x.try_into().unwrap());
    }
    Ok(())
}
pub(crate) fn quantize_f16_to_q8_0_uninit(
    src: &[u16],
    dst: &mut [MaybeUninit<BlockQ8_0>],
) -> Result<(), Error> {
    if !src.len().is_multiple_of(QK4_0) {
        return Err(Error::InvalidLayout);
    }
    let nb = src.len() / QK4_0;
    if dst.len() < nb {
        return Err(Error::ShortBuffer);
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            crate::neon_w4::quantize_f16_to_q8_0_neon(src, &mut dst[..nb]);
        }
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut buf = [0.0f32; QK4_0];
        for b in 0..nb {
            let base = b * QK4_0;
            for t in 0..QK4_0 {
                buf[t] = widen(src[base + t]);
            }
            dst[b].write(quantize_f32_block_q8_0(&buf));
        }
        Ok(())
    }
}

/// Quantize a contiguous slice of IEEE binary16 activations (length multiple of 32) to [`BlockQ8_0`].
pub fn quantize_f16_to_q8_0(src: &[u16], dst: &mut [BlockQ8_0]) -> Result<(), Error> {
    quantize_f16_to_q8_0_uninit(src, output(dst))
}

/// The activation stride is in elements (blocks for prequantized Q8).
#[derive(Clone, Copy)]
pub struct Projection {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldc: usize,
}
#[derive(Clone, Copy)]
pub enum Weights<'a> {
    Raw(&'a [BlockQ4_0]),
    Packed(&'a [u8]),
}
#[derive(Clone, Copy)]
pub enum Activation<'a> {
    /// Use FP16 dot products with FP32 accumulation across groups.
    Half(&'a [u16]),
    /// Quantize each activation group once, with bounded stack usage.
    Quantize(&'a [u16]),
    /// Prequantized input. Each sum_q must equal the sum of its 32 signed bytes.
    Q8(&'a [BlockQ8_0]),
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Auto,
    Scalar,
    /// Compare SCVTF with the exponent injection decoder for Half.
    Convert,
    Exponent,
    /// Compare explicit signed nibble subtraction with activation-sum folding for Q8.
    Subtract,
    Fold,
}

impl Weights<'_> {
    fn block(self, j: usize, b: usize, nb: usize) -> BlockQ4_0 {
        match self {
            Self::Raw(x) => x[j * nb + b],
            Self::Packed(x) => {
                let p = &x[j / 4 * sm8250_w4_panel_bytes(nb * 32).unwrap()..];
                let s = nb * 64 + b * 8 + j % 4 * 2;
                BlockQ4_0 {
                    scale: u16::from_le_bytes([p[s], p[s + 1]]),
                    qs: p[b * 64 + j % 4 * 16..][..16].try_into().unwrap(),
                }
            }
        }
    }
}

impl Projection {
    pub fn run(
        self,
        a: Activation<'_>,
        w: Weights<'_>,
        c: &mut [f32],
        mode: Kernel,
    ) -> Result<(), Error> {
        self.compute(a, w, output(c), mode)
    }
    pub(crate) fn compute(
        self,
        a: Activation<'_>,
        w: Weights<'_>,
        c: &mut [MaybeUninit<f32>],
        mode: Kernel,
    ) -> Result<(), Error> {
        let Self { m, n, k, lda, ldc } = self;
        if !k.is_multiple_of(32) {
            return Err(Error::InvalidLayout);
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        if c.len() < span_2d(m, n, ldc)? {
            return Err(Error::ShortBuffer);
        }
        if k == 0 {
            for i in 0..m {
                c[i * ldc..][..n].fill(MaybeUninit::new(0.));
            }
            return Ok(());
        }
        let nb = k / 32;
        let short = match w {
            Weights::Raw(x) => x.len() < n.checked_mul(nb).ok_or(Error::InvalidLayout)?,
            Weights::Packed(x) => x.len() < sm8250_w4_bytes(n, k).ok_or(Error::InvalidLayout)?,
        };
        let (len, width) = match a {
            Activation::Half(x) | Activation::Quantize(x) => (x.len(), k),
            Activation::Q8(x) => (x.len(), nb),
        };
        if short || len < span_2d(m, width, lda)? {
            return Err(Error::ShortBuffer);
        }
        match a {
            Activation::Quantize(x) => self.quantized(x, w, c, mode),
            Activation::Half(x) => {
                // At most four products of magnitude <= 8*1024 per half lane. Scan once,
                // outside the panel loop. Larger activations use FP32 even for zero scales.
                let mode = if mode != Kernel::Scalar
                    && (0..m).any(|i| x[i * lda..][..k].iter().any(|v| v & 0x7fff > 0x6400))
                {
                    Kernel::Scalar
                } else {
                    mode
                };
                self.tile(a, w, c, mode, 0, nb);
                Ok(())
            }
            Activation::Q8(_) => {
                self.tile(a, w, c, mode, 0, nb);
                Ok(())
            }
        }
    }

    #[inline(never)]
    fn quantized(
        self,
        x: &[u16],
        w: Weights<'_>,
        c: &mut [MaybeUninit<f32>],
        mode: Kernel,
    ) -> Result<(), Error> {
        // 5 KiB of scratch for up to four tokens. Preserve the FP32 running sum
        // across K slices, including for the last partial panel.
        let mut scratch = [MaybeUninit::uninit(); 128];
        for i in (0..self.m).step_by(4) {
            let m = (self.m - i).min(4);
            let stride = 128 / m;
            for b in (0..self.k / 32).step_by(stride) {
                let count = (self.k / 32 - b).min(stride);
                for t in 0..m {
                    quantize_f16_to_q8_0_uninit(
                        &x[(i + t) * self.lda + b * 32..][..count * 32],
                        &mut scratch[t * count..][..count],
                    )?;
                }
                // SAFETY: all m contiguous rows of count blocks were written above.
                let q = unsafe { core::slice::from_raw_parts(scratch.as_ptr().cast(), m * count) };
                Self {
                    m,
                    lda: count,
                    ..self
                }
                .tile(Activation::Q8(q), w, &mut c[i * self.ldc..], mode, b, count);
            }
        }
        Ok(())
    }
    fn tile(
        self,
        a: Activation<'_>,
        w: Weights<'_>,
        c: &mut [MaybeUninit<f32>],
        mode: Kernel,
        start: usize,
        count: usize,
    ) {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if mode != Kernel::Scalar {
            let caps = W4Caps::detect();
            // SAFETY: compute checked full spans and features. In sliced mode only
            // activation rows are shortened. The weights keep their full K stride.
            unsafe {
                match a {
                    Activation::Half(x) if caps.fp16 => {
                        return crate::neon_w4::half(self, x, w, c, mode)
                    }
                    Activation::Q8(x) if caps.dotprod => {
                        return crate::neon_w4::dot(self, x, w, c, mode, start, count)
                    }
                    _ => {}
                }
            }
        }
        let _ = mode;
        for i in 0..self.m {
            for j in 0..self.n {
                let dst = &mut c[i * self.ldc + j];
                // SAFETY: only quantized() continues an already written output tile.
                let mut acc = if start == 0 {
                    0.
                } else {
                    unsafe { dst.assume_init() }
                };
                for b in 0..count {
                    let block = w.block(j, start + b, self.k / 32);
                    let scale = widen(block.scale);
                    let q = |p: usize| ((block.qs[p % 16] >> (p / 16 * 4)) & 15) as i32 - 8;
                    match a {
                        Activation::Half(x) => {
                            let mut sum = 0.;
                            for p in 0..32 {
                                sum = fma32(widen(x[i * self.lda + b * 32 + p]), q(p) as f32, sum);
                            }
                            acc = fma32(sum, scale, acc);
                        }
                        Activation::Q8(x) => {
                            let v = &x[i * self.lda + b];
                            let sum: i32 = (0..32).map(|p| q(p) * i32::from(v.qs[p])).sum();
                            acc = fma32(sum as f32, scale * v.scale, acc);
                        }
                        Activation::Quantize(_) => unreachable!(),
                    }
                }
                dst.write(acc);
            }
        }
    }
}
