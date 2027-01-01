// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use crate::{float::*, Error, Shape};
use core::mem::MaybeUninit;

pub(crate) trait Real: Copy {
    fn load(self) -> f32;
    fn load_half(self) -> u16;
    fn store(x: f32) -> Self;
}
impl Real for f32 {
    fn load(self) -> f32 {
        self
    }
    fn load_half(self) -> u16 {
        narrow(self)
    }
    fn store(x: f32) -> Self {
        x
    }
}
impl Real for u16 {
    fn load(self) -> f32 {
        widen(self)
    }
    fn load_half(self) -> u16 {
        // Finite binary16 values round-trip through binary32 exactly.
        // Keep the previous conversion for NaNs and infinities (including
        // NaN quieting), but do not convert every finite input twice.
        if self & 0x7c00 == 0x7c00 {
            narrow(widen(self))
        } else {
            self
        }
    }
    fn store(x: f32) -> Self {
        narrow(x)
    }
}

// The reference loop orders reductions identically to the vector tiles.
#[inline]
fn dot<T: Real>(s: Shape, a: &[T], b: &[T], i: usize, j: usize, half: bool) -> f32 {
    if half {
        let mut z = 0;
        for p in 0..s.k {
            z = fma16(a[s.a(i, p)].load_half(), b[s.b(p, j)].load_half(), z)
        }
        widen(z)
    } else {
        let mut z = 0.0;
        for p in 0..s.k {
            z = fma32(a[s.a(i, p)].load(), b[s.b(p, j)].load(), z)
        }
        z
    }
}

// Safety: all logical C cells must be initialized when beta is nonzero.
pub(crate) unsafe fn run<T: Real>(
    s: Shape,
    a: &[T],
    b: &[T],
    c: &mut [MaybeUninit<T>],
    alpha: f32,
    beta: f32,
    half: bool,
    scalar: bool,
) -> Result<(), Error> {
    let read = alpha != 0.0 && s.k != 0;
    s.check(read, [a.len(), b.len(), c.len()])?;
    if s.m == 0 || s.n == 0 || (!read && beta == 1.0) {
        return Ok(());
    }
    let mut write = |i: usize, j: usize, z: f32| {
        let dst = &mut c[i * s.ldc + j];
        let product = if read { alpha * z } else { 0.0 };
        let value = if beta == 0.0 {
            product
        } else {
            product + beta * dst.assume_init().load()
        };
        dst.write(T::store(value));
    };
    #[cfg(target_arch = "aarch64")]
    let native_half = read && half && !scalar && crate::w4::W4Caps::detect().fp16;
    // 32x32 output blocks, 4x4 (single) or 4x8 (half) register tiles.
    // For K=128 two single panels plus output occupy 36 KiB.
    for ii in (0..s.m).step_by(32) {
        for jj in (0..s.n).step_by(32) {
            let end_i = (ii + 32).min(s.m);
            let end_j = (jj + 32).min(s.n);
            let mut i = ii;
            while i < end_i {
                let rows = (end_i - i).min(4);
                let mut j = jj;
                while j < end_j {
                    #[cfg(target_arch = "aarch64")]
                    if native_half && end_j - j >= 8 {
                        // Only the u16 entry points request half accumulation.
                        let block = match rows {
                            1 => crate::neon::half::<1, _>(s, a, b, i, j),
                            2 => crate::neon::half::<2, _>(s, a, b, i, j),
                            3 => crate::neon::half::<3, _>(s, a, b, i, j),
                            _ => crate::neon::half::<4, _>(s, a, b, i, j),
                        };
                        for (r, line) in block[..rows].iter().enumerate() {
                            for (l, &x) in line.iter().enumerate() {
                                write(i + r, j + l, widen(x))
                            }
                        }
                        j += 8;
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if read && !scalar && !half && !s.tb && end_j - j >= 4 {
                        let block = match rows {
                            1 => crate::neon::single::<1, _>(s, a, b, i, j),
                            2 => crate::neon::single::<2, _>(s, a, b, i, j),
                            3 => crate::neon::single::<3, _>(s, a, b, i, j),
                            _ => crate::neon::single::<4, _>(s, a, b, i, j),
                        };
                        for (r, line) in block[..rows].iter().enumerate() {
                            for (l, &x) in line.iter().enumerate() {
                                write(i + r, j + l, x)
                            }
                        }
                        j += 4;
                        continue;
                    }
                    for r in i..i + rows {
                        write(r, j, if read { dot(s, a, b, r, j, half) } else { 0.0 })
                    }
                    j += 1;
                }
                i += rows;
            }
        }
    }
    let _ = scalar;
    Ok(())
}

pub(crate) fn output<T>(c: &mut [T]) -> &mut [MaybeUninit<T>] {
    // MaybeUninit has identical layout. Kernels only write initialized cells.
    unsafe { core::slice::from_raw_parts_mut(c.as_mut_ptr().cast(), c.len()) }
}

pub fn sgemm(
    s: Shape,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    alpha: f32,
    beta: f32,
    scalar: bool,
) -> Result<(), Error> {
    unsafe { run(s, a, b, output(c), alpha, beta, false, scalar) }
}
pub fn hgemm(
    s: Shape,
    a: &[u16],
    b: &[u16],
    c: &mut [u16],
    alpha: f32,
    beta: f32,
    accumulate_f32: bool,
    scalar: bool,
) -> Result<(), Error> {
    unsafe { run(s, a, b, output(c), alpha, beta, !accumulate_f32, scalar) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_load_matches_previous_round_trip_for_every_encoding() {
        for bits in 0..=u16::MAX {
            assert_eq!(bits.load_half(), narrow(widen(bits)), "{bits:04x}");
        }
    }
}
