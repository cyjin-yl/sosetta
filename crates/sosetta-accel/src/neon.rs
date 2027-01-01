// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use crate::{gemm::Real, Shape};
use core::arch::aarch64::*;
use core::arch::asm;

// The AMX layout guarantees two dense K x 16 panels and a 16 x 16
// output. Hold four whole rows in registers across the reduction.
pub unsafe fn outer32(k: usize, y: &[f32], x: &[f32], z: &mut [f32]) {
    for r in (0..16).step_by(4) {
        let mut block = [[vdupq_n_f32(0.0); 4]; 4];
        for p in 0..k {
            let a = vld1q_f32(y.as_ptr().add(16 * p + r));
            for j in 0..4 {
                let b = vld1q_f32(x.as_ptr().add(16 * p + 4 * j));
                block[0][j] = vfmaq_laneq_f32::<0>(block[0][j], b, a);
                block[1][j] = vfmaq_laneq_f32::<1>(block[1][j], b, a);
                block[2][j] = vfmaq_laneq_f32::<2>(block[2][j], b, a);
                block[3][j] = vfmaq_laneq_f32::<3>(block[3][j], b, a);
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                vst1q_f32(z.as_mut_ptr().add(16 * (r + i) + 4 * j), block[i][j]);
            }
        }
    }
}

// Callers check the entire strided spans and only dispatch complete tiles
// with 1..=4 output rows and four contiguous B columns. Unaligned NEON loads are allowed on normal RAM.
#[inline]
pub unsafe fn single<const ROWS: usize, T: Real>(
    s: Shape,
    a: &[T],
    b: &[T],
    i: usize,
    j: usize,
) -> [[f32; 4]; 4] {
    let mut z = [vdupq_n_f32(0.0); 4];
    for p in 0..s.k {
        let pos = s.b(p, j);
        let row = if core::mem::size_of::<T>() == 4 {
            vld1q_f32(b.as_ptr().add(pos).cast())
        } else {
            let values: [f32; 4] = core::array::from_fn(|r| b[pos + r].load());
            vld1q_f32(values.as_ptr())
        };
        for (r, sum) in z[..ROWS].iter_mut().enumerate() {
            *sum = vfmaq_n_f32(*sum, row, a[s.a(i + r, p)].load())
        }
    }
    core::mem::transmute(z)
}

// Safety: checked u16 spans, rows in 1..=4, eight valid output columns,
// and FP16 support. Each lane computes one dot in increasing K order.
#[target_feature(enable = "fp16")]
#[inline]
pub unsafe fn half<const ROWS: usize, T: Real>(
    s: Shape,
    a: &[T],
    b: &[T],
    i: usize,
    j: usize,
) -> [[u16; 8]; 4] {
    let a = a.as_ptr().cast::<u16>();
    let b = b.as_ptr().cast::<u16>();
    let mut z = [vdupq_n_u16(0); 4];
    for p in 0..s.k {
        let row = if s.tb {
            let v: [u16; 8] = core::array::from_fn(|n| *b.add(s.b(p, j + n)));
            vld1q_u16(v.as_ptr())
        } else {
            vld1q_u16(b.add(s.b(p, j)))
        };
        for (r, sum) in z[..ROWS].iter_mut().enumerate() {
            let x = vdupq_n_u16(*a.add(s.a(i + r, p)));
            asm!("fmla {z:v}.8h, {x:v}.8h, {row:v}.8h",
                 z=inout(vreg) *sum, x=in(vreg) x, row=in(vreg) row, options(pure,nomem,nostack));
        }
    }
    core::mem::transmute(z)
}

#[cfg(target_feature = "dotprod")]
#[inline]
pub unsafe fn dots<const SIGNED: bool>(
    rows: [*const u8; 4],
    packed: &[[u8; 16]],
    sums: &mut [[i32; 4]; 4],
) {
    let mut z: [int32x4_t; 4] = core::mem::transmute(*sums);
    for (p, group) in packed.iter().enumerate() {
        let b = vld1q_u8(group.as_ptr());
        for r in 0..4 {
            let a = vdupq_n_u32(rows[r].add(4 * p).cast::<u32>().read_unaligned());
            if SIGNED {
                asm!("sdot {z:v}.4s, {a:v}.16b, {b:v}.16b",z=inout(vreg) z[r],a=in(vreg) a,b=in(vreg) b,options(pure,nomem,nostack));
            } else {
                asm!("udot {z:v}.4s, {a:v}.16b, {b:v}.16b",z=inout(vreg) z[r],a=in(vreg) a,b=in(vreg) b,options(pure,nomem,nostack));
            }
        }
    }
    *sums = core::mem::transmute(z);
}
