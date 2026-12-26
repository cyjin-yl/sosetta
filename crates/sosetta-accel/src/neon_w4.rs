// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! AArch64 NEON (`FEAT_FP16` + `FEAT_DOTPROD`) fused register-dequantization
//! microkernels for SM8250 (Snapdragon 870 / Kryo 585).

use crate::w4::{
    quantize_f32_block_q8_0, sm8250_w4_panel_bytes, BlockQ8_0, Kernel, Projection, Weights, QK4_0,
};
use core::{
    arch::{aarch64::*, asm},
    mem::MaybeUninit,
};

/// Baseline ARMv8.0-A NEON FP16 -> Q8_0 block quantization.
#[inline]
pub unsafe fn quantize_f16_to_q8_0_neon(src: &[u16], dst: &mut [MaybeUninit<BlockQ8_0>]) {
    let nb = dst.len();
    let v_min127 = vdupq_n_s8(-127);
    for b in 0..nb {
        let p = src.as_ptr().add(b * QK4_0);
        let h0 = vld1q_u16(p);
        let h1 = vld1q_u16(p.add(8));
        let h2 = vld1q_u16(p.add(16));
        let h3 = vld1q_u16(p.add(24));

        let (f0, f1) = fcvtl_pair(h0);
        let (f2, f3) = fcvtl_pair(h1);
        let (f4, f5) = fcvtl_pair(h2);
        let (f6, f7) = fcvtl_pair(h3);

        let m01 = vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1));
        let m23 = vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3));
        let m45 = vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5));
        let m67 = vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7));
        let m03 = vmaxq_f32(m01, m23);
        let m47 = vmaxq_f32(m45, m67);
        let mall = vmaxq_f32(m03, m47);
        let amax = vmaxvq_f32(mall);

        if !amax.is_finite() {
            let mut tmp = [0.0f32; QK4_0];
            vst1q_f32(tmp.as_mut_ptr(), f0);
            vst1q_f32(tmp.as_mut_ptr().add(4), f1);
            vst1q_f32(tmp.as_mut_ptr().add(8), f2);
            vst1q_f32(tmp.as_mut_ptr().add(12), f3);
            vst1q_f32(tmp.as_mut_ptr().add(16), f4);
            vst1q_f32(tmp.as_mut_ptr().add(20), f5);
            vst1q_f32(tmp.as_mut_ptr().add(24), f6);
            vst1q_f32(tmp.as_mut_ptr().add(28), f7);
            dst[b].write(quantize_f32_block_q8_0(&tmp));
            continue;
        }
        if amax == 0.0 {
            dst[b].write(BlockQ8_0::default());
            continue;
        }

        let scale = amax / 127.0;
        let inv = 127.0 / amax;

        let i0 = vcvtnq_s32_f32(vmulq_n_f32(f0, inv));
        let i1 = vcvtnq_s32_f32(vmulq_n_f32(f1, inv));
        let i2 = vcvtnq_s32_f32(vmulq_n_f32(f2, inv));
        let i3 = vcvtnq_s32_f32(vmulq_n_f32(f3, inv));
        let i4 = vcvtnq_s32_f32(vmulq_n_f32(f4, inv));
        let i5 = vcvtnq_s32_f32(vmulq_n_f32(f5, inv));
        let i6 = vcvtnq_s32_f32(vmulq_n_f32(f6, inv));
        let i7 = vcvtnq_s32_f32(vmulq_n_f32(f7, inv));

        let s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        let s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        let s45 = vcombine_s16(vqmovn_s32(i4), vqmovn_s32(i5));
        let s67 = vcombine_s16(vqmovn_s32(i6), vqmovn_s32(i7));

        let q_lo = vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), v_min127);
        let q_hi = vmaxq_s8(vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)), v_min127);

        let sum_q = (vaddlvq_s8(q_lo) as i32) + (vaddlvq_s8(q_hi) as i32);

        let mut qs = [0i8; QK4_0];
        vst1q_s8(qs.as_mut_ptr(), q_lo);
        vst1q_s8(qs.as_mut_ptr().add(16), q_hi);
        dst[b].write(BlockQ8_0 { scale, sum_q, qs });
    }
}

#[inline(always)]
unsafe fn fcvtl_pair(h: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let lo: float32x4_t;
    let hi: float32x4_t;
    asm!(
        "fcvtl {lo:v}.4s, {h:v}.4h",
        "fcvtl2 {hi:v}.4s, {h:v}.8h",
        h = in(vreg) h,
        lo = out(vreg) lo,
        hi = out(vreg) hi,
        options(pure, nomem, nostack),
    );
    (lo, hi)
}

// A raw tail duplicates its last valid row, and a packed tail already has
// padding. Both use the same arithmetic and store only the requested lanes.
#[derive(Clone, Copy)]
struct Panel {
    q: [*const u8; 4],
    s: *const u8,
}
impl Panel {
    unsafe fn new(w: Weights<'_>, d: Projection, j: usize) -> Self {
        let nb = d.k / 32;
        match w {
            Weights::Packed(p) => {
                let base = p.as_ptr().add(j / 4 * sm8250_w4_panel_bytes(d.k).unwrap());
                Self {
                    q: core::array::from_fn(|r| base.add(16 * r)),
                    s: base.add(nb * 64),
                }
            }
            Weights::Raw(p) => Self {
                q: core::array::from_fn(|r| {
                    p.as_ptr()
                        .add((j + r).min(d.n - 1) * nb)
                        .cast::<u8>()
                        .add(2)
                }),
                s: core::ptr::null(),
            },
        }
    }
    #[inline(always)]
    unsafe fn load<const PACK: bool>(self, b: usize) -> ([uint8x16_t; 4], float32x4_t) {
        let step = if PACK { 64 } else { 18 };
        let ptr = if PACK {
            core::array::from_fn(|r| self.q[0].add(step * b + r * 16))
        } else {
            self.q.map(|p| p.add(step * b))
        };
        if PACK {
            asm!("prfm pldl1strm, [{p}, #512]",p=in(reg)ptr[0],options(nostack,readonly));
        }
        let h = if PACK {
            vreinterpret_u16_u8(vld1_u8(self.s.add(b * 8)))
        } else {
            let scales = ptr.map(|p| p.sub(2).cast::<u16>().read_unaligned());
            vld1_u16(scales.as_ptr())
        };
        let scale: float32x4_t;
        asm!("fcvtl {out:v}.4s, {h:v}.4h",out=out(vreg)scale,h=in(vreg)h,options(pure,nomem,nostack));
        (ptr.map(|p| vld1q_u8(p)), scale)
    }
}

#[inline(always)]
unsafe fn store(c: &mut [MaybeUninit<f32>], j: usize, n: usize, acc: float32x4_t) {
    if n - j >= 4 {
        vst1q_f32(c.as_mut_ptr().add(j).cast(), acc)
    } else {
        let values: [f32; 4] = core::mem::transmute(acc);
        for (out, x) in c[j..n].iter_mut().zip(values) {
            out.write(x);
        }
    }
}

#[inline]
#[target_feature(enable = "fp16")]
unsafe fn halves<const EXP: bool>(v: uint16x8_t) -> uint16x8_t {
    let y: uint16x8_t;
    if EXP {
        let bias = vdupq_n_u16(0x6408);
        asm!("fsub {y:v}.8h, {v:v}.8h, {bias:v}.8h",y=out(vreg)y,v=in(vreg)v,bias=in(vreg)bias,options(pure,nomem,nostack));
    } else {
        asm!("scvtf {y:v}.8h, {v:v}.8h",y=out(vreg)y,v=in(vreg)v,options(pure,nomem,nostack));
    }
    y
}
#[inline]
#[target_feature(enable = "fp16")]
unsafe fn decode<const EXP: bool>(q: uint8x16_t) -> [uint16x8_t; 2] {
    // Half 0x6400 has unit spacing. Inject nibbles as the low byte,
    // subtract 1032 exactly, and leave the results in SIMD registers.
    let (l, h) = if EXP {
        let hi = vdupq_n_u8(0x64);
        (
            vreinterpretq_u16_u8(vzip1q_u8(q, hi)),
            vreinterpretq_u16_u8(vzip2q_u8(q, hi)),
        )
    } else {
        let q = vreinterpretq_s8_u8(vsubq_u8(q, vdupq_n_u8(8)));
        (
            vreinterpretq_u16_s16(vmovl_s8(vget_low_s8(q))),
            vreinterpretq_u16_s16(vmovl_high_s8(q)),
        )
    };
    [halves::<EXP>(l), halves::<EXP>(h)]
}

#[inline]
#[target_feature(enable = "fp16")]
unsafe fn half_product(a: [uint16x8_t; 4], w: [uint16x8_t; 4]) -> float32x4_t {
    let h: uint16x8_t;
    asm!("fmul {h:v}.8h, {a0:v}.8h, {w0:v}.8h",
 "fmla {h:v}.8h, {a1:v}.8h, {w1:v}.8h",
 "fmla {h:v}.8h, {a2:v}.8h, {w2:v}.8h",
 "fmla {h:v}.8h, {a3:v}.8h, {w3:v}.8h",
 h=out(vreg)h,a0=in(vreg)a[0],a1=in(vreg)a[1],a2=in(vreg)a[2],a3=in(vreg)a[3],
 w0=in(vreg)w[0],w1=in(vreg)w[1],w2=in(vreg)w[2],w3=in(vreg)w[3],options(pure,nomem,nostack));
    let (lo, hi) = fcvtl_pair(h);
    vaddq_f32(lo, hi)
}

#[target_feature(enable = "fp16")]
#[inline(never)]
unsafe fn half_tile<const PACK: bool, const EXP: bool, const M: usize>(
    d: Projection,
    a: *const u16,
    p: Panel,
) -> [float32x4_t; M] {
    let mut acc = [vdupq_n_f32(0.); M];
    for b in 0..d.k / 32 {
        let (bytes, scale) = p.load::<PACK>(b);
        let x: [[uint16x8_t; 4]; M] = core::array::from_fn(|t| {
            core::array::from_fn(|l| vld1q_u16(a.add(t * d.lda + b * 32 + l * 8)))
        });
        let mut sums = [[vdupq_n_f32(0.); 4]; M];
        for r in 0..4 {
            let [w0, w1] = decode::<EXP>(vandq_u8(bytes[r], vdupq_n_u8(15)));
            let [w2, w3] = decode::<EXP>(vshrq_n_u8::<4>(bytes[r]));
            for t in 0..M {
                sums[t][r] = half_product(x[t], [w0, w1, w2, w3]);
            }
        }
        for t in 0..M {
            let [a, b, c, e] = sums[t];
            let sum = vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, e));
            acc[t] = vfmaq_f32(acc[t], sum, scale);
        }
    }
    acc
}

#[target_feature(enable = "fp16")]
pub(super) unsafe fn half(
    d: Projection,
    x: &[u16],
    w: Weights<'_>,
    c: &mut [MaybeUninit<f32>],
    mode: Kernel,
) {
    for i in (0..d.m).step_by(2) {
        for j in (0..d.n).step_by(4) {
            let p = Panel::new(w, d, j);
            let a = x.as_ptr().add(i * d.lda);
            macro_rules! tile {
                ($m:literal) => {
                    match (matches!(w, Weights::Packed(_)), mode != Kernel::Convert) {
                        (true, true) => half_tile::<true, true, $m>(d, a, p),
                        (true, false) => half_tile::<true, false, $m>(d, a, p),
                        (false, true) => half_tile::<false, true, $m>(d, a, p),
                        (false, false) => half_tile::<false, false, $m>(d, a, p),
                    }
                };
            }
            if i + 1 < d.m {
                let [x, y] = tile!(2);
                store(&mut c[i * d.ldc..], j, d.n, x);
                store(&mut c[(i + 1) * d.ldc..], j, d.n, y);
            } else {
                store(&mut c[i * d.ldc..], j, d.n, tile!(1)[0]);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn dot_pair(lo: int8x16_t, hi: int8x16_t, x: int8x16_t, y: int8x16_t) -> int32x4_t {
    let mut sum = vdupq_n_s32(0);
    asm!("sdot {s:v}.4s, {l:v}.16b, {x:v}.16b", "sdot {s:v}.4s, {h:v}.16b, {y:v}.16b",
 s=inout(vreg)sum,l=in(vreg)lo,h=in(vreg)hi,x=in(vreg)x,y=in(vreg)y,options(pure,nomem,nostack));
    sum
}

#[target_feature(enable = "dotprod")]
#[inline(never)]
unsafe fn dot_tile<const PACK: bool, const FOLD: bool, const M: usize>(
    lda: usize,
    a: *const BlockQ8_0,
    p: Panel,
    start: usize,
    count: usize,
    initial: [float32x4_t; M],
) -> [float32x4_t; M] {
    let mut acc = initial;
    if PACK && FOLD && M == 1 {
        acc[0] = packed_dot(a, p, start, count, initial[0]);
        return acc;
    }
    let offset = vdupq_n_u8(if FOLD { 0 } else { 8 });
    for b in 0..count {
        let (bytes, scale) = p.load::<PACK>(start + b);
        let lo = bytes.map(|q| vreinterpretq_s8_u8(vsubq_u8(vandq_u8(q, vdupq_n_u8(15)), offset)));
        let hi = bytes.map(|q| vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(q), offset)));
        for t in 0..M {
            let v = &*a.add(t * lda + b);
            let x = vld1q_s8(v.qs.as_ptr());
            let y = vld1q_s8(v.qs.as_ptr().add(16));
            let [s0, s1, s2, s3] = core::array::from_fn(|r| dot_pair(lo[r], hi[r], x, y));
            let mut sum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            if FOLD {
                sum = vsubq_s32(sum, vdupq_n_s32(v.sum_q << 3));
            }
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(sum), vmulq_n_f32(scale, v.scale));
        }
    }
    acc
}

#[target_feature(enable = "dotprod")]
pub(super) unsafe fn dot(
    d: Projection,
    x: &[BlockQ8_0],
    w: Weights<'_>,
    c: &mut [MaybeUninit<f32>],
    mode: Kernel,
    start: usize,
    count: usize,
) {
    let mut i = 0;
    while i < d.m {
        let batch = if d.m - i >= 4 { 4 } else { 1 };
        for j in (0..d.n).step_by(4) {
            let p = Panel::new(w, d, j);
            let a = x.as_ptr().add(i * d.lda);
            macro_rules! tile {
                ($m:literal) => {{
                    let acc = core::array::from_fn(|t| {
                        if start == 0 {
                            return vdupq_n_f32(0.);
                        }
                        // Only continuation tiles read C. Never read uninitialized padding.
                        let row = &c[(i + t) * d.ldc + j..];
                        if d.n - j >= 4 {
                            vld1q_f32(row.as_ptr().cast())
                        } else {
                            let mut prev = [0.; 4];
                            for r in 0..d.n - j {
                                prev[r] = row[r].assume_init();
                            }
                            vld1q_f32(prev.as_ptr())
                        }
                    });
                    let result = match (
                        matches!(w, Weights::Packed(_)),
                        mode == Kernel::Fold || (mode != Kernel::Subtract && $m == 1),
                    ) {
                        (true, true) => dot_tile::<true, true, $m>(d.lda, a, p, start, count, acc),
                        (true, false) => {
                            dot_tile::<true, false, $m>(d.lda, a, p, start, count, acc)
                        }
                        (false, true) => {
                            dot_tile::<false, true, $m>(d.lda, a, p, start, count, acc)
                        }
                        (false, false) => {
                            dot_tile::<false, false, $m>(d.lda, a, p, start, count, acc)
                        }
                    };
                    for (t, val) in result.into_iter().enumerate() {
                        store(&mut c[(i + t) * d.ldc..], j, d.n, val);
                    }
                }};
            }
            if batch == 4 {
                tile!(4)
            } else {
                tile!(1)
            }
        }
        i += batch;
    }
}
// Keep four independent low/high dot chains in flight. Schedule scale
// conversion and activation bias alongside the integer reductions.
#[target_feature(enable = "dotprod")]
#[inline(never)]
unsafe fn packed_dot(
    a: *const BlockQ8_0,
    p: Panel,
    start: usize,
    count: usize,
    mut acc: float32x4_t,
) -> float32x4_t {
    // count is nonzero. Panel bytes and scales were checked by Projection.
    let q = p.q[0].add(start * 64);
    let scales = p.s.add(start * 8);
    asm!(
 "2:",
 "prfm pldl1strm, [{q}, #512]",
 "ldp q0,q1,[{q}]",
 "ldp q2,q3,[{q}, #32]",
 "add {q},{q},#64",
 "ldr d4,[{s}],#8",
 "ldur q5,[{a},#8]",
 "ldur q6,[{a},#24]",
 "ldr {bias:w},[{a},#4]",
 "ldr s7,[{a}],#40",
 "and v16.16b,v0.16b,{mask:v}.16b",
 "and v17.16b,v1.16b,{mask:v}.16b",
 "and v18.16b,v2.16b,{mask:v}.16b",
 "and v19.16b,v3.16b,{mask:v}.16b",
 "movi v20.4s,#0", "movi v21.4s,#0", "movi v22.4s,#0", "movi v23.4s,#0",
 "neg {bias:w},{bias:w},lsl #3",
 "sdot v20.4s,v16.16b,v5.16b", "ushr v0.16b,v0.16b,#4",
 "sdot v21.4s,v17.16b,v5.16b", "ushr v1.16b,v1.16b,#4",
 "sdot v22.4s,v18.16b,v5.16b", "ushr v2.16b,v2.16b,#4",
 "sdot v23.4s,v19.16b,v5.16b", "ushr v3.16b,v3.16b,#4",
 "fcvtl v4.4s,v4.4h",
 "sdot v20.4s,v0.16b,v6.16b", "sdot v21.4s,v1.16b,v6.16b",
 "sdot v22.4s,v2.16b,v6.16b", "sdot v23.4s,v3.16b,v6.16b",
 "dup v16.4s,{bias:w}", "fmul v4.4s,v4.4s,v7.s[0]",
 "addp v20.4s,v20.4s,v21.4s", "addp v22.4s,v22.4s,v23.4s",
 "subs {count},{count},#1",
 "addp v20.4s,v20.4s,v22.4s", "add v20.4s,v20.4s,v16.4s",
 "scvtf v20.4s,v20.4s", "fmla {acc:v}.4s,v20.4s,v4.4s",
 "b.ne 2b",
 q=inout(reg)q=>_,s=inout(reg)scales=>_,a=inout(reg)a=>_,count=inout(reg)count=>_,
 bias=out(reg)_,mask=in(vreg)vdupq_n_u8(15),acc=inout(vreg)acc,
 out("v0")_,out("v1")_,out("v2")_,out("v3")_,out("v4")_,out("v5")_,out("v6")_,out("v7")_,
 out("v16")_,out("v17")_,out("v18")_,out("v19")_,out("v20")_,out("v21")_,out("v22")_,out("v23")_,
 options(nostack,readonly));
    acc
}
