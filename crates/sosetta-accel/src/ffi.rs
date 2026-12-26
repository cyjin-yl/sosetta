// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! # Safety
//! Every exported function requires live, aligned C objects matching the
//! spans in sosetta_accel.h. Output must be exclusive and initialized when
//! read. The caller owns callback synchronization and feature selection.
use crate::{
    gemm, quant,
    w4::{self, BlockQ4_0, BlockQ8_0, W4Caps, QK4_0},
    Error, Quant, Shape,
};
use core::{
    ffi::c_void,
    mem::{size_of, MaybeUninit},
    slice,
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Layout {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub ta: u32,
    pub tb: u32,
}
impl Layout {
    fn shape(self) -> Result<Shape, Error> {
        let Self {
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            ta,
            tb,
        } = self;
        if ta > 1 || tb > 1 {
            return Err(Error::InvalidMode);
        }
        Ok(Shape {
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            ta: ta != 0,
            tb: tb != 0,
        })
    }
}
#[repr(C)]
pub struct OffloadOps {
    pub min_macs: u64,
    pub context: *mut c_void,
    pub sgemm: Option<
        unsafe extern "C" fn(
            *mut c_void,
            Layout,
            *const f32,
            *const f32,
            *mut f32,
            f32,
            f32,
        ) -> i32,
    >,
}
#[repr(C)]
pub struct QuantParams {
    pub bias: *const i32,
    pub za: i32,
    pub zb: i32,
    pub mul: i32,
    pub min: i32,
    pub max: i32,
    pub shift: u32,
    pub requant: u32,
}

fn validate<T>(p: *const T, n: usize) -> Result<(), Error> {
    if n != 0
        && (p.is_null()
            || !p.is_aligned()
            || n > isize::MAX as usize / size_of::<T>()
            || (p as usize).checked_add(n * size_of::<T>()).is_none())
    {
        Err(Error::InvalidLayout)
    } else {
        Ok(())
    }
}
unsafe fn input<'a, T>(ptr: *const T, n: usize) -> Result<&'a [T], Error> {
    validate(ptr, n)?;
    Ok(if n == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, n)
    })
}
unsafe fn output<'a, T>(ptr: *mut T, n: usize) -> Result<&'a mut [MaybeUninit<T>], Error> {
    validate(ptr, n)?;
    Ok(if n == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(ptr.cast(), n)
    })
}
fn status(result: Result<(), Error>) -> i32 {
    if result.is_ok() {
        0
    } else {
        -1
    }
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_accel_sgemm(
    d: Layout,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    alpha: f32,
    beta: f32,
    ops: *const OffloadOps,
) -> i32 {
    status((|| {
        let s = d.shape()?;
        let [na, nb, nc] = s.sizes(alpha != 0.0)?;
        let (aa, bb) = (input(a, na)?, input(b, nb)?);
        validate(c, nc)?;
        if na != 0 {
            if let Some(op) = ops.as_ref() {
                let macs = (s.m as u64)
                    .saturating_mul(s.n as u64)
                    .saturating_mul(s.k as u64);
                if macs >= op.min_macs {
                    if let Some(call) = op.sgemm {
                        if call(op.context, d, a, b, c, alpha, beta) == 0 {
                            return Ok(());
                        }
                    }
                }
            }
        }
        gemm::run(s, aa, bb, output(c, nc)?, alpha, beta, false, false)
    })())
}
#[no_mangle]
pub unsafe extern "C" fn sosetta_accel_hgemm(
    d: Layout,
    a: *const u16,
    b: *const u16,
    c: *mut u16,
    alpha: f32,
    beta: f32,
    wide: u32,
) -> i32 {
    status((|| {
        if wide > 1 {
            return Err(Error::InvalidMode);
        }
        let s = d.shape()?;
        let [na, nb, nc] = s.sizes(alpha != 0.0)?;
        gemm::run(
            s,
            input(a, na)?,
            input(b, nb)?,
            output(c, nc)?,
            alpha,
            beta,
            wide == 0,
            false,
        )
    })())
}
macro_rules! integer {
    ($name:ident,$ty:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            d: Layout,
            a: *const $ty,
            b: *const $ty,
            c: *mut i32,
            params: *const QuantParams,
        ) -> i32 {
            status((|| {
                let s = d.shape()?;
                let [na, nb, nc] = s.sizes(true)?;
                if nc == 0 {
                    return Ok(());
                }
                let mut q = Quant::default();
                if let Some(v) = params.as_ref() {
                    if v.requant > 1 {
                        return Err(Error::InvalidMode);
                    }
                    q.za = v.za;
                    q.zb = v.zb;
                    if !v.bias.is_null() {
                        q.bias = Some(input(v.bias, s.n)?)
                    }
                    if v.requant != 0 {
                        q.requant = Some((v.mul, v.shift, v.min, v.max))
                    }
                }
                quant::run(s, input(a, na)?, input(b, nb)?, output(c, nc)?, q, false)
            })())
        }
    };
}
integer!(sosetta_accel_igemm_s8, i8);
integer!(sosetta_accel_igemm_u8, u8);

#[no_mangle]
pub unsafe extern "C" fn sosetta_accel_cblas_sgemm(
    order: i32,
    ta: i32,
    tb: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    a: *const f32,
    lda: i32,
    b: *const f32,
    ldb: i32,
    beta: f32,
    c: *mut f32,
    ldc: i32,
) {
    if !matches!(order, 101 | 102)
        || !matches!(ta, 111..=113)
        || !matches!(tb, 111..=113)
        || [m, n, k, lda, ldb, ldc].iter().any(|&x| x < 0)
    {
        return;
    }
    let (m, n, a, b, lda, ldb, ta, tb) = if order == 101 {
        (m, n, a, b, lda, ldb, ta, tb)
    } else {
        (n, m, b, a, ldb, lda, tb, ta)
    };
    let d = Layout {
        m: m as _,
        n: n as _,
        k: k as _,
        ta: (ta != 111) as _,
        tb: (tb != 111) as _,
        lda: lda as _,
        ldb: ldb as _,
        ldc: ldc as _,
    };
    sosetta_accel_sgemm(d, a, b, c, alpha, beta, core::ptr::null());
}
#[no_mangle]
pub unsafe extern "C" fn sosetta_accel_bnns_matmul(
    d: Layout,
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    c: *mut f32,
    ops: *const OffloadOps,
) -> i32 {
    if bias.is_null() || d.m == 0 || d.n == 0 {
        return sosetta_accel_sgemm(d, a, b, c, 1.0, 0.0, ops);
    }
    let Ok(bias) = input(bias, d.n) else {
        return -1;
    };
    let rc = sosetta_accel_sgemm(d, a, b, c, 1.0, 0.0, ops);
    if rc == 0 {
        for i in 0..d.m {
            for (j, x) in bias.iter().enumerate() {
                *c.add(i * d.ldc + j) += *x
            }
        }
    }
    rc
}

#[no_mangle]
pub extern "C" fn sosetta_accel_w4_caps() -> u32 {
    W4Caps::detect().bits()
}

#[no_mangle]
pub extern "C" fn sosetta_accel_sm8250_w4_bytes(n: usize, k: usize) -> usize {
    w4::sm8250_w4_bytes(n, k).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_accel_pack_f32_to_q4_0(
    src: *const f32,
    n: usize,
    k: usize,
    dst: *mut BlockQ4_0,
) -> i32 {
    status((|| {
        if !k.is_multiple_of(QK4_0) {
            return Err(Error::InvalidLayout);
        }
        let need_src = n.checked_mul(k).ok_or(Error::InvalidLayout)?;
        let need_dst = n.checked_mul(k / QK4_0).ok_or(Error::InvalidLayout)?;
        w4::pack_f32_to_q4_0_uninit(input(src, need_src)?, n, k, output(dst, need_dst)?)
    })())
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_accel_repack_q4_0_to_sm8250_w4(
    src: *const BlockQ4_0,
    n: usize,
    k: usize,
    dst: *mut u8,
    dst_bytes: usize,
) -> i32 {
    status((|| {
        let need_dst = w4::sm8250_w4_bytes(n, k).ok_or(Error::InvalidLayout)?;
        if dst_bytes < need_dst {
            return Err(Error::ShortBuffer);
        }
        let need_src = n.checked_mul(k / QK4_0).ok_or(Error::InvalidLayout)?;
        w4::repack_q4_0_to_sm8250_w4_uninit(input(src, need_src)?, n, k, output(dst, need_dst)?)
    })())
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_accel_pack_f32_to_w4a16(
    src: *const f32,
    n: usize,
    k: usize,
    dst: *mut u8,
    dst_bytes: usize,
) -> i32 {
    status((|| {
        let need_dst = w4::sm8250_w4_bytes(n, k).ok_or(Error::InvalidLayout)?;
        if dst_bytes < need_dst {
            return Err(Error::ShortBuffer);
        }
        let need_src = n.checked_mul(k).ok_or(Error::InvalidLayout)?;
        w4::pack_f32_to_w4a16_uninit(input(src, need_src)?, n, k, output(dst, need_dst)?)
    })())
}

#[no_mangle]
pub unsafe extern "C" fn sosetta_accel_quantize_f16_to_q8_0(
    src: *const u16,
    len: usize,
    dst: *mut BlockQ8_0,
) -> i32 {
    status((|| {
        if !len.is_multiple_of(QK4_0) {
            return Err(Error::InvalidLayout);
        }
        let nb = len / QK4_0;
        w4::quantize_f16_to_q8_0_uninit(input(src, len)?, output(dst, nb)?)
    })())
}

macro_rules! raw_projection {
    ($name:ident,$kind:ident) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            m: usize,
            n: usize,
            k: usize,
            a: *const u16,
            lda: usize,
            w: *const BlockQ4_0,
            c: *mut f32,
            ldc: usize,
        ) -> i32 {
            status((|| {
                if !k.is_multiple_of(32) {
                    return Err(Error::InvalidLayout);
                }
                if m == 0 || n == 0 {
                    return Ok(());
                }
                let d = w4::Projection { m, n, k, lda, ldc };
                let weights = w4::Weights::Raw(input(
                    w,
                    n.checked_mul(k / 32).ok_or(Error::InvalidLayout)?,
                )?);
                d.compute(
                    w4::Activation::$kind(input(a, w4::span_2d(m, k, lda)?)?),
                    weights,
                    output(c, w4::span_2d(m, n, ldc)?)?,
                    w4::Kernel::Auto,
                )
            })())
        }
    };
}
raw_projection!(sosetta_accel_gemm_w4a16_q4_0, Half);
raw_projection!(sosetta_accel_gemm_w4a8_sdot_q4_0, Quantize);
macro_rules! packed_projection {
    ($name:ident,$kind:ident,$ty:ty,$group:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            m: usize,
            n: usize,
            k: usize,
            a: *const $ty,
            lda: usize,
            w: *const u8,
            bytes: usize,
            c: *mut f32,
            ldc: usize,
        ) -> i32 {
            status((|| {
                if !k.is_multiple_of(32) {
                    return Err(Error::InvalidLayout);
                }
                if m == 0 || n == 0 {
                    return Ok(());
                }
                let need = w4::sm8250_w4_bytes(n, k).ok_or(Error::InvalidLayout)?;
                if bytes < need {
                    return Err(Error::ShortBuffer);
                }
                let d = w4::Projection { m, n, k, lda, ldc };
                d.compute(
                    w4::Activation::$kind(input(a, w4::span_2d(m, k / $group, lda)?)?),
                    w4::Weights::Packed(input(w, need)?),
                    output(c, w4::span_2d(m, n, ldc)?)?,
                    w4::Kernel::Auto,
                )
            })())
        }
    };
}
packed_projection!(sosetta_accel_gemm_w4a16_sm8250, Half, u16, 1);
packed_projection!(sosetta_accel_gemm_w4a8_sdot_sm8250, Quantize, u16, 1);
packed_projection!(sosetta_accel_gemm_w4a8_sm8250_q8_0, Q8, BlockQ8_0, 32);
