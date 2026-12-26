// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Round-to-nearest, ties-to-even. No libm or half type required.

pub fn widen(h: u16) -> f32 {
    let sign = (h as u32 & 0x8000) << 16;
    let exp = (h >> 10) & 31;
    let frac = (h & 1023) as u32;
    let mag = match exp {
        0 => (frac as f32 * (1.0 / 16777216.0)).to_bits(),
        31 => 0x7f800000 | (frac << 13),
        _ => ((exp as u32 + 112) << 23) | (frac << 13),
    };
    f32::from_bits(sign | mag)
}

pub fn narrow(x: f32) -> u16 {
    round_half(x as f64)
}

fn round_half(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) as u16) & 0x8000;
    let e = ((bits >> 52) & 2047) as i32 - 1023;
    if x.is_nan() {
        return sign | 0x7e00 | ((bits >> 42) as u16 & 1023);
    }
    if e > 15 {
        return sign | 0x7c00;
    }
    if e < -25 {
        return sign;
    }
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    let shift = 42 + (-14 - e).max(0);
    let high = mantissa >> shift;
    let low = mantissa - (high << shift);
    let halfway = 1 << (shift - 1);
    let up = low > halfway || (low == halfway && high & 1 != 0);
    sign | (((e + 14).max(0) as u16) * 1024 + high as u16 + up as u16)
}

pub fn fma16(a: u16, b: u16, c: u16) -> u16 {
    // A half product is exact in double. Round directly to half to avoid
    // losing a tie-breaking addend in an intermediate single conversion.
    round_half(widen(a) as f64 * widen(b) as f64 + widen(c) as f64)
}

#[inline]
pub fn fma32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let out: f32;
        core::arch::asm!("fmadd {s:s}, {a:s}, {b:s}, {c:s}", s=out(vreg) out, a=in(vreg) a, b=in(vreg) b, c=in(vreg) c, options(pure, nomem, nostack));
        out
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // The product is exact. If addition rounded, force the last bit
        // odd in the direction of the TwoSum residual before narrowing.
        let p = a as f64 * b as f64;
        let z = c as f64;
        let s = p + z;
        let v = s - p;
        let error = (p - (s - v)) + (z - v);
        if s.is_finite() && error != 0.0 && s.to_bits() & 1 == 0 {
            let toward_zero = error.is_sign_negative() != s.is_sign_negative();
            let bits = if toward_zero {
                s.to_bits() - 1
            } else {
                s.to_bits() + 1
            };
            f64::from_bits(bits) as f32
        } else {
            s as f32
        }
    }
}
