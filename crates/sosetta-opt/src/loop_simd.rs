// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Match an entire AAPCS64 leaf (including the zero-count edge and return).
//! x0, x1 point to n=x2 elements, s0/h0 supplies the AXPY multiplier.
//! Ordinary, stable, valid memory, no side entry or hidden alias through a
//! second mapping. Only ABI results and destination elements are live out.
#[path = "kernels.rs"]
mod kernels;
use kernels::*;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Kind {
    I8,
    U8,
    F32,
    F16,
    AxpyF32,
    AxpyF16,
}
#[derive(Debug, Copy, Clone)]
pub struct Target {
    pub dotprod: bool,
    pub fp16: bool,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Reason {
    UnknownLoop,
    MissingFeature,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Upgrade {
    Skipped(Reason),
    Rewritten { kind: Kind, words: &'static [u32] },
}

// The scalar keys fix the two strides, register allocation, latch displacement,
// decrement, early exit and exact memory effects. No wildcard instructions.
const PATTERNS: [(Kind, &[u32], &[u32]); 6] = [
    (Kind::I8, I8_SCALAR, I8_SIMD),
    (Kind::U8, U8_SCALAR, U8_SIMD),
    (Kind::F32, F32_SCALAR, F32_SIMD),
    (Kind::F16, F16_SCALAR, F16_SIMD),
    (Kind::AxpyF32, AXPYF32_SCALAR, AXPYF32_SIMD),
    (Kind::AxpyF16, AXPYF16_SCALAR, AXPYF16_SIMD),
];
/// Canonical scalar source for synthetic code producers and differential tests.
pub fn scalar(kind: Kind) -> &'static [u32] {
    PATTERNS.iter().find(|p| p.0 == kind).unwrap().1
}
/// Dot inputs are read-only. FP reductions check for exact sums of signed
/// unit products (including zero) before reordering. Otherwise they execute
/// the sequential FMADD loop. AXPY checks both half-open byte ranges before
/// the first store. Every FP kernel checks FPCR before using vector arithmetic.
pub fn upgrade_hot_loop(code: &[u32], target: Target) -> Upgrade {
    let Some(&(kind, _, words)) = PATTERNS.iter().find(|p| p.1 == code) else {
        return Upgrade::Skipped(Reason::UnknownLoop);
    };
    let supported = match kind {
        Kind::I8 | Kind::U8 => target.dotprod,
        Kind::F16 | Kind::AxpyF16 => target.fp16,
        Kind::F32 | Kind::AxpyF32 => true,
    };
    if !supported {
        return Upgrade::Skipped(Reason::MissingFeature);
    }
    Upgrade::Rewritten { kind, words }
}
