// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#![no_std]
#![forbid(unsafe_code)]
//! Offline A64 rewriting. See docs/AOT_SUPEROPT.md for input contracts.
extern crate alloc;
use alloc::vec::Vec;
pub mod a77_layout;
pub mod loop_simd;
pub mod pauth_fold;
mod reloc;

/// Closed, fully linked region. Code begins at base. Any inline data is a
/// separate, immutable, pointer-free trailing pool. No external entry edges,
/// PC inspection, code-as-data, unwinding metadata or external relocations.
#[derive(Clone, Copy)]
pub struct Region<'a> {
    pub base: u64,
    pub code: &'a [u32],
    pub pool: &'a [u32],
}
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidRegion,
    Indirect,
    Unsupported,
    External,
    OutOfRange,
    SplitPair,
    BadProfile,
}
#[derive(Debug)]
pub struct Image {
    pub words: Vec<u32>,
    pub code_words: usize,
    pub pool_start: usize,
    /// Old code word to new code word, including redirected hint targets.
    pub map: Vec<usize>,
    /// Count of branch instructions whose displacement changed.
    pub relocated_branches: usize,
}
