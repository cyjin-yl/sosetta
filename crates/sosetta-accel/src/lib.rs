// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#![no_std]
//! SM8250 kernels. Compile-time and runtime target features select the available paths.
#[cfg(all(feature = "std", target_arch = "aarch64", not(target_os = "none")))]
extern crate std;
pub mod amx_block;
pub mod blur;
pub mod ffi;
pub mod float;
mod gemm;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_w4;
mod quant;
pub mod w4;

pub use gemm::{hgemm, sgemm};
pub use quant::{igemm, Quant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidLayout,
    ShortBuffer,
    InvalidMode,
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub ta: bool,
    pub tb: bool,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
}
impl Shape {
    pub fn dense(m: usize, n: usize, k: usize) -> Self {
        Self {
            m,
            n,
            k,
            ta: false,
            tb: false,
            lda: k,
            ldb: n,
            ldc: n,
        }
    }
    pub(crate) fn sizes(self, read: bool) -> Result<[usize; 3], Error> {
        fn span(r: usize, c: usize, ld: usize, trans: bool) -> Result<usize, Error> {
            let (r, c) = if trans { (c, r) } else { (r, c) };
            if ld < c {
                return Err(Error::InvalidLayout);
            }
            (r - 1)
                .checked_mul(ld)
                .and_then(|v| v.checked_add(c))
                .ok_or(Error::InvalidLayout)
        }
        if self.m == 0 || self.n == 0 {
            return Ok([0; 3]);
        }
        let c = span(self.m, self.n, self.ldc, false)?;
        if !read || self.k == 0 {
            return Ok([0, 0, c]);
        }
        Ok([
            span(self.m, self.k, self.lda, self.ta)?,
            span(self.k, self.n, self.ldb, self.tb)?,
            c,
        ])
    }
    fn check(self, read: bool, lens: [usize; 3]) -> Result<(), Error> {
        if self
            .sizes(read)?
            .iter()
            .zip(lens)
            .any(|(&need, len)| need > len)
        {
            return Err(Error::ShortBuffer);
        }
        Ok(())
    }
    #[inline]
    fn a(self, i: usize, p: usize) -> usize {
        if self.ta {
            p * self.lda + i
        } else {
            i * self.lda + p
        }
    }
    #[inline]
    fn b(self, p: usize, j: usize) -> usize {
        if self.tb {
            j * self.ldb + p
        } else {
            p * self.ldb + j
        }
    }
}
