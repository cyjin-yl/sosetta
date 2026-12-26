// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use crate::{
    reloc::{Plan, NOP},
    Error, Image, Region,
};

/// Explicit target contract. No folding on machines enforcing either feature.
#[derive(Clone, Copy)]
pub struct Features {
    pub pauth: bool,
    pub bti: bool,
}
#[derive(Debug)]
pub struct Fold {
    pub image: Image,
    pub eliminated: usize,
    /// Net saving including any required alignment before the literal pool.
    pub bytes_saved: usize,
}
fn redundant(w: u32) -> bool {
    matches!(
        w,
        NOP | 0xd50320ff
            | 0xd503231f
            | 0xd503233f
            | 0xd503235f
            | 0xd503237f
            | 0xd503239f
            | 0xd50323bf
            | 0xd50323df
            | 0xd50323ff
            | 0xd503241f
            | 0xd503245f
            | 0xd503249f
            | 0xd50324df
    )
}
pub fn fold_redundant_pauth(r: Region, features: Features) -> Result<Fold, Error> {
    if features.pauth || features.bti {
        return Err(Error::Unsupported);
    }
    let mut plan = Plan::new(r)?;
    for (i, &w) in r.code.iter().enumerate() {
        plan.map[i] = plan.words.len();
        if !redundant(w) {
            plan.words.push(w)
        }
    }
    let image = plan.finish()?;
    Ok(Fold {
        eliminated: r.code.len() - image.code_words,
        bytes_saved: (r.code.len() + r.pool.len() - image.words.len()) * 4,
        image,
    })
}
