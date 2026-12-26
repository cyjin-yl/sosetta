// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use crate::{
    reloc::{Op, Plan, NOP},
    Error, Image, Region,
};
use alloc::{vec, vec::Vec};

#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub start: usize,
    pub count: u64,
}
#[derive(Debug)]
pub struct Layout {
    pub image: Image,
    pub inverted: usize,
    pub padding_bytes: usize,
    pub bridges: usize,
}

fn inversion(w: u32) -> Option<u32> {
    if w >> 24 == 0x54 {
        (w & 15 < 14).then_some(1)
    } else {
        Some(1 << 24)
    }
}

/// A preheader may execute padding only if it cannot itself be in a cycle.
/// Suppress padding in functions with calls (implicit return edges).
fn preheader(edges: &[[Option<usize>; 2]], pre: usize, header: usize) -> bool {
    let mut seen = vec![false; edges.len()];
    let mut stack = Vec::new();
    let mut cyclic = |root: usize| {
        seen.fill(false);
        stack.clear();
        stack.push(root);
        while let Some(b) = stack.pop() {
            if seen[b] {
                continue;
            }
            seen[b] = true;
            for &t in edges[b].iter().flatten() {
                if t == root {
                    return true;
                }
                stack.push(t);
            }
        }
        false
    };
    cyclic(header) && !cyclic(pre)
}

/// Profile starts in original word order. All targets and all instructions
/// following a terminator must start a block. Extra splits are allowed except
/// inside page pairs. The entry block remains first.
pub fn layout(r: Region, blocks: &[Block], hot: u64, max_pad: usize) -> Result<Layout, Error> {
    let mut p = Plan::new(r)?;
    let n = r.code.len();
    if blocks.first().map(|b| b.start) != Some(0)
        || blocks.last().unwrap().start >= n
        || blocks.windows(2).any(|w| w[0].start >= w[1].start)
    {
        return Err(Error::BadProfile);
    }
    let end = |b: usize| blocks.get(b + 1).map_or(n, |next| next.start);
    let mut calls = false;
    let mut edges = Vec::with_capacity(blocks.len());
    for (b, block) in blocks.iter().enumerate() {
        let last = end(b) - 1;
        if matches!(p.ops[block.start], Op::Low) {
            return Err(Error::SplitPair);
        }
        if p.ops[block.start..last]
            .iter()
            .any(|op| matches!(op, Op::Branch { .. } | Op::Ret))
        {
            return Err(Error::BadProfile);
        }
        let fall = p.ops[last].falls().then_some(b + 1);
        let taken = if let Op::Branch { target, link, .. } = p.ops[last] {
            let t = blocks
                .binary_search_by_key(&target, |b| b.start)
                .map_err(|_| Error::BadProfile)?;
            calls |= link;
            (!link).then_some(t)
        } else {
            None
        };
        edges.push([taken, fall]);
    }
    let mut ranked: Vec<_> = (0..blocks.len()).collect();
    ranked.sort_unstable_by_key(|&i| (core::cmp::Reverse(blocks[i].count), i));
    let mut order = Vec::with_capacity(blocks.len());
    let mut placed = vec![false; blocks.len()];
    for &seed in core::iter::once(&0).chain(ranked.iter()) {
        if placed[seed] {
            continue;
        }
        let mut b = seed;
        loop {
            order.push(b);
            placed[b] = true;
            let Some(&next) = edges[b]
                .iter()
                .flatten()
                .filter(|&&s| !placed[s] && (blocks[s].count >= hot || blocks[b].count < hot))
                .max_by_key(|&&s| blocks[s].count)
            else {
                break;
            };
            b = next;
        }
    }
    let mut inverted = 0;
    let mut padding_bytes = 0;
    for (pos, &b) in order.iter().enumerate() {
        let next = order.get(pos + 1).copied();
        let last = end(b) - 1;
        let [taken, mut fall] = edges[b];
        for i in blocks[b].start..=last {
            p.map[i] = p.words.len();
            p.words.push(r.code[i]);
        }
        if let (Some(t), Some(f)) = (taken, fall) {
            if next == Some(t) && t != f {
                if let Some(mask) = inversion(r.code[last]) {
                    p.words[p.map[last]] ^= mask;
                    if let Op::Branch { target, .. } = &mut p.ops[last] {
                        *target = blocks[f].start;
                    }
                    fall = Some(t);
                    inverted += 1;
                }
            }
        }
        if let Some(f) = fall {
            if Some(f) != next {
                p.bridges.push((p.words.len(), blocks[f].start));
                p.words.push(0x14000000);
            } else if !calls && blocks[b].count < hot && blocks[f].count >= hot {
                let bytes = (r.base as usize)
                    .wrapping_add(p.words.len() * 4)
                    .wrapping_neg()
                    & 15;
                if bytes != 0 && bytes <= max_pad && preheader(&edges, b, f) {
                    p.words.resize(p.words.len() + bytes / 4, NOP);
                    padding_bytes += bytes;
                }
            }
        }
    }
    let bridges = p.bridges.len();
    Ok(Layout {
        image: p.finish()?,
        inverted,
        padding_bytes,
        bridges,
    })
}
