// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Island pool allocation (single-pool and multi-span zero-slack pools, direct
//! islands and 4-word shared-helper trampolines) and the exclusive-reservation
//! analyses that keep islands out of load-exclusive/store-exclusive windows.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use crate::decode::{decode_exclusive, decode_flow, ExclusiveOp, Flow};
use crate::encode;

pub const GUARD_BYTES: u64 = 16;
pub const ALIGN: u64 = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pool {
    pub segment: String,
    pub vmaddr: u64,
    pub fileoff: u64,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolSpan {
    pub pool: Pool,
    pub section: Option<String>,
    pub used: u64,
}

#[derive(Debug, Clone)]
pub struct SharedHelper {
    pub word: u32,
    pub helper_va: u64,
    pub helper_fileoff: u64,
    pub words: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct PlacedIsland {
    pub island_va: u64,
    pub island_fileoff: u64,
    pub helper_va: Option<u64>,
    pub site_word: u32,
    pub words: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IslandError {
    NoIslandPool,
    PoolExhausted,
    OutOfBranchRange,
}

impl IslandError {
    pub const fn as_str(self) -> &'static str {
        match self {
            IslandError::NoIslandPool => "no_island_pool",
            IslandError::PoolExhausted => "island_pool_exhausted",
            IslandError::OutOfBranchRange => "island_out_of_branch_range",
        }
    }
}

pub struct Allocator {
    /// First pool span (kept for single-pool v1 callers).
    pub pool: Option<Pool>,
    /// All disjoint 4-byte-aligned executable zero-slack spans in priority order.
    pub spans: Vec<PoolSpan>,
    /// Total bytes consumed across all spans.
    pub used: u64,
    /// Primary helper entry per instruction word (first emitted copy).
    pub helpers: BTreeMap<u32, SharedHelper>,
    /// Every emitted helper copy in creation order (including range-replicated copies across >128 MiB spans).
    pub all_helpers: Vec<SharedHelper>,
    /// Islands and trampolines placed so far.
    pub islands: usize,
}

impl Allocator {
    pub fn new(pool: Option<Pool>) -> Self {
        let spans = match &pool {
            Some(p) if p.size >= 4 && (p.vmaddr & 3) == 0 && (p.fileoff & 3) == 0 => {
                vec![PoolSpan { pool: p.clone(), section: None, used: 0 }]
            }
            _ => Vec::new(),
        };
        Self {
            pool,
            spans,
            used: 0,
            helpers: BTreeMap::new(),
            all_helpers: Vec::new(),
            islands: 0,
        }
    }

    /// Construct a multi-section zero-slack allocator from prioritized `(Pool, optional_section_name)` spans.
    /// Enforces 4-byte alignment and non-overlapping file/VM intervals.
    pub fn with_spans(raw_spans: Vec<(Pool, Option<String>)>) -> Self {
        // Both harvesters put an optional tail first and then emit gaps
        // in ascending order. Alignment rounds starts up monotonically.
        let ordered = raw_spans.windows(2).skip(1).all(|pair|
            pair[0].0.fileoff <= pair[1].0.fileoff && pair[0].0.vmaddr <= pair[1].0.vmaddr);
        let mut spans: Vec<PoolSpan> = Vec::with_capacity(raw_spans.len());
        for (mut p, section) in raw_spans {
            if (p.vmaddr & 3) != (p.fileoff & 3) {
                continue;
            }
            let misalign = (4 - (p.vmaddr & 3)) & 3;
            if p.size < misalign + 4 {
                continue;
            }
            let (Some(vm), Some(file)) = (p.vmaddr.checked_add(misalign), p.fileoff.checked_add(misalign))
                else { continue };
            p.vmaddr = vm;
            p.fileoff = file;
            p.size = (p.size - misalign) & !3;
            if p.size == 0 {
                continue;
            }
            let intersects = |existing: &PoolSpan| {
                let old = &existing.pool;
                let hits = |a: u64, b: u64| u128::from(a) < u128::from(b) + u128::from(p.size)
                    && u128::from(b) < u128::from(a) + u128::from(old.size);
                hits(old.fileoff, p.fileoff) || hits(old.vmaddr, p.vmaddr)
            };
            // The first accepted span may be the priority tail. Of the
            // remaining disjoint spans only the last can reach p on either
            // axis. Arbitrary caller-supplied priorities retain first-wins.
            let overlaps = if ordered {
                spans.last().is_some_and(intersects) || (spans.len() > 1 && intersects(&spans[0]))
            } else {
                spans.iter().any(intersects)
            };
            if !overlaps {
                spans.push(PoolSpan { pool: p, section, used: 0 });
            }
        }
        let first = spans.first().map(|s| s.pool.clone());
        Self {
            pool: first,
            spans,
            used: 0,
            helpers: BTreeMap::new(),
            all_helpers: Vec::new(),
            islands: 0,
        }
    }

    pub fn total_pool_bytes(&self) -> u64 {
        self.spans.iter().map(|s| s.pool.size).sum()
    }

    pub fn place(&mut self, site_va: u64, body: &[u32]) -> Result<PlacedIsland, IslandError> {
        if self.spans.is_empty() {
            return Err(IslandError::NoIslandPool);
        }
        if (site_va & 3) != 0 {
            return Err(IslandError::OutOfBranchRange);
        }
        let size = 4u64 * (body.len() as u64 + 1);
        let mut any_capacity = false;
        for span in &mut self.spans {
            if span.used + size > span.pool.size {
                continue;
            }
            any_capacity = true;
            let island_va = span.pool.vmaddr + span.used;
            let island_fileoff = span.pool.fileoff + span.used;
            if (island_va & 3) != 0 || (island_fileoff & 3) != 0 {
                continue;
            }
            let Ok(enter) = encode::branch(site_va, island_va) else { continue };
            let Ok(leave) = encode::branch(island_va + 4 * body.len() as u64, site_va + 4) else { continue };
            let mut words = Vec::with_capacity(body.len() + 1);
            words.extend_from_slice(body);
            words.push(leave);
            span.used += size;
            self.used += size;
            self.islands += 1;
            return Ok(PlacedIsland {
                island_va,
                island_fileoff,
                helper_va: None,
                site_word: enter,
                words,
            });
        }
        Err(if any_capacity { IslandError::OutOfBranchRange } else { IslandError::PoolExhausted })
    }

    pub fn place_shared(
        &mut self,
        site_va: u64,
        key: u32,
        helper_body: &[u32],
        frame: u32,
    ) -> Result<PlacedIsland, IslandError> {
        if self.spans.is_empty() {
            return Err(IslandError::NoIslandPool);
        }
        if (site_va & 3) != 0 {
            return Err(IslandError::OutOfBranchRange);
        }
        let tramp_size = 16u64;
        let mut any_capacity = false;

        // Pass 1: reuse an already-emitted helper for `key` if reachable within ±128 MiB from a span with 16 B free.
        // The primary map already indexes the first copy. Check replicas
        // only when the first BL is out of range. Span priority still comes
        // before helper creation order.
        let replicas = self.all_helpers.len() > self.helpers.len();
        let entry = self.helpers.entry(key);
        if let std::collections::btree_map::Entry::Occupied(ref found) = entry {
            let primary = found.get();
            for span in &mut self.spans {
                if span.used + tramp_size > span.pool.size {
                    continue;
                }
                any_capacity = true;
                let tramp_va = span.pool.vmaddr + span.used;
                let tramp_off = span.pool.fileoff + span.used;
                if (tramp_va & 3) != 0 || (tramp_off & 3) != 0 {
                    continue;
                }
                let Ok(enter) = encode::branch(site_va, tramp_va) else { continue };
                let Ok(leave) = encode::branch(tramp_va + 12, site_va + 4) else { continue };
                let link = |va| encode::branch_link(tramp_va + 4, va).ok().map(|call| (va, call));
                let reachable = link(primary.helper_va).or_else(|| {
                    if !replicas { return None; }
                    self.all_helpers.iter()
                        .filter(|h| h.word == key && h.helper_va != primary.helper_va)
                        .find_map(|h| link(h.helper_va))
                });
                if let Some((hva, call)) = reachable {
                    let tramp = vec![
                        encode::str_sp_pre(30, -(frame as i32)).unwrap(),
                        call,
                        encode::ldr_sp_post(30, frame as i32).unwrap(),
                        leave,
                    ];
                    span.used += tramp_size;
                    self.used += tramp_size;
                    self.islands += 1;
                    return Ok(PlacedIsland {
                        island_va: tramp_va,
                        island_fileoff: tramp_off,
                        helper_va: Some(hva),
                        site_word: enter,
                        words: tramp,
                    });
                }
            }
        }

        // Pass 2: emit a fresh helper + 16-byte trampoline in a span with `helper_size + 16` bytes within ±128 MiB.
        let helper_size = 4u64 * (helper_body.len() as u64 + 1);
        let total_size = helper_size + tramp_size;
        for span in &mut self.spans {
            if span.used + total_size > span.pool.size {
                continue;
            }
            any_capacity = true;
            let helper_va = span.pool.vmaddr + span.used;
            let helper_off = span.pool.fileoff + span.used;
            let tramp_va = helper_va + helper_size;
            let tramp_off = helper_off + helper_size;
            if (helper_va & 3) != 0 || (helper_off & 3) != 0 {
                continue;
            }
            let Ok(enter) = encode::branch(site_va, tramp_va) else { continue };
            let Ok(call) = encode::branch_link(tramp_va + 4, helper_va) else { continue };
            let Ok(leave) = encode::branch(tramp_va + 12, site_va + 4) else { continue };
            let tramp = vec![
                encode::str_sp_pre(30, -(frame as i32)).unwrap(),
                call,
                encode::ldr_sp_post(30, frame as i32).unwrap(),
                leave,
            ];
            let mut hwords = Vec::with_capacity(helper_body.len() + 1);
            hwords.extend_from_slice(helper_body);
            hwords.push(encode::RET);
            let helper = SharedHelper {
                word: key,
                helper_va,
                helper_fileoff: helper_off,
                words: hwords,
            };
            entry.or_insert_with(|| helper.clone());
            self.all_helpers.push(helper);
            span.used += total_size;
            self.used += total_size;
            self.islands += 1;
            return Ok(PlacedIsland {
                island_va: tramp_va,
                island_fileoff: tramp_off,
                helper_va: Some(helper_va),
                site_word: enter,
                words: tramp,
            });
        }

        Err(if any_capacity { IslandError::OutOfBranchRange } else { IslandError::PoolExhausted })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExclusiveEscape {
    pub va: u64,
    pub reason: &'static str,
    pub target: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct ExclusiveState {
    pub live: HashSet<u64>,
    pub escapes: Vec<ExclusiveEscape>,
}

/// Find trailing zero slack inside a region `[seg_off, seg_off + seg_size)` after `used_end`.
pub fn find_trailing_zero_pool(
    segment: &str,
    seg_vmaddr: u64,
    seg_fileoff: u64,
    seg_filesize: u64,
    used_end_fileoff: u64,
    data: &[u8],
) -> Option<Pool> {
    let seg_end = seg_fileoff.checked_add(seg_filesize)?;
    let start = (used_end_fileoff.checked_add(GUARD_BYTES)? + ALIGN - 1) & !(ALIGN - 1);
    if start >= seg_end || seg_end as usize > data.len() {
        return None;
    }
    let slice = &data[start as usize..seg_end as usize];
    if slice.iter().any(|&b| b != 0) {
        return None;
    }
    let size = (seg_end - start) & !3;
    if size == 0 {
        return None;
    }
    Some(Pool {
        segment: segment.to_owned(),
        vmaddr: seg_vmaddr + (start - seg_fileoff),
        fileoff: start,
        size,
    })
}

/// Local reservation reachability + unresolved-transfer escape tracking
/// (matching PR #62's whole-image `exclusive_analysis`).
pub fn exclusive_analysis(proven: &HashMap<u64, u32>) -> ExclusiveState {
    let mut work: Vec<(u64, u64)> = Vec::new();
    for (&pc, &word) in proven {
        if decode_exclusive(word) == ExclusiveOp::LoadExclusive {
            work.push((pc.wrapping_add(4), pc));
        }
    }
    let mut live: HashSet<u64> = HashSet::new();
    let mut escaped: BTreeSet<(u64, &'static str, Option<u64>)> = BTreeSet::new();

    while let Some((pc, source)) = work.pop() {
        let Some(&word) = proven.get(&pc) else {
            escaped.insert((source, "unsupported exclusive-state escape: leaves proven instruction domain", Some(pc)));
            continue;
        };
        if !live.insert(pc) {
            continue;
        }
        if decode_exclusive(word) == ExclusiveOp::EndExclusive {
            continue;
        }
        match decode_flow(word, pc) {
            Flow::DirectCall(target) => {
                work.push((target, pc));
                work.push((pc.wrapping_add(4), pc));
            }
            Flow::IndirectCall => {
                escaped.insert((pc, "unsupported exclusive-state escape: unresolved call with live reservation", None));
                work.push((pc.wrapping_add(4), pc));
            }
            Flow::ReturnOrStop => {
                escaped.insert((pc, "unsupported exclusive-state escape: return with live reservation", None));
            }
            Flow::IndirectBranch => {
                escaped.insert((pc, "unsupported exclusive-state escape: unknown indirect branch with live reservation", None));
            }
            Flow::DirectBranch(target) => {
                work.push((target, pc));
            }
            Flow::CondBranch(target) => {
                work.push((target, pc));
                work.push((pc.wrapping_add(4), pc));
            }
            Flow::Fallthrough => {
                work.push((pc.wrapping_add(4), pc));
            }
        }
    }

    let escapes = escaped
        .into_iter()
        .map(|(va, reason, target)| ExclusiveEscape { va, reason, target })
        .collect();
    ExclusiveState { live, escapes }
}

/// `islands.find_pool`: the zero slack ending the one executable segment that
/// holds instruction sections.
pub fn find_pool(image: &crate::image::Image, data: &[u8]) -> Option<Pool> {
    let executable: Vec<&crate::image::Segment> = image.segments.iter()
        .filter(|segment| segment.initprot & 4 != 0 && segment.filesize != 0
                && segment.sections.iter().any(|section| section.flags & crate::image::INSTRUCTIONS != 0 && section.size != 0))
        .collect();
    let [segment] = executable[..] else { return None };
    if segment.initprot & 2 != 0 || segment.flags != 0 {
        return None;
    }
    let used = segment.sections.iter().map(|section| u128::from(section.addr) + u128::from(section.size)).max()?;
    let file_end = u128::from(segment.vmaddr) + u128::from(segment.filesize);
    let start = (used + GUARD_BYTES as u128).div_ceil(ALIGN as u128) * ALIGN as u128;
    if start >= file_end {
        return None;
    }
    let tail = u128::from(segment.fileoff) + used.checked_sub(u128::from(segment.vmaddr))?;
    let end = u128::from(segment.fileoff) + u128::from(segment.filesize);
    if data.get(tail as usize..end as usize).is_none_or(|bytes| bytes.iter().any(|&byte| byte != 0)) {
        return None;
    }
    for region in [image.code_signature, image.chained_fixups].into_iter().flatten() {
        if u128::from(region.offset) < end && u128::from(segment.fileoff) < u128::from(region.offset) + u128::from(region.size) {
            return None;
        }
    }
    let size = (file_end - start) / 4 * 4;
    if size == 0 {
        return None;
    }
    Some(Pool {
        segment: segment.name.clone(),
        vmaddr: start as u64,
        fileoff: (u128::from(segment.fileoff) + start - u128::from(segment.vmaddr)) as u64,
        size: size as u64,
    })
}

/// Whether a section name is non-code metadata, unwind/LSDA, stub stride table, or FIPS seal.
#[inline]
pub fn is_excluded_slack_section_name(name: &str) -> bool {
    matches!(
        name,
        "__unwind_info"
            | "__eh_frame"
            | "__gcc_except_tab"
            | "__const"
            | "__cstring"
            | "__objc_methname"
            | "__objc_classname"
            | "__objc_methtype"
            | "__stubs"
            | "__auth_stubs"
            | "__objc_stubs"
            | "__selector_stubs"
            | "__fips_hmacs"
    )
}

/// Multi-span zero-slack pool harvester for a standalone Mach-O image.
///
/// Harvests:
/// 1. The primary segment-tail pool (`find_pool`, placed first so existing layouts keep identical VAs
///    until the tail slack fills or falls outside `±128 MiB`), followed by
/// 2. All-zero padding between the end of a regular executable code section
///    (`S_REGULAR` + `S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS`, excluding stub tables
///    and a `__fips_hmacs`-sealed `__text`) and the next section, inside the same non-writable
///    `VM_PROT_EXECUTE` segment within `CodeDirectory` `code_limit`.
///
/// Only bytes that no section owns are taken. Zero bytes inside a section are
/// its contents: a zero-valued literal or table tail there reads the same as
/// padding, and nothing here tracks what code reads, so they are never a pool.
pub fn find_multi_section_pools(image: &crate::image::Image, data: &[u8]) -> Vec<(Pool, Option<String>)> {
    let mut out: Vec<(Pool, Option<String>)> = Vec::new();
    let executable: Vec<&crate::image::Segment> = image
        .segments
        .iter()
        .filter(|segment| {
            segment.initprot & 4 != 0
                && segment.initprot & 2 == 0
                && segment.flags == 0
                && segment.filesize != 0
                && segment
                    .sections
                    .iter()
                    .any(|s| s.flags & crate::image::INSTRUCTIONS != 0 && s.size != 0)
        })
        .collect();
    let [segment] = executable[..] else { return out };

    let seg_end_fileoff = match segment.fileoff.checked_add(segment.filesize) {
        Some(end) if (end as usize) <= data.len() => end,
        _ => return out,
    };
    for region in [image.code_signature, image.chained_fixups].into_iter().flatten() {
        if u128::from(region.offset) < u128::from(seg_end_fileoff)
            && u128::from(segment.fileoff) < u128::from(region.offset) + u128::from(region.size)
        {
            return out;
        }
    }
    let code_limit = image.code_signature.map_or(data.len() as u64, |r| r.offset);
    if seg_end_fileoff > code_limit {
        return out;
    }

    let primary = find_pool(image, data);
    let primary_start_fileoff = primary.as_ref().map(|p| p.fileoff);
    if let Some(p) = primary {
        out.push((p, None));
    }

    // Never harvest inside __text if image carries an un-resealed __fips_hmacs section.
    let has_fips_hmac = image
        .segments
        .iter()
        .flat_map(|s| &s.sections)
        .any(|s| s.name == "__fips_hmacs");

    let mut sections: Vec<&crate::image::Section> = segment.sections.iter().collect();
    sections.sort_by_key(|s| (s.offset, s.addr));

    for (idx, sec) in sections.iter().enumerate() {
        let is_regular_code = (sec.flags & crate::image::INSTRUCTIONS) != 0
            && !sec.zero_fill()
            && (sec.flags & 0xFF) == 0
            && sec.size >= 4
            && (sec.addr & 3) == 0
            && (sec.offset & 3) == 0
            && !is_excluded_slack_section_name(&sec.name)
            && !(has_fips_hmac && sec.name == "__text");
        if !is_regular_code {
            continue;
        }

        // Candidate window starts at `sec.offset` and ends at the next section's start (or segment tail / primary pool start).
        let mut window_end_fileoff = sections
            .get(idx + 1)
            .map_or(seg_end_fileoff, |next| next.offset.min(seg_end_fileoff));
        if let Some(pstart) = primary_start_fileoff {
            if window_end_fileoff > pstart && sec.offset < pstart {
                // Stop before primary pool (subtracting GUARD_BYTES is unneeded since primary already starts after last section + GUARD_BYTES).
                window_end_fileoff = window_end_fileoff.min(pstart);
            }
        }
        window_end_fileoff = window_end_fileoff.min(code_limit);
        if window_end_fileoff <= sec.offset {
            continue;
        }

        // The section owns all of its bytes; only the gap after it is a candidate.
        let mut used_fileoff = sec.offset.saturating_add(sec.size).min(window_end_fileoff);

        // LC_DATA_IN_CODE entries reaching into the gap.
        for &(doff, dlen, _) in &image.data_in_code {
            let dend = doff.saturating_add(dlen);
            if doff < window_end_fileoff && dend > sec.offset && dend > used_fileoff {
                used_fileoff = dend.min(window_end_fileoff);
            }
        }

        // The last non-zero byte before the next section.
        let slice = &data[sec.offset as usize..window_end_fileoff as usize];
        if let Some(last_nz) = slice.iter().rposition(|&b| b != 0) {
            let nz_end = sec.offset + last_nz as u64 + 1;
            if nz_end > used_fileoff {
                used_fileoff = nz_end;
            }
        }

        let start = ((used_fileoff + GUARD_BYTES) + ALIGN - 1) & !(ALIGN - 1);
        let end = window_end_fileoff & !3;
        if start >= end || (end - start) < 4 {
            continue;
        }
        if data[start as usize..end as usize].iter().any(|&b| b != 0) {
            continue;
        }
        let vmaddr = segment.vmaddr + (start - segment.fileoff);
        if (vmaddr & 3) != 0 {
            continue;
        }
        out.push((
            Pool {
                segment: segment.name.clone(),
                vmaddr,
                fileoff: start,
                size: end - start,
            },
            Some(sec.name.clone()),
        ));
    }

    out
}

/// An unresolved transfer with a live reservation, as `islands.exclusive_analysis` reports it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LiveEscape {
    pub va: u64,
    pub reason: &'static str,
    pub target: Option<i128>,
}

/// Addresses inside a load-exclusive/store-exclusive interval, and the escapes.
#[derive(Debug, Clone)]
pub struct LiveExclusive {
    pub live: HashSet<u64>,
    pub escapes: Vec<LiveEscape>,
}

/// `islands.exclusive_analysis` over a proof (reference whole-image mode).
pub fn exclusive_live(proof: &crate::proof::Proof) -> LiveExclusive {
    use crate::a64::{branch_target, Exclusive, Flow};
    let insns = &proof.insns;
    let jumps: HashMap<u64, &Vec<i128>> = proof.tables.iter().map(|table| (table.dispatch, &table.targets)).collect();
    let mut work: Vec<(i128, u64)> = insns.iter()
        .filter(|&(index, _)| proof.code[index].is_some() && insns.seen(index).exclusive() == Exclusive::Load)
        .map(|(_, pc)| (i128::from(pc) + 4, pc))
        .collect();
    let (mut live, mut escaped) = (HashSet::new(), BTreeSet::new());
    while let Some((pc, source)) = work.pop() {
        let index = u64::try_from(pc).ok().and_then(|pc| insns.index(pc)).filter(|&index| proof.code[index].is_some());
        let Some(index) = index else {
            escaped.insert(LiveEscape { va: source, reason: "leaves proven instruction domain", target: Some(pc) });
            continue;
        };
        let address = pc as u64;
        if !live.insert(address) {
            continue;
        }
        let (word, seen) = (insns.word(index), insns.seen(index));
        if seen.exclusive() == Exclusive::End {
            continue;
        }
        let flow = seen.flow();
        match flow {
            Flow::Call => {
                work.push((branch_target(word, address, flow).into(), address));
                work.push((pc + 4, address));
            }
            Flow::IndirectCall => {
                escaped.insert(LiveEscape { va: address, reason: "unresolved call with live reservation", target: None });
                work.push((pc + 4, address));
            }
            Flow::Stop | Flow::Udf => {
                escaped.insert(LiveEscape { va: address, reason: "return with live reservation", target: None });
            }
            Flow::Indirect => match jumps.get(&address) {
                Some(targets) => work.extend(targets.iter().map(|&target| (target, address))),
                None => {
                    escaped.insert(LiveEscape { va: address, reason: "unknown indirect branch with live reservation", target: None });
                }
            },
            Flow::Branch => work.push((branch_target(word, address, flow).into(), address)),
            Flow::Conditional | Flow::CompareBranch => {
                work.push((branch_target(word, address, flow).into(), address));
                work.push((pc + 4, address));
            }
            _ => work.push((pc + 4, address)),
        }
    }
    let mut escapes: Vec<LiveEscape> = escaped.into_iter().collect();
    escapes.sort_by(|a, b| (a.va, a.reason, a.target.unwrap_or(-1)).cmp(&(b.va, b.reason, b.target.unwrap_or(-1))));
    LiveExclusive { live, escapes }
}

/* =========================================================================
 * Closed store-exclusive consumers
 * =========================================================================
 *
 * An island adds instructions, and a stack-scratch island adds stores. Inside
 * a load-exclusive/store-exclusive window that can make the store-exclusive
 * fail forever, so a site is left alone when a reservation that some
 * store-exclusive later consumes can be live there.
 *
 * `exclusive_live` follows a reservation forward from every load-exclusive
 * along proven edges. Where the reservation leaves those edges (a return, an
 * unresolved call or branch, unproven code) it records an escape, and the
 * reference then keeps every island out of the image, because the reservation
 * could be anywhere.
 *
 * Only a store-exclusive consumes a reservation. `consumer_closure` walks
 * backward from every store-exclusive over proven predecessor edges and stops
 * at load-exclusives, at other store-exclusives and at instructions that clear
 * the monitor. The store-exclusive is *closed* when that walk never visits
 *
 *   - an entry: a declared root of any grade, a call target, or an address
 *     proven code forms (`Proof::entries`);
 *   - the instruction after a call, where a callee returns;
 *   - a function that holds an indirect branch the proof did not resolve,
 *     which could be a jump table entering the region.
 *
 * Those are the places control can arrive other than through a proven
 * predecessor. So when a closed store-exclusive runs with the monitor set,
 * every instruction since the load-exclusive that set it lies in the walked
 * region: by induction backward from the store-exclusive, each executed
 * instruction is a proven predecessor of the next, and the walk covers all of
 * them until a load-exclusive. A reservation that escaped can therefore not be
 * consumed by a closed store-exclusive. When every store-exclusive of an image
 * is closed, its escapes stop blocking islands outside the live set and the
 * walked regions.
 *
 * A load-exclusive need not have a store-exclusive at all. Wait loops use one
 * to arm the monitor so that WFE wakes when another core writes the address,
 * and leave with it armed. WFE may return at any time, so nothing an island
 * does can lose a wake-up; such a loop is in the live set while its
 * reservation stays on proven edges, and what escapes from it has no consumer.
 *
 * Not proven here: store-exclusives outside the supplied proven code. A batch
 * of images checks the others it was given (scripts/route_a_batch.py).
 */

/// What a proven word does to the local exclusive monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Monitor {
    None,
    /// A load-exclusive: a reservation is live after it.
    Load,
    /// A store-exclusive: the only instruction that consumes a reservation.
    Store,
    /// `clrex` or an exception-generating instruction: no reservation survives it.
    Clear,
}

/// Where a proven word hands control.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transfer {
    Next,
    /// A direct call: control enters the target and comes back to the next word.
    Call(i128),
    IndirectCall,
    /// A return, a trap, or anything else with no successor.
    Stop,
    Branch(i128),
    /// The target or the next word.
    Conditional(i128),
    /// An indirect branch whose jump table the proof decoded.
    Table(Vec<i128>),
    UnknownBranch,
}

/// Store-exclusive encodings by their fixed bits alone: the single forms
/// (`o2 = L = o1 = 0`) and the pair forms (`o2 = L = 0`, `o1 = 1`). The
/// should-be-one Rt2 field is not read, so an encoding that executes as a
/// store-exclusive is never taken for a monitor clear.
pub const fn is_store_exclusive(word: u32) -> bool {
    word & 0x3FE0_0000 == 0x0800_0000 || word & 0xBFE0_0000 == 0x8820_0000
}

/// Proven code as the closure reads it.
pub trait ReservationCode {
    /// The proven instruction at `pc`.
    fn at(&self, pc: u64) -> Option<(Monitor, Transfer)>;
    /// Every proven instruction.
    fn each(&self, visit: &mut dyn FnMut(u64, Monitor, Transfer));
    /// Whether something other than a proven predecessor may transfer to `pc`.
    /// Call targets need not be included; the closure collects them itself.
    fn entry(&self, pc: u64) -> bool;
    /// The half-open declared function atom holding `pc`.
    fn atom(&self, pc: u64) -> Option<(u64, u64)>;
}

/// The atom of `pc`: from the last declared start at or before it to the next
/// one, both clamped to the instruction section holding `pc`.
pub fn atom_of(starts: &BTreeSet<u64>, sections: &[(u64, u64)], pc: u64) -> Option<(u64, u64)> {
    let &(low, high) = sections.iter().find(|&&(low, high)| low <= pc && pc < high)?;
    let start = starts.range(..=pc).next_back().copied().filter(|&start| start >= low).unwrap_or(low);
    let end = starts.range(pc + 1..).next().copied().filter(|&end| end < high).unwrap_or(high);
    Some((start, end))
}

/// A store-exclusive that may consume a reservation set outside its own window.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct OpenConsumer {
    /// The store-exclusive.
    pub va: u64,
    /// The instruction of its backward region where control can arrive from elsewhere.
    pub at: u64,
    pub reason: &'static str,
}

/// The result of `consumer_closure`.
#[derive(Debug, Clone, Default)]
pub struct ConsumerClosure {
    /// Store-exclusives in proven code.
    pub consumers: usize,
    /// Every instruction a backward walk visited: the windows of the closed
    /// store-exclusives, and what was walked of the open ones.
    pub interior: HashSet<u64>,
    /// The store-exclusives that are not closed, by address.
    pub open: Vec<OpenConsumer>,
}

impl ConsumerClosure {
    /// Every store-exclusive consumes only a reservation set inside its own window.
    pub fn closed(&self) -> bool {
        self.open.is_empty()
    }
}

/// Instructions one backward walk may visit before the store-exclusive is
/// called open. A real window is a handful of instructions.
const REGION_LIMIT: usize = 1 << 16;

/// Walk backward from every store-exclusive; see the comment above.
pub fn consumer_closure(code: &dyn ReservationCode) -> ConsumerClosure {
    let mut consumers: Vec<u64> = Vec::new();
    code.each(&mut |pc, monitor, _| {
        if monitor == Monitor::Store {
            consumers.push(pc);
        }
    });
    if consumers.is_empty() {
        return ConsumerClosure::default();
    }
    consumers.sort_unstable();
    // Reverse edges of direct transfers, call targets, and unresolved indirect branches.
    let (mut sources, mut called, mut unresolved): (Vec<(u64, u64)>, HashSet<u64>, Vec<u64>) = (Vec::new(), HashSet::new(), Vec::new());
    code.each(&mut |pc, _, transfer| {
        let mut edge = |target: i128| {
            if let Ok(target) = u64::try_from(target) {
                sources.push((target, pc));
            }
        };
        match transfer {
            Transfer::Branch(target) | Transfer::Conditional(target) => edge(target),
            Transfer::Table(targets) => targets.into_iter().for_each(edge),
            Transfer::Call(target) => {
                if let Ok(target) = u64::try_from(target) {
                    called.insert(target);
                }
            }
            Transfer::UnknownBranch => unresolved.push(pc),
            Transfer::Next | Transfer::IndirectCall | Transfer::Stop => {}
        }
    });
    sources.sort_unstable();
    unresolved.sort_unstable();
    let branches_to = |pc: u64| {
        let first = sources.partition_point(|&(target, _)| target < pc);
        sources[first..].iter().take_while(move |&&(target, _)| target == pc).map(|&(_, source)| source)
    };
    let unresolved_in = |(low, high): (u64, u64)| {
        unresolved.get(unresolved.partition_point(|&pc| pc < low)).is_some_and(|&pc| pc < high)
    };

    let (mut interior, mut open) = (HashSet::new(), Vec::new());
    for &consumer in &consumers {
        let (mut seen, mut work, mut fault) = (HashSet::new(), vec![consumer], None);
        'walk: while let Some(pc) = work.pop() {
            if !seen.insert(pc) {
                continue;
            }
            if seen.len() > REGION_LIMIT {
                fault = Some((pc, "the region before the store-exclusive is too large to bound"));
                break;
            }
            if code.entry(pc) || called.contains(&pc) {
                fault = Some((pc, "reachable from an entry without a load-exclusive"));
                break;
            }
            match code.atom(pc) {
                Some(atom) if !unresolved_in(atom) => {}
                Some(_) => {
                    fault = Some((pc, "its function holds an unresolved indirect branch"));
                    break;
                }
                None => {
                    fault = Some((pc, "outside every instruction section"));
                    break;
                }
            }
            // The physical predecessor reaches `pc` by falling through, or by returning to it.
            let before = pc.checked_sub(4).and_then(|before| code.at(before).map(|read| (before, read)));
            let mut predecessors: Vec<(u64, Monitor)> = Vec::new();
            if let Some((before, (monitor, transfer))) = before {
                match transfer {
                    Transfer::Call(_) | Transfer::IndirectCall => {
                        fault = Some((pc, "reachable from a call return without a load-exclusive"));
                        break 'walk;
                    }
                    Transfer::Next | Transfer::Conditional(_) => predecessors.push((before, monitor)),
                    Transfer::Stop | Transfer::Branch(_) | Transfer::Table(_) | Transfer::UnknownBranch => {}
                }
            }
            for source in branches_to(pc) {
                // `sources` only holds proven instructions.
                if let Some((monitor, _)) = code.at(source) {
                    predecessors.push((source, monitor));
                }
            }
            // A load-exclusive opens the window; a store-exclusive or a clear
            // before it leaves no reservation to consume on that path.
            work.extend(predecessors.into_iter().filter(|&(_, monitor)| monitor == Monitor::None).map(|(pc, _)| pc));
        }
        interior.extend(seen);
        if let Some((at, reason)) = fault {
            open.push(OpenConsumer { va: consumer, at, reason });
        }
    }
    ConsumerClosure { consumers: consumers.len(), interior, open }
}

/// Why an island may not replace the instruction at `va`, if it may not.
///
/// `live` and `escapes` are the forward analysis of the same code. Escapes
/// only block the rest of the image while some store-exclusive is open.
pub fn island_block(live: &HashSet<u64>, escapes: bool, closure: &ConsumerClosure, va: u64) -> Option<&'static str> {
    if live.contains(&va) || closure.interior.contains(&va) {
        Some("inside_exclusive_sequence")
    } else if escapes && !closure.closed() {
        Some("unresolved_exclusive_state_escape")
    } else {
        None
    }
}

/// A proof read as `ReservationCode`.
struct ProofCode<'a, 'b> {
    proof: &'a crate::proof::Proof<'b>,
    tables: HashMap<u64, &'a Vec<i128>>,
    sections: Vec<(u64, u64)>,
}

impl ProofCode<'_, '_> {
    fn read(&self, index: usize, pc: u64) -> (Monitor, Transfer) {
        use crate::a64::{branch_target, Exclusive, Flow};
        let (word, seen) = (self.proof.insns.word(index), self.proof.insns.seen(index));
        // The fixed bits decide what consumes, whatever the decoders made of the word.
        let monitor = match seen.exclusive() {
            _ if is_store_exclusive(word) => Monitor::Store,
            Exclusive::None => Monitor::None,
            Exclusive::Load => Monitor::Load,
            Exclusive::End => Monitor::Clear,
        };
        let flow = seen.flow();
        let transfer = match flow {
            Flow::Call => Transfer::Call(branch_target(word, pc, flow).into()),
            Flow::IndirectCall => Transfer::IndirectCall,
            Flow::Stop | Flow::Udf => Transfer::Stop,
            Flow::Indirect => self.tables.get(&pc).map_or(Transfer::UnknownBranch, |targets| Transfer::Table((*targets).clone())),
            Flow::Branch => Transfer::Branch(branch_target(word, pc, flow).into()),
            Flow::Conditional | Flow::CompareBranch => Transfer::Conditional(branch_target(word, pc, flow).into()),
            Flow::Undecodable | Flow::Straight | Flow::AddSp => Transfer::Next,
        };
        (monitor, transfer)
    }
}

impl ReservationCode for ProofCode<'_, '_> {
    fn at(&self, pc: u64) -> Option<(Monitor, Transfer)> {
        let index = self.proof.insns.index(pc).filter(|&index| self.proof.code[index].is_some())?;
        Some(self.read(index, pc))
    }

    fn each(&self, visit: &mut dyn FnMut(u64, Monitor, Transfer)) {
        for (index, pc) in self.proof.insns.iter() {
            if self.proof.code[index].is_some() {
                let (monitor, transfer) = self.read(index, pc);
                visit(pc, monitor, transfer);
            }
        }
    }

    fn entry(&self, pc: u64) -> bool {
        self.proof.entries.contains(&pc)
    }

    fn atom(&self, pc: u64) -> Option<(u64, u64)> {
        atom_of(&self.proof.starts, &self.sections, pc)
    }
}

/// `consumer_closure` over a proof.
pub fn proof_consumer_closure(proof: &crate::proof::Proof) -> ConsumerClosure {
    consumer_closure(&ProofCode {
        proof,
        tables: proof.tables.iter().map(|table| (table.dispatch, &table.targets)).collect(),
        sections: proof.insns.section_ranges(),
    })
}

#[cfg(test)]
mod reservation_and_span_tests {
    use super::*;

    const RET: u32 = 0xD65F_03C0;
    const NOP: u32 = 0xD503_201F;
    const LDXR_X0_X1: u32 = 0xC85F_7C20;
    const STXR_W2_X0_X1: u32 = 0xC802_7C20;
    const CBNZ_W0_PLUS8: u32 = 0x3500_0040; // cbnz w0, pc+8
    const BLR_X8: u32 = 0xD63F_0100;
    const BR_X8: u32 = 0xD61F_0100;
    const SVC_80: u32 = 0xD400_1001;
    const SB: u32 = 0xD503_30FF;
    const FJCVTZS_W0_D0: u32 = 0x1E7E_0000;
    const SECTION: [(u64, u64); 1] = [(0x1000, 0x10000)];

    /// Proven words with declared function starts, read as `ReservationCode`.
    struct WordCode<'a> {
        words: &'a HashMap<u64, u32>,
        starts: BTreeSet<u64>,
        sections: Vec<(u64, u64)>,
    }

    impl WordCode<'_> {
        fn read(word: u32, pc: u64) -> (Monitor, Transfer) {
            let monitor = match decode_exclusive(word) {
                _ if is_store_exclusive(word) => Monitor::Store,
                ExclusiveOp::None => Monitor::None,
                ExclusiveOp::LoadExclusive => Monitor::Load,
                ExclusiveOp::EndExclusive => Monitor::Clear,
            };
            let transfer = match decode_flow(word, pc) {
                Flow::Fallthrough => Transfer::Next,
                Flow::DirectCall(target) => Transfer::Call(target.into()),
                Flow::IndirectCall => Transfer::IndirectCall,
                Flow::ReturnOrStop => Transfer::Stop,
                Flow::IndirectBranch => Transfer::UnknownBranch,
                Flow::DirectBranch(target) => Transfer::Branch(target.into()),
                Flow::CondBranch(target) => Transfer::Conditional(target.into()),
            };
            (monitor, transfer)
        }
    }

    impl ReservationCode for WordCode<'_> {
        fn at(&self, pc: u64) -> Option<(Monitor, Transfer)> {
            self.words.get(&pc).map(|&word| Self::read(word, pc))
        }

        fn each(&self, visit: &mut dyn FnMut(u64, Monitor, Transfer)) {
            for (&pc, &word) in self.words {
                let (monitor, transfer) = Self::read(word, pc);
                visit(pc, monitor, transfer);
            }
        }

        fn entry(&self, pc: u64) -> bool {
            self.starts.contains(&pc)
        }

        fn atom(&self, pc: u64) -> Option<(u64, u64)> {
            atom_of(&self.starts, &self.sections, pc)
        }
    }

    /// `consumer_closure` over proven words; `sections` are `(address, size)`.
    fn word_consumer_closure(words: &HashMap<u64, u32>, starts: &[u64], sections: &[(u64, u64)]) -> ConsumerClosure {
        consumer_closure(&WordCode {
            words,
            starts: starts.iter().copied().collect(),
            sections: sections.iter().map(|&(address, size)| (address, address.saturating_add(size))).collect(),
        })
    }

    fn place_fn(map: &mut HashMap<u64, u32>, base: u64, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            map.insert(base + 4 * i as u64, w);
        }
    }

    fn bl(from: u64, to: u64) -> u32 {
        encode::branch_link(from, to).unwrap()
    }

    /// The forward analysis, the closure, and the decision for one site.
    fn analyse(map: &HashMap<u64, u32>, starts: &[u64]) -> (ExclusiveState, ConsumerClosure) {
        (exclusive_analysis(map), word_consumer_closure(map, starts, &SECTION))
    }

    fn block(state: &(ExclusiveState, ConsumerClosure), va: u64) -> Option<&'static str> {
        island_block(&state.0.live, !state.0.escapes.is_empty(), &state.1, va)
    }

    #[test]
    fn store_exclusive_encodings_are_recognised_by_fixed_bits() {
        // stxrb, stxrh, stxr w, stxr x, stlxr x, stxp w, stxp x, stlxp x, and stxr with Rt2 != 31.
        for word in [0x0802_7C20, 0x4802_7C20, 0x8802_7C20, 0xC802_7C20, 0xC802_FC20,
                     0x8822_0820, 0xC822_0820, 0xC822_8820, 0xC802_0020] {
            assert!(is_store_exclusive(word), "{word:#010x}");
        }
        // ldxr, ldaxr, ldxp, clrex, svc, brk, stlr, stllr, ldar, cas, casal, casp.
        for word in [LDXR_X0_X1, 0xC85F_FC20, 0xC87F_0820, 0xD503_3F5F, SVC_80, 0xD420_0020,
                     0xC89F_FC20, 0xC89F_7C20, 0xC8DF_FC20, 0xC8A0_7C20, 0xC8E0_FC20, 0x4820_7C20] {
            assert!(!is_store_exclusive(word), "{word:#010x}");
        }
    }

    #[test]
    fn dyld_getpid_window_is_closed_and_its_live_return_blocks_nothing_else() {
        // libsyscall's __getpid as dyld carries it at __text+0xcd40:
        //   svc #0x80; ldxr w10, [x9]; cbnz w10, done; stxr wzr, w0, [x9]; done: ret
        let mut map = HashMap::new();
        place_fn(&mut map, 0x1000, &[SVC_80, 0x885F_7D2A, 0x3500_004A, 0x881F_7D20, RET]);
        place_fn(&mut map, 0x1100, &[bl(0x1100, 0x1000), BLR_X8, SB, RET]);
        place_fn(&mut map, 0x1200, &[SB, RET]);
        let state = analyse(&map, &[0x1000, 0x1100, 0x1200]);
        // The early exit returns with the reservation set: the reference would block the image.
        assert_eq!(state.0.escapes.len(), 1);
        assert_eq!(state.0.escapes[0].va, 0x1010);
        assert_eq!((state.1.consumers, state.1.closed()), (1, true));
        assert_eq!(state.1.interior, HashSet::from([0x1008, 0x100C]));
        assert_eq!(block(&state, 0x1008), Some("inside_exclusive_sequence"));
        assert_eq!(block(&state, 0x1108), None);
        assert_eq!(block(&state, 0x1200), None);
    }

    #[test]
    fn retry_loop_is_closed() {
        // retry: ldxr; nop; stxr w2; cbnz w2, retry; ret
        let mut map = HashMap::new();
        place_fn(&mut map, 0x1000, &[NOP, LDXR_X0_X1, NOP, STXR_W2_X0_X1, 0x35FF_FFA2, RET]);
        let state = analyse(&map, &[0x1000]);
        assert!(state.0.escapes.is_empty());
        assert!(state.1.closed());
        assert_eq!(state.1.interior, HashSet::from([0x1008, 0x100C]));
    }

    #[test]
    fn store_exclusive_after_an_indirect_call_is_open() {
        // helper: ldxr; ret      user: blr x8; fjcvtzs; stxr; ret
        let mut map = HashMap::new();
        place_fn(&mut map, 0x1000, &[LDXR_X0_X1, RET]);
        place_fn(&mut map, 0x1100, &[BLR_X8, FJCVTZS_W0_D0, STXR_W2_X0_X1, RET]);
        place_fn(&mut map, 0x1200, &[SB, RET]);
        let state = analyse(&map, &[0x1000, 0x1100, 0x1200]);
        assert_eq!(state.1.open, [OpenConsumer { va: 0x1108, at: 0x1104, reason: "reachable from a call return without a load-exclusive" }]);
        assert!(block(&state, 0x1104).is_some());
        // The reservation left the helper, so no island anywhere.
        assert_eq!(block(&state, 0x1200), Some("unresolved_exclusive_state_escape"));

        // The same with a helper that pairs its own store-exclusive and only
        // returns the reservation from its early exit.
        let mut map = HashMap::new();
        place_fn(&mut map, 0x4000, &[LDXR_X0_X1, CBNZ_W0_PLUS8, STXR_W2_X0_X1, RET]);
        place_fn(&mut map, 0x4100, &[BLR_X8, FJCVTZS_W0_D0, STXR_W2_X0_X1, RET]);
        let state = analyse(&map, &[0x4000, 0x4100]);
        assert_eq!(state.1.consumers, 2);
        assert_eq!((state.1.open.len(), state.1.open[0].va, state.1.open[0].at), (1, 0x4108, 0x4104));
        assert!(block(&state, 0x4104).is_some());
    }

    #[test]
    fn reservation_returned_through_two_frames_is_still_consumed() {
        // h: ldxr; cbnz +8; stxr; ret     g: bl h; fjcvtzs; ret     k: bl g; stxr; ret
        let mut map = HashMap::new();
        place_fn(&mut map, 0x2000, &[LDXR_X0_X1, CBNZ_W0_PLUS8, STXR_W2_X0_X1, RET]);
        place_fn(&mut map, 0x2100, &[bl(0x2100, 0x2000), FJCVTZS_W0_D0, RET]);
        place_fn(&mut map, 0x2200, &[bl(0x2200, 0x2100), STXR_W2_X0_X1, RET]);
        let state = analyse(&map, &[0x2000, 0x2100, 0x2200]);
        assert_eq!(state.1.consumers, 2);
        assert_eq!(state.1.open, [OpenConsumer { va: 0x2204, at: 0x2204, reason: "reachable from a call return without a load-exclusive" }]);
        // g's site lies between h's load-exclusive and k's store-exclusive.
        assert_eq!(block(&state, 0x2104), Some("unresolved_exclusive_state_escape"));
    }

    #[test]
    fn reservation_returned_through_a_tail_call_is_still_consumed() {
        // h: ldxr; cbnz +8; stxr; ret     wrapper: b h     k: bl wrapper; fjcvtzs; stxr; ret
        let mut map = HashMap::new();
        place_fn(&mut map, 0x3000, &[LDXR_X0_X1, CBNZ_W0_PLUS8, STXR_W2_X0_X1, RET]);
        place_fn(&mut map, 0x3100, &[encode::branch(0x3100, 0x3000).unwrap()]);
        place_fn(&mut map, 0x3200, &[bl(0x3200, 0x3100), FJCVTZS_W0_D0, STXR_W2_X0_X1, RET]);
        let state = analyse(&map, &[0x3000, 0x3100, 0x3200]);
        assert_eq!(state.1.open.len(), 1);
        assert_eq!((state.1.open[0].va, state.1.open[0].at), (0x3208, 0x3204));
        assert!(block(&state, 0x3204).is_some());
    }

    #[test]
    fn store_exclusive_reachable_from_its_function_entry_is_open() {
        // f: stxr; ret            g: cbz x3, mid; ldxr; mid: nop; stxr; ret
        let mut map = HashMap::new();
        place_fn(&mut map, 0x1000, &[STXR_W2_X0_X1, RET]);
        place_fn(&mut map, 0x1100, &[0xB400_0043, LDXR_X0_X1, NOP, STXR_W2_X0_X1, RET]);
        let state = analyse(&map, &[0x1000, 0x1100]);
        let reason = "reachable from an entry without a load-exclusive";
        assert_eq!(state.1.open, [OpenConsumer { va: 0x1000, at: 0x1000, reason },
                                  OpenConsumer { va: 0x110C, at: 0x1100, reason }]);
        // A direct call target is an entry even when no start declares it.
        let mut map = HashMap::new();
        place_fn(&mut map, 0x1000, &[bl(0x1000, 0x1008), RET, NOP, STXR_W2_X0_X1, RET]);
        let state = analyse(&map, &[0x1000]);
        assert_eq!((state.1.open[0].va, state.1.open[0].at), (0x100C, 0x1008));
    }

    #[test]
    fn unresolved_indirect_branch_opens_only_its_own_function() {
        // f: ldxr; cbnz +8; stxr; br x8        g: ldxr; cbnz +8; stxr; ret       h: br x8
        let mut map = HashMap::new();
        place_fn(&mut map, 0x1000, &[LDXR_X0_X1, CBNZ_W0_PLUS8, STXR_W2_X0_X1, BR_X8]);
        place_fn(&mut map, 0x1100, &[LDXR_X0_X1, CBNZ_W0_PLUS8, STXR_W2_X0_X1, RET]);
        place_fn(&mut map, 0x1200, &[BR_X8]);
        let state = analyse(&map, &[0x1000, 0x1100, 0x1200]);
        assert_eq!(state.1.open, [OpenConsumer { va: 0x1008, at: 0x1008, reason: "its function holds an unresolved indirect branch" }]);
    }

    /// Code given as a list, for edges and entries the word decoder cannot express.
    struct Listed {
        code: BTreeMap<u64, (Monitor, Transfer)>,
        entries: HashSet<u64>,
        starts: BTreeSet<u64>,
    }

    impl ReservationCode for Listed {
        fn at(&self, pc: u64) -> Option<(Monitor, Transfer)> {
            self.code.get(&pc).cloned()
        }
        fn each(&self, visit: &mut dyn FnMut(u64, Monitor, Transfer)) {
            for (&pc, (monitor, transfer)) in &self.code {
                visit(pc, *monitor, transfer.clone());
            }
        }
        fn entry(&self, pc: u64) -> bool {
            self.entries.contains(&pc)
        }
        fn atom(&self, pc: u64) -> Option<(u64, u64)> {
            atom_of(&self.starts, &SECTION, pc)
        }
    }

    fn listed(words: &[(Monitor, Transfer)], entries: &[u64]) -> Listed {
        Listed {
            code: words.iter().cloned().enumerate().map(|(index, word)| (0x1000 + 4 * index as u64, word)).collect(),
            entries: entries.iter().copied().collect(),
            starts: BTreeSet::from([0x1000]),
        }
    }

    #[test]
    fn decoded_jump_tables_are_predecessors_and_declared_roots_are_entries() {
        use Monitor::{Clear, Load, None as Plain, Store};
        use Transfer::{Next, Stop, Table};
        // 0x1000 ldxr; 0x1004 table -> {0x1008, 0x100c}; 0x1008 plain; 0x100c stxr; 0x1010 ret
        let table = Table(vec![0x1008, 0x100C]);
        let shape = [(Load, Next), (Plain, table.clone()), (Plain, Next), (Store, Next), (Plain, Stop)];
        let closure = consumer_closure(&listed(&shape, &[0x1000]));
        assert!(closure.closed());
        assert_eq!(closure.interior, HashSet::from([0x1004, 0x1008, 0x100C]));
        // A landing pad or code pointer inside the window opens it.
        let closure = consumer_closure(&listed(&shape, &[0x1000, 0x1008]));
        assert_eq!(closure.open, [OpenConsumer { va: 0x100C, at: 0x1008, reason: "reachable from an entry without a load-exclusive" }]);
        // A path from a monitor clear carries no reservation and ends the walk.
        let cleared = [(Plain, Next), (Clear, Next), (Plain, Next), (Store, Next), (Plain, Stop)];
        let closure = consumer_closure(&listed(&cleared, &[0x1000]));
        assert!(closure.closed());
        assert_eq!(closure.interior, HashSet::from([0x1008, 0x100C]));
        // No store-exclusive: nothing to close, whatever else the code does.
        let closure = consumer_closure(&listed(&[(Load, Next), (Plain, Stop)], &[0x1000]));
        assert_eq!((closure.consumers, closure.closed()), (0, true));
    }

    #[test]
    fn escapes_block_islands_only_while_a_store_exclusive_is_open() {
        let live = HashSet::from([0x1004]);
        let closed = ConsumerClosure { consumers: 1, interior: HashSet::from([0x1008]), open: vec![] };
        let open = ConsumerClosure { open: vec![OpenConsumer { va: 0x2000, at: 0x2000, reason: "" }], ..closed.clone() };
        for (escapes, closure, site, expected) in [
            (false, &closed, 0x1004, Some("inside_exclusive_sequence")),
            (false, &closed, 0x1008, Some("inside_exclusive_sequence")),
            (false, &closed, 0x3000, None),
            (true, &closed, 0x3000, None),
            (false, &open, 0x3000, None),
            (true, &open, 0x3000, Some("unresolved_exclusive_state_escape")),
        ] {
            assert_eq!(island_block(&live, escapes, closure, site), expected);
        }
    }

    #[test]
    fn shared_lookup_reuses_the_first_reachable_copy_per_word() {
        let near = 0x1000_0000;
        let far = 0x3000_0000;
        let mut alloc = Allocator::with_spans(vec![
            (Pool { segment: "__TEXT".into(), vmaddr: near, fileoff: 0, size: 256 }, None),
            (Pool { segment: "__TEXT".into(), vmaddr: far, fileoff: 256, size: 256 }, None),
        ]);
        let words = [encode::NOP; 3];
        for (i, (base, key, expected)) in [
            (near, 1, near), (far, 2, far), (far, 1, far + 32),
            (near, 1, near), (far, 1, far + 32), (far, 2, far),
        ].into_iter().enumerate() {
            let placed = alloc.place_shared(base + 4096 + i as u64 * 4, key, &words, 160).unwrap();
            assert_eq!(placed.helper_va, Some(expected));
            assert_eq!(placed.words[1], encode::branch_link(placed.island_va + 4, expected).unwrap());
        }
        assert_eq!(alloc.helpers.len(), 2);
        assert_eq!(alloc.all_helpers.len(), 3);
        assert_eq!(alloc.used, 3 * 16 + 6 * 16);
        assert_eq!(alloc.place_shared(0x5000_0000, 1, &words, 160).unwrap_err(), IslandError::OutOfBranchRange);
    }

    #[test]
    fn ordered_gaps_preserve_priority_on_both_axes() {
        let span = |fileoff, vmaddr, size| (Pool {
            segment: "__TEXT".into(), fileoff, vmaddr, size,
        }, None);
        // One priority tail, then gaps sorted in both address spaces.
        // The tail conflicts with the fourth candidate only in file space,
        // and the fifth only in VM space. Touching endpoints remain valid.
        let mut gaps = vec![
            span(40, 72, 8), span(1, 1, 11), span(8, 16, 4),
            span(40, 32, 4), span(48, 72, 4), span(52, 80, 8),
        ];
        let offsets = |allocator: Allocator| allocator.spans.into_iter()
            .map(|s| (s.pool.fileoff, s.pool.vmaddr, s.pool.size)).collect::<Vec<_>>();
        assert_eq!(offsets(Allocator::with_spans(gaps.clone())),
                   [(40, 72, 8), (4, 4, 8), (52, 80, 8)]);
        // Backtrack on each axis separately to collide with a middle span.
        gaps.push(span(4, 88, 4));
        gaps.push(span(60, 8, 4));
        gaps.push(span(64, 96, 4));
        assert_eq!(offsets(Allocator::with_spans(gaps)),
                   [(40, 72, 8), (4, 4, 8), (52, 80, 8), (64, 96, 4)]);
        assert!(Allocator::with_spans(vec![span(u64::MAX, 3, 8)]).spans.is_empty());
    }

    #[test]
    fn multi_span_allocator_spills_across_sections_and_enforces_128mib_branch_reachability() {
        let mut alloc = Allocator::with_spans(vec![
            (Pool { segment: "__TEXT".into(), vmaddr: 0x1_0000_2000, fileoff: 0x2000, size: 16 }, None),
            (Pool { segment: "__TEXT".into(), vmaddr: 0x1_2000_0000, fileoff: 0x3000, size: 64 }, Some("__far".into())),
            (Pool { segment: "__TEXT".into(), vmaddr: 0x1_0100_0000, fileoff: 0x4000, size: 64 }, Some("__text_cold".into())),
        ]);
        let body = [encode::DSB_SY, encode::ISB];
        let first = alloc.place(0x1_0000_0100, &body).unwrap();
        assert_eq!(first.island_va, 0x1_0000_2000);
        let second = alloc.place(0x1_0000_0104, &body).unwrap();
        assert_eq!(second.island_va, 0x1_0100_0000);
        assert_eq!(alloc.spans[0].used, 12);
        assert_eq!(alloc.spans[1].used, 0);
        assert_eq!(alloc.spans[2].used, 12);

        let third = alloc.place(0x1_2000_0100, &body).unwrap();
        assert_eq!(third.island_va, 0x1_2000_0000);

        assert_eq!(alloc.place(0x1_8000_0000, &body).unwrap_err(), IslandError::OutOfBranchRange);
    }
}
