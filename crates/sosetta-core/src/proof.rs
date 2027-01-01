// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Prove which words of a userland image's instruction sections are code.
//!
//! Ported from `scripts/route_a_zeta/zeta_userland_code.py` (`decode`,
//! `materialized`, `jump_table`, `table_entry_context`, `walk`,
//! `prove_roots`, `prove`), which remains the reference for every rule here.
//!
//! Apple's linker leaves LC_DATA_IN_CODE empty, while clang places arm64e jump
//! tables and hand-written decoder tables inside `__text`, so a linear sweep
//! cannot tell a table entry from an instruction. Control flow is walked from
//! the entry point, unwind-covered function starts and, after a strict
//! tentative walk, from code pointers, landing pads, other starts and symbols.
//! The hardened arm64e jump-table dispatch is decoded exactly. Words no walk
//! reaches are not proven code, and anything unusual stops the proof rather
//! than being guessed.
//!
//! The walk reads each word through the decision tables of `a64`, which
//! record what the walk's two decoders said about every possible word.
//!
//! Addresses follow the reference's arbitrary-precision integers where a value
//! can leave the 64-bit range (`i128`), so a walk that runs off the end of the
//! address space fails the way the reference does instead of wrapping.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::a64::{self, Flow, Form, Seen};
use crate::image::{Image, Section};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofError(pub String);

impl fmt::Display for ProofError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ProofError {}

type Checked<T> = Result<T, ProofError>;

fn fail<T>(message: impl Into<String>) -> Checked<T> {
    Err(ProofError(message.into()))
}

/// The evidence that first proved a word to be code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Grade {
    /// Reached from the entry point or a function start a nonzero unwind encoding covers.
    Unwind,
    /// A chained-fixup rebase target or an address proven code forms with ADR or ADRP/ADD.
    Pointer,
    /// An exception landing pad named by an LSDA.
    Landing,
    /// The entry of a symbol stub or an Objective-C stub in a shared cache.
    Stub,
    /// A function start without unwind coverage, or a defined symbol.
    Start,
    /// Code after a proven terminator inside a proven atom.
    Gap,
}

impl Grade {
    pub fn name(self) -> &'static str {
        match self {
            Grade::Unwind => "unwind",
            Grade::Pointer => "pointer",
            Grade::Landing => "landing",
            Grade::Stub => "stub",
            Grade::Start => "start",
            Grade::Gap => "gap",
        }
    }
}

/// Where a non-strict walk stopped without proving the next word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Anomaly {
    LeavesInstructionSections,
    ReachesTable,
    ReachesUndecodableWord,
}

impl Anomaly {
    pub fn name(self) -> &'static str {
        match self {
            Anomaly::LeavesInstructionSections => "leaves_instruction_sections",
            Anomaly::ReachesTable => "reaches_table",
            Anomaly::ReachesUndecodableWord => "reaches_undecodable_word",
        }
    }
}

#[derive(Clone, Copy)]
struct Span {
    addr: u64,
    size: u64,
    offset: u64,
    /// Index of this section's first word among all words.
    first: usize,
}

/// Every word of the instruction sections, as the walk's decoders see it.
pub struct Insns<'a> {
    data: &'a [u8],
    /// In the order of the image's instruction sections.
    spans: Vec<Span>,
    /// Span indexes ordered by address, for lookups.
    by_address: Vec<usize>,
    words: Vec<u32>,
    seen: Vec<Seen>,
    /// Actual section boundaries when the candidate spans exclude declared
    /// data. A cut before data is not a new noreturn-call section boundary.
    original_section_ends: Option<HashSet<u128>>,
}

impl<'a> Insns<'a> {
    /// `sections` must be the image's instruction sections in load-command order.
    pub fn new(data: &'a [u8], sections: &[&Section]) -> Insns<'a> {
        let mut spans = Vec::with_capacity(sections.len());
        let (mut words, mut seen) = (Vec::new(), Vec::new());
        for section in sections {
            spans.push(Span { addr: section.addr, size: section.size, offset: section.offset, first: words.len() });
            for at in (section.offset..section.offset + section.size).step_by(4) {
                let word = u32::from_le_bytes(data[at as usize..at as usize + 4].try_into().unwrap());
                words.push(word);
                seen.push(Seen::of(word));
            }
        }
        let mut by_address: Vec<usize> = (0..spans.len()).collect();
        by_address.sort_by_key(|&index| spans[index].addr);
        Insns { data, spans, by_address, words, seen, original_section_ends: None }
    }

    pub(crate) fn with_section_ends(mut self, ends: impl IntoIterator<Item = u128>) -> Self {
        self.original_section_ends = Some(ends.into_iter().collect());
        self
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Sorted `(addr, addr + size)` ranges of the instruction sections backing `self`.
    pub fn section_ranges(&self) -> Vec<(u64, u64)> {
        self.by_address
            .iter()
            .map(|&idx| (self.spans[idx].addr, self.spans[idx].addr.saturating_add(self.spans[idx].size)))
            .collect()
    }

    /// Index of the word at `pc`, if `pc` is the address of a word of an instruction section.
    pub fn index(&self, pc: u64) -> Option<usize> {
        let position = self.by_address.partition_point(|&index| self.spans[index].addr <= pc);
        let span = self.spans[*self.by_address.get(position.checked_sub(1)?)?];
        let delta = pc - span.addr;
        (delta < span.size && delta % 4 == 0).then(|| span.first + (delta / 4) as usize)
    }

    fn index_wide(&self, pc: i128) -> Option<usize> {
        u64::try_from(pc).ok().and_then(|pc| self.index(pc))
    }

    pub fn word(&self, index: usize) -> u32 {
        self.words[index]
    }

    pub fn seen(&self, index: usize) -> Seen {
        self.seen[index]
    }

    pub fn address(&self, index: usize) -> u64 {
        let position = self.spans.partition_point(|span| span.first <= index) - 1;
        let span = self.spans[position];
        span.addr + 4 * (index - span.first) as u64
    }

    /// File offset of the word at `index`.
    pub fn offset(&self, index: usize) -> u64 {
        let position = self.spans.partition_point(|span| span.first <= index) - 1;
        let span = self.spans[position];
        span.offset + 4 * (index - span.first) as u64
    }

    /// (index, address) of every word, sections in load-command order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.spans.iter().flat_map(|span| {
            (0..span.size / 4).map(move |word| (span.first + word as usize, span.addr + 4 * word))
        })
    }

    /// One past the highest word address.
    pub fn end(&self) -> u128 {
        self.spans.iter().map(|span| u128::from(span.addr) + u128::from(span.size)).max().unwrap_or(0)
    }

    /// The instruction-section ends, where a final noreturn call may stop.
    fn section_ends(&self) -> HashSet<u128> {
        self.original_section_ends.clone().unwrap_or_else(||
            self.spans.iter().map(|span| u128::from(span.addr) + u128::from(span.size)).collect())
    }

    /// Whether one actual word preserves the reaching values of `protected`
    /// (a mask of x0-x30 and NZCV): `preserves_registers` in the reference.
    fn preserves(&self, pc: u64, protected: u32) -> bool {
        self.index(pc).and_then(|index| a64::writes(self.words[index])).is_some_and(|writes| writes & protected == 0)
    }

    fn data(&self) -> &'a [u8] {
        self.data
    }
}

/// Where a proof reads the bytes of a jump table: `va_to_off` in the reference.
pub trait FileBacked {
    /// File offset of `length` file-backed bytes at `address`, in the data the instructions come from.
    fn offset_of(&self, address: u64, length: u64) -> Option<u64>;
}

impl FileBacked for Image {
    fn offset_of(&self, address: u64, length: u64) -> Option<u64> {
        Image::offset_of(self, address, length)
    }
}

/// A decoded hardened arm64e jump-table dispatch.
#[derive(Debug, Clone)]
pub struct JumpTable {
    pub dispatch: u64,
    pub guard_start: u64,
    pub table: u64,
    pub entries: u64,
    pub anchor: u64,
    /// The distinct targets, ascending.
    pub targets: Vec<i128>,
}

impl JumpTable {
    fn words(&self) -> impl Iterator<Item = u64> + '_ {
        (0..self.entries).map(move |entry| self.table + 4 * entry)
    }
}

const X16: u32 = 1 << 16;

/// The word at `pc - 4 * back`, if there is one.
fn before(insns: &Insns, pc: u64, back: u64) -> Option<(u64, u32, Seen)> {
    let at = pc.checked_sub(4 * back)?;
    let index = insns.index(at)?;
    Some((at, insns.word(index), insns.seen(index)))
}

/// Decode a hardened dispatch with an intact local clamp, or return None.
///
/// The six instructions ending at `pc` must be
/// `adrp x17, #page; add x17, x17, #low; ldrsw x16, [x17, x16, lsl #2]; adr x17, #anchor;
/// add x16, x17, x16; br x16`, and within the eight words before them a
/// `csel x16, x16, xzr, ls` (or `csneg`) must follow a `cmp x16, #N` or a
/// `cmp x16, xM` whose bound a `mov` sets. Every crossed word must preserve the
/// index, the flags or the bound. This local check does not prove that every
/// path into the dispatch runs the clamp; `table_entry_context` vetoes tables
/// whose guard can be entered past its start.
pub fn jump_table(insns: &Insns, image: &dyn FileBacked, pc: u64) -> Checked<Option<JumpTable>> {
    let Some((at, word, seen)) = before(insns, pc, 5) else { return Ok(None) };
    // The reference matches "x17, #0x..." and Capstone prints a page of zero as "#0".
    let page = a64::adrp_page(word, at);
    if seen.form() != Form::Adrp || a64::rd(word) != 17 || page == 0 {
        return Ok(None);
    }
    let Some((_, word, seen)) = before(insns, pc, 4) else { return Ok(None) };
    if seen.form() != Form::AddSameImmediate || a64::rd(word) != 17 || a64::immediate_is_shifted(word) {
        return Ok(None);
    }
    let low = a64::shifted_immediate(word);
    if !before(insns, pc, 3).is_some_and(|(_, _, seen)| seen.form() == Form::DispatchLoad) {
        return Ok(None);
    }
    let Some((at, word, seen)) = before(insns, pc, 2) else { return Ok(None) };
    let anchor = a64::adr_target(word, at);
    // An anchor printed in decimal (below ten) does not match "#0x...".
    if seen.form() != Form::Adr || a64::rd(word) != 17 || anchor <= 9 {
        return Ok(None);
    }
    if !before(insns, pc, 1).is_some_and(|(_, _, seen)| seen.form() == Form::DispatchAdd)
        || !before(insns, pc, 0).is_some_and(|(_, _, seen)| seen.form() == Form::DispatchBranch)
    {
        return Ok(None);
    }
    let (mut limit, mut guard_start): (Option<u128>, u64) = (None, 0);
    for slot in 6..14 {
        let Some((at, _, seen)) = before(insns, pc, slot) else { return Ok(None) };
        if seen.form() == Form::ClampSelect {
            for back in 1..6 {
                let Some((compare_at, compare, compare_seen)) = before(insns, at, back) else { return Ok(None) };
                match compare_seen.form() {
                    Form::CompareIndexImmediate => {
                        limit = Some(a64::shifted_immediate(compare).into());
                        guard_start = compare_at;
                        break;
                    }
                    Form::CompareIndexRegister => {
                        let bound = a64::rm(compare);
                        if bound == 31 {
                            limit = Some(0);
                            guard_start = compare_at;
                            break;
                        }
                        for setter_back in 1..6 {
                            let Some((setter_at, setter, setter_seen)) = before(insns, compare_at, setter_back) else {
                                return Ok(None);
                            };
                            if setter_seen.form() == Form::MoveConstant {
                                let (register, width, value) = a64::move_constant(setter)
                                    .ok_or_else(|| ProofError(format!("unreadable constant move at {setter_at:#x}")))?;
                                if register == bound {
                                    if u128::from(value) >= 1u128 << width {
                                        return Ok(None);
                                    }
                                    limit = Some(value.into());
                                    guard_start = setter_at;
                                    break;
                                }
                            }
                            if !insns.preserves(setter_at, 1 << bound) {
                                return Ok(None);
                            }
                        }
                        break;
                    }
                    _ => {}
                }
                if !insns.preserves(compare_at, X16 | a64::NZCV) {
                    return Ok(None);
                }
            }
            break;
        }
        if !insns.preserves(at, X16) {
            return Ok(None);
        }
    }
    let Some(limit) = limit else { return Ok(None) };
    let base = u128::from(page) + u128::from(low);
    let count = limit + 1;
    let start = u64::try_from(base).ok().zip(u64::try_from(4 * count).ok())
        .and_then(|(base, length)| image.offset_of(base, length))
        .ok_or_else(|| ProofError(format!("address {base:#x} is not file-backed")))?;
    let data = insns.data();
    let mut targets: Vec<i128> = (0..count as u64)
        .map(|entry| {
            let at = (start + 4 * entry) as usize;
            i128::from(anchor) + i128::from(i32::from_le_bytes(data[at..at + 4].try_into().unwrap()))
        })
        .collect();
    targets.sort_unstable();
    targets.dedup();
    Ok(Some(JumpTable { dispatch: pc, guard_start, table: base as u64, entries: count as u64, anchor, targets }))
}

/// Addresses formed by ADR, or ADRP followed by ADD; `excluded` names producers, not targets.
fn materialized(insns: &Insns, members: impl Iterator<Item = usize>, contains: impl Fn(u64) -> bool,
                excluded: &HashSet<u64>) -> Checked<BTreeSet<u128>> {
    let mut found = BTreeSet::new();
    for index in members {
        let pc = insns.address(index);
        if excluded.contains(&pc) {
            continue;
        }
        let (word, seen) = (insns.word(index), insns.seen(index));
        match seen.form() {
            Form::Adr => {
                found.insert(u128::from(a64::adr_target(word, pc)));
            }
            // The reference reads the text after '#' as a number and fails on this form.
            Form::AdrWithoutLabel => return fail(format!("adr without a label at {pc:#x}")),
            Form::Adrp => {
                let Some(next) = pc.checked_add(4).filter(|&next| contains(next)) else { continue };
                let following = insns.index(next).unwrap();
                let add = insns.word(following);
                if insns.seen(following).form() == Form::AddSameImmediate && a64::rd(add) == a64::rd(word) {
                    found.insert(u128::from(a64::adrp_page(word, pc)) + u128::from(a64::shifted_immediate(add)));
                }
            }
            _ => {}
        }
    }
    Ok(found)
}

/// Instruction addresses the finished proof's code forms with ADR, or ADRP
/// followed by ADD. Unlike `materialized` this never fails and reads every
/// ADR, labelled by the decoder or not: it only widens `Proof::entries`.
fn formed_by_proven_code(insns: &Insns, code: &[Option<Grade>]) -> Vec<u64> {
    let mut found = Vec::new();
    for (index, pc) in insns.iter() {
        if code[index].is_none() {
            continue;
        }
        let (word, seen) = (insns.word(index), insns.seen(index));
        let formed = match seen.form() {
            Form::Adr | Form::AdrWithoutLabel => Some(u128::from(a64::adr_target(word, pc))),
            Form::Adrp => pc.checked_add(4).and_then(|next| insns.index(next)).filter(|&next| code[next].is_some())
                .filter(|&next| insns.seen(next).form() == Form::AddSameImmediate && a64::rd(insns.word(next)) == a64::rd(word))
                .map(|next| u128::from(a64::adrp_page(word, pc)) + u128::from(a64::shifted_immediate(insns.word(next)))),
            _ => None,
        };
        if let Some(address) = formed.and_then(|address| u64::try_from(address).ok()).filter(|&address| insns.index(address).is_some()) {
            found.push(address);
        }
    }
    found
}

/// The conservative entry superset that vetoes jump-table guards.
struct TableContext {
    candidates: HashMap<u64, JumpTable>,
    /// Candidate dispatches in the order they were found.
    order: Vec<u64>,
    /// dispatch -> an entry that lands after the start of its guard.
    rejected: HashMap<u64, i128>,
}

/// `table_entry_context`: every direct transfer, every materialized address and
/// every locally recognized table contributes potential entries, whether or not
/// its source is proven code. They only disqualify table bounds; they never
/// grant code roots. `roots` are all declared roots and guard-only entries.
fn table_entry_context(insns: &Insns, image: &dyn FileBacked, roots: &BTreeSet<i128>) -> Checked<TableContext> {
    let mut entries: Vec<i128> = roots.iter().copied().collect();
    let (mut candidates, mut order) = (HashMap::new(), Vec::new());
    for (index, pc) in insns.iter() {
        let (word, seen) = (insns.word(index), insns.seen(index));
        if seen.flow().is_direct() {
            entries.push(a64::branch_target(word, pc, seen.flow()).into());
        }
        if seen.form() == Form::DispatchBranch {
            if let Some(table) = jump_table(insns, image, pc)? {
                entries.extend(&table.targets);
                order.push(pc);
                candidates.insert(pc, table);
            }
        }
    }
    // A recognized dispatch consumes its own `adr x17, .` only as the base of
    // the relative table. That self-reference is not an independent entry into
    // the middle of the clamp, so that producer (never its target) is excluded.
    let anchors: HashSet<u64> = candidates.values()
        .filter(|table| Some(table.anchor) == table.dispatch.checked_sub(8))
        .map(|table| table.anchor)
        .collect();
    entries.extend(materialized(insns, 0..insns.len(), |pc| insns.index(pc).is_some(), &anchors)?
        .into_iter().map(|address| address as i128));
    entries.sort_unstable();
    entries.dedup();
    let mut rejected = HashMap::new();
    for pc in &order {
        let table = &candidates[pc];
        let after = entries.partition_point(|&entry| entry <= i128::from(table.guard_start));
        if let Some(&entry) = entries.get(after) {
            if entry <= i128::from(*pc) {
                rejected.insert(*pc, entry);
            }
        }
    }
    Ok(TableContext { candidates, order, rejected })
}

/// What one walk found.
struct Walked {
    found: Vec<usize>,
    tables: Vec<u64>,
    anomalies: Vec<(Anomaly, i128)>,
    /// Addresses in code other proofs own where a path ended.
    reached: Vec<u64>,
}

struct Walker<'a, 'b> {
    insns: &'b Insns<'a>,
    /// Ranges of code that other proofs own; reaching one ends that path.
    external: &'b [(u64, u64)],
    starts: &'b BTreeSet<u64>,
    section_ends: HashSet<u128>,
    context: TableContext,
}

impl Walker<'_, '_> {
    fn is_start(&self, pc: i128) -> bool {
        u64::try_from(pc).is_ok_and(|pc| self.starts.contains(&pc))
    }

    /// Follow control flow from `roots` (last first); a strict walk returns
    /// None instead of stopping at a doubtful word. `code` holds the grades of
    /// words already proven; a walk stops where it reaches them.
    fn walk(&self, roots: &[i128], code: &[Option<Grade>], data_words: &HashSet<u64>, strict: bool)
            -> Checked<Option<Walked>> {
        let insns = self.insns;
        // This also covers a new caller entering a dispatch already present in code.
        for pc in &self.context.order {
            if let Some(entry) = self.context.rejected.get(pc) {
                if insns.index(*pc).is_some_and(|index| code[index].is_some()) {
                    return fail(format!("jump-table clamp at {pc:#x} can be bypassed by entry {entry:#x}"));
                }
            }
        }
        let mut found_set: HashSet<usize> = HashSet::new();
        let (mut found, mut tables, mut anomalies, mut work) = (Vec::new(), Vec::new(), Vec::new(), roots.to_vec());
        let mut reached = Vec::new();
        while let Some(mut pc) = work.pop() {
            let mut after_call = false;
            loop {
                let index = insns.index_wide(pc);
                if index.is_some_and(|index| code[index].is_some() || found_set.contains(&index)) {
                    break;
                }
                let seen = index.map(|index| insns.seen(index));
                if seen.is_none() && u64::try_from(pc).is_ok_and(|pc| {
                    let position = self.external.partition_point(|&(begin, _)| begin <= pc);
                    position > 0 && pc < self.external[position - 1].1
                }) {
                    reached.push(pc as u64);
                    break;      // another proof owns this code
                }
                if strict && after_call && seen.is_some_and(|seen| seen.flow() == Flow::Udf) {
                    break;      // the trap clang places after a call to a noreturn function
                }
                let in_table = u64::try_from(pc).is_ok_and(|pc| data_words.contains(&pc));
                let unusable = match seen {
                    None => Some(Anomaly::LeavesInstructionSections),
                    Some(seen) if !seen.decoded() => Some(Anomaly::ReachesUndecodableWord),
                    Some(_) if in_table => Some(Anomaly::ReachesTable),
                    Some(seen) if strict && seen.flow() == Flow::Udf => Some(Anomaly::ReachesUndecodableWord),
                    Some(_) => None,
                };
                if let Some(kind) = unusable {
                    if strict {
                        return Ok(None);
                    }
                    // The reference names a table before an undecodable word.
                    let kind = if seen.is_some() && in_table { Anomaly::ReachesTable } else { kind };
                    anomalies.push((kind, pc));
                    break;
                }
                let (index, seen) = (index.unwrap(), seen.unwrap());
                let (word, flow) = (insns.word(index), seen.flow());
                // A call's stack-argument cleanup still counts as following the call.
                after_call = flow.is_call() || (after_call && flow == Flow::AddSp);
                found_set.insert(index);
                found.push(index);
                let address = pc as u64;
                match flow {
                    Flow::Branch => {
                        work.push(a64::branch_target(word, address, flow).into());
                        break;
                    }
                    Flow::Call | Flow::Conditional | Flow::CompareBranch => {
                        work.push(a64::branch_target(word, address, flow).into());
                    }
                    Flow::Stop | Flow::Udf => break,
                    Flow::Indirect => {
                        if let Some(entry) = self.context.rejected.get(&address) {
                            return fail(format!("jump-table clamp at {address:#x} can be bypassed by entry {entry:#x}"));
                        }
                        if let Some(table) = self.context.candidates.get(&address) {
                            tables.push(address);
                            work.extend(&table.targets);
                        }
                        break;
                    }
                    _ => {}
                }
                pc += 4;
                if after_call && self.section_ends.contains(&(pc as u128)) {
                    // A final noreturn call (with its stack cleanup) may end exactly at an
                    // instruction-section boundary. Its queued callee must still prove.
                    break;
                }
                if self.is_start(pc) {
                    // Only a call to a noreturn function may run into the next atom, unless
                    // that atom is already proven code (offlineasm places a global label
                    // every few instructions).
                    let next = insns.index_wide(pc);
                    let proven = next.is_some_and(|next| code[next].is_some() || found_set.contains(&next));
                    if strict && !after_call && !proven {
                        return Ok(None);
                    }
                    break;
                }
            }
        }
        Ok(Some(Walked { found, tables, anomalies, reached }))
    }
}

/// The result of a proof, with the per-grade root counts the reference reports.
pub struct Proof<'a> {
    pub insns: Insns<'a>,
    /// Grade of each word of `insns`, or None when it is not proven code.
    pub code: Vec<Option<Grade>>,
    pub data_words: HashSet<u64>,
    /// Decoded jump tables, in the order the proof found them.
    pub tables: Vec<JumpTable>,
    pub anomalies: Vec<(Anomaly, i128)>,
    pub roots: RootCounts,
    /// The declared function starts (`LC_FUNCTION_STARTS`), which bound atoms.
    pub starts: BTreeSet<u64>,
    /// Instruction addresses that something other than a proven predecessor may
    /// transfer to: every declared root of any grade, every root a walk was
    /// tried from, and every address proven code forms with ADR or ADRP+ADD.
    /// A superset is harmless to its one user, the store-exclusive closure.
    pub entries: HashSet<u64>,
    /// Addresses in code other proofs own (`Roots::external`) where an accepted
    /// walk ended: calls and branches into other images or stub islands of a
    /// cache, and transfers into the middle of a word. This proof says nothing
    /// about what is there.
    pub reached: BTreeSet<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootCounts {
    pub unwind: usize,
    pub pointer_accepted: usize,
    pub start_accepted: usize,
    /// Accepted roots of each ordered grade, in order.
    pub ordered_accepted: Vec<(Grade, usize)>,
    pub gap_accepted: Option<usize>,
    /// (root, grade) of every tentative walk that failed and was not later accepted.
    pub rejected: Vec<(i128, Grade)>,
}

impl Proof<'_> {
    pub fn proven(&self) -> usize {
        self.code.iter().filter(|grade| grade.is_some()).count()
    }

    pub fn grade(&self, pc: u64) -> Option<Grade> {
        self.insns.index(pc).and_then(|index| self.code[index])
    }
}

/// The roots a proof starts from.
pub struct Roots {
    pub strong: BTreeSet<u64>,
    pub weak: BTreeSet<u64>,
    pub starts: BTreeSet<u64>,
    pub pointers: BTreeSet<u64>,
    /// Further tentative grades, tried in this order after code pointers: landing
    /// pads for a standalone image, then stub entries in a shared cache.
    pub ordered: Vec<(Grade, BTreeSet<u64>)>,
    /// Declared addresses that only veto table guards.
    pub guard_entries: BTreeSet<u64>,
    /// Sorted, disjoint ranges of code that other proofs own (a shared cache).
    pub external: Vec<(u64, u64)>,
}

/// `prove_roots`: strong roots are walked first, then code pointers and
/// ADR/ADRP addresses, landing pads and bare starts, each accepted only after a
/// strict tentative walk; then roots that ran into a start proven only later
/// are retried, and finally, when `gaps` is set, code after a proven
/// terminator inside a proven atom.
pub fn prove_roots<'a>(insns: Insns<'a>, image: &dyn FileBacked, roots: &Roots, gaps: bool) -> Checked<Proof<'a>> {
    let potential: BTreeSet<i128> = roots.strong.iter().chain(&roots.weak).chain(&roots.starts).chain(&roots.pointers)
        .chain(&roots.guard_entries).chain(roots.ordered.iter().flat_map(|(_, extra)| extra))
        .map(|&address| i128::from(address)).collect();
    let context = table_entry_context(&insns, image, &potential)?;
    let mut entries: HashSet<u64> = potential.iter().filter_map(|&pc| u64::try_from(pc).ok())
        .filter(|&pc| insns.index(pc).is_some()).collect();
    drop(potential);
    let walker = Walker { insns: &insns, external: &roots.external, starts: &roots.starts, section_ends: insns.section_ends(), context };
    let mut code: Vec<Option<Grade>> = vec![None; insns.len()];
    let strong: Vec<i128> = roots.strong.iter().filter(|&&pc| insns.index(pc).is_some()).map(|&pc| pc.into()).collect();
    let first = walker.walk(&strong, &code, &HashSet::new(), false)?.expect("a non-strict walk always finishes");
    for &index in &first.found {
        code[index] = Some(Grade::Unwind);
    }
    let mut tables: Vec<u64> = first.tables;
    let anomalies = first.anomalies;
    let reached = std::cell::RefCell::new(first.reached.into_iter().collect::<BTreeSet<u64>>());
    let table_words = |dispatches: &[u64]| -> Vec<u64> {
        dispatches.iter().flat_map(|pc| walker.context.candidates[pc].words()).collect()
    };
    let mut data_words: HashSet<u64> = table_words(&tables).into_iter().collect();
    let mut tried: HashSet<i128> = HashSet::new();
    let mut rejected: Vec<(i128, Grade)> = Vec::new();

    let attempt = |root: i128, grade: Grade, code: &mut Vec<Option<Grade>>, tables: &mut Vec<u64>,
                       data_words: &mut HashSet<u64>, tried: &mut HashSet<i128>,
                       rejected: &mut Vec<(i128, Grade)>| -> Checked<Option<Vec<usize>>> {
        tried.insert(root);
        let result = walker.walk(&[root], code, data_words, true)?;
        let accepted = result.filter(|walked| {
            if walked.tables.is_empty() { return true; }
            let found: HashSet<usize> = walked.found.iter().copied().collect();
            !table_words(&walked.tables).iter().any(|&word| {
                insns.index(word).is_some_and(|index| code[index].is_some() || found.contains(&index))
            })
        });
        let Some(walked) = accepted else {
            rejected.push((root, grade));
            return Ok(None);
        };
        for &index in &walked.found {
            code[index] = Some(grade);
        }
        reached.borrow_mut().extend(walked.reached.iter().copied());
        data_words.extend(table_words(&walked.tables));
        tables.extend(walked.tables);
        Ok(Some(walked.found))
    };
    let open = |pc: i128, code: &[Option<Grade>], data_words: &HashSet<u64>, tried: &HashSet<i128>| {
        insns.index_wide(pc).is_some_and(|index| code[index].is_none())
            && !u64::try_from(pc).is_ok_and(|pc| data_words.contains(&pc))
            && !tried.contains(&pc)
    };

    let (mut pointer_accepted, mut start_accepted) = (0usize, 0usize);
    let mut ordered_accepted: Vec<(Grade, usize)> = roots.ordered.iter().map(|(grade, _)| (*grade, 0)).collect();
    // Each wave snapshots its sorted open roots before any walks, including
    // roots another walk in that wave may reach. Code, data and tried only
    // grow, so a previously closed candidate never needs to be proposed again.
    let none = HashSet::new();
    let mut pointers = roots.pointers.iter().map(|&pc| i128::from(pc));
    let mut frontier = first.found;
    loop {
        // An ADRP can become productive after its ADD is proven. Look back
        // by address, not index: adjacent sections can be out of file order.
        let producers = frontier.drain(..).filter_map(|index| match insns.seen(index).form() {
            Form::Adr | Form::AdrWithoutLabel | Form::Adrp => Some(index),
            Form::AddSameImmediate => insns.address(index).checked_sub(4)
                .and_then(|pc| insns.index(pc))
                .filter(|&prev| code[prev].is_some() && insns.seen(prev).form() == Form::Adrp),
            _ => None,
        });
        let formed = materialized(&insns, producers,
                                  |pc| insns.index(pc).is_some_and(|index| code[index].is_some()), &none)?;
        let candidates: BTreeSet<i128> = pointers.by_ref()
            .chain(formed.into_iter().map(|pc| pc as i128))
            .filter(|&pc| open(pc, &code, &data_words, &tried))
            .collect();
        if candidates.is_empty() {
            break;
        }
        for root in candidates {
            if let Some(found) = attempt(root, Grade::Pointer, &mut code, &mut tables, &mut data_words,
                                         &mut tried, &mut rejected)? {
                pointer_accepted += 1;
                frontier.extend(found);
            }
        }
    }
    drop(frontier);
    for (position, (grade, extra)) in roots.ordered.iter().enumerate() {
        for &root in extra {
            if open(root.into(), &code, &data_words, &tried) {
                ordered_accepted[position].1 += usize::from(attempt(root.into(), *grade, &mut code, &mut tables,
                                                                    &mut data_words, &mut tried, &mut rejected)?.is_some());
            }
        }
    }
    for &root in &roots.weak {
        if open(root.into(), &code, &data_words, &tried) {
            start_accepted += usize::from(attempt(root.into(), Grade::Start, &mut code, &mut tables, &mut data_words,
                                                  &mut tried, &mut rejected)?.is_some());
        }
    }
    // A root that ran into a start proven only later is tried again until nothing changes.
    loop {
        let retry = std::mem::take(&mut rejected);
        let mut progress = false;
        for (root, grade) in retry {
            let index = insns.index_wide(root);
            if index.is_some_and(|index| code[index].is_some()) || u64::try_from(root).is_ok_and(|pc| data_words.contains(&pc)) {
                continue;
            }
            if attempt(root, grade, &mut code, &mut tables, &mut data_words, &mut tried, &mut rejected)?.is_some() {
                match grade {
                    Grade::Pointer => pointer_accepted += 1,
                    Grade::Start => start_accepted += 1,
                    Grade::Unwind | Grade::Gap => unreachable!("gap roots are never retried"),
                    other => {
                        let entry = ordered_accepted.iter_mut().find(|(grade, _)| *grade == other).unwrap();
                        entry.1 += 1;
                    }
                }
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    let mut gap_accepted = None;
    if gaps {
        let mut accepted = 0;
        let atoms: Vec<u64> = roots.starts.iter().copied().collect();
        let last = insns.end();
        loop {
            let mut progress = false;
            for (position, &start) in atoms.iter().enumerate() {
                if !insns.index(start).is_some_and(|index| code[index].is_some()) {
                    continue;
                }
                let end = atoms.get(position + 1).map_or(last, |&next| u128::from(next));
                let mut pc = u128::from(start);
                while pc + 4 < end {
                    let after = pc + 4;
                    let ends_run = u64::try_from(pc).ok().and_then(|pc| insns.index(pc))
                        .is_some_and(|index| code[index].is_some() && insns.seen(index).flow().ends_run());
                    if ends_run && open(after as i128, &code, &data_words, &tried)
                        && attempt(after as i128, Grade::Gap, &mut code, &mut tables, &mut data_words, &mut tried,
                                   &mut rejected)?.is_some()
                    {
                        accepted += 1;
                        progress = true;
                    }
                    pc += 4;
                }
            }
            if !progress {
                break;
            }
        }
        gap_accepted = Some(accepted);
    }
    data_words.extend(literal_pool_words(&insns, &code, &roots.starts));
    let conflict = data_words.iter().copied()
        .filter(|&word| insns.index(word).is_some_and(|index| code[index].is_some())).min();
    if let Some(word) = conflict {
        return fail(format!("jump table overlaps proven code at {word:#x}"));
    }
    let counts = RootCounts {
        unwind: roots.strong.len(), pointer_accepted, start_accepted, ordered_accepted, gap_accepted, rejected,
    };
    let tables = tables.iter().map(|pc| walker.context.candidates[pc].clone()).collect();
    drop(walker);
    entries.extend(tried.iter().filter_map(|&pc| u64::try_from(pc).ok()).filter(|&pc| insns.index(pc).is_some()));
    entries.extend(formed_by_proven_code(&insns, &code));
    let reached = reached.into_inner();
    Ok(Proof { insns, code, data_words, tables, anomalies, roots: counts, starts: roots.starts.clone(), entries, reached })
}

/// The image's instruction sections, checked as the rewriter checks them.
pub fn instruction_sections(image: &Image) -> Checked<Vec<&Section>> {
    let mut sections = Vec::new();
    for segment in &image.segments {
        for section in &segment.sections {
            if section.size == 0 || section.flags & crate::image::INSTRUCTIONS == 0 {
                continue;
            }
            if segment.initprot & 4 == 0 {
                return fail(format!("instruction section {} is not executable", section.name));
            }
            if section.zero_fill() {
                return fail("zero-fill instruction section");
            }
            if section.addr % 4 != 0 || section.size % 4 != 0 {
                return fail("unaligned instruction section");
            }
            sections.push(section);
        }
    }
    Ok(sections)
}

/// Words inside instruction sections proven to be read as literal-pool data by
/// proven `LDR Wt/Xt/St/Dt/Qt, #label` or `ADR Xd, #label; ...; LD1 {v..}, [Xd]`
/// sequences, provided none of the referenced words are proven code or declared
/// function starts.
fn literal_pool_words(insns: &Insns, code: &[Option<Grade>], starts: &BTreeSet<u64>) -> Vec<u64> {
    let mut words = Vec::new();
    let mut record = |target: i128, bytes: u64| {
        if target < 0 || target % 4 != 0 || bytes == 0 || bytes % 4 != 0 {
            return;
        }
        let Ok(base) = u64::try_from(target) else { return };
        let count = bytes / 4;
        for step in 0..count {
            let Some(va) = base.checked_add(step * 4) else { return };
            let Some(idx) = insns.index(va) else { return };
            if code[idx].is_some() || starts.contains(&va) {
                return;
            }
        }
        for step in 0..count {
            words.push(base + step * 4);
        }
    };
    for (index, pc) in insns.iter() {
        if code[index].is_none() {
            continue;
        }
        let word = insns.word(index);
        // LDR (literal) integer & SIMD/FP: op0 bits [29:24]: 0x18 (W/X/SW) or 0x1C (S/D/Q).
        if word & 0x3B00_0000 == 0x1800_0000 {
            let opc = (word >> 30) & 3;
            let vr = (word >> 26) & 1;
            let size = match (vr, opc) {
                (0, 0) | (1, 0) => 4u64,
                (0, 1) | (0, 2) | (1, 1) => 8u64,
                (1, 2) => 16u64,
                _ => 0u64,
            };
            if size != 0 {
                let imm19 = ((word >> 5) & 0x7_FFFF) as i32;
                let signed = (imm19 << 13) >> 13;
                record(i128::from(pc) + i128::from(signed) * 4, size);
            }
        } else if word & 0x9F00_0000 == 0x1000_0000 {
            // ADR Xd, #imm21 followed within a straight-line proven run by LD1 {v..}, [Xd]
            let rd = word & 31;
            if rd == 31 {
                continue;
            }
            let imm21 = ((((word >> 5) & 0x7_FFFF) << 2) | ((word >> 29) & 3)) as i32;
            let signed = (imm21 << 11) >> 11;
            let target = i128::from(pc) + i128::from(signed);
            for ahead in 1..=8u64 {
                let Some(next_pc) = pc.checked_add(ahead * 4) else { break };
                let Some(next_idx) = insns.index(next_pc) else { break };
                if code[next_idx].is_none() {
                    break;
                }
                let w = insns.word(next_idx);
                let flow = insns.seen(next_idx).flow();
                // Advanced SIMD load multiple structures (no offset): 0 Q 00110001000000 opcode size Rn Rt
                if w & 0xBFFF_0000 == 0x0C40_0000 && ((w >> 5) & 31) == rd {
                    let q = (w >> 30) & 1;
                    let opcode = (w >> 12) & 0xF;
                    let nregs = match opcode {
                        0x7 => 1u64,
                        0xA => 2u64,
                        0x6 => 3u64,
                        0x2 => 4u64,
                        _ => 0u64,
                    };
                    if nregs != 0 {
                        record(target, nregs * if q == 1 { 16 } else { 8 });
                    }
                    break;
                }
                if !matches!(flow, Flow::Straight | Flow::AddSp) {
                    break;
                }
            }
        }
    }
    words
}

/// `prove`: the declared entries, roots and landing pads of a standalone image,
/// then the proof with the gap grade.
pub fn prove<'a>(data: &'a [u8], image: &Image, sections: &[&Section]) -> Checked<Proof<'a>> {
    let guard_entries = crate::entries::declared_entries(data).map_err(|error| ProofError(error.to_string()))?;
    let insns = Insns::new(data, sections);
    let seeds = crate::roots::seeds(data, image)?;
    let landing = crate::roots::image_landing_pads(data, image)?;
    let stubs = crate::roots::image_stub_entries(image);
    let pointers = crate::roots::pointer_targets(data, image)?;
    let mut ordered = vec![(Grade::Landing, landing)];
    if !stubs.is_empty() {
        ordered.push((Grade::Stub, stubs));
    }
    let roots = Roots {
        strong: seeds.strong, weak: seeds.weak, starts: seeds.starts, pointers,
        ordered, guard_entries, external: vec![],
    };
    prove_roots(insns, image, &roots, true)
}

/// Per-grade counts of the proven words, for reports.
pub fn grade_counts(proof: &Proof) -> BTreeMap<&'static str, usize> {
    let mut counts = BTreeMap::new();
    for grade in proof.code.iter().flatten() {
        *counts.entry(grade.name()).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod standalone_stubs_and_literals_tests {
    use super::*;
    use crate::image::Segment;

    fn make_section(name: &str, addr: u64, offset: u64, size: u64, flags: u32, reserved2: u32) -> Section {
        Section {
            name: name.into(), segment: "__TEXT".into(), addr, size, offset, flags,
            align: 2, reloff: 0, nreloc: 0, reserved2,
        }
    }

    #[test]
    fn pointer_waves_revisit_split_pairs_and_preserve_candidate_order() {
        struct NoTables;
        impl FileBacked for NoTables {
            fn offset_of(&self, _: u64, _: u64) -> Option<u64> { None }
        }
        // The strong walk stops at the start immediately following ADRP.
        // In the first wave both ADD and RET are explicit roots. ADD reaches
        // RET first, but both attempts still count. The pair then exposes an
        // ADR chain. Its last link points at an invalid strict root (UDF).
        let words: [u32; 10] = [
            0x9100_3021, 0xd65f_03c0, // 1004: ADD X1, X1, #12; RET
            0x1000_0040, 0xd65f_03c0, // 100c: ADR X0, .+8; RET
            0x1000_0040, 0xd65f_03c0, // 1014: ADR X0, .+8; RET
            0x1000_0040, 0xd65f_03c0, // 101c: ADR X0, .+8; RET
            0, 0x9000_0001,           // 1024: UDF; 1000: ADRP X1, page
        ];
        let raw: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let head = make_section("head", 0x1000, 36, 4, 0x8000_0400, 0);
        let tail = make_section("tail", 0x1004, 0, 36, 0x8000_0400, 0);
        let roots = Roots {
            strong: [0x1000].into(), starts: [0x1004].into(), pointers: [0x1004, 0x1008].into(),
            weak: BTreeSet::new(), ordered: vec![], guard_entries: BTreeSet::new(), external: vec![],
        };
        let proof = prove_roots(Insns::new(&raw, &[&tail, &head]), &NoTables, &roots, false).unwrap();
        assert_eq!(proof.roots.pointer_accepted, 5);
        assert_eq!(proof.roots.rejected, [(0x1024, Grade::Pointer)]);
        assert_eq!(proof.grade(0x1000), Some(Grade::Unwind));
        assert_eq!(proof.grade(0x1024), None);
        assert_eq!(&proof.code[..8], &[Some(Grade::Pointer); 8]);
    }

    #[test]
    fn image_stub_entries_strides_symbol_stubs() {
        let sec = make_section("__stubs", 0x94ac, 0x94ac, 0x24, 0x8000_0408, 12);
        let seg = Segment {
            name: "__TEXT".into(), vmaddr: 0, vmsize: 0x10000, fileoff: 0, filesize: 0x10000,
            maxprot: 5, initprot: 5, flags: 0, sections: vec![sec],
        };
        let img = Image {
            cpu_type: crate::image::CPU_TYPE_ARM64, subtype_raw: 2, file_type: 6, flags: 0,
            ncmds: 0, sizeofcmds: 0, segments: vec![seg], data_in_code: vec![],
            candidate_ranges: vec![], code_signature: None, chained_fixups: None,
            blockers: vec![], warnings: vec![],
        };
        let entries = crate::roots::image_stub_entries(&img);
        assert_eq!(entries.into_iter().collect::<Vec<_>>(), vec![0x94ac, 0x94b8, 0x94c4]);
    }

    #[test]
    fn literal_pool_marks_adr_ld1_and_ldr_literal_but_skips_starts() {
        // 0x1000: ldr d1, #0x1014       (0x5c0000a1 -> imm19=5, +20 bytes = 0x1014, 8B)
        // 0x1004: adr x0, #0x101c       (0x100000c0 -> imm21=+24 = 0x101c)
        // 0x1008: fcvt d0, s0           (0x1e22c000)
        // 0x100c: ld1 {v16.1d..v19.1d}, [x0] (0x0c402c10 -> Q=0, opcode=2 (4 regs), size=3, Rn=0, Rt=16 -> 32B)
        // 0x1010: ret                   (0xd65f03c0)
        // 0x1014..0x101b: double literal (8B)
        // 0x101c..0x103b: 4-double Taylor table (32B), including 0xf8e397b6 (1/8! low word) at 0x1024
        let words: Vec<u32> = vec![
            0x5c00_00a1, 0x1000_00c0, 0x1e22_c000, 0x0c40_2c10, 0xd65f_03c0,
            0x652b_82fe, 0x4067_1547,
            0x02f9_f08f, 0x3e92_eb34, 0xf8e3_97b6, 0x3efa_0005,
            0x044b_54a7, 0x3f56_c16e, 0x549b_8f53, 0x3fa5_5555,
        ];
        let mut raw = Vec::new();
        for w in &words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        let sec = make_section("__text", 0x1000, 0, raw.len() as u64, 0x8000_0400, 0);
        let insns = Insns::new(&raw, &[&sec]);
        let mut code = vec![None; words.len()];
        for slot in &mut code[..5] {
            *slot = Some(Grade::Unwind);
        }
        let found: HashSet<u64> = literal_pool_words(&insns, &code, &BTreeSet::new()).into_iter().collect();
        assert!(found.contains(&0x1014) && found.contains(&0x1018));
        assert!(found.contains(&0x101c) && found.contains(&0x1024) && found.contains(&0x1038));
        assert!(!found.contains(&0x1000) && !found.contains(&0x1010));

        // Negative control: if 0x1024 is declared as a function start, the 32B block is NOT marked data.
        let mut starts = BTreeSet::new();
        starts.insert(0x1024);
        let guarded: HashSet<u64> = literal_pool_words(&insns, &code, &starts).into_iter().collect();
        assert!(guarded.contains(&0x1014));
        assert!(!guarded.contains(&0x1024));
    }
}
