// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Sosetta proper: translate one thin arm64e userland Mach-O for `sm8250-kryo585`.
//!
//! Ported from the retired Python `scripts/sosetta/translate.py`. Stage 1 is the equal-width
//! PAuth lowering with all of its Mach-O, code-proof and signature gates.
//! Stage 2 classifies every instruction the proof reached, as stage 1 leaves
//! it, lowers the foreign ones it has a rule for and records the rest. Its
//! output differs from the stage 1 output only in bytes it accounts for.
//!
//! `PlanMode::ReferenceV1` is that port, held to the frozen Python results.
//! `PlanMode::PostRiir` adds what Python never had: escapes of a live
//! reservation stop blocking islands once every store-exclusive is closed
//! (`islands::consumer_closure`), island pools may span several zero gaps, and
//! every retained site is given a runtime tier.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::commpage;
use crate::image::{self, Image};
use crate::islands::{self, Allocator, ConsumerClosure, LiveExclusive, Pool, PoolSpan};
use crate::json::{hex, Json};
use crate::macho::{resign_code_pages, stage_adhoc_signature, validated_code_directory, verify_code_pages, CodeSigRange};
use crate::pacga::Policy;
use crate::pauth;
use crate::proof::{self, Proof};
use crate::rules::{self, LoweringKind, FRAME};
use crate::runtime_tier::{self, RuntimeTier};
use crate::sha256::{sha256, sha256_hex};
use crate::stage1::{self, Stage1Error};
use crate::tables;
use crate::verdict::{self, Status, Verdict};

pub const SCHEMA: &str = "sosetta-translation-v1";
/// Per-feature site records kept in a report.
const SITE_LIMIT: usize = 4096;
/// Open store-exclusives listed in a report; the total is always given.
const OPEN_LIMIT: usize = 256;

/// Analysis and pool mode:
/// - `ReferenceV1`: exact Python-oracle parity (the frozen parity suites).
/// - `PostRiir`: closed store-exclusive consumers, multi-span zero-gap pools and runtime tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlanMode {
    #[default]
    ReferenceV1,
    PostRiir,
}

type Checked<T> = Result<T, Stage1Error>;

fn require(condition: bool, message: impl FnOnce() -> String) -> Checked<()> {
    if condition { Ok(()) } else { Err(Stage1Error(message())) }
}

fn error(message: impl std::fmt::Display) -> Stage1Error {
    Stage1Error(message.to_string())
}

fn word_text(word: u32) -> String {
    format!("{word:#010x}")
}

/// One audited site: (address, file offset, word after stage 1, stage-1 blocker).
struct Site {
    va: u64,
    fileoff: u64,
    word: u32,
    blocker: Option<String>,
}

struct Record {
    va: u64,
    fileoff: u64,
    word: u32,
    name: String,
    feature: String,
}

struct Inline {
    record: Record,
    replacement: u32,
    rule: &'static str,
    strategy: String,
}

struct Placed {
    record: Record,
    rule: &'static str,
    strategy: String,
    stack_bytes: u32,
    island_va: u64,
    island_fileoff: u64,
    helper_va: Option<u64>,
    site_word: u32,
    words: Vec<u32>,
}

struct Retained {
    record: Record,
    reason: String,
    runtime_tier: RuntimeTier,
    function: Option<u64>,
}

/// Every decision for one image.
pub struct Plan {
    mode: PlanMode,
    census: BTreeMap<&'static str, usize>,
    native_requires: BTreeMap<&'static str, usize>,
    inline: Vec<Inline>,
    islands: Vec<Placed>,
    helpers: Vec<islands::SharedHelper>,
    retained: Vec<Retained>,
    functions: BTreeMap<u64, Json>,
    pool: Option<Pool>,
    spans: Vec<PoolSpan>,
    total_pool_bytes: u64,
    used: u64,
    exclusive: LiveExclusive,
    /// The store-exclusive closure, in `PostRiir` mode.
    closure: Option<ConsumerClosure>,
    proof: Json,
}

impl Plan {
    pub fn retained_sites(&self) -> usize {
        self.retained.len()
    }
}

/// The words each proven instruction holds after stage 1, computed with the
/// stage's own per-instruction policy. When the stage's real output is given
/// the two must agree, so an audit and a translation see identical code.
fn visit_proven_sites(proof: &Proof, image: &Image, stage1: Option<&[u8]>, policy: Policy,
                      mut visit: impl FnMut(Site)) -> Checked<usize> {
    let dice = stage1::data_in_code_words(image);
    let mut edits = 0usize;
    for (index, va) in proof.insns.iter() {
        let fileoff = proof.insns.offset(index);
        if proof.code[index].is_none() || dice.contains(&fileoff) {
            continue;
        }
        let (mut word, mut blocker) = (proof.insns.word(index), None);
        match pauth::lower_with(word, policy) {
            Ok(Some((_, replacement))) => {
                word = replacement;
                edits += 1;
            }
            Ok(None) => {}
            Err(failure) => blocker = Some(failure.reason.to_owned()),
        }
        if let Some(stage1) = stage1 {
            let at = fileoff as usize;
            require(blocker.is_none() && stage1[at..at + 4] == word.to_le_bytes(),
                    || format!("equal-width stage output differs from its policy at {va:#x}"))?;
        }
        visit(Site { va, fileoff, word, blocker });
    }
    Ok(edits)
}

/// Function start, direct callers and capability tests for retained sites.
fn function_context(proof: &Proof, addresses: &[u64]) -> (HashMap<u64, u64>, BTreeMap<u64, Json>) {
    let starts: Vec<u64> = proof.starts.iter().copied().collect();
    let last = proof.insns.end();
    let mut wanted: HashMap<u64, (u64, u128)> = HashMap::new();
    for &address in addresses {
        let position = starts.partition_point(|&start| start <= address);
        if position > 0 {
            let end = starts.get(position).map_or(last, |&next| u128::from(next));
            wanted.insert(address, (starts[position - 1], end));
        }
    }
    let functions: BTreeSet<(u64, u128)> = wanted.values().copied().collect();
    let entries: BTreeSet<u64> = functions.iter().map(|&(start, _)| start).collect();
    let mut callers: HashMap<u64, usize> = HashMap::new();
    for (index, pc) in proof.insns.iter() {
        let seen = proof.insns.seen(index);
        if proof.code[index].is_some() && matches!(seen.flow(), crate::a64::Flow::Branch | crate::a64::Flow::Call) {
            let target = crate::a64::branch_target(proof.insns.word(index), pc, seen.flow());
            if entries.contains(&target) {
                *callers.entry(target).or_insert(0) += 1;
            }
        }
    }
    let mut details = BTreeMap::new();
    for &(start, end) in &functions {
        let bits = commpage::capability_tests(proof, start, u64::try_from(end).unwrap_or(u64::MAX));
        details.insert(start, Json::object()
            .with("function", hex(start))
            .with("direct_branches_to_entry", callers.get(&start).copied().unwrap_or(0))
            .with("capability_bits_tested", Json::List(bits.into_iter().map(|bit| Json::object()
                .with("bit", bit).with("name", commpage::bit_name(bit))).collect())));
    }
    (wanted.into_iter().map(|(address, (start, _))| (address, start)).collect(), details)
}

/// `plan` in `ReferenceV1` mode.
pub fn plan(data: &[u8], stage1: Option<(&[u8], usize)>, share_helpers: bool, policy: Policy)
            -> Checked<(Plan, Image)> {
    plan_with_mode(data, stage1, share_helpers, policy, PlanMode::ReferenceV1)
}

/// `plan_with_mode`: classify proven code as stage 1 leaves it and decide every site.
///
/// Without `stage1` this is an audit: nothing is written and no signature is
/// needed, so it also covers images the stage-1 signer cannot yet handle.
pub fn plan_with_mode(data: &[u8], stage1: Option<(&[u8], usize)>, share_helpers: bool, policy: Policy, mode: PlanMode)
                      -> Checked<(Plan, Image)> {
    crate::target::load(TARGET).map_err(error)?;
    let image = image::parse(data).map_err(error)?;
    require(image.blockers.is_empty(), || format!("blocked input: {}", image.blockers.join("; ")))?;
    require(image.is_arm64e(), || "Sosetta expects a thin arm64e userland image".into())?;
    let sections = proof::instruction_sections(&image).map_err(error)?;
    if sections.is_empty() {
        let plan = Plan {
            mode, census: BTreeMap::new(), native_requires: BTreeMap::new(), inline: vec![], islands: vec![],
            helpers: vec![], retained: vec![], functions: BTreeMap::new(), pool: None, spans: vec![],
            total_pool_bytes: 0, used: 0,
            exclusive: LiveExclusive { live: Default::default(), escapes: vec![] },
            closure: (mode == PlanMode::PostRiir).then(ConsumerClosure::default),
            proof: Json::object().with("proven_instructions", 0).with("audited_instructions", 0)
                .with("unproven_words", 0).with("equal_width_edits", 0),
        };
        return Ok((plan, image));
    }
    let proof = proof::prove(data, &image, &sections).map_err(error)?;
    let proven = proof.proven();
    if let Some((_, expected)) = stage1 {
        require(proven == expected, || "Sosetta and the equal-width stage proved different code".into())?;
    }
    // Native sites contribute to the report but never need a placement.
    // Keep only the ordered worklist, counting all sites before filtering.
    let mut sites = Vec::new();
    let mut scan = verdict::Census::default();
    let equal_width = visit_proven_sites(&proof, &image, stage1.map(|(bytes, _)| bytes), policy, |site| {
        if scan.record(site.word) {
            sites.push(site);
        }
    })?;
    let (census, mut requires) = scan.totals();
    let (mut inline, mut placed, mut retained) = (Vec::new(), Vec::new(), Vec::new());

    let mut allocator = match mode {
        PlanMode::ReferenceV1 => Allocator::new(islands::find_pool(&image, data)),
        PlanMode::PostRiir => Allocator::with_spans(islands::find_multi_section_pools(&image, data)),
    };

    // Record live escapes even when this image needs no islands: another image
    // in a conversion domain may contain a callee that would otherwise move.
    let exclusive = islands::exclusive_live(&proof);
    let closure = (mode == PlanMode::PostRiir).then(|| islands::proof_consumer_closure(&proof));

    for site in &sites {
        let (verdict, occurrences) = scan.planned(site.word);
        let record = Record {
            va: site.va, fileoff: site.fileoff, word: site.word, name: verdict.name.clone(),
            feature: verdict.feature.map_or_else(|| verdict.status.name().to_uppercase(), str::to_owned),
        };
        let foreign = verdict.status == Status::Foreign;
        let (mut lowering, mut reason) = match if foreign { rules::lower_sm8250(site.word) } else { Ok(None) } {
            Ok(lowering) => (lowering, site.blocker.clone().unwrap_or_else(|| {
                if foreign { "no_lowering_rule".into() } else { verdict.status.name().into() }
            })),
            Err(rejected) => (None, rejected.as_str().to_owned()),
        };
        let mut island = None;
        if let Some(found) = lowering.as_ref().filter(|lowering| lowering.kind == LoweringKind::Island) {
            let blocked_reason: Option<&'static str> = match &closure {
                Some(closure) => islands::island_block(&exclusive.live, !exclusive.escapes.is_empty(), closure, site.va),
                None => {
                    if exclusive.live.contains(&site.va) {
                        Some("inside_exclusive_sequence")
                    } else if !exclusive.escapes.is_empty() {
                        Some("unresolved_exclusive_state_escape")
                    } else {
                        None
                    }
                }
            };
            if let Some(why) = blocked_reason {
                (lowering, reason) = (None, why.into());
            } else {
                let helper = if share_helpers && occurrences >= 2 {
                    rules::shared_helper_slice(site.word, found).map_err(|why| error(why.as_str()))?.map(<[u32]>::to_vec)
                } else {
                    None
                };
                let result = match &helper {
                    Some(body) => allocator.place_shared(site.va, site.word, body, FRAME).map(|placed| (placed, true)),
                    None => allocator.place(site.va, found.words().map_err(|why| error(why.as_str()))?).map(|placed| (placed, false)),
                };
                match result {
                    Ok(done) => island = Some(done),
                    Err(failure) => (lowering, reason) = (None, failure.as_str().into()),
                }
            }
        }
        let Some(lowering) = lowering else {
            let runtime_tier = runtime_tier::classify_retained(record.word, &reason);
            retained.push(Retained { record, reason, runtime_tier, function: None });
            continue;
        };
        match island {
            None => inline.push(Inline {
                replacement: *lowering.words().map_err(|why| error(why.as_str()))?.first()
                    .ok_or_else(|| error("empty inline lowering"))?, rule: lowering.rule, strategy: lowering.strategy.to_owned(), record,
            }),
            Some((island, shared)) => placed.push(Placed {
                rule: lowering.rule,
                strategy: if shared { format!("{}:shared_helper", lowering.strategy) } else { lowering.strategy.to_owned() },
                stack_bytes: if shared { FRAME } else { lowering.stack_bytes },
                island_va: island.island_va, island_fileoff: island.island_fileoff, helper_va: island.helper_va,
                site_word: island.site_word, words: island.words, record,
            }),
        }
    }
    let helpers: Vec<islands::SharedHelper> = allocator.all_helpers.clone();
    let mut emitted: BTreeSet<u32> = inline.iter().map(|edit| edit.replacement).collect();
    for edit in &placed {
        emitted.insert(edit.site_word);
        emitted.extend(&edit.words);
    }
    for helper in &helpers {
        emitted.extend(&helper.words);
    }
    let emitted: HashMap<u32, Verdict> = emitted.into_iter().map(|word| (word, verdict::classify(word))).collect();
    let foreign: BTreeMap<u32, &str> = emitted.iter().filter(|(_, verdict)| verdict.status != Status::Native)
        .map(|(&word, verdict)| (word, verdict.name.as_str())).collect();
    require(foreign.is_empty(), || format!("a lowering emitted an instruction the target lacks: {}",
        foreign.iter().take(4).map(|(word, name)| format!("{word:#010x} {name}")).collect::<Vec<_>>().join(", ")))?;
    let mut count_requires = |word: &u32| {
        if let Some(requirement) = emitted[word].requires {
            *requires.entry(requirement).or_insert(0) += 1;
        }
    };
    inline.iter().for_each(|edit| count_requires(&edit.replacement));
    placed.iter().flat_map(|edit| &edit.words).for_each(&mut count_requires);
    helpers.iter().flat_map(|helper| &helper.words).for_each(&mut count_requires);
    let addresses: Vec<u64> = retained.iter().map(|site: &Retained| site.record.va).collect();
    let (owners, functions) = function_context(&proof, &addresses);
    for site in &mut retained {
        site.function = owners.get(&site.record.va).copied();
    }
    let proof_report = Json::object()
        .with("proven_instructions", proven)
        .with("audited_instructions", census.values().sum::<usize>())
        .with("unproven_words", proof.insns.len() - proven)
        .with("equal_width_edits", equal_width);
    let total_pool_bytes = allocator.total_pool_bytes();
    let plan = Plan {
        mode, census, native_requires: requires, inline, islands: placed, helpers, retained, functions,
        pool: allocator.pool.clone(), spans: allocator.spans, total_pool_bytes, used: allocator.used,
        exclusive, closure, proof: proof_report,
    };
    Ok((plan, image))
}

/// `apply`: write planned edits and islands, re-hash code pages and account for every byte.
pub fn apply(stage1: &[u8], plan: &Plan, image: &Image) -> Checked<Option<(Vec<u8>, crate::macho::VerifiedSignature)>> {
    if plan.inline.is_empty() && plan.islands.is_empty() {
        return Ok(None);
    }
    let mut out = stage1.to_vec();
    let mut owned: BTreeSet<usize> = BTreeSet::new();
    let mut put = |out: &mut Vec<u8>, offset: u64, word: u32, expected: u32| -> Checked<()> {
        let at = offset as usize;
        require(out[at..at + 4] == expected.to_le_bytes(), || "stale Sosetta edit".into())?;
        out[at..at + 4].copy_from_slice(&word.to_le_bytes());
        owned.extend(at..at + 4);
        Ok(())
    };
    for edit in &plan.inline {
        require(image.is_candidate(edit.record.fileoff, 4), || "edit outside validated code candidates".into())?;
        put(&mut out, edit.record.fileoff, edit.replacement, edit.record.word)?;
    }
    for helper in &plan.helpers {
        for (index, &word) in helper.words.iter().enumerate() {
            put(&mut out, helper.helper_fileoff + 4 * index as u64, word, 0)?;
        }
    }
    for edit in &plan.islands {
        require(image.is_candidate(edit.record.fileoff, 4), || "edit outside validated code candidates".into())?;
        put(&mut out, edit.record.fileoff, edit.site_word, edit.record.word)?;
        for (index, &word) in edit.words.iter().enumerate() {
            put(&mut out, edit.island_fileoff + 4 * index as u64, word, 0)?;
        }
    }
    let result = image::parse(&out).map_err(error)?;
    require(result.blockers.is_empty(), || "translated image has unexpected geometry".into())?;
    let region = result.code_signature.ok_or_else(|| error("translated image lost its signature"))?;
    let range = CodeSigRange { offset: region.offset, size: region.size };
    let directory = validated_code_directory(&out, range, true).map_err(error)?;
    require(owned.iter().all(|&offset| (offset as u64) < directory.code_limit), || "edit inside the signature".into())?;
    resign_code_pages(&mut out, &directory).map_err(error)?;
    let first = directory.at + directory.hash_offset;
    owned.extend(first..first + 32 * directory.code_slots);
    require(out.len() == stage1.len()
            && out.iter().zip(stage1).enumerate().all(|(at, (new, old))| new == old || owned.contains(&at)),
            || "Sosetta changed bytes it does not own".into())?;
    let verified = verify_code_pages(&out, range).map_err(error)?;
    let cdhash: String = sha256(&out[directory.at..directory.at + directory.length])[..20].iter()
        .map(|byte| format!("{byte:02x}")).collect();
    require(verified.cdhash == cdhash, || "independent CodeDirectory hash differs".into())?;
    Ok(Some((out, verified)))
}

fn retained_tiers_json(sites: impl Iterator<Item = RuntimeTier>) -> Json {
    let mut counts: BTreeMap<&'static str, usize> = RuntimeTier::ALL.iter().map(|t| (t.as_str(), 0)).collect();
    for tier in sites {
        *counts.entry(tier.as_str()).or_insert(0) += 1;
    }
    Json::from(counts.into_iter().map(|(k, v)| (k.to_owned(), v)).collect::<BTreeMap<_, _>>())
}

fn retained_report(plan: &Plan) -> Json {
    let post_riir = plan.mode == PlanMode::PostRiir;
    struct Group<'a> {
        sites: usize,
        instructions: BTreeMap<&'a str, usize>,
        reasons: BTreeMap<&'a str, usize>,
        runtime_tiers: BTreeMap<&'static str, usize>,
        functions: BTreeSet<u64>,
        records: Vec<Json>,
    }
    let mut groups: BTreeMap<&str, Group> = BTreeMap::new();
    for site in &plan.retained {
        let group = groups.entry(site.record.feature.as_str()).or_insert_with(|| Group {
            sites: 0,
            instructions: BTreeMap::new(),
            reasons: BTreeMap::new(),
            runtime_tiers: BTreeMap::new(),
            functions: BTreeSet::new(),
            records: vec![],
        });
        group.sites += 1;
        *group.instructions.entry(site.record.name.as_str()).or_insert(0) += 1;
        *group.reasons.entry(site.reason.as_str()).or_insert(0) += 1;
        *group.runtime_tiers.entry(site.runtime_tier.as_str()).or_insert(0) += 1;
        if let Some(function) = site.function {
            group.functions.insert(function);
        }
        if group.records.len() < SITE_LIMIT {
            let mut rec = Json::object()
                .with("va", hex(site.record.va)).with("fileoff", site.record.fileoff)
                .with("word", word_text(site.record.word)).with("name", site.record.name.clone())
                .with("reason", site.reason.clone()).with("function", site.function.map(hex));
            if post_riir {
                rec.set("runtime_tier", site.runtime_tier.as_str());
            }
            group.records.push(rec);
        }
    }
    Json::List(groups.into_iter().map(|(feature, group)| {
        let mut entry = Json::object()
            .with("feature", feature)
            .with("sites", group.sites)
            .with("instructions", Json::from(group.instructions.into_iter().map(|(k, v)| (k.to_owned(), v)).collect::<BTreeMap<_, _>>()))
            .with("reasons", Json::from(group.reasons.into_iter().map(|(k, v)| (k.to_owned(), v)).collect::<BTreeMap<_, _>>()))
            .with("functions", Json::List(group.functions.iter().map(|start| plan.functions[start].clone()).collect()))
            .with("records_truncated", group.sites > group.records.len())
            .with("records", Json::List(group.records))
            .with("instructions_unchanged", true)
            .with("executes_on_target", false)
            .with("runtime_dispatch_verified", false);
        if post_riir {
            entry.set("runtime_tiers", Json::from(group.runtime_tiers.into_iter().map(|(k, v)| (k.to_owned(), v)).collect::<BTreeMap<_, _>>()));
        }
        entry
    }).collect())
}

fn edit_base(record: &Record, rule: &str, strategy: &str) -> Json {
    Json::object()
        .with("va", hex(record.va)).with("fileoff", record.fileoff).with("original", word_text(record.word))
        .with("name", record.name.clone()).with("feature", record.feature.clone())
        .with("rule", rule).with("strategy", strategy)
}

/// What the decision tables say about where they came from, in place of the
/// reference's llvm-mc identity.
pub(crate) fn decoder_identity() -> Json {
    let table = tables::walk_table();
    let target = tables::sm8250_table();
    Json::object()
        .with("kind", "decision tables derived from the pinned decoders by scripts/sosetta_tables")
        .with("decoders", Json::List(table.header("decoder").map(Json::from).collect()))
        .with("scanner_sha256", table.header("scanner-sha256").next())
        .with("walk_table_sha256", table.header("body-sha256").next())
        .with("target_table_sha256", target.header("body-sha256").next())
}

pub fn target_summary() -> Json {
    // plan() has already loaded the target, so this cannot fail here.
    crate::target::load(TARGET).map_or(Json::Null, |target| target.summary())
}

/// The one target whose decision tables this build carries.
pub const TARGET: &str = "sm8250-kryo585";

/// `describe`: the Sosetta section of a report. It holds no instruction bytes
/// of the input beyond individual retained or lowered words.
pub fn describe(plan: &Plan) -> Json {
    let retained = retained_report(plan);
    let inline = Json::List(plan.inline.iter().map(|edit| edit_base(&edit.record, edit.rule, &edit.strategy)
        .with("replacement", word_text(edit.replacement))).collect());
    let islands = Json::List(plan.islands.iter().map(|edit| {
        let mut entry = edit_base(&edit.record, edit.rule, &edit.strategy)
            .with("island_va", hex(edit.island_va)).with("island_fileoff", edit.island_fileoff)
            .with("site_word", word_text(edit.site_word)).with("stack_bytes", edit.stack_bytes)
            .with("words", Json::List(edit.words.iter().map(|&word| word_text(word).into()).collect()));
        if let Some(helper) = edit.helper_va {
            entry.set("helper_va", hex(helper));
        }
        entry
    }).collect());
    let mut by_rule: BTreeMap<String, usize> = BTreeMap::new();
    for rule in plan.inline.iter().map(|edit| edit.rule).chain(plan.islands.iter().map(|edit| edit.rule)) {
        *by_rule.entry(rule.to_owned()).or_insert(0) += 1;
    }
    let mut lowered = Json::object().with("inline", inline).with("islands", islands).with("by_rule", Json::from(by_rule));
    if !plan.helpers.is_empty() {
        lowered.set("shared_helpers", Json::List(plan.helpers.iter().map(|helper| Json::object()
            .with("word", word_text(helper.word)).with("helper_va", hex(helper.helper_va))
            .with("helper_fileoff", helper.helper_fileoff)
            .with("words", Json::List(helper.words.iter().map(|&word| word_text(word).into()).collect()))).collect()));
    }

    let escapes = Json::List(plan.exclusive.escapes.iter().map(|escape| {
        let mut entry = Json::object().with("va", hex(escape.va))
            .with("reason", format!("unsupported exclusive-state escape: {}", escape.reason));
        if let Some(target) = escape.target {
            entry.set("target", hex(target));
        }
        entry
    }).collect());
    let escaped = !plan.exclusive.escapes.is_empty();
    let exclusive_json = match &plan.closure {
        None => Json::object()
            .with("scope", "local-load-exclusive-origins-in-supplied-proven-code")
            .with("live_instruction_count", plan.exclusive.live.len())
            .with("escapes", escapes)
            .with("unresolved_escape_blocks_islands", escaped)
            .with("external_entry_state_proven", false),
        // Escapes are always listed: a batch needs them from every image, and
        // they only block this image's islands while a store-exclusive is open.
        Some(closure) => Json::object()
            .with("scope", "local-load-exclusive-origins-and-store-exclusive-closure-in-supplied-proven-code")
            .with("mode", "closed-consumers-v1")
            .with("live_instruction_count", plan.exclusive.live.len())
            .with("escapes", escapes)
            .with("store_exclusives", closure.consumers)
            .with("store_exclusives_closed", closure.closed())
            .with("open_store_exclusives", Json::List(closure.open.iter().take(OPEN_LIMIT).map(|open| Json::object()
                .with("va", hex(open.va)).with("at", hex(open.at)).with("reason", open.reason)).collect()))
            .with("open_store_exclusives_total", closure.open.len())
            .with("store_exclusive_window_instructions", closure.interior.len())
            .with("unresolved_escape_blocks_islands", escaped && !closure.closed())
            .with("external_entry_state_proven", false)
            .with("external_store_exclusives_proven", false),
    };

    let island_pool_json = match plan.mode {
        PlanMode::ReferenceV1 => plan.pool.as_ref().map(|pool| Json::object()
            .with("segment", pool.segment.clone()).with("va", hex(pool.vmaddr))
            .with("fileoff", pool.fileoff).with("bytes", pool.size).with("used_bytes", plan.used))
            .unwrap_or(Json::Null),
        PlanMode::PostRiir => match plan.spans.first() {
            None => Json::Null,
            Some(first) => Json::object()
                .with("segment", first.pool.segment.clone())
                .with("va", hex(first.pool.vmaddr))
                .with("fileoff", first.pool.fileoff)
                .with("bytes", plan.total_pool_bytes)
                .with("used_bytes", plan.used)
                .with("span_count", plan.spans.len())
                .with("spans", Json::List(plan.spans.iter().map(|s| Json::object()
                    .with("segment", s.pool.segment.clone())
                    .with("section", s.section.clone())
                    .with("va", hex(s.pool.vmaddr))
                    .with("fileoff", s.pool.fileoff)
                    .with("bytes", s.pool.size)
                    .with("used_bytes", s.used)).collect())),
        },
    };

    let unproven = plan.proof.get("unproven_words").cloned().unwrap_or(Json::Int(0));
    let to_map = |map: &BTreeMap<&'static str, usize>| Json::from(map.iter().map(|(k, v)| (k.to_string(), *v)).collect::<BTreeMap<_, _>>());
    let mut obj = Json::object()
        .with("schema", SCHEMA)
        .with("target", target_summary())
        .with("decoder", decoder_identity())
        .with("proof", plan.proof.clone())
        .with("census", to_map(&plan.census))
        .with("native_requires", to_map(&plan.native_requires))
        .with("lowered", lowered)
        .with("exclusive_state", exclusive_json)
        .with("native_on_target", plan.retained.is_empty())
        .with("retained", retained)
        .with("island_pool", island_pool_json)
        .with("capability_source", Json::object()
            .with("repository", commpage::SOURCE_REPOSITORY).with("commit", commpage::SOURCE_COMMIT)
            .with("path", commpage::SOURCE_PATH).with("sha256", commpage::SOURCE_SHA256))
        .with("every_proven_instruction_classified", true)
        .with("unproven_words_not_audited", unproven)
        .with("physical_execution_verified", false);
    if plan.mode == PlanMode::PostRiir {
        obj.set("retained_runtime_tiers", retained_tiers_json(plan.retained.iter().map(|s| s.runtime_tier)));
    }
    obj
}

/// `audit_userland` (`ReferenceV1` mode).
pub fn audit(data: &[u8], share_helpers: bool, policy: Policy) -> Checked<Json> {
    audit_with_mode(data, share_helpers, policy, PlanMode::ReferenceV1)
}

/// `audit_with_mode`: classify an image as translation would leave it, without writing anything.
pub fn audit_with_mode(data: &[u8], share_helpers: bool, policy: Policy, mode: PlanMode) -> Checked<Json> {
    let (plan, _) = plan_with_mode(data, None, share_helpers, policy, mode)?;
    Ok(Json::object()
        .with("schema", "sosetta-audit-v1")
        .with("input_sha256", sha256_hex(data))
        .with("input_bytes", data.len())
        .with("pacga_policy", policy.name())
        .with("sosetta", describe(&plan))
        .with("image_written", false)
        .with("os_boot_verified", false))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetainedPolicy {
    Report,
    Reject,
}

/// `translate_userland` (`ReferenceV1` mode, preserving exact frozen Python parity).
pub fn translate(data: &[u8], retained: RetainedPolicy, share_helpers: bool, strip_cms_to_adhoc: bool,
                 options: &stage1::Options)
                 -> Checked<(Vec<u8>, Json)> {
    translate_with_mode(data, retained, share_helpers, strip_cms_to_adhoc, options, PlanMode::ReferenceV1)
}

/// Origin of one 4-byte code-page patch entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageEditKind {
    Stage1,
    Inline,
    Helper,
    IslandSite,
    Island,
}

impl PageEditKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stage1 => "stage1",
            Self::Inline => "inline",
            Self::Helper => "helper",
            Self::IslandSite => "island_site",
            Self::Island => "island",
        }
    }
}

/// One 4-byte patch targeting the original signed image's code pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageEdit {
    pub fileoff: u64,
    pub page_index: u32,
    pub offset: u32,
    pub original_word: u32,
    pub new_word: u32,
    pub kind: PageEditKind,
}

/// Deterministic, sorted list of code-page patches emitted alongside translation.
///
/// Covers all stage-1 PAuth lowerings and stage-2 inline/helper/island edits
/// within `0..code_limit`. Header `cpusubtype` (bytes `8..12`) and signature
/// metadata updates are excluded because transparent page translation keeps the
/// original signed file intact on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageEditList {
    pub page_size: u32,
    pub code_limit: u64,
    pub original_cdhash: String,
    pub edits: Vec<PageEdit>,
}

impl PageEditList {
    pub fn unique_pages(&self) -> usize {
        let pages: BTreeSet<u32> = self.edits.iter().map(|e| e.page_index).collect();
        pages.len()
    }

    /// Apply every edit to `original[..code_limit]`, checking alignment, bounds,
    /// page geometry, and expected original words (stale-edit guard).
    pub fn apply_to_code_pages(&self, original: &[u8]) -> Checked<Vec<u8>> {
        let limit = self.code_limit as usize;
        require(self.page_size > 0 && self.page_size.is_power_of_two(),
                || format!("invalid page size: {}", self.page_size))?;
        require(limit <= original.len(),
                || format!("code_limit {limit:#x} exceeds input length {:#x}", original.len()))?;
        let mut out = original[..limit].to_vec();
        let page_size = u64::from(self.page_size);
        for edit in &self.edits {
            require(edit.fileoff % 4 == 0,
                    || format!("unaligned page edit at {:#x}", edit.fileoff))?;
            require(edit.fileoff.checked_add(4).is_some_and(|end| end <= self.code_limit),
                    || format!("page edit outside code_limit: {:#x}", edit.fileoff))?;
            let recomputed = u64::from(edit.page_index) * page_size + u64::from(edit.offset);
            require(u64::from(edit.offset) < page_size && recomputed == edit.fileoff,
                    || format!("page edit coordinate mismatch at {:#x}", edit.fileoff))?;
            let at = edit.fileoff as usize;
            require(out[at..at + 4] == edit.original_word.to_le_bytes(),
                    || format!("stale page edit at {:#x}", edit.fileoff))?;
            out[at..at + 4].copy_from_slice(&edit.new_word.to_le_bytes());
        }
        Ok(out)
    }

    pub fn to_json(&self) -> Json {
        let edits: Vec<Json> = self.edits.iter().map(|e| {
            Json::object()
                .with("page_index", e.page_index)
                .with("offset", hex(e.offset))
                .with("fileoff", hex(e.fileoff))
                .with("original_word", hex(e.original_word))
                .with("new_word", hex(e.new_word))
                .with("kind", e.kind.as_str())
        }).collect();
        Json::object()
            .with("schema", "sosetta-page-edit-list-v1")
            .with("page_size", self.page_size)
            .with("code_limit", hex(self.code_limit))
            .with("original_cdhash", self.original_cdhash.clone())
            .with("edit_count", self.edits.len())
            .with("unique_pages", self.unique_pages())
            .with("edits", Json::List(edits))
    }
}

fn build_page_edit_list(
    original: &[u8],
    stage1_edits: &[stage1::Edit],
    plan: &Plan,
) -> Checked<PageEditList> {
    let parsed = image::parse(original).map_err(error)?;
    let region = parsed.code_signature
        .ok_or_else(|| error("original image lacks an embedded code signature"))?;
    let range = CodeSigRange { offset: region.offset, size: region.size };
    let directory = validated_code_directory(original, range, false).map_err(error)?;
    let page_size = 1u32 << directory.page_shift;
    let code_limit = directory.code_limit;
    let original_cdhash: String = sha256(&original[directory.at..directory.at + directory.length])[..20]
        .iter().map(|byte| format!("{byte:02x}")).collect();

    let mut merged: BTreeMap<u64, (u32, u32, PageEditKind)> = BTreeMap::new();
    let record = |merged: &mut BTreeMap<u64, (u32, u32, PageEditKind)>,
                  fileoff: u64,
                  expected: u32,
                  new_word: u32,
                  kind: PageEditKind| -> Checked<()> {
        require(fileoff % 4 == 0, || format!("unaligned edit at {fileoff:#x}"))?;
        require(fileoff.checked_add(4).is_some_and(|end| end <= code_limit),
                || format!("edit outside code_limit: {fileoff:#x}"))?;
        if let Some(entry) = merged.get_mut(&fileoff) {
            require(entry.1 == expected,
                    || format!("overlapping edit mismatch at {fileoff:#x}"))?;
            entry.1 = new_word;
            entry.2 = kind;
        } else {
            merged.insert(fileoff, (expected, new_word, kind));
        }
        Ok(())
    };

    for edit in stage1_edits {
        record(&mut merged, edit.fileoff, edit.original, edit.ordinary, PageEditKind::Stage1)?;
    }
    for edit in &plan.inline {
        record(&mut merged, edit.record.fileoff, edit.record.word, edit.replacement, PageEditKind::Inline)?;
    }
    for helper in &plan.helpers {
        for (index, &word) in helper.words.iter().enumerate() {
            record(&mut merged, helper.helper_fileoff + 4 * index as u64, 0, word, PageEditKind::Helper)?;
        }
    }
    for edit in &plan.islands {
        record(&mut merged, edit.record.fileoff, edit.record.word, edit.site_word, PageEditKind::IslandSite)?;
        for (index, &word) in edit.words.iter().enumerate() {
            record(&mut merged, edit.island_fileoff + 4 * index as u64, 0, word, PageEditKind::Island)?;
        }
    }

    let page_size_u64 = u64::from(page_size);
    let edits = merged.into_iter()
        .filter(|(_, (orig, new, _))| orig != new)
        .map(|(fileoff, (original_word, new_word, kind))| PageEdit {
            fileoff,
            page_index: (fileoff / page_size_u64) as u32,
            offset: (fileoff % page_size_u64) as u32,
            original_word,
            new_word,
            kind,
        })
        .collect();

    Ok(PageEditList { page_size, code_limit, original_cdhash, edits })
}

/// `translate_with_mode`: stage 1 followed by Sosetta; returns (image, report).
///
/// `Reject` refuses an image that keeps any instruction the target cannot
/// execute; `Report` records them and leaves them unchanged. With
/// `strip_cms_to_adhoc` a CMS-signed Mach-O is first staged as an
/// equal-length ad-hoc image.
pub fn translate_with_mode(data: &[u8], retained: RetainedPolicy, share_helpers: bool, strip_cms_to_adhoc: bool,
                           options: &stage1::Options, mode: PlanMode)
                           -> Checked<(Vec<u8>, Json)> {
    let (output, report, _) = translate_with_page_edits(data, retained, share_helpers, strip_cms_to_adhoc, options, mode)?;
    Ok((output, report))
}

/// `translate_with_page_edits`: same as `translate_with_mode`, also returning the
/// deterministic code-page edit list bound to the original signed image.
pub fn translate_with_page_edits(data: &[u8], retained: RetainedPolicy, share_helpers: bool, strip_cms_to_adhoc: bool,
                                 options: &stage1::Options, mode: PlanMode)
                                 -> Checked<(Vec<u8>, Json, PageEditList)> {
    let original_sha256 = sha256_hex(data);
    let (working, staging) = if strip_cms_to_adhoc {
        let (staged, stripped) = stage_adhoc_signature(data).map_err(error)?;
        let original_flags = image::parse(data).ok().and_then(|parsed| parsed.code_signature)
            .and_then(|region| validated_code_directory(data, CodeSigRange { offset: region.offset, size: region.size }, false).ok())
            .map(|directory| directory.flags)
            .ok_or_else(|| error("image lacks an embedded code signature"))?;
        let report = Json::object()
            .with("cms_stripped_to_adhoc", stripped != 0 || original_flags & 2 == 0)
            .with("original_code_directory_flags", hex(original_flags))
            .with("staged_code_directory_flags", hex(original_flags | 2))
            .with("stripped_cms_payload_bytes", stripped)
            .with("cms_or_apple_trust_verified", false);
        (staged, Some(report))
    } else {
        (data.to_vec(), None)
    };
    let stage = stage1::rewrite_userland(&working, options)?;
    let proven = stage.lowered.proof.as_ref().map_or(0, Proof::proven);
    let (plan, image) = plan_with_mode(&working, Some((&stage.output, proven)), share_helpers, options.policy(), mode)?;
    let edits = stage.report.get("instruction_edits").cloned();
    require(plan.proof.get("equal_width_edits") == edits.as_ref(),
            || "Sosetta and the equal-width stage count different edits".into())?;
    let section = describe(&plan);
    if retained == RetainedPolicy::Reject && !plan.retained.is_empty() {
        let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
        for site in &plan.retained {
            *groups.entry(site.record.feature.as_str()).or_insert(0) += 1;
        }
        let summary: Vec<String> = groups.iter().map(|(feature, sites)| format!("{feature}:{sites}")).collect();
        return Err(error(format!("image retains instructions the target lacks: {}", summary.join(", "))));
    }
    let page_edits = build_page_edit_list(data, &stage.lowered.edits, &plan)?;
    let applied = apply(&stage.output, &plan, &image)?;
    let mut report = stage.report;
    report.set("equal_width_stage", Json::object()
        .with("output_sha256", report.get("output_sha256").cloned().unwrap_or(Json::Null))
        .with("cdhash", report.get("cdhash").cloned().unwrap_or(Json::Null)));
    if let Some(staging) = staging {
        report.set("original_input_sha256", original_sha256);
        report.set("cms_staging", staging);
    }
    let output = match applied {
        Some((output, verified)) => {
            report.set("cdhash", verified.cdhash.clone());
            report.set("independent_signature", stage1::signature_json(&verified));
            report.set("output_sha256", sha256_hex(&output));
            output
        }
        None => stage.output,
    };
    let mut requirements: Vec<Json> = match report.get("runtime_requirements") {
        Some(Json::List(items)) => items.iter()
            .filter(|item| !matches!(item, Json::Str(text) if text.starts_with("non-PAuth instructions")))
            .cloned().collect(),
        _ => vec![],
    };
    if !plan.retained.is_empty() {
        requirements.push("retained instructions listed under sosetta.retained are never executed on the target, \
                           or a matching runtime supplies their semantics".into());
    }
    if !plan.native_requires.is_empty() {
        requirements.push("the target kernel enables the EL0 controls listed under sosetta.native_requires".into());
    }
    report.set("target_isa_audited", true);
    report.set("sosetta", section);
    report.set("runtime_requirements", Json::List(requirements));
    Ok((output, report, page_edits))
}
