// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Offline split-cache writing over the same immutable cache snapshot and
//! instruction proof as the default `cache-audit`: every image is proven
//! against the code of the whole cache, and what its walks relied on outside
//! the image is checked before anything is written. At most two text
//! subcaches are held for writing — the current one and the last whose pool
//! can still lend room to it — and one image proof is retained at a time.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::fs;
use std::io::{Seek, Write};
use std::path::Path;

use crate::cache_audit::{holds_stub_island, island_entries, subcache_pool, ImageProofRecord, Links};
use crate::dyld_cache::{Cache, CacheError, Image, INSTRUCTIONS};
use crate::json::Json;
use crate::islands::{exclusive_live, proof_consumer_closure, Allocator, IslandError, PlacedIsland};
use crate::macho::{read_u32_le, resign_code_pages_threads, validated_code_directory, verify_code_pages, CodeDirectory, CodeSigRange, MachOError, VerifiedSignature};
use crate::pacga::{exclusive_analysis, is_pacga, Policy};
use crate::pauth;
use crate::rules::{lower_sm8250, shared_helper_slice, LoweringKind, FRAME};
use crate::runtime_tier::{classify_retained, RuntimeTier};
use crate::sha256::{hmac_sha256, sha256_hex};
use crate::verdict::{self, Status};

#[derive(Debug, Clone)]
pub struct ImagePlanSummary {
    pub path: String,
    pub subcache_index: usize,
    pub proven_instructions: usize,
    pub pauth_edits: usize,
    pub inline_lowered: usize,
    pub islands_lowered: usize,
    pub by_rule: BTreeMap<String, usize>,
    pub retained_by_feature: BTreeMap<String, usize>,
    pub retained_by_reason: BTreeMap<String, usize>,
    pub retained_runtime_tiers: BTreeMap<String, usize>,
    pub fips_hmac_resealed: bool,
    pub fips_treatment: FipsTreatment,
}

#[derive(Debug, Clone)]
pub struct SubcacheTranslateSummary {
    pub index: usize,
    pub filename: String,
    pub pool_bytes: u64,
    pub pool_used_bytes: u64,
    pub pool_span_count: usize,
    pub pauth_edits: usize,
    pub sosetta_inline: usize,
    pub sosetta_islands: usize,
    /// Islands in this file's pool for sites of another file.
    pub lent_islands: usize,
    /// Bytes of this file's pool those islands and their helpers use.
    pub lent_bytes: u64,
    /// This file's sites whose island is in another file's pool.
    pub borrowed_islands: usize,
    pub shared_helpers: usize,
    pub fips_seals_updated: usize,
    /// Authenticated stubs of a stub island in this file whose branch was rewritten.
    pub stub_island_edits: usize,
    pub pages_verified: usize,
    pub page_shift: u8,
    pub original_cdhash: String,
    pub new_cdhash: String,
    pub output_sha256: String,
    pub verified: bool,
}

#[derive(Debug, Clone)]
pub struct CacheTranslateReport {
    pub pacga_policy: &'static str,
    pub subcache_count: usize,
    pub total_images: usize,
    pub selected_images: usize,
    pub modified_subcaches: Vec<SubcacheTranslateSummary>,
    pub image_summaries: Vec<ImagePlanSummary>,
    pub total_sosetta_islands: usize,
    pub total_sosetta_inline: usize,
    pub total_pauth_edits: usize,
    /// PAuth edits in the stub islands, which no image owns; not part of `total_pauth_edits`.
    pub total_stub_island_edits: usize,
    pub total_pool_used_bytes: u64,
    pub total_fips_seals: usize,
    /// Known Apple-unsealed variants whose existing integrity failure was preserved.
    /// These are never included in `total_fips_seals`.
    pub preserved_unsealed_fips: usize,
    pub unsealed_fips_policy: UnsealedFips,
    pub retained_runtime_tiers: BTreeMap<String, usize>,
    pub share_helpers: bool,
    pub apply_pauth: bool,
    pub exclusive_domain: ExclusiveDomainSummary,
    /// `cache_audit`'s account of every edge out of a selected image.
    pub code_closure: Json,
    pub unproven_pac: UnprovenPacSummary,
    pub os_boot_verified: bool,
}

/// Words shaped like non-hint PAC instructions that no proof of a selected
/// image reached. The equal-width stage only edits proven instructions, so
/// such a word stays as it is: harmless if it is data, an undefined
/// instruction on the target if it is code the proof missed.
#[derive(Debug, Clone, Default)]
pub struct UnprovenPacSummary {
    pub count: usize,
    /// PAC-shaped entries of decoded jump tables: data, and not counted above.
    pub jump_table_entries: usize,
    /// The first 16: image, address, word and what it would be as an instruction.
    pub records: Vec<(String, u64, u32, &'static str)>,
    pub left_unchanged: bool,
}

/// What the writer does when `UnprovenPacSummary::count` is not zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnprovenPac {
    /// Write nothing and name the words.
    Refuse,
    /// Leave the words unchanged and record them in the report.
    Leave,
}

/// An opt-in source-preservation policy, not permission to repair or bypass an
/// invalid integrity check. Every other malformed or mismatched seal is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsealedFips {
    Refuse,
    PreserveKnownVariants,
}

impl UnsealedFips {
    pub fn as_str(self) -> &'static str {
        match self { Self::Refuse => "refuse", Self::PreserveKnownVariants => "preserve_known_apple_variants" }
    }
}

/// Describes only this writer's HMAC treatment, never FIPS qualification or
/// execution of the module's self-tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FipsTreatment {
    NotDeclared,
    ValidatedUnchanged,
    Resealed,
    PreservedUnsealed,
}

impl FipsTreatment {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotDeclared => "not_declared", Self::ValidatedUnchanged => "validated_unchanged",
            Self::Resealed => "resealed", Self::PreservedUnsealed => "preserved_unsealed",
        }
    }

    pub fn integrity_status(self) -> &'static str {
        match self {
            Self::NotDeclared => "not_declared",
            Self::ValidatedUnchanged | Self::Resealed => "hmac_matches",
            Self::PreservedUnsealed => "hmac_mismatch_preserved",
        }
    }
}

/// Apple dyld's CacheDylib::fipsSign returns for every install name except the
/// main libcorecrypto.dylib. The two diagnostic variants below therefore keep
/// their pre-cache seals, even when cache relocation changes their text/offsets.
/// This is source provenance for the narrow preservation policy, not a claim
/// that the closed cache was built from this exact public dyld revision.
pub const UNSEALED_FIPS_SOURCE: &str = "https://github.com/apple-oss-distributions/dyld/blob/fd8d0c4d52320ebf64db34f3cb280310d905c5ae/cache_builder/CacheDylib.cpp";
pub const UNSEALED_FIPS_SOURCE_SHA256: &str = "242740c6a6a42c5363789e35f97fd1d29806160d2998550eb91fdaa211996b76";
const UNSEALED_FIPS_VARIANTS: [&str; 2] = [
    "/usr/lib/system/libcorecrypto_noasm.dylib", "/usr/lib/system/libcorecrypto_trace.dylib",
];

/// Reservation closure of the selected images only. Unselected images have
/// not been qualified, even when the selected domain admits islands.
#[derive(Debug, Clone, Default)]
pub struct ExclusiveDomainSummary {
    pub images_with_escapes: usize,
    pub images_with_open_store_exclusives: usize,
    pub islands_admitted: bool,
    pub unaudited_images_qualified: bool,
}

fn cache_error(error: CacheError) -> MachOError {
    MachOError(error.0)
}

fn empty_tiers() -> BTreeMap<String, usize> {
    RuntimeTier::ALL.iter().map(|tier| (tier.as_str().to_owned(), 0)).collect()
}

fn image_summary(path: &str, file: usize) -> ImagePlanSummary {
    ImagePlanSummary {
        path: path.to_owned(), subcache_index: file, proven_instructions: 0,
        pauth_edits: 0, inline_lowered: 0, islands_lowered: 0,
        by_rule: BTreeMap::new(), retained_by_feature: BTreeMap::new(),
        retained_by_reason: BTreeMap::new(), retained_runtime_tiers: empty_tiers(),
        fips_hmac_resealed: false, fips_treatment: FipsTreatment::NotDeclared,
    }
}

/// An island site of one file waiting for room, with what placing it needs.
struct Overflow {
    file: usize,
    summary: usize,
    va: u64,
    offset: u64,
    word: u32,
    feature: String,
    rule: String,
    helper: Option<Vec<u32>>,
    body: Vec<u32>,
    /// Why its own file's pool did not take it.
    reason: &'static str,
}

impl Overflow {
    fn place_in(&self, allocator: &mut Allocator) -> Result<PlacedIsland, IslandError> {
        match &self.helper {
            Some(words) => allocator.place_shared(self.va, self.word, words, FRAME),
            None => allocator.place(self.va, &self.body),
        }
    }
}

/// A file whose writable copy is held until no waiting site can use its pool.
struct OpenFile {
    output: Vec<u8>,
    allocator: Allocator,
    pool_total: u64,
    pool_span_count: usize,
    signature: CodeSigRange,
    original_signature: VerifiedSignature,
    directory: CodeDirectory,
    pauth: usize,
    inline: usize,
    islands: usize,
    lent_islands: usize,
    lent_bytes: u64,
    borrowed_islands: usize,
}

#[derive(Default)]
struct Totals {
    islands: usize,
    inline: usize,
    pauth: usize,
    pool_used: u64,
    fips: usize,
    stubs: usize,
}

/// Retain the waiting sites of `file`, then finish and write it if it was
/// selected or lent room: shared helpers, stub islands, FIPS seals and the
/// code signature. A file with a pool that lent nothing is dropped unwritten.
#[allow(clippy::too_many_arguments)]
fn close_file(
    cache: &Cache,
    file: usize,
    mut this: OpenFile,
    pending: &mut Vec<Overflow>,
    image_summaries: &mut [ImagePlanSummary],
    files: &BTreeSet<usize>,
    island_stubs: &BTreeMap<usize, usize>,
    seals: &BTreeMap<usize, Vec<FipsSeal>>,
    output_dir: Option<&Path>,
    modified_subcaches: &mut Vec<SubcacheTranslateSummary>,
    totals: &mut Totals,
    threads: usize,
) -> Result<(), MachOError> {
    for site in pending.extract_if(.., |site| site.file == file) {
        record_retained(&mut image_summaries[site.summary], &site.feature, site.word, site.reason);
    }
    if !files.contains(&file) && this.lent_islands == 0 {
        return Ok(());
    }
    let cache_file = &cache.files[file];
    let original: &[u8] = &cache_file.data;
    let output = &mut this.output;
    for helper in &this.allocator.all_helpers {
        write_native_words(output, helper.helper_fileoff, &helper.words)?;
    }
    let mut stub_edits = 0;
    if island_stubs.contains_key(&file) {
        let (branch, blocker) = post_pauth(BRAA_X16_X17, true, Policy::Reject);
        if blocker.is_some() || branch == BRAA_X16_X17 || verdict::classify(branch).status != Status::Native {
            return Err(MachOError(format!("no native replacement for the stub island branch {BRAA_X16_X17:#010x}")));
        }
        for entry in island_entries(cache, file).map_err(cache_error)?.iter().filter(|entry| entry.form == AUTHENTICATED_STUB) {
            write_word(output, entry.offset + 12, branch)?;
            stub_edits += 1;
        }
    }
    let mut fips = 0;
    if let Some(file_seals) = seals.get(&file) {
        for seal in file_seals {
            if seal.preserved.is_some() { continue; }
            let mac = hmac_sha256(&[0u8; 32], &output[seal.text_off..seal.text_off + seal.text_size]);
            if output[seal.field_off..seal.field_off + 32] != mac {
                output[seal.field_off..seal.field_off + 32].copy_from_slice(&mac);
                fips += 1;
                for summary in image_summaries.iter_mut().filter(|summary| summary.path == seal.path) {
                    summary.fips_hmac_resealed = true;
                    summary.fips_treatment = FipsTreatment::Resealed;
                }
            }
        }
        // Check after every reseal in this file, so an earlier preserved
        // consumer cannot accidentally read a later-updated HMAC field.
        for seal in file_seals {
            let Some(preserved) = &seal.preserved else { continue };
            let field = &output[seal.field_off..seal.field_off + 32];
            let consumer = &output[preserved.consumer_off..preserved.consumer_off + seal.text_size];
            let header_range = preserved.header_off..preserved.header_off + preserved.header_size;
            if field != preserved.original || output[header_range.clone()] != original[header_range]
                || field == hmac_sha256(&[0u8; 32], consumer)
            {
                return Err(MachOError(format!("{}: unsealed FIPS field or original integrity-failure result changed", seal.path)));
            }
        }
    }
    resign_code_pages_threads(output, &this.directory, threads)?;
    let new_signature = verify_code_pages(output, this.signature)?;
    let output_sha256 = sha256_hex(output);
    if let Some(dir) = output_dir {
        let dest = dir.join(&cache_file.name);
        let mut target = fs::OpenOptions::new().write(true).create_new(true).open(&dest)
            .map_err(|error| MachOError(format!("create {}: {error}", dest.display())))?;
        // Blocks of zeros become holes: a cut-down cache is mostly holes.
        let written = output.chunks(4096).try_for_each(|block| if block.iter().any(|&byte| byte != 0) {
            target.write_all(block)
        } else {
            target.seek_relative(block.len() as i64)
        }).and_then(|()| target.set_len(output.len() as u64));
        written.map_err(|error| MachOError(format!("write {}: {error}", dest.display())))?;
    }
    totals.islands += this.islands;
    totals.inline += this.inline;
    totals.pauth += this.pauth;
    totals.pool_used += this.allocator.used;
    totals.fips += fips;
    totals.stubs += stub_edits;
    modified_subcaches.push(SubcacheTranslateSummary {
        index: file, filename: cache_file.name.clone(), pool_bytes: this.pool_total,
        pool_used_bytes: this.allocator.used, pool_span_count: this.pool_span_count, pauth_edits: this.pauth,
        sosetta_inline: this.inline, sosetta_islands: this.islands,
        lent_islands: this.lent_islands, lent_bytes: this.lent_bytes, borrowed_islands: this.borrowed_islands,
        shared_helpers: this.allocator.all_helpers.len(), fips_seals_updated: fips, stub_island_edits: stub_edits,
        pages_verified: new_signature.code_pages_verified, page_shift: new_signature.code_page_shift,
        original_cdhash: this.original_signature.cdhash, new_cdhash: new_signature.cdhash,
        output_sha256, verified: true,
    });
    Ok(())
}

fn record_retained(summary: &mut ImagePlanSummary, feature: &str, word: u32, reason: &str) {
    *summary.retained_by_feature.entry(feature.to_owned()).or_insert(0) += 1;
    *summary.retained_by_reason.entry(reason.to_owned()).or_insert(0) += 1;
    *summary.retained_runtime_tiers.entry(classify_retained(word, reason).as_str().to_owned()).or_insert(0) += 1;
}

/// The form of a stub island entry that authenticates the pointer it loads:
/// `adrp x17; add x17, x17, #lo; ldr x16, [x17]; braa x16, x17`.
const AUTHENTICATED_STUB: &str = "adrp_add_ldr_braa";
const BRAA_X16_X17: u32 = 0xD71F_0A11;

fn post_pauth(word: u32, apply: bool, pacga: Policy) -> (u32, Option<&'static str>) {
    if !apply {
        return (word, None);
    }
    match pauth::lower_with(word, pacga) {
        Ok(Some((_, replacement))) => (replacement, None),
        Ok(None) => (word, None),
        Err(failure) => (word, Some(failure.reason)),
    }
}

struct FipsSeal {
    path: String,
    field_addr: u64,
    field_off: usize,
    text_addr: u64,
    text_off: usize,
    text_size: usize,
    preserved: Option<PreservedFips>,
}

struct PreservedFips {
    /// The actual !CC_KERNEL consumer hashes mach_header + section.offset.
    /// Admission restricts this range to the same file as text and seal so its
    /// post-write integrity result can be checked before that file is emitted.
    consumer_off: usize,
    header_off: usize,
    header_size: usize,
    original: [u8; 32],
}

fn overlap(a: u64, size_a: u64, b: u64, size_b: u64) -> bool {
    size_a != 0 && size_b != 0 && u128::from(a) < u128::from(b) + u128::from(size_b)
        && u128::from(b) < u128::from(a) + u128::from(size_a)
}

fn unsealed_fips_identity(image: &Image<'_>) -> Result<(), MachOError> {
    let fail = || MachOError(format!("{}: unsealed FIPS variant lacks its exact LC_ID_DYLIB identity", image.path));
    let header = image.cache.read(image.address.into(), 32).map_err(cache_error)?;
    if read_u32_le(header, 12)? != 6 { return Err(fail()); }
    let size = read_u32_le(header, 20)?;
    let commands = image.cache.read(i128::from(image.address) + 32, size.into()).map_err(cache_error)?;
    let (mut at, mut found) = (0, false);
    // Image::parse already validated every command's size and the complete
    // table. Check this identity independently of the cache's path list.
    while at < commands.len() {
        let size = read_u32_le(commands, at + 4)? as usize;
        if read_u32_le(commands, at)? == 0xD {
            if found || size < 24 { return Err(fail()); }
            let start = read_u32_le(commands, at + 8)? as usize;
            if !(24..size).contains(&start) { return Err(fail()); }
            let name = &commands[at + start..at + size];
            let Some(end) = name.iter().position(|byte| *byte == 0) else { return Err(fail()) };
            if &name[..end] != image.path.as_bytes() { return Err(fail()); }
            found = true;
        }
        at += size;
    }
    if !found { return Err(fail()); }
    Ok(())
}

/// A declared seal must describe the bytes this writer can reseal. In
/// particular, a truncated, mismatched or cross-file seal is not silently
/// ignored while its text is rewritten.
fn fips_seal(image: &Image<'_>, file: usize, policy: UnsealedFips) -> Result<Option<FipsSeal>, MachOError> {
    let fields: Vec<_> = image.sections.iter().filter(|section| section.name == "__fips_hmacs").collect();
    if fields.is_empty() {
        return Ok(None);
    }
    let fail = |reason: &str| MachOError(format!("{}: {reason}", image.path));
    let [field] = fields[..] else { return Err(fail("multiple __fips_hmacs sections")) };
    if field.size != 32 {
        return Err(fail("__fips_hmacs is not a 32-byte HMAC-SHA256 seal"));
    }
    let texts: Vec<_> = image.sections.iter().filter(|section| {
        section.name == "__text" && matches!(section.segment.as_str(), "__TEXT" | "__TEXT_EXEC")
    }).collect();
    let [text] = texts[..] else { return Err(fail("FIPS seal lacks a unique __text section")) };
    if text.size == 0 || text.flags & INSTRUCTIONS == 0 || text.flags & 0xFF != 0
        || field.flags != 0 || field.segment != "__TEXT"
    {
        return Err(fail("FIPS text and seal are not regular instruction/data sections"));
    }
    let header = image.cache.read(image.address.into(), 32).map_err(cache_error)?;
    let header_size = 32 + u64::from(read_u32_le(header, 20)?);
    for checked in [text, field] {
        if overlap(checked.addr, checked.size, image.address, header_size)
            || image.sections.iter().chain(&image.selector_sections).any(|other| {
                !std::ptr::eq(checked, other) && overlap(checked.addr, checked.size, other.addr, other.size)
            })
        {
            return Err(fail("FIPS text or seal overlaps another section or Mach-O header"));
        }
    }
    // fipspost_get_hmac hashes mach_header + section.offset. The cache's
    // virtual-address mapping must identify those same bytes before we can
    // claim that resealing __text preserves the consumer's HMAC contract.
    let consumer_matches_text = image.address.checked_add(text.fileoff) == Some(text.addr);
    let (text_file, text_off, text_room) = image.cache.locate(text.addr.into()).map_err(cache_error)?;
    let (field_file, field_off, field_room) = image.cache.locate(field.addr.into()).map_err(cache_error)?;
    if text_file != file || field_file != file {
        return Err(fail("FIPS text and seal must share the instruction subcache"));
    }
    if text_room < text.size || field_room < field.size {
        return Err(fail("FIPS text or seal crosses a cache mapping"));
    }
    let text_bytes = image.cache.read(text.addr.into(), text.size.into()).map_err(cache_error)?;
    let field_bytes = image.cache.read(field.addr.into(), field.size.into()).map_err(cache_error)?;
    let hmac_matches_text = field_bytes == hmac_sha256(&[0u8; 32], text_bytes);
    let preserved = if consumer_matches_text && hmac_matches_text { None } else {
        let reason = if !consumer_matches_text {
            "FIPS __text offset does not match its Mach-O header-relative address"
        } else { "original __fips_hmacs does not match __text" };
        if policy != UnsealedFips::PreserveKnownVariants || !UNSEALED_FIPS_VARIANTS.contains(&image.path.as_str()) {
            return Err(fail(reason));
        }
        unsealed_fips_identity(image)?;
        // Admit only the observed cache-relocated form, not a general HMAC
        // mismatch. Neither an already-valid seal nor an unrelated malformed
        // offset may use this exception.
        if consumer_matches_text || hmac_matches_text || text.segment != "__TEXT"
            || text.fileoff != text_off || field.fileoff != field_off
        {
            return Err(fail("unsealed FIPS variant does not have the known cache-relative offset/seal form"));
        }
        let consumer = image.address.checked_add(text.fileoff).ok_or_else(|| fail("FIPS consumer address overflow"))?;
        let (consumer_file, consumer_off, room) = image.cache.locate(consumer.into()).map_err(cache_error)?;
        if consumer_file != file || room < text.size || overlap(consumer, text.size, field.addr, field.size) {
            return Err(fail("unsealed FIPS consumer must be a bounded, disjoint range in the instruction subcache"));
        }
        let bytes = image.cache.read(consumer.into(), text.size.into()).map_err(cache_error)?;
        if field_bytes == hmac_sha256(&[0u8; 32], bytes) {
            return Err(fail("unsealed FIPS consumer unexpectedly has a valid original seal"));
        }
        let (header_file, header_off, header_room) = image.cache.locate(image.address.into()).map_err(cache_error)?;
        if header_file != file || header_room < header_size {
            return Err(fail("unsealed FIPS header must share the instruction subcache"));
        }
        Some(PreservedFips {
            consumer_off: consumer_off as usize, original: field_bytes.try_into().unwrap(),
            header_off: header_off as usize, header_size: header_size as usize,
        })
    };
    Ok(Some(FipsSeal {
        path: image.path.clone(), field_addr: field.addr, field_off: field_off as usize,
        text_addr: text.addr, text_off: text_off as usize, text_size: text.size as usize, preserved,
    }))
}

fn write_word(bytes: &mut [u8], offset: u64, word: u32) -> Result<(), MachOError> {
    let at = usize::try_from(offset).map_err(|_| MachOError("edit offset does not fit memory".into()))?;
    let end = at.checked_add(4).ok_or_else(|| MachOError("edit offset overflow".into()))?;
    let slot = bytes.get_mut(at..end).ok_or_else(|| MachOError(format!("edit leaves subcache at {offset:#x}")))?;
    slot.copy_from_slice(&word.to_le_bytes());
    Ok(())
}

fn write_native_words(bytes: &mut [u8], offset: u64, words: &[u32]) -> Result<(), MachOError> {
    for (index, &word) in words.iter().enumerate() {
        let at = offset.checked_add(4 * index as u64)
            .ok_or_else(|| MachOError("island offset overflow".into()))?;
        if read_u32_le(bytes, at as usize)? != 0 {
            return Err(MachOError(format!("non-zero island/helper slot at {at:#x}")));
        }
        if verdict::classify(word).status != Status::Native {
            return Err(MachOError(format!("cache lowering emitted non-native word {word:#010x}")));
        }
        write_word(bytes, at, word)?;
    }
    Ok(())
}

/// Open one immutable snapshot of every input file, then use the same strict
/// cache reader and code proof as `cache-audit` to write the selected images.
pub fn translate_cache_subcaches(
    main_cache: &Path,
    output_dir: Option<&Path>,
    image_filters: &[String],
    share_helpers: bool,
    apply_pauth: bool,
) -> Result<CacheTranslateReport, MachOError> {
    let cache = Cache::open(main_cache).map_err(cache_error)?;
    translate_cache(&cache, output_dir, image_filters, share_helpers, apply_pauth)
}

/// `translate_cache_with`, refusing a cache that has unproven PAC-shaped words.
pub fn translate_cache(
    cache: &Cache,
    output_dir: Option<&Path>,
    image_filters: &[String],
    share_helpers: bool,
    apply_pauth: bool,
) -> Result<CacheTranslateReport, MachOError> {
    translate_cache_with(cache, output_dir, image_filters, share_helpers, apply_pauth, UnprovenPac::Refuse)
}

/// Write from an already-open cache snapshot. Unmodified cache files are not
/// copied: `output_dir` receives the rewritten instruction subcaches only.
/// The caller may use the same snapshot to publish a complete cache bundle.
///
/// A first pass proves each selected image, counts shared-helper candidates
/// and checks the reservation domain, the code closure and the unproven
/// PAC-shaped words. The second pass rebuilds one proof at a time while
/// holding the current subcache's writable copy and, at most, the copy of
/// the last earlier text subcache with an island pool. A site whose own
/// file's pool has no room for its island waits until that file's images
/// are done, then borrows room in the other open file when every branch
/// stays within ±128 MiB; a file is written once a later one opens, and
/// sites still waiting for it are retained with their original reason.
/// Stub-island files never lend. No cache-file rereads
/// or per-subcache maps of every proven word are needed.
///
/// Nothing is written when an edge out of a selected image, or a direct stub
/// of an island, ends in a selected image at an address that image did not
/// prove, or anywhere that is not an instruction or a stub entry: a root was
/// then accepted on the strength of code nobody established. Edges into
/// images that were not selected cannot be checked; they are counted, and
/// `code_closure.closed` stays false for such a run.
///
/// With `apply_pauth` the stub islands are written too, whatever the
/// selection: they belong to no image and every image calls through them.
/// Their authenticated stubs get the same branch rewrite as an image's own,
/// counted apart from the images' edits, and a cache with an island entry of
/// no known form is refused.
pub fn translate_cache_with(
    cache: &Cache,
    output_dir: Option<&Path>,
    image_filters: &[String],
    share_helpers: bool,
    apply_pauth: bool,
    unproven_pac_policy: UnprovenPac,
) -> Result<CacheTranslateReport, MachOError> {
    translate_cache_with_policies(cache, output_dir, image_filters, share_helpers, apply_pauth,
        unproven_pac_policy, UnsealedFips::Refuse)
}

/// The same strict writer with an explicit policy for the two known Apple-
/// unsealed CoreCrypto variants. Preserving them never reseals their HMAC,
/// fixes their original offsets, or disables a runtime integrity check.
pub fn translate_cache_with_policies(
    cache: &Cache,
    output_dir: Option<&Path>,
    image_filters: &[String],
    share_helpers: bool,
    apply_pauth: bool,
    unproven_pac_policy: UnprovenPac,
    unsealed_fips_policy: UnsealedFips,
) -> Result<CacheTranslateReport, MachOError> {
    translate_cache_with_pacga(cache, output_dir, image_filters, share_helpers, apply_pauth, unproven_pac_policy,
        unsealed_fips_policy, Policy::Reject)
}

/// The same writer with a PACGA policy. Under `qarma5-svc-v1` a proven PACGA becomes the call of
/// the matching kernel's PACGA service, as in a standalone file. It stays unchanged, and is recorded
/// as retained, where the call could clear a live load-exclusive reservation.
#[allow(clippy::too_many_arguments)]
pub fn translate_cache_with_pacga(
    cache: &Cache,
    output_dir: Option<&Path>,
    image_filters: &[String],
    share_helpers: bool,
    apply_pauth: bool,
    unproven_pac_policy: UnprovenPac,
    unsealed_fips_policy: UnsealedFips,
    pacga: Policy,
) -> Result<CacheTranslateReport, MachOError> {
    translate_cache_with_pacga_threads(
        cache,
        output_dir,
        image_filters,
        share_helpers,
        apply_pauth,
        unproven_pac_policy,
        unsealed_fips_policy,
        pacga,
        1,
    )
}

struct Pass1CodeResult {
    file: usize,
    record: ImageProofRecord,
    unproven_count: usize,
    jump_table_entries: usize,
    unproven_records: Vec<(String, u64, u32, &'static str)>,
    seal: Option<FipsSeal>,
    has_escapes: bool,
    has_open_store_exclusives: bool,
    helper_counts: HashMap<u32, usize>,
}

enum Pass1ImageResult {
    NoCode { file: usize },
    WithCode(Box<Pass1CodeResult>),
}

struct PreparedIslandSite {
    va: u64,
    offset: u64,
    word: u32,
    feature: String,
    rule: String,
    helper: Option<Vec<u32>>,
    body: Vec<u32>,
}

struct Pass2ImageWork {
    summary: ImagePlanSummary,
    word_writes: Vec<(u64, u32)>,
    island_sites: Vec<PreparedIslandSite>,
}

#[allow(clippy::too_many_arguments)]
fn analyze_pass1_image(
    cache: &Cache,
    links: &Links,
    slide_targets: &[u64],
    address: u64,
    path: &str,
    share_helpers: bool,
    apply_pauth: bool,
    unsealed_fips_policy: UnsealedFips,
    pacga: Policy,
) -> Result<Pass1ImageResult, MachOError> {
    let image = Image::parse(cache, address, path).map_err(cache_error)?;
    let Some((file, sections, proof)) = links.prove(cache, path, Some(slide_targets)).map_err(cache_error)? else {
        if image.sections.iter().any(|section| section.name == "__fips_hmacs") {
            return Err(MachOError(format!("{path}: FIPS seal lacks instruction sections")));
        }
        let (file, _, _) = cache.locate(address.into()).map_err(cache_error)?;
        return Ok(Pass1ImageResult::NoCode { file });
    };
    let record = Links::build_record(path, &sections, &proof);
    let mut unproven_count = 0usize;
    let mut jump_table_entries = 0usize;
    let mut unproven_records = Vec::new();
    if apply_pauth {
        for (index, va) in proof.insns.iter().filter(|&(index, _)| proof.code[index].is_none()) {
            let word = proof.insns.word(index);
            if !pauth::is_candidate(word) {
                continue;
            }
            if proof.data_words.contains(&va) {
                jump_table_entries += 1;
                continue;
            }
            unproven_count += 1;
            if unproven_records.len() < 16 {
                let form = pauth::describe(word).map_or("UNALLOCATED", |form| form.mnemonic);
                unproven_records.push((path.to_owned(), va, word, form));
            }
        }
    }
    let seal = fips_seal(&image, file, unsealed_fips_policy)?;
    let has_escapes = !exclusive_live(&proof).escapes.is_empty();
    let has_open_store_exclusives = !proof_consumer_closure(&proof).closed();
    let mut local_helpers = HashMap::new();
    if share_helpers {
        for (index, _) in proof.insns.iter().filter(|&(index, _)| proof.code[index].is_some()) {
            let (word, blocker) = post_pauth(proof.insns.word(index), apply_pauth, pacga);
            if blocker.is_none()
                && verdict::classify(word).status == Status::Foreign
                && lower_sm8250(word)
                    .ok()
                    .flatten()
                    .is_some_and(|lowering| lowering.kind == LoweringKind::Island)
            {
                *local_helpers.entry(word).or_insert(0) += 1;
            }
        }
    }
    Ok(Pass1ImageResult::WithCode(Box::new(Pass1CodeResult {
        file,
        record,
        unproven_count,
        jump_table_entries,
        unproven_records,
        seal,
        has_escapes,
        has_open_store_exclusives,
        helper_counts: local_helpers,
    })))
}

#[allow(clippy::too_many_arguments)]
fn prepare_pass2_image(
    cache: &Cache,
    links: &Links,
    slide_targets: &[u64],
    file: usize,
    path: &str,
    file_seals: Option<&[FipsSeal]>,
    file_helpers: Option<&HashMap<u32, usize>>,
    islands_admitted: bool,
    share_helpers: bool,
    apply_pauth: bool,
    pacga: Policy,
) -> Result<Pass2ImageWork, MachOError> {
    let Some((proven_file, _, proof)) = links.prove(cache, path, Some(slide_targets)).map_err(cache_error)? else {
        return Err(MachOError(format!("{path}: instruction sections changed in cache snapshot")));
    };
    if proven_file != file {
        return Err(MachOError(format!("{path}: instruction subcache changed in cache snapshot")));
    }
    let exclusive = exclusive_live(&proof);
    // The service that stands for PACGA enters the kernel, which clears a reservation.
    let (pacga_live, pacga_escapes) = if pacga == Policy::Qarma5Svc {
        exclusive_analysis(&proof)
    } else {
        Default::default()
    };
    let mut summary = image_summary(path, file);
    summary.proven_instructions = proof.proven();
    if let Some(seal) = file_seals.and_then(|seals| seals.iter().find(|seal| seal.path == path)) {
        summary.fips_treatment = if seal.preserved.is_some() {
            FipsTreatment::PreservedUnsealed
        } else {
            FipsTreatment::ValidatedUnchanged
        };
    }
    let mut word_writes = Vec::new();
    let mut island_sites = Vec::new();
    // Proof iteration owns the exact offsets/words admitted by the
    // audit; unproven literals and padding are never edit candidates.
    for (index, va) in proof.insns.iter().filter(|&(index, _)| proof.code[index].is_some()) {
        let original_word = proof.insns.word(index);
        let offset = proof.insns.offset(index);
        let (word, blocker) = match post_pauth(original_word, apply_pauth, pacga) {
            (word, None)
                if word != original_word
                    && is_pacga(original_word)
                    && (!pacga_escapes.is_empty() || pacga_live.contains(&va)) =>
            {
                (original_word, Some("pacga_service_would_clear_a_live_reservation"))
            }
            outcome => outcome,
        };
        if word != original_word {
            word_writes.push((offset, word));
            summary.pauth_edits += 1;
        }
        let decision = verdict::classify(word);
        if decision.status == Status::Native {
            continue;
        }
        let feature = decision
            .feature
            .map_or_else(|| decision.status.name().to_uppercase(), str::to_owned);
        if let Some(reason) = blocker {
            record_retained(&mut summary, &feature, word, reason);
            continue;
        }
        if decision.status != Status::Foreign {
            record_retained(&mut summary, &feature, word, decision.status.name());
            continue;
        }
        let lowering = match lower_sm8250(word) {
            Ok(Some(lowering)) => lowering,
            Ok(None) => {
                record_retained(&mut summary, &feature, word, "no_lowering_rule");
                continue;
            }
            Err(reason) => {
                record_retained(&mut summary, &feature, word, reason.as_str());
                continue;
            }
        };
        let body = lowering.words().map_err(|reason| MachOError(reason.as_str().to_owned()))?;
        if lowering.kind == LoweringKind::Inline {
            let replacement = *body.first().ok_or_else(|| MachOError("empty inline lowering".into()))?;
            if verdict::classify(replacement).status != Status::Native {
                return Err(MachOError(format!("cache lowering emitted non-native word {replacement:#010x}")));
            }
            word_writes.push((offset, replacement));
            summary.inline_lowered += 1;
            *summary.by_rule.entry(lowering.rule.to_owned()).or_insert(0) += 1;
        } else {
            let blocked = if exclusive.live.contains(&va) {
                Some("inside_exclusive_sequence")
            } else if !exclusive.escapes.is_empty() || !islands_admitted {
                // Per-image policy stays more conservative than the
                // audit's closed-consumer optimization. The selected
                // domain also stops an escape in a different image.
                Some("unresolved_exclusive_state_escape")
            } else {
                None
            };
            if let Some(reason) = blocked {
                record_retained(&mut summary, &feature, word, reason);
                continue;
            }
            let helper = if share_helpers
                && file_helpers.and_then(|counts| counts.get(&word)).copied().unwrap_or(0) >= 2
            {
                shared_helper_slice(word, &lowering)
                    .map_err(|reason| MachOError(reason.as_str().to_owned()))?
                    .map(<[u32]>::to_vec)
            } else {
                None
            };
            island_sites.push(PreparedIslandSite {
                va,
                offset,
                word,
                feature,
                rule: lowering.rule.to_owned(),
                helper,
                body: body.to_vec(),
            });
        }
    }
    Ok(Pass2ImageWork {
        summary,
        word_writes,
        island_sites,
    })
}

/// Deterministic multi-threaded cache writer using `std::thread::scope`.
///
/// Guarantees bit-for-bit identical output subcaches, islands, pool allocation,
/// and JSON proofs across any `threads >= 1` by running per-image proof and
/// lowering preparation in parallel and folding results + placing islands in
/// the exact single-threaded image/VA order.
#[allow(clippy::too_many_arguments)]
pub fn translate_cache_with_pacga_threads(
    cache: &Cache,
    output_dir: Option<&Path>,
    image_filters: &[String],
    share_helpers: bool,
    apply_pauth: bool,
    unproven_pac_policy: UnprovenPac,
    unsealed_fips_policy: UnsealedFips,
    pacga: Policy,
    threads: usize,
) -> Result<CacheTranslateReport, MachOError> {
    if threads == 0 {
        return Err(MachOError("--threads must be >= 1".into()));
    }
    let wanted: BTreeSet<&str> = image_filters.iter().map(String::as_str).collect();
    let known: BTreeSet<&str> = cache.images.iter().map(|(_, path)| path.as_str()).collect();
    if let Some(path) = wanted.difference(&known).next() {
        return Err(MachOError(format!("image not found in shared cache: {path}")));
    }
    let selected: Vec<_> = cache.images.iter()
        .filter(|(_, path)| wanted.is_empty() || wanted.contains(path.as_str())).collect();
    if selected.is_empty() {
        return Err(MachOError("no matching images in dyld shared cache".into()));
    }
    let slide_targets = cache.slide_targets().map_err(cache_error)?;
    let mut by_subcache: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    let mut helper_counts: BTreeMap<usize, HashMap<u32, usize>> = BTreeMap::new();
    let mut seals: BTreeMap<usize, Vec<FipsSeal>> = BTreeMap::new();
    let mut image_summaries = Vec::with_capacity(selected.len());
    let mut exclusive_domain = ExclusiveDomainSummary::default();
    let mut links = Links::new(cache).map_err(cache_error)?;
    let mut unproven_pac = UnprovenPacSummary { left_unchanged: unproven_pac_policy == UnprovenPac::Leave, ..Default::default() };

    // Pass 1: validate & prove every selected image (parallelized when threads > 1).
    let pass1_results: Vec<Result<Pass1ImageResult, MachOError>> = if threads <= 1 || selected.len() <= 1 {
        selected
            .iter()
            .map(|&&(address, ref path)| {
                analyze_pass1_image(
                    cache, &links, &slide_targets, address, path,
                    share_helpers, apply_pauth, unsealed_fips_policy, pacga,
                )
            })
            .collect()
    } else {
        let n_workers = threads.min(selected.len());
        let next_idx = AtomicUsize::new(0);
        let links_ref = &links;
        let selected_ref = &selected;
        let slides_ref = &slide_targets;
        let mut buckets: Vec<Vec<(usize, Result<Pass1ImageResult, MachOError>)>> = Vec::with_capacity(n_workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let next = &next_idx;
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= selected_ref.len() {
                            break;
                        }
                        let &(address, ref path) = selected_ref[idx];
                        let res = analyze_pass1_image(
                            cache, links_ref, slides_ref, address, path,
                            share_helpers, apply_pauth, unsealed_fips_policy, pacga,
                        );
                        local.push((idx, res));
                    }
                    local
                }));
            }
            for handle in handles {
                buckets.push(handle.join().expect("cache pass-1 worker panicked"));
            }
        });
        let mut ordered: Vec<Option<Result<Pass1ImageResult, MachOError>>> =
            (0..selected.len()).map(|_| None).collect();
        for bucket in buckets {
            for (idx, res) in bucket {
                ordered[idx] = Some(res);
            }
        }
        ordered.into_iter().map(|slot| slot.expect("every pass-1 image processed")).collect()
    };

    // Fold Pass 1 outcomes in exact deterministic `selected` order.
    for (&(_, ref path), outcome) in selected.iter().zip(pass1_results) {
        match outcome? {
            Pass1ImageResult::NoCode { file } => {
                image_summaries.push(image_summary(path, file));
            }
            Pass1ImageResult::WithCode(box_res) => {
                let Pass1CodeResult {
                    file,
                    record,
                    unproven_count,
                    jump_table_entries,
                    unproven_records,
                    seal,
                    has_escapes,
                    has_open_store_exclusives,
                    helper_counts: local_helpers,
                } = *box_res;
                links.insert_record(record);
                unproven_pac.jump_table_entries += jump_table_entries;
                unproven_pac.count += unproven_count;
                for rec in unproven_records {
                    if unproven_pac.records.len() < 16 {
                        unproven_pac.records.push(rec);
                    }
                }
                by_subcache.entry(file).or_default().push(path.as_str());
                if let Some(seal) = seal {
                    seals.entry(file).or_default().push(seal);
                }
                if has_escapes {
                    exclusive_domain.images_with_escapes += 1;
                }
                if has_open_store_exclusives {
                    exclusive_domain.images_with_open_store_exclusives += 1;
                }
                if share_helpers {
                    let counts = helper_counts.entry(file).or_default();
                    for (word, cnt) in local_helpers {
                        *counts.entry(word).or_insert(0) += cnt;
                    }
                }
            }
        }
    }
    exclusive_domain.islands_admitted = exclusive_domain.images_with_escapes == 0
        || exclusive_domain.images_with_open_store_exclusives == 0;

    // A preserved field/text must belong solely to its declared image, even
    // when another image was not selected for conversion. Validate before
    // creating output; the final byte comparison is an additional write guard.
    let preserved: Vec<_> = seals.values().flatten().filter(|seal| seal.preserved.is_some()).collect();
    for &(address, ref path) in &cache.images {
        if preserved.is_empty() { break; }
        let image = Image::parse(cache, address, path).map_err(cache_error)?;
        for &seal in &preserved {
            if *path == seal.path { continue; }
            if image.segments.iter().any(|(_, segment)| overlap(seal.text_addr, seal.text_size as u64, segment.vmaddr, segment.vmsize)
                || overlap(seal.field_addr, 32, segment.vmaddr, segment.vmsize))
            {
                return Err(MachOError(format!("{}: preserved FIPS text or seal overlaps another image: {path}", seal.path)));
            }
        }
    }
    let preserved_unsealed_fips = preserved.len();

    let code_closure = links.report(cache).map_err(cache_error)?;
    let targets = |path: &[&str]| path.iter().try_fold(&code_closure, |value, key| value.get(key));
    let unestablished = |counts: Option<&Json>| match counts {
        Some(Json::Object(counts)) => counts.iter()
            .filter(|(kind, _)| !matches!(kind.as_str(), "proven_code" | "island_stub" | "unaudited_image"))
            .map(|(_, count)| if let Json::Int(count) = count { *count } else { 0 }).sum::<i128>(),
        _ => 0,
    };
    let (edges, stubs) = (targets(&["edges_by_target"]), targets(&["stub_islands", "direct_stubs_by_target"]));
    if unestablished(edges) != 0 || unestablished(stubs) != 0 {
        return Err(MachOError(format!(
            "cache code closure is open: an accepted walk or a direct stub ends where no instruction is proven \
             (edges by target {}, direct stubs by target {})",
            edges.map_or_else(String::new, Json::compact), stubs.map_or_else(String::new, Json::compact))));
    }
    if unproven_pac.count != 0 && unproven_pac_policy == UnprovenPac::Refuse {
        let (path, va, word, form) = &unproven_pac.records[0];
        return Err(MachOError(format!(
            "{} word(s) shaped like non-hint PAC instructions are not proven code and would stay unconverted \
             (first: {path} {va:#x} {word:#010x} {form}); pass --leave-unproven-pac to leave them and record them",
            unproven_pac.count)));
    }

    // The stub islands belong to no image, so no proof reaches into them and
    // no selection leaves them out: every image calls through them. Each entry
    // is one of a few exact forms; the one that authenticates its target is
    // rewritten below. An entry of no known form could hold anything.
    let mut island_stubs: BTreeMap<usize, usize> = BTreeMap::new();
    if apply_pauth {
        for file in 0..cache.files.len() {
            for entry in island_entries(cache, file).map_err(cache_error)? {
                match entry.form {
                    AUTHENTICATED_STUB => *island_stubs.entry(file).or_insert(0) += 1,
                    "other" => return Err(MachOError(format!(
                        "{}: stub island entry {:#x} has no known form and would stay unconverted",
                        cache.files[file].name, entry.address))),
                    _ => {}
                }
            }
        }
    }
    let files: BTreeSet<usize> = by_subcache.keys().chain(island_stubs.keys()).copied().collect();

    let mut pool_files = BTreeSet::new();
    for file in 0..cache.files.len() {
        if !holds_stub_island(cache, file) && subcache_pool(cache, file).map_err(cache_error)?.is_some() {
            pool_files.insert(file);
        }
    }
    if let Some(dir) = output_dir {
        for &file in files.iter().chain(&pool_files) {
            let dest = dir.join(&cache.files[file].name);
            if dest.exists() {
                return Err(MachOError(format!("refusing to overwrite {}", dest.display())));
            }
        }
        fs::create_dir_all(dir).map_err(|error| MachOError(format!("create {}: {error}", dir.display())))?;
    }

    let order: BTreeSet<usize> = files.iter().copied().chain(pool_files.iter().copied()).collect();

    let mut modified_subcaches = Vec::new();
    let mut totals = Totals::default();
    let mut open: BTreeMap<usize, OpenFile> = BTreeMap::new();
    let mut pending: Vec<Overflow> = Vec::new();
    let mut last_pool_file: Option<usize> = None;
    for file in order {
        let closing: Vec<usize> = open.keys().copied().filter(|&other| Some(other) != last_pool_file).collect();
        for other in closing {
            let file_open = open.remove(&other).expect("an open file");
            close_file(cache, other, file_open, &mut pending, &mut image_summaries, &files, &island_stubs, &seals,
                output_dir, &mut modified_subcaches, &mut totals, threads)?;
        }

        let cache_file = &cache.files[file];
        let original: &[u8] = &cache_file.data;
        let signature = CodeSigRange { offset: cache_file.signature.0, size: cache_file.signature.1 };
        let original_signature = verify_code_pages(original, signature)?;
        let directory = validated_code_directory(original, signature, true)?;
        let allocator = Allocator::new(subcache_pool(cache, file).map_err(cache_error)?);
        let mut this = OpenFile {
            pool_total: allocator.total_pool_bytes(), pool_span_count: allocator.spans.len(), allocator,
            output: original.to_vec(), signature, original_signature, directory,
            pauth: 0, inline: 0, islands: 0, lent_islands: 0, lent_bytes: 0, borrowed_islands: 0,
        };
        let paths = by_subcache.get(&file).map_or(&[][..], Vec::as_slice);
        let file_seals = seals.get(&file).map(Vec::as_slice);
        let file_helpers = helper_counts.get(&file);

        // Pass 2: prove and lower each image of this subcache (parallelized when threads > 1),
        // then apply writes and place islands sequentially in exact deterministic image/VA order.
        let prepared: Vec<Result<Pass2ImageWork, MachOError>> = if threads <= 1 || paths.len() <= 1 {
            paths
                .iter()
                .map(|&path| {
                    prepare_pass2_image(
                        cache, &links, &slide_targets, file, path, file_seals, file_helpers,
                        exclusive_domain.islands_admitted, share_helpers, apply_pauth, pacga,
                    )
                })
                .collect()
        } else {
            let n_workers = threads.min(paths.len());
            let next_idx = AtomicUsize::new(0);
            let links_ref = &links;
            let slides_ref = &slide_targets;
            let islands_admitted = exclusive_domain.islands_admitted;
            let mut buckets: Vec<Vec<(usize, Result<Pass2ImageWork, MachOError>)>> = Vec::with_capacity(n_workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_workers);
                for _ in 0..n_workers {
                    let next = &next_idx;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= paths.len() {
                                break;
                            }
                            let res = prepare_pass2_image(
                                cache, links_ref, slides_ref, file, paths[idx], file_seals, file_helpers,
                                islands_admitted, share_helpers, apply_pauth, pacga,
                            );
                            local.push((idx, res));
                        }
                        local
                    }));
                }
                for handle in handles {
                    buckets.push(handle.join().expect("cache pass-2 worker panicked"));
                }
            });
            let mut ordered: Vec<Option<Result<Pass2ImageWork, MachOError>>> =
                (0..paths.len()).map(|_| None).collect();
            for bucket in buckets {
                for (idx, res) in bucket {
                    ordered[idx] = Some(res);
                }
            }
            ordered.into_iter().map(|slot| slot.expect("every pass-2 image processed")).collect()
        };

        for work in prepared {
            let Pass2ImageWork { mut summary, word_writes, island_sites } = work?;
            let summary_index = image_summaries.len();
            for (offset, word) in word_writes {
                write_word(&mut this.output, offset, word)?;
            }
            for prepared_site in island_sites {
                let site = Overflow {
                    file,
                    summary: summary_index,
                    va: prepared_site.va,
                    offset: prepared_site.offset,
                    word: prepared_site.word,
                    feature: prepared_site.feature,
                    rule: prepared_site.rule,
                    helper: prepared_site.helper,
                    body: prepared_site.body,
                    reason: "",
                };
                match site.place_in(&mut this.allocator) {
                    Ok(placed) => {
                        write_word(&mut this.output, site.offset, placed.site_word)?;
                        write_native_words(&mut this.output, placed.island_fileoff, &placed.words)?;
                        summary.islands_lowered += 1;
                        *summary.by_rule.entry(site.rule).or_insert(0) += 1;
                    }
                    Err(reason) => {
                        pending.push(Overflow { reason: reason.as_str(), ..site });
                    }
                }
            }
            this.pauth += summary.pauth_edits;
            this.inline += summary.inline_lowered;
            this.islands += summary.islands_lowered;
            image_summaries.push(summary);
        }
        open.insert(file, this);

        // Every waiting site may now use the room left in any other open file.
        let mut waiting = Vec::new();
        for site in pending.drain(..) {
            let mut placed = None;
            for (&lender, lender_open) in open.iter_mut().filter(|(&lender, _)| lender != site.file) {
                let before = lender_open.allocator.used;
                if let Ok(island) = site.place_in(&mut lender_open.allocator) {
                    write_native_words(&mut lender_open.output, island.island_fileoff, &island.words)?;
                    lender_open.lent_islands += 1;
                    lender_open.lent_bytes += lender_open.allocator.used - before;
                    placed = Some((lender, island.site_word));
                    break;
                }
            }
            let Some((_, site_word)) = placed else {
                waiting.push(site);
                continue;
            };
            let origin = open.get_mut(&site.file).expect("a waiting site's file is open");
            write_word(&mut origin.output, site.offset, site_word)?;
            origin.islands += 1;
            origin.borrowed_islands += 1;
            let summary = &mut image_summaries[site.summary];
            summary.islands_lowered += 1;
            *summary.by_rule.entry(site.rule).or_insert(0) += 1;
        }
        pending = waiting;
        if pool_files.contains(&file) {
            last_pool_file = Some(file);
        }
    }
    for (file, file_open) in std::mem::take(&mut open) {
        close_file(cache, file, file_open, &mut pending, &mut image_summaries, &files, &island_stubs, &seals,
            output_dir, &mut modified_subcaches, &mut totals, threads)?;
    }
    modified_subcaches.sort_by_key(|summary| summary.index);
    let mut total_tiers = empty_tiers();
    for summary in &image_summaries {
        for (tier, &count) in &summary.retained_runtime_tiers {
            *total_tiers.entry(tier.clone()).or_insert(0) += count;
        }
    }
    let Totals { islands: total_islands, inline: total_inline, pauth: total_pauth, pool_used: total_pool_used,
        fips: total_fips, stubs: total_stubs } = totals;
    Ok(CacheTranslateReport {
        pacga_policy: pacga.name(),
        subcache_count: cache.files.len(), total_images: cache.images.len(), selected_images: selected.len(),
        modified_subcaches, image_summaries, total_sosetta_islands: total_islands,
        total_sosetta_inline: total_inline, total_pauth_edits: total_pauth, total_stub_island_edits: total_stubs,
        total_pool_used_bytes: total_pool_used,
        total_fips_seals: total_fips, preserved_unsealed_fips, unsealed_fips_policy, retained_runtime_tiers: total_tiers,
        share_helpers, apply_pauth, exclusive_domain, code_closure, unproven_pac, os_boot_verified: false,
    })
}
