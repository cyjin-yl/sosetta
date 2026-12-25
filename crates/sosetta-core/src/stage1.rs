// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Stage 1: equal-width lowering of PAuth instructions into the process-wide
//! plain-pointer ABI.
//!
//! Ported from `scripts/route_a_zeta/rewrite-zeta-userland.py` (`lower`,
//! `rewrite`) as `scripts/arm64_lowering/pipeline.py::rewrite_userland` runs
//! it: the stronger Mach-O parser owns all geometry, and both 4 KiB (iPadOS)
//! and 16 KiB (macOS) ad-hoc SHA-256 CodeDirectories are re-signed. Only the
//! default PACGA policy ("reject") exists here.
//!
//! Every non-hint PAC instruction the code proof reaches gets its ordinary
//! lowering; a PAC-shaped word that is neither proven code nor a decoded jump
//! table nor data-in-code stops the rewrite. Hint-space forms (`pacibsp`,
//! `autibsp` ...) are architectural NOPs without FEAT_PAuth and stay as they
//! are. Authentication is not preserved: every interacting loader, kernel and
//! image must agree to use plain pointers.

use std::collections::{BTreeMap, HashSet};

use crate::image::{self, Image};
use crate::json::{hex, Json};
use crate::macho::{validated_code_directory, verify_code_pages, resign_code_pages, CodeSigRange, VerifiedSignature};
use crate::pacga::Policy;
use crate::pauth;
use crate::proof::{self, Grade, Proof};
use crate::sha256::{sha256, sha256_hex};

const HINT: u32 = 0xD503_201F;
const HINT_MASK: u32 = 0xFFFF_F01F;
const CD_FLAGS: usize = 12;
const CD_PLATFORM: usize = 38;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage1Error(pub String);

impl std::fmt::Display for Stage1Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Stage1Error {}

type Checked<T> = Result<T, Stage1Error>;

fn require(condition: bool, message: impl FnOnce() -> String) -> Checked<()> {
    if condition { Ok(()) } else { Err(Stage1Error(message())) }
}

fn error(message: impl std::fmt::Display) -> Stage1Error {
    Stage1Error(message.to_string())
}

/// One proven PAC instruction and its ordinary replacement.
#[derive(Debug, Clone)]
pub struct Edit {
    pub va: u64,
    pub fileoff: u64,
    pub mnemonic: &'static str,
    pub evidence: Grade,
    pub original: u32,
    pub ordinary: u32,
}

/// A proven FEAT_S1POE2 instruction, which stays unchanged.
#[derive(Debug, Clone)]
pub struct RetainedPoe2 {
    pub va: u64,
    pub fileoff: u64,
    pub word: u32,
    pub mnemonic: &'static str,
}

pub struct Lowered<'a> {
    pub edits: Vec<Edit>,
    /// `proof` in the reference report: roots, counts, kept table words, the admission.
    pub report: Json,
    pub retained_poe2: Vec<RetainedPoe2>,
    /// None when the image has no instruction section.
    pub proof: Option<Proof<'a>>,
}

/// File offsets of the whole words that data-in-code entries touch.
pub fn data_in_code_words(image: &Image) -> HashSet<u64> {
    let mut words = HashSet::new();
    for &(offset, length, _) in &image.data_in_code {
        let mut at = offset & !3;
        while at < (offset + length + 3) & !3 {
            words.insert(at);
            at += 4;
        }
    }
    words
}

fn counts<K: Into<String>>(entries: impl IntoIterator<Item = K>) -> Json {
    let mut map: BTreeMap<String, usize> = BTreeMap::new();
    for key in entries {
        *map.entry(key.into()).or_insert(0) += 1;
    }
    map.into()
}

/// The reference's `exclusive_edit_admission`: every edit's monitor and branch
/// effect is checked against the original. Only an SVC introduced for PACGA
/// (the qarma5-svc-v1 ABI) can change the monitor; then every live-state escape
/// and every PACGA inside a reservation blocks the image.
fn admission(edits: &[Edit], proof: &Proof, policy: Policy) -> Checked<Json> {
    let mut seen = HashSet::new();
    let mut effects: BTreeMap<String, usize> = BTreeMap::new();
    let mut digest = String::new();
    let mut exceptions = Vec::new();
    for edit in edits {
        require(edit.va & 3 == 0 && proof.grade(edit.va).is_some(), || "monitor edit is outside proven aligned code".into())?;
        require(seen.insert(edit.va), || "duplicate monitor edit address".into())?;
        let effect = pauth::monitor_effect_with(edit.original, edit.ordinary, policy)
            .map_err(|failure| error(failure.text(edit.original)))?;
        *effects.entry(effect.into()).or_insert(0) += 1;
        if effect == "introduced_exception_return" {
            exceptions.push(edit.va);
        }
        digest.push_str(&format!("[{},{},{},\"{effect}\"]\n", edit.va, edit.original, edit.ordinary));
    }
    let (hazards, escapes) = if policy == Policy::Qarma5Svc {
        crate::pacga::exclusive_analysis(proof)
    } else {
        (Default::default(), Vec::new())
    };
    let mut blocked = Vec::new();
    if !exceptions.is_empty() {
        blocked.extend(escapes.iter().cloned());
        blocked.extend(exceptions.iter().filter(|pc| hazards.contains(pc)).map(|&pc| Json::object()
            .with("va", hex(pc)).with("reason", "PACGA spans a live load-exclusive reservation")));
    }
    Ok(Json::object()
        .with("schema", "route-a-exclusive-edit-admission-v1")
        .with("scope", "this-owner-instruction-delta-under-plain-pointer-ABI")
        .with("admitted", blocked.is_empty())
        .with("checked_edits", seen.len())
        .with("checked_edit_sha256", sha256_hex(digest.as_bytes()))
        .with("effect_counts", Json::from(effects))
        .with("introduced_exception_addresses", Json::List(exceptions.iter().map(|&pc| hex(pc).into()).collect()))
        .with("equivalent_monitor_effects", exceptions.is_empty())
        .with("live_state_escapes", Json::List(escapes))
        .with("blocked", Json::List(blocked))
        .with("monitor_or_event_reset_assumed", false)
        .with("computed_target_closure_claimed", false)
        .with("inter_owner_entry_state_proven", false))
}

/// `lower`: edits for proven PAC instructions; fails on any unproven PAC word.
pub fn lower<'a>(data: &'a [u8], image: &Image, policy: Policy) -> Checked<Lowered<'a>> {
    let sections = proof::instruction_sections(image).map_err(error)?;
    if sections.is_empty() {
        // Umbrella and resource-only images: an empty __text, nothing to lower.
        let report = Json::object().with("roots", Json::object()).with("proven_instructions", 0)
            .with("jump_tables", 0).with("jump_table_entries", 0).with("kept", Json::object())
            .with("edits_by_evidence", Json::object()).with("anomalies", Json::object());
        return Ok(Lowered { edits: vec![], report, retained_poe2: vec![], proof: None });
    }
    let proof = proof::prove(data, image, &sections).map_err(error)?;
    let dice = data_in_code_words(image);
    let (mut edits, mut kept, mut unproven, mut retained_poe2) = (Vec::new(), BTreeMap::new(), Vec::new(), Vec::new());
    for (index, address) in proof.insns.iter() {
        let fileoff = proof.insns.offset(index);
        let (word, seen) = (proof.insns.word(index), proof.insns.seen(index));
        let in_code = proof.code[index].is_some() && !dice.contains(&fileoff);
        let in_table = proof.data_words.contains(&address);
        if in_code {
            if let Some(name) = crate::verdict::tchange_name(word) {
                retained_poe2.push(RetainedPoe2 { va: address, fileoff, word, mnemonic: name });
            }
        }
        let lowered = match pauth::lower_with(word, policy) {
            Ok(lowered) => lowered,
            Err(failure) => {
                let text = failure.text(word);
                if in_code {
                    return Err(error(format!("unlowerable PAC instruction in proven code at {address:#x}: {text}")));
                }
                if !in_table && !dice.contains(&fileoff) {
                    unproven.push(format!("unlowerable@{address:#x}: {text}"));
                }
                None
            }
        };
        let Some((name, ordinary)) = lowered else {
            // Only the hint-space forms decode to a PAC name and need no lowering.
            let pac_named = proof.code[index].is_some() && seen.pac_name().is_some();
            require(!pac_named || word & HINT_MASK == HINT, || format!(
                "unsupported PAC instruction {} in proven code at {address:#x}", seen.pac_name().unwrap_or("")))?;
            continue;
        };
        if in_code {
            require(seen.pac_name() == Some(name), || format!("PAC opcode/decoder disagreement at {address:#x}"))?;
            edits.push(Edit { va: address, fileoff, mnemonic: name, evidence: proof.code[index].unwrap(), original: word, ordinary });
        } else if in_table || dice.contains(&fileoff) {
            *kept.entry(format!("table:{name}")).or_insert(0usize) += 1;
        } else {
            unproven.push(format!("{name}@{address:#x}"));
        }
    }
    require(unproven.is_empty(), || format!("{} PAC-shaped words are not proven code: {}", unproven.len(),
                                            unproven.iter().take(8).cloned().collect::<Vec<_>>().join(", ")))?;
    let admission = admission(&edits, &proof, policy)?;
    if admission.get("admitted") != Some(&Json::Bool(true)) {
        let reasons: Vec<String> = match admission.get("blocked") {
            Some(Json::List(items)) => items.iter().take(8).map(|item| match (item.get("reason"), item.get("va")) {
                (Some(Json::Str(reason)), Some(Json::Str(va))) => format!("{reason} at {va}"),
                _ => String::new(),
            }).collect(),
            _ => vec![],
        };
        return Err(error(format!("PACGA ABI rejects {}", reasons.join("; "))));
    }
    let mut roots = Json::object()
        .with("unwind", proof.roots.unwind)
        .with("pointer_accepted", proof.roots.pointer_accepted)
        .with("start_accepted", proof.roots.start_accepted)
        .with("rejected", Json::List(proof.roots.rejected.iter().map(|&(address, grade)| {
            Json::object().with("address", hex(address)).with("grade", grade.name())
        }).collect()));
    for (grade, accepted) in &proof.roots.ordered_accepted {
        roots.set(&format!("{}_accepted", grade.name()), *accepted);
    }
    if let Some(gap) = proof.roots.gap_accepted {
        roots.set("gap_accepted", gap);
    }
    let report = Json::object()
        .with("roots", roots)
        .with("proven_instructions", proof.proven())
        .with("jump_tables", proof.tables.len())
        .with("jump_table_entries", proof.tables.iter().map(|table| table.entries).sum::<u64>())
        .with("kept", Json::from(kept))
        .with("edits_by_evidence", counts(edits.iter().map(|edit| edit.evidence.name())))
        .with("anomalies", counts(proof.anomalies.iter().map(|(kind, _)| kind.name())))
        .with("exclusive_edit_admission", admission);
    Ok(Lowered { edits, report, retained_poe2, proof: Some(proof) })
}

fn signature_range(image: &Image) -> Checked<CodeSigRange> {
    image.code_signature.map(|region| CodeSigRange { offset: region.offset, size: region.size })
        .ok_or_else(|| error("rewrite requires an existing supported CodeDirectory"))
}

pub fn signature_json(signature: &VerifiedSignature) -> Json {
    Json::object()
        .with("code_pages_verified", signature.code_pages_verified)
        .with("code_page_shift", signature.code_page_shift)
        .with("code_directory_version", hex(signature.code_directory_version))
        .with("effective_code_limit", signature.effective_code_limit)
        .with("cdhash", signature.cdhash.clone())
        .with("cms_or_apple_trust_verified", false)
}

/// The staged stage-1 image, its report and the proof that drove it.
pub struct Rewritten<'a> {
    pub output: Vec<u8>,
    pub report: Json,
    pub lowered: Lowered<'a>,
}

const FILETYPES: [(u32, &str); 4] = [(2, "execute"), (6, "dylib"), (7, "dylinker"), (8, "bundle")];

/// Stage-1 choices beyond the defaults, as `pipeline.rewrite_userland` takes them.
#[derive(Debug, Clone, Default)]
pub struct Options {
    pub policy: Option<Policy>,
    /// The linked kernel that the qarma5-svc-v1 ABI binds to.
    pub pacga_kernel: Option<Vec<u8>>,
    /// An explicit CodeDirectory platform byte.
    pub platform_identifier: Option<u8>,
    /// An explicit CS_RUNTIME choice for executables.
    pub hardened_runtime: Option<bool>,
}

impl Options {
    pub fn policy(&self) -> Policy {
        self.policy.unwrap_or(Policy::Reject)
    }
}

const CS_RUNTIME: u32 = 0x10000;

/// `pipeline.rewrite_userland` around `rewrite`.
pub fn rewrite_userland<'a>(data: &'a [u8], options: &Options) -> Checked<Rewritten<'a>> {
    let policy = options.policy();
    let image = image::parse(data).map_err(error)?;
    require(image.blockers.is_empty(), || format!("blocked input: {}", image.blockers.join("; ")))?;
    require(image.is_arm64e(), || "rewrite requires a thin arm64e userland image".into())?;
    let range = signature_range(&image)?;
    let original_signature = verify_code_pages(data, range).map_err(error)?;
    let runtime = match (policy, &options.pacga_kernel) {
        (Policy::Reject, None) => Json::Null,
        (Policy::Reject, Some(_)) => return Err(error("a PACGA kernel requires explicit PACGA ABI selection")),
        (Policy::Qarma5Svc, None) => return Err(error("PACGA ABI requires the matching runtime kernel")),
        (Policy::Qarma5Svc, Some(kernel)) => crate::pacga::runtime_kernel(kernel).map_err(error)?,
    };
    let directory = validated_code_directory(data, range, true).map_err(error)?;
    let lowered = lower(data, &image, policy)?;
    let mut seen = HashSet::new();
    for edit in &lowered.edits {
        require(edit.fileoff % 4 == 0 && seen.insert(edit.fileoff) && image.is_candidate(edit.fileoff, 4),
                || format!("CFG edit outside validated code candidates: {:#x}", edit.fileoff))?;
    }
    let mut output = data.to_vec();
    let mut owned: HashSet<usize> = HashSet::new();
    for edit in &lowered.edits {
        let at = edit.fileoff as usize;
        require(image.is_candidate(edit.fileoff, 4), || "instruction edit is outside strict code/data boundaries".into())?;
        require((at + 4) as u64 <= directory.code_limit, || "instruction edit inside the signature".into())?;
        require(output[at..at + 4] == edit.original.to_le_bytes(), || "stale instruction edit".into())?;
        output[at..at + 4].copy_from_slice(&edit.ordinary.to_le_bytes());
        owned.extend(at..at + 4);
    }
    output[8..12].copy_from_slice(&0u32.to_le_bytes());
    owned.extend(8..12);
    let mut flags = directory.flags;
    if let (Some(hardened), 2) = (options.hardened_runtime, image.file_type) {
        flags = if hardened { flags | CS_RUNTIME } else { flags & !CS_RUNTIME };
    }
    output[directory.at + CD_FLAGS..directory.at + CD_FLAGS + 4].copy_from_slice(&flags.to_be_bytes());
    owned.extend(directory.at + CD_FLAGS..directory.at + CD_FLAGS + 4);
    owned.insert(directory.at + CD_PLATFORM);
    if let Some(platform) = options.platform_identifier {
        output[directory.at + CD_PLATFORM] = platform;
    }
    let cdhash = |bytes: &[u8]| -> String {
        sha256(&bytes[directory.at..directory.at + directory.length])[..20].iter().map(|byte| format!("{byte:02x}")).collect()
    };
    let original_cdhash = cdhash(data);
    resign_code_pages(&mut output, &directory).map_err(error)?;
    let first = directory.at + directory.hash_offset;
    owned.extend(first..first + 32 * directory.code_slots);
    let new_cdhash = cdhash(&output);
    let independent = verify_code_pages(&output, range).map_err(error)?;
    require(independent.cdhash == new_cdhash, || "independent CodeDirectory hash differs".into())?;
    require(output.iter().zip(data).enumerate().all(|(at, (new, old))| new == old || owned.contains(&at)),
            || "rewrite changed bytes it does not own".into())?;
    require(output.len() == data.len(), || "equal-width rewrite changed the file size".into())?;
    let result = image::parse(&output).map_err(error)?;
    require(result.subtype_raw == 0 && result.blockers.is_empty(),
            || "rewritten image has unexpected architecture/geometry".into())?;
    let verified = verify_code_pages(&output, range).map_err(error)?;
    require(verified.cdhash == new_cdhash, || "independent CodeDirectory hash differs from signer".into())?;

    let filetype = FILETYPES.iter().find(|(kind, _)| *kind == image.file_type).map(|entry| entry.1)
        .ok_or_else(|| error(format!("unsupported file type {}", image.file_type)))?;
    let proof_report = lowered.report.clone();
    let retained_isa = retained_isa(&lowered.retained_poe2);
    let report = Json::object()
        .with("schema", "route-a-userland-rewrite-v1")
        .with("filetype", filetype)
        .with("identifier", directory.identifier.clone())
        .with("original_subtype", hex(image.subtype_raw))
        .with("subtype", "0x0")
        .with("code_directory_flags", hex(flags))
        .with("platform_identifier", output[directory.at + CD_PLATFORM])
        .with("signing_policy_overrides", Json::object().with("platform_identifier", options.platform_identifier)
            .with("hardened_runtime", options.hardened_runtime))
        .with("instruction_counts", counts(lowered.edits.iter().map(|edit| edit.mnemonic)))
        .with("instruction_edits", lowered.edits.len())
        .with("code_proof", proof_report)
        .with("data_in_code_ranges", image.data_in_code.len())
        .with("code_slots", directory.code_slots)
        .with("original_cdhash", original_cdhash)
        .with("cdhash", new_cdhash)
        .with("chained_fixups_unchanged", true)
        .with("hardware_tested", false)
        .with("os_boot_verified", false)
        .with("original_signature", signature_json(&original_signature))
        .with("independent_signature", signature_json(&verified))
        .with("retained_isa_requirements", retained_isa)
        .with("target_isa_audited", false)
        .with("pacga_policy", policy.name())
        .with("pacga_runtime", runtime)
        .with("input_sha256", sha256_hex(data))
        .with("output_sha256", sha256_hex(&output))
        .with("input_bytes", data.len())
        .with("output_bytes", output.len())
        .with("plain_pointer_abi", true)
        .with("authentication_preserved", false)
        .with("artifact_kind", "staged_userland_binary")
        .with("runtime_requirements", Json::List([
            "all interacting loaders and code use ordinary pointers",
            "dyld authenticated fixups resolve to ordinary pointers",
            "kernel dyld/shared-region pagers implement ordinary authenticated rebases",
            "4K/16K slide-page handling matches the target XNU build",
            "new cdhash is included in the matching owner trust bundle",
            "non-PAuth instructions and runtime feature dispatch are verified for A77",
        ].into_iter().map(Json::from).collect()));
    Ok(Rewritten { output, report, lowered })
}

fn retained_isa(retained: &[RetainedPoe2]) -> Json {
    if retained.is_empty() {
        return Json::List(vec![]);
    }
    Json::List(vec![Json::object()
        .with("feature", "FEAT_S1POE2")
        .with("instruction_count", retained.len())
        .with("mnemonic_counts", counts(retained.iter().map(|item| item.mnemonic)))
        .with("instructions", Json::List(retained.iter().map(|item| Json::object()
            .with("va", hex(item.va)).with("fileoff", item.fileoff)
            .with("word", hex(item.word)).with("mnemonic", item.mnemonic)).collect()))
        .with("instructions_unchanged", true)
        .with("native_on_a77", false)
        .with("runtime_dispatch_verified", false)])
}
