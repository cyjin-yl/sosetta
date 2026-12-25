// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Plain-pointer PAuth lowering used by stage 1.
//!
//! Ports `scripts/arm64_lowering/instructions.py` (`describe`, `lower` and
//! `monitor_effect` with `plain_pointers=True, pacga_policy="reject"`,
//! `PAUTH_LR_AUTH_FORMS`), `pacga.is_pacga`, and
//! `scripts/route_a_zeta/zeta_userland_pauth.py` (`lower`, `candidate_indices`).
//!
//! This is a plain-pointer compatibility ABI, not pointer authentication: it is
//! valid only when loaders, fixups, the kernel and all code produce raw pointers.
//! A `None` from [`describe`] means "not recognized here", not "native".

use crate::encode::{NOP, RET};

// (encoding, Python mnemonic, `mnemonic.lower()` as zeta returns it)
type Form = (u32, &'static str, &'static str);

const PAUTH_LR_FORMS: [Form; 2] =
    [(0xDAC1_BBFE, "AUTIA171615", "autia171615"), (0xDAC1_BFFE, "AUTIB171615", "autib171615")];

/// `instructions.PAUTH_LR_AUTH_FORMS`: FEAT_PAuth_LR AUTIA171615/AUTIB171615,
/// whose encodings fix every operand (X17 authenticated with X16 and X15).
pub const PAUTH_LR_AUTH_FORMS: [(u32, &str); 2] = [
    (PAUTH_LR_FORMS[0].0, PAUTH_LR_FORMS[0].1),
    (PAUTH_LR_FORMS[1].0, PAUTH_LR_FORMS[1].1),
];
const REGISTER_FORMS: [Form; 8] = [
    (0xDAC1_0000, "PACIA", "pacia"), (0xDAC1_0400, "PACIB", "pacib"),
    (0xDAC1_0800, "PACDA", "pacda"), (0xDAC1_0C00, "PACDB", "pacdb"),
    (0xDAC1_1000, "AUTIA", "autia"), (0xDAC1_1400, "AUTIB", "autib"),
    (0xDAC1_1800, "AUTDA", "autda"), (0xDAC1_1C00, "AUTDB", "autdb"),
];
const ZERO_FORMS: [Form; 10] = [
    (0xDAC1_23E0, "PACIZA", "paciza"), (0xDAC1_27E0, "PACIZB", "pacizb"),
    (0xDAC1_2BE0, "PACDZA", "pacdza"), (0xDAC1_2FE0, "PACDZB", "pacdzb"),
    (0xDAC1_33E0, "AUTIZA", "autiza"), (0xDAC1_37E0, "AUTIZB", "autizb"),
    (0xDAC1_3BE0, "AUTDZA", "autdza"), (0xDAC1_3FE0, "AUTDZB", "autdzb"),
    (0xDAC1_43E0, "XPACI", "xpaci"), (0xDAC1_47E0, "XPACD", "xpacd"),
];
const HINT_FORMS: [Form; 13] = [
    (0xD503_211F, "PACIA1716", "pacia1716"), (0xD503_215F, "PACIB1716", "pacib1716"),
    (0xD503_219F, "AUTIA1716", "autia1716"), (0xD503_21DF, "AUTIB1716", "autib1716"),
    (0xD503_231F, "PACIAZ", "paciaz"), (0xD503_235F, "PACIBZ", "pacibz"),
    (0xD503_239F, "AUTIAZ", "autiaz"), (0xD503_23DF, "AUTIBZ", "autibz"),
    (0xD503_233F, "PACIASP", "paciasp"), (0xD503_237F, "PACIBSP", "pacibsp"),
    (0xD503_23BF, "AUTIASP", "autiasp"), (0xD503_23FF, "AUTIBSP", "autibsp"),
    (0xD503_20FF, "XPACLRI", "xpaclri"),
];
const BRANCH_REGISTER_FORMS: [Form; 4] = [
    (0xD71F_0800, "BRAA", "braa"), (0xD71F_0C00, "BRAB", "brab"),
    (0xD73F_0800, "BLRAA", "blraa"), (0xD73F_0C00, "BLRAB", "blrab"),
];
const BRANCH_ZERO_FORMS: [Form; 4] = [
    (0xD61F_081F, "BRAAZ", "braaz"), (0xD61F_0C1F, "BRABZ", "brabz"),
    (0xD63F_081F, "BLRAAZ", "blraaz"), (0xD63F_0C1F, "BLRABZ", "blrabz"),
];
const RETURNS: [Form; 2] = [(0xD65F_0BFF, "RETAA", "retaa"), (0xD65F_0FFF, "RETAB", "retab")];
const EXCEPTION_RETURNS: [Form; 2] =
    [(0xD69F_0BFF, "ERETAA", "eretaa"), (0xD69F_0FFF, "ERETAB", "eretab")];

fn find(table: &[Form], key: u32) -> Option<(&'static str, &'static str)> {
    table.iter().find(|f| f.0 == key).map(|f| (f.1, f.2))
}

/// The `operands` dict of a Python record: `Some` exactly for the keys Python
/// sets, with the same meaning (register numbers; `*_is_sp`/`*_is_zero` mark
/// register 31; `offset` is the signed byte offset of LDRAA/LDRAB).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Operands {
    pub base: Option<u8>,
    pub base_is_sp: Option<bool>,
    pub destination: Option<u8>,
    pub destination_is_zero: Option<bool>,
    pub modifier: Option<u8>,
    pub modifier_is_sp: Option<bool>,
    pub offset: Option<i32>,
    pub second_modifier: Option<u8>,
    pub second_modifier_is_sp: Option<bool>,
    pub source: Option<u8>,
    pub source_is_zero: Option<bool>,
    pub target: Option<u8>,
    pub writeback: Option<bool>,
    pub zero_modifier: Option<bool>,
}

const NO_OPERANDS: Operands = Operands {
    base: None, base_is_sp: None, destination: None, destination_is_zero: None,
    modifier: None, modifier_is_sp: None, offset: None, second_modifier: None,
    second_modifier_is_sp: None, source: None, source_is_zero: None, target: None,
    writeback: None, zero_modifier: None,
};

/// `instructions._record`. `supported`, `requires_plain_pointers` and
/// `authentication_preserved` are derived or constant, so they are not stored.
/// The private lower-case mnemonic is what zeta's `lower` returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Described {
    pub word: u32,
    /// Upper case, as Python.
    pub mnemonic: &'static str,
    pub family: &'static str,
    pub action: &'static str,
    pub replacement: Option<u32>,
    pub reason: Option<&'static str>,
    pub operands: Operands,
    lower_mnemonic: &'static str,
}

impl Described {
    pub const REQUIRES_PLAIN_POINTERS: bool = true;
    pub const AUTHENTICATION_PRESERVED: bool = false;

    /// An equal-width replacement exists under the plain-pointer ABI; this
    /// does not mean PAC checks are preserved.
    pub fn supported(&self) -> bool {
        self.replacement.is_some()
    }
}

/// `instructions.LoweringError`'s `mnemonic` and `reason` (its `word` is the
/// caller's input word).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unlowerable {
    pub mnemonic: &'static str,
    pub reason: &'static str,
}

/// `pacga.is_pacga`.
#[inline]
pub fn is_pacga(word: u32) -> bool {
    word & 0xFFE0_FC00 == 0x9AC0_3000
}

/// Ports `instructions.describe`. The branch order is Python's.
pub fn describe(word: u32) -> Option<Described> {
    let rec = |names: (&'static str, &'static str), family, replacement, action, operands, reason| {
        Some(Described {
            word,
            mnemonic: names.0,
            family,
            action,
            replacement,
            reason,
            operands,
            lower_mnemonic: names.1,
        })
    };

    if let Some(names) = find(&PAUTH_LR_FORMS, word) {
        let operands = Operands {
            destination: Some(17),
            modifier: Some(16),
            modifier_is_sp: Some(false),
            second_modifier: Some(15),
            second_modifier_is_sp: Some(false),
            ..NO_OPERANDS
        };
        return rec(names, "auth", Some(NOP), "nop", operands, None);
    }

    if let Some(names) = find(&HINT_FORMS, word) {
        // These exact hints already execute as NOP on the non-PAuth target.
        return rec(names, "hint", Some(word), "preserve_hint", NO_OPERANDS, None);
    }

    if let Some(names) = find(&REGISTER_FORMS, word & 0xFFFF_FC00) {
        let family = if names.0.starts_with("AUT") { "auth" } else { "sign" };
        let modifier = ((word >> 5) & 31) as u8;
        let operands = Operands {
            destination: Some((word & 31) as u8),
            modifier: Some(modifier),
            modifier_is_sp: Some(modifier == 31),
            ..NO_OPERANDS
        };
        return rec(names, family, Some(NOP), "nop", operands, None);
    }

    if let Some(names) = find(&ZERO_FORMS, word & 0xFFFF_FFE0) {
        let family = if names.0.starts_with("XPAC") {
            "strip"
        } else if names.0.starts_with("AUT") {
            "auth"
        } else {
            "sign"
        };
        let operands = Operands { destination: Some((word & 31) as u8), ..NO_OPERANDS };
        return rec(names, family, Some(NOP), "nop", operands, None);
    }

    // Zero-modifier forms require all low five bits set, so neighbouring
    // unallocated words never become executable branches.
    let (names, modifier, zero_modifier) = match find(&BRANCH_REGISTER_FORMS, word & 0xFFFF_FC00) {
        Some(names) => (Some(names), (word & 31) as u8, false),
        None => (find(&BRANCH_ZERO_FORMS, word & 0xFFFF_FC1F), 0, true),
    };
    if let Some(names) = names {
        let is_call = names.0.starts_with("BLR");
        let replacement = (if is_call { 0xD63F_0000 } else { 0xD61F_0000 }) | (word & 0x3E0);
        let operands = Operands {
            target: Some(((word >> 5) & 31) as u8),
            modifier: Some(modifier),
            modifier_is_sp: Some(!zero_modifier && modifier == 31),
            zero_modifier: Some(zero_modifier),
            ..NO_OPERANDS
        };
        let family = if is_call { "call" } else { "branch" };
        return rec(names, family, Some(replacement), "plain_branch", operands, None);
    }

    if let Some(names) = find(&RETURNS, word) {
        let operands = Operands { target: Some(30), modifier_is_sp: Some(true), ..NO_OPERANDS };
        return rec(names, "return", Some(RET), "plain_return", operands, None);
    }
    if let Some(names) = find(&EXCEPTION_RETURNS, word) {
        let reason = Some("privileged_exception_return_not_supported");
        return rec(names, "exception_return", None, "reject", NO_OPERANDS, reason);
    }

    if word & 0xFF20_0400 == 0xF820_0400 {
        let names = if word & (1 << 23) != 0 { ("LDRAB", "ldrab") } else { ("LDRAA", "ldraa") };
        let writeback = word & (1 << 11) != 0;
        let base = (word >> 5) & 31;
        let destination = word & 31;
        let mut immediate = (((word >> 12) & 0x1FF) | (((word >> 22) & 1) << 9)) as i32;
        if immediate & 0x200 != 0 {
            immediate -= 0x400;
        }
        let offset = immediate * 8;
        let operands = Operands {
            base: Some(base as u8),
            base_is_sp: Some(base == 31),
            destination: Some(destination as u8),
            destination_is_zero: Some(destination == 31),
            offset: Some(offset),
            writeback: Some(writeback),
            ..NO_OPERANDS
        };
        // The original authenticates the base, adds the offset, then loads:
        // an ordinary load is equivalent only when that base is already raw.
        if writeback && base == destination && base != 31 {
            let reason = Some("constrained_unpredictable_writeback_overlap");
            return rec(names, "load", None, "reject", operands, reason);
        }
        let registers = (base << 5) | destination;
        let (replacement, action) = if writeback {
            if !(-256..=255).contains(&offset) {
                let reason = Some("writeback_offset_needs_expansion");
                return rec(names, "load", None, "reject", operands, reason);
            }
            (0xF840_0C00 | (((offset as u32) & 0x1FF) << 12) | registers, "ldr_pre_index")
        } else if offset >= 0 {
            (0xF940_0000 | (((offset / 8) as u32) << 10) | registers, "ldr_unsigned_offset")
        } else if offset >= -256 {
            (0xF840_0000 | (((offset as u32) & 0x1FF) << 12) | registers, "ldur_signed_offset")
        } else {
            let reason = Some("negative_offset_needs_expansion");
            return rec(names, "load", None, "reject", operands, reason);
        };
        return rec(names, "load", Some(replacement), action, operands, None);
    }

    if is_pacga(word) {
        // A generic data signature is neither a pointer nor an identity; Rm==31 is SP.
        let source = ((word >> 5) & 31) as u8;
        let modifier = ((word >> 16) & 31) as u8;
        let operands = Operands {
            destination: Some((word & 31) as u8),
            source: Some(source),
            source_is_zero: Some(source == 31),
            modifier: Some(modifier),
            modifier_is_sp: Some(modifier == 31),
            ..NO_OPERANDS
        };
        let reason = Some("generic_signature_requires_a_separate_abi");
        return rec(("PACGA", "pacga"), "generic_signature", None, "reject", operands, reason);
    }

    None
}

fn reject(info: &Described) -> Unlowerable {
    // Every record without a replacement carries a reason.
    Unlowerable { mnemonic: info.mnemonic, reason: info.reason.unwrap_or_default() }
}

/// Ports `instructions.lower(word, plain_pointers=True, pacga_policy="reject")`:
/// `(upper-case mnemonic, replacement)`, hints included with their own word.
pub fn lower_plain(word: u32) -> Result<Option<(&'static str, u32)>, Unlowerable> {
    Ok(lower_described(word)?.map(|(info, replacement)| (info.mnemonic, replacement)))
}

fn lower_described(word: u32) -> Result<Option<(Described, u32)>, Unlowerable> {
    let Some(info) = describe(word) else { return Ok(None) };
    match info.replacement {
        Some(replacement) => Ok(Some((info, replacement))),
        None => Err(reject(&info)),
    }
}

/// Ports `zeta_userland_pauth.lower(word, pacga_policy="reject")`:
/// `(lower-case mnemonic, replacement)`, or `None` when the word is not PAuth
/// or lowers to itself (the preserved hints).
pub fn lower(word: u32) -> Result<Option<(&'static str, u32)>, Unlowerable> {
    Ok(match lower_described(word)? {
        Some((_, replacement)) if replacement == word => None,
        Some((info, replacement)) => Some((info.lower_mnemonic, replacement)),
        None => None,
    })
}

#[cfg(feature = "std")]
/// [`lower`] under a PACGA policy: `qarma5-svc-v1` lowers PACGA to its SVC and
/// refuses a source SVC in the ABI's namespace (`zeta_userland_pauth.lower`).
pub fn lower_with(word: u32, policy: crate::pacga::Policy) -> Result<Option<(&'static str, u32)>, Unlowerable> {
    use crate::pacga::{encode, is_svc, Policy};
    if policy == Policy::Qarma5Svc {
        if is_svc(word) {
            return Err(Unlowerable { mnemonic: "", reason: "source instruction collides with the PACGA SVC ABI namespace" });
        }
        if is_pacga(word) {
            return Ok(Some(("pacga", encode(word))));
        }
    }
    lower(word)
}

#[cfg(feature = "std")]
/// [`monitor_effect`] under a PACGA policy: the SVC that replaces PACGA introduces
/// an exception return, which the reservation analysis must then admit.
pub fn monitor_effect_with(word: u32, replacement: u32, policy: crate::pacga::Policy) -> Result<&'static str, Unlowerable> {
    use crate::pacga::{encode, Policy};
    if policy == Policy::Qarma5Svc && word != replacement && is_pacga(word) {
        return if replacement == encode(word) {
            Ok("introduced_exception_return")
        } else {
            Err(Unlowerable { mnemonic: "PACGA", reason: "replacement_encoding_differs" })
        };
    }
    monitor_effect(word, replacement)
}

#[cfg(feature = "std")]
impl Unlowerable {
    /// The reference's exception text for this failure on `word`.
    pub fn text(&self, word: u32) -> String {
        if self.mnemonic.is_empty() {
            self.reason.to_owned()
        } else {
            format!("{} (0x{word:08x}): {}", self.mnemonic, self.reason)
        }
    }
}

const fn edit_error(reason: &'static str) -> Unlowerable {
    Unlowerable { mnemonic: "edit", reason }
}

/// Ports `instructions.monitor_effect(word, replacement, plain_pointers=True,
/// pacga_policy="reject")`: the exclusive-monitor/event effect certificate of
/// one exact edit. Loads are decoded independently from the replacement.
pub fn monitor_effect(word: u32, replacement: u32) -> Result<&'static str, Unlowerable> {
    if word == replacement {
        return Ok("unchanged");
    }
    let Some(info) = describe(word) else { return Err(edit_error("unmodeled_instruction_effect")) };
    let fail = |reason| Err(Unlowerable { mnemonic: info.mnemonic, reason });
    match lower_described(word)? {
        Some((_, expected)) if expected == replacement => {}
        _ => return fail("replacement_encoding_differs"),
    }
    let (family, action) = (info.family, info.action);
    if family == "generic_signature" {
        // Only the QARMA5 SVC ABI introduces an exception return; "reject" never does.
        return fail("unmodeled_signature_effect");
    }
    if matches!(family, "auth" | "sign" | "strip") && action == "nop" && replacement == NOP {
        return Ok("same_no_memory_or_monitor_operation");
    }
    if matches!(family, "branch" | "call") && action == "plain_branch" {
        // Same target register, link-register update and branch type.
        let opcode = if family == "call" { 0xD63F_0000 } else { 0xD61F_0000 };
        return match info.operands.target {
            Some(target) if replacement == opcode | ((target as u32) << 5) => {
                Ok("same_branch_and_monitor_effect")
            }
            _ => fail("branch_effect_differs"),
        };
    }
    if family == "return" && action == "plain_return" && replacement == RET {
        return Ok("same_branch_and_monitor_effect");
    }
    if family == "load" {
        let (offset, writeback) = if replacement & 0xFFC0_0000 == 0xF940_0000 {
            ((((replacement >> 10) & 0xFFF) * 8) as i32, false)
        } else if matches!(replacement & 0xFFE0_0C00, 0xF840_0000 | 0xF840_0C00) {
            let mut offset = ((replacement >> 12) & 0x1FF) as i32;
            if offset & 0x100 != 0 {
                offset -= 0x200;
            }
            (offset, replacement & 0xC00 == 0xC00)
        } else {
            return fail("unmodeled_load_effect");
        };
        let base = ((replacement >> 5) & 31) as u8;
        let destination = (replacement & 31) as u8;
        let source = &info.operands;
        let source_writeback = source.writeback.unwrap_or(false);
        let original = (
            source.base,
            source.destination,
            source.offset,
            source.writeback,
            source_writeback || source.base != Some(31),
        );
        let ordinary = (Some(base), Some(destination), Some(offset), Some(writeback), writeback || base != 31);
        if original != ordinary {
            return fail("load_access_effect_differs");
        }
        return Ok("same_64bit_load_and_monitor_effect");
    }
    fail("unmodeled_instruction_effect")
}

// zeta_userland_pauth.PAC_MASKS (pacga_policy="reject" adds no SVC mask).
const PAC_MASKS: [(u32, u32); 9] = [
    (0xFFFF_0000, 0xDAC1_0000), (0xFFE0_FC00, 0x9AC0_3000), (0xFFFF_F81F, 0xD61F_081F),
    (0xFFFF_F81F, 0xD63F_081F), (0xFFFF_F800, 0xD71F_0800), (0xFFFF_F800, 0xD73F_0800),
    (0xFFFF_FBFF, 0xD65F_0BFF), (0xFFFF_FBFF, 0xD69F_0BFF), (0xFF20_0400, 0xF820_0400),
];

/// The per-word predicate of `zeta_userland_pauth.candidate_indices(words,
/// pacga_policy="reject")`: the non-hint PAuth class census, rejected
/// encodings included. It is broader than [`describe`] in the 0xDAC1 block.
#[inline]
pub fn is_candidate(word: u32) -> bool {
    for (mask, value) in PAC_MASKS {
        if word & mask == value && (value != 0xDAC1_0000 || (word >> 10) & 0x3F <= 0x11) {
            return true;
        }
    }
    PAUTH_LR_AUTH_FORMS.iter().any(|&(w, _)| w == word)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::sha256::{hex_encode_32, Sha256};
    use std::string::String;
    use std::vec::Vec;

    fn hex_digest(h: Sha256) -> String {
        String::from_utf8(hex_encode_32(&h.finalize()).to_vec()).unwrap()
    }

    fn flag(b: bool) -> &'static str {
        if b { "true" } else { "false" }
    }

    fn render_operands(o: &Operands) -> String {
        let u = |v: Option<u8>| v.map(|v| v.to_string());
        let b = |v: Option<bool>| v.map(|v| flag(v).to_string());
        // Python's sorted(operands) key order.
        let fields = [
            ("base", u(o.base)), ("base_is_sp", b(o.base_is_sp)),
            ("destination", u(o.destination)), ("destination_is_zero", b(o.destination_is_zero)),
            ("modifier", u(o.modifier)), ("modifier_is_sp", b(o.modifier_is_sp)),
            ("offset", o.offset.map(|v| v.to_string())),
            ("second_modifier", u(o.second_modifier)),
            ("second_modifier_is_sp", b(o.second_modifier_is_sp)),
            ("source", u(o.source)), ("source_is_zero", b(o.source_is_zero)),
            ("target", u(o.target)), ("writeback", b(o.writeback)),
            ("zero_modifier", b(o.zero_modifier)),
        ];
        let parts: Vec<String> =
            fields.iter().filter_map(|(k, v)| v.as_ref().map(|v| format!("{k}={v}"))).collect();
        if parts.is_empty() { "{}".into() } else { parts.join(",") }
    }

    fn render_lowered(r: Result<Option<(&str, u32)>, Unlowerable>) -> String {
        match r {
            Ok(None) => "-".into(),
            Ok(Some((m, rep))) => format!("{m}:{rep:08x}"),
            Err(e) => format!("E:{}:{}", e.mnemonic, e.reason),
        }
    }

    fn render_monitor(word: u32, replacement: u32) -> String {
        match monitor_effect(word, replacement) {
            Ok(effect) => effect.into(),
            Err(e) => format!("E:{}:{}", e.mnemonic, e.reason),
        }
    }

    /// One line per word, byte-identical to `render()` in the Python reference
    /// script described in `pauth_matches_python_exhaustively`.
    fn render(word: u32) -> String {
        let d = match describe(word) {
            None => "-".into(),
            Some(d) => format!(
                "{} {} {} {} {} {} {} {} {:08x} {}",
                d.mnemonic,
                d.family,
                d.action,
                d.replacement.map_or("-".into(), |r| format!("{r:08x}")),
                d.reason.unwrap_or("-"),
                d.supported() as u8,
                Described::REQUIRES_PLAIN_POINTERS as u8,
                Described::AUTHENTICATION_PRESERVED as u8,
                d.word,
                render_operands(&d.operands),
            ),
        };
        let plain = lower_plain(word);
        let rep = plain.ok().flatten().map(|(_, r)| r);
        let m1 = rep.map_or("-".into(), |r| render_monitor(word, r));
        let m2 = render_monitor(word, NOP);
        let m3 = render_monitor(word, rep.unwrap_or(word) ^ (1 << (word & 31)));
        format!(
            "{word:08x} {d} | {} | {} | {m1} | {m2} | {m3}\n",
            render_lowered(plain),
            render_lowered(lower(word)),
        )
    }

    /// Pins the Rust port to the Python over every word that can be PAuth.
    ///
    /// Candidates: the ascending words where `is_candidate` holds, hashed as
    /// little-endian u32. Python: `candidate_indices(words, pacga_policy="reject")`
    /// over np.arange(0, 2**32) in 2^24-word chunks, written with
    /// `.astype("<u4").tofile()` and hashed with sha256sum. A word can match
    /// `mask/value` only if its top halfword h has h & (mask >> 16) == value >> 16,
    /// so scanning those 64 Ki-word blocks covers all 2^32 words (a full 2^32
    /// Rust scan gave the same file).
    ///
    /// Union: candidates plus the 13 `_HINT_FORMS` words, ascending; `describe`
    /// is None elsewhere (each of its branches tests a sub-space of a PAC_MASKS
    /// entry or an exact hint). Each word renders as
    /// "{word:08x} {D} | {L} | {Z} | {M1} | {M2} | {M3}\n" where D is "-" or
    /// "MNEMONIC family action {replacement:08x|-} {reason|-} {supported:0|1}
    /// {requires_plain_pointers:0|1} {authentication_preserved:0|1}
    /// {record word:08x} {k=v,... in sorted(key) order, bools true/false, or {}}",
    /// L is instructions.lower(word, plain_pointers=True, pacga_policy="reject")
    /// and Z is zeta_userland_pauth.lower(word, pacga_policy="reject"), each "-",
    /// "mnemonic:{replacement:08x}" or "E:{LoweringError.mnemonic}:{reason}";
    /// M1/M2/M3 are monitor_effect(word, r, plain_pointers=True) for r = L's
    /// replacement ("-" without one), NOP, and (L's replacement or word) ^
    /// (1 << (word & 31)), each the effect or "E:mnemonic:reason". The Python
    /// digests hash those lines from python3.13 at commit d707251, for every
    /// union word and for union[::61]. The full rendering is 1.4 GB, so debug
    /// tests keep a named fast subset and an explicit full CI gate, independent of profile.
    fn compare_pauth_with_python(stride: usize, expected: &str) {
        let blocks = (0..=0xFFFFu32).filter(|&h| {
            PAC_MASKS.iter().any(|&(mask, value)| h & (mask >> 16) == value >> 16)
                || PAUTH_LR_AUTH_FORMS.iter().any(|&(w, _)| w >> 16 == h)
        });
        let mut cands = Sha256::new();
        let mut union: Vec<u32> = Vec::with_capacity(4_250_000);
        for h in blocks {
            for word in (h << 16)..=(h << 16 | 0xFFFF) {
                if is_candidate(word) {
                    cands.update(&word.to_le_bytes());
                    union.push(word);
                }
            }
        }
        assert_eq!(union.len(), 4_249_734);
        assert_eq!(hex_digest(cands), "490d68df01a8420ef9bf4629481c5b718fc7108b9361b946a255e1da4b05d507");

        union.extend(HINT_FORMS.iter().map(|f| f.0));
        union.sort_unstable();
        union.dedup();
        assert_eq!(union.len(), 4_249_747);
        let mut rendered = Sha256::new();
        for &word in union.iter().step_by(stride) {
            rendered.update(render(word).as_bytes());
        }
        assert_eq!(hex_digest(rendered), expected);
    }
    #[test]
    fn pauth_candidates_and_sample_match_python() {
        compare_pauth_with_python(61, "58cf9d7910b137dc6e74db131871558875db91cf8bba499778ac548d3766bfa9");
    }

    #[test]
    #[ignore = "full 4,249,747-word semantics; required separately in CI"]
    fn pauth_lowering_matches_python_full() {
        compare_pauth_with_python(1, "12a654a8a089c68ad2fbaa5f9c9b50294ed047f817b3222146614520cb236b42");
    }
}
