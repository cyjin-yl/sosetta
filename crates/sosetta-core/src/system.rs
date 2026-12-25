// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Exact classification of the A64 system-instruction class at EL0
//! (port of the retired Python `scripts/sosetta/system.py`).
//!
//! LLVM prints every word of this class as a generic MSR, MRS or SYS whatever
//! features are enabled, so a decode says nothing about the target. This is an
//! allow-list: a word is native only when its whole encoding is named here as
//! available at EL0 on an Armv8.2-A core; everything else is reported.
//!
//! Encoding: bits 31:22 = 1101010100, L = 21, op0 = 20:19, op1 = 18:16,
//! CRn = 15:12, CRm = 11:8, op2 = 7:5, Rt = 4:0 (Arm DDI 0487, C4.1).

const MASK: u32 = 0xFFC0_0000;
const VALUE: u32 = 0xD500_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Native,
    Foreign,
    Privileged,
}

impl Status {
    /// The status strings of Python's `Verdict.status`.
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Native => "native",
            Status::Foreign => "foreign",
            Status::Privileged => "privileged",
        }
    }
}

/// Python's `Verdict`: `feature` names what is missing when foreign,
/// `requires` a kernel control or ABI condition when native.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    pub status: Status,
    pub name: String,
    pub feature: Option<&'static str>,
    pub requires: Option<&'static str>,
}

impl Verdict {
    fn native(name: impl Into<String>, requires: Option<&'static str>) -> Self {
        Self { status: Status::Native, name: name.into(), feature: None, requires }
    }
    fn foreign(name: impl Into<String>, feature: &'static str) -> Self {
        Self { status: Status::Foreign, name: name.into(), feature: Some(feature), requires: None }
    }
    fn privileged(name: impl Into<String>) -> Self {
        Self { status: Status::Privileged, name: name.into(), feature: None, requires: None }
    }
}

/// Port of `system.in_class`.
pub fn in_class(word: u32) -> bool {
    word & MASK == VALUE
}

/// `system._HINTS`.
fn hint_name(number: u32) -> Option<&'static str> {
    Some(match number {
        0 => "nop",
        1 => "yield",
        2 => "wfe",
        3 => "wfi",
        4 => "sev",
        5 => "sevl",
        6 => "dgh",
        7 => "xpaclri",
        8 => "pacia1716",
        10 => "pacib1716",
        12 => "autia1716",
        14 => "autib1716",
        16 => "esb",
        17 => "psb csync",
        18 => "tsb csync",
        19 => "gcsb dsync",
        20 => "csdb",
        22 => "clrbhb",
        24 => "paciaz",
        25 => "paciasp",
        26 => "pacibz",
        27 => "pacibsp",
        28 => "autiaz",
        29 => "autiasp",
        30 => "autibz",
        31 => "autibsp",
        32 => "bti",
        34 => "bti c",
        36 => "bti j",
        38 => "bti jc",
        39 => "pacm",
        40 => "chkfeat x16",
        _ => return None,
    })
}

/// `system._PAUTH_HINTS`: these sign, authenticate or strip on a PAuth CPU, so
/// as NOPs they are only correct under the plain-pointer ABI Route A requires.
fn is_pauth_hint(number: u32) -> bool {
    matches!(number, 7 | 8 | 10 | 12 | 14 | 24..=31 | 39)
}

/// `system._PSTATE_FOREIGN`, keyed by (op1, op2).
fn pstate_foreign(op1: u32, op2: u32) -> Option<(&'static str, &'static str)> {
    Some(match (op1, op2) {
        (3, 1) => ("ssbs", "FEAT_SSBS"),
        (3, 2) => ("dit", "FEAT_DIT"),
        (3, 3) => ("svcr", "FEAT_SME"),
        (3, 4) => ("tco", "FEAT_MTE"),
        _ => return None,
    })
}

/// `system._PSTATE_PRIVILEGED`, keyed by (op1, op2).
fn pstate_privileged(op1: u32, op2: u32) -> Option<&'static str> {
    Some(match (op1, op2) {
        (0, 3) => "uao",
        (0, 4) => "pan",
        (0, 5) => "spsel",
        (1, 0) => "allint",
        (3, 6) => "daifset",
        (3, 7) => "daifclr",
        _ => return None,
    })
}

/// `system._FLAG_FORMS`, keyed by op2.
fn flag_form(op2: u32) -> Option<(&'static str, &'static str)> {
    Some(match op2 {
        0 => ("cfinv", "FEAT_FlagM"),
        1 => ("xaflag", "FEAT_FlagM2"),
        2 => ("axflag", "FEAT_FlagM2"),
        _ => return None,
    })
}

type Key = (u32, u32, u32, u32);

/// `system._SYS_NATIVE`: SYS operations an EL0 program may execute, keyed by
/// (op1, CRn, CRm, op2), with the kernel control they need.
fn sys_native(key: Key) -> Option<(&'static str, &'static str)> {
    Some(match key {
        (3, 7, 4, 1) => ("dc zva", "SCTLR_EL1.DZE"),
        (3, 7, 5, 1) => ("ic ivau", "SCTLR_EL1.UCI"),
        (3, 7, 10, 1) => ("dc cvac", "SCTLR_EL1.UCI"),
        (3, 7, 11, 1) => ("dc cvau", "SCTLR_EL1.UCI"),
        (3, 7, 12, 1) => ("dc cvap", "SCTLR_EL1.UCI"),
        (3, 7, 14, 1) => ("dc civac", "SCTLR_EL1.UCI"),
        _ => return None,
    })
}

/// `system._SYS_FOREIGN`, keyed by (op1, CRn, CRm, op2).
fn sys_foreign(key: Key) -> Option<(&'static str, &'static str)> {
    Some(match key {
        (3, 7, 13, 1) => ("dc cvadp", "FEAT_DPB2"),
        (3, 7, 3, 4) => ("cfp rctx", "FEAT_SPECRES"),
        (3, 7, 3, 5) => ("dvp rctx", "FEAT_SPECRES"),
        (3, 7, 3, 6) => ("cosp rctx", "FEAT_SPECRES2"),
        (3, 7, 3, 7) => ("cpp rctx", "FEAT_SPECRES"),
        (3, 7, 4, 3) => ("dc gva", "FEAT_MTE"),
        (3, 7, 4, 4) => ("dc gzva", "FEAT_MTE"),
        (3, 7, 10, 3) => ("dc cgvac", "FEAT_MTE"),
        (3, 7, 10, 5) => ("dc cgdvac", "FEAT_MTE"),
        (3, 7, 12, 3) => ("dc cgvap", "FEAT_MTE"),
        (3, 7, 12, 5) => ("dc cgdvap", "FEAT_MTE"),
        (3, 7, 13, 3) => ("dc cgvadp", "FEAT_MTE"),
        (3, 7, 13, 5) => ("dc cgdvadp", "FEAT_MTE"),
        (3, 7, 14, 3) => ("dc cigvac", "FEAT_MTE"),
        (3, 7, 14, 5) => ("dc cigdvac", "FEAT_MTE"),
        (3, 7, 7, 0) => ("gcspushm", "FEAT_GCS"),
        (3, 7, 7, 1) => ("gcspopm", "FEAT_GCS"),
        (3, 7, 7, 2) => ("gcsss1", "FEAT_GCS"),
        (3, 7, 7, 3) => ("gcsss2", "FEAT_GCS"),
        _ => return None,
    })
}

/// `system._REG_NATIVE`: op0 == 3 registers reachable from EL0, keyed by
/// (op1, CRn, CRm, op2), as (name, writable, requires).
fn reg_native(key: Key) -> Option<(&'static str, bool, Option<&'static str>)> {
    Some(match key {
        (3, 4, 2, 0) => ("NZCV", true, None),
        (3, 4, 4, 0) => ("FPCR", true, None),
        (3, 4, 4, 1) => ("FPSR", true, None),
        (3, 13, 0, 2) => ("TPIDR_EL0", true, None),
        (3, 13, 0, 3) => ("TPIDRRO_EL0", false, None),
        (3, 0, 0, 7) => ("DCZID_EL0", false, None),
        (3, 0, 0, 1) => ("CTR_EL0", false, Some("SCTLR_EL1.UCT")),
        (3, 14, 0, 0) => ("CNTFRQ_EL0", false, Some("CNTKCTL_EL1.EL0VCTEN")),
        (3, 14, 0, 1) => ("CNTPCT_EL0", false, Some("CNTKCTL_EL1.EL0PCTEN")),
        (3, 14, 0, 2) => ("CNTVCT_EL0", false, Some("CNTKCTL_EL1.EL0VCTEN")),
        _ => return None,
    })
}

/// `system._REG_PRIVILEGED`: EL0 DAIF access traps unless SCTLR_EL1.UMA is
/// set, and XNU does not set it.
fn reg_privileged(key: Key) -> Option<&'static str> {
    match key {
        (3, 4, 2, 1) => Some("DAIF"),
        _ => None,
    }
}

/// `system._REG_FOREIGN`, keyed by (op1, CRn, CRm, op2). The two FEAT_S1POE2
/// names follow LLVM's AArch64SystemOperands.td.
fn reg_foreign(key: Key) -> Option<(&'static str, &'static str)> {
    Some(match key {
        (3, 4, 2, 2) => ("SVCR", "FEAT_SME"),
        (3, 4, 2, 5) => ("DIT", "FEAT_DIT"),
        (3, 4, 2, 6) => ("SSBS", "FEAT_SSBS"),
        (3, 4, 2, 7) => ("TCO", "FEAT_MTE"),
        (3, 4, 4, 2) => ("FPMR", "FEAT_FPMR"),
        (3, 4, 0, 3) => ("TINDEX_EL0", "FEAT_S1POE2"),
        (3, 2, 4, 0) => ("RNDR", "FEAT_RNG"),
        (3, 2, 4, 1) => ("RNDRRS", "FEAT_RNG"),
        (3, 2, 5, 1) => ("GCSPR_EL0", "FEAT_GCS"),
        (3, 10, 2, 4) => ("POR_EL0", "FEAT_S1POE"),
        (3, 13, 0, 0) => ("TPIDR3_EL0", "FEAT_S1POE2"),
        (3, 13, 0, 5) => ("TPIDR2_EL0", "FEAT_SME"),
        (3, 13, 0, 7) => ("SCXTNUM_EL0", "FEAT_CSV2_2"),
        (3, 14, 0, 5) => ("CNTPCTSS_EL0", "FEAT_ECV"),
        (3, 14, 0, 6) => ("CNTVCTSS_EL0", "FEAT_ECV"),
        _ => return None,
    })
}

/// Port of `system.classify` for an Armv8.2-A EL0 target; `None` where Python
/// raises (word outside the class).
pub fn classify(word: u32) -> Option<Verdict> {
    if !in_class(word) {
        return None;
    }
    let load = (word >> 21) & 1 != 0;
    let op0 = (word >> 19) & 3;
    let op1 = (word >> 16) & 7;
    let crn = (word >> 12) & 15;
    let crm = (word >> 8) & 15;
    let op2 = (word >> 5) & 7;
    let rt = word & 31;
    // `system._generic`
    let generic = format!("S{op0}_{op1}_C{crn}_C{crm}_{op2}");

    if op0 == 0 {
        if load {
            if (op1, crn, op2) == (3, 3, 3) && crm <= 1 {
                return Some(Verdict::foreign(if crm == 0 { "tstart" } else { "ttest" }, "FEAT_TME"));
            }
            return Some(Verdict::foreign(format!("sysl-class {generic}"), "UNALLOCATED"));
        }
        if rt != 31 {
            if (op1, crn, crm) == (3, 1, 0) && op2 <= 1 {
                return Some(Verdict::foreign(if op2 == 0 { "wfet" } else { "wfit" }, "FEAT_WFxT"));
            }
            return Some(Verdict::foreign(format!("system-class {generic}"), "UNALLOCATED"));
        }
        if op1 == 3 && crn == 2 {
            let number = (crm << 3) | op2;
            let name = match hint_name(number) {
                Some(n) => String::from(n),
                None => format!("hint #{number}"),
            };
            if number == 3 {
                return Some(Verdict::native(name, Some("kernel WFI policy at EL0")));
            }
            let requires = if is_pauth_hint(number) { Some("plain-pointer ABI") } else { None };
            return Some(Verdict::native(name, requires));
        }
        if op1 == 3 && crn == 3 {
            return Some(match op2 {
                2 => Verdict::native("clrex", None),
                4 => Verdict::native("dsb", None),
                5 => Verdict::native("dmb", None),
                6 => Verdict::native("isb", None),
                7 if crm == 0 => Verdict::foreign("sb", "FEAT_SB"),
                1 if crm & 3 == 2 => Verdict::foreign("dsb nxs", "FEAT_XS"),
                3 if crm == 0 => Verdict::foreign("tcommit", "FEAT_TME"),
                _ => Verdict::foreign(format!("barrier-class {generic}"), "UNALLOCATED"),
            });
        }
        if crn == 4 {
            if op1 == 0 && crm == 0 {
                if let Some((name, feature)) = flag_form(op2) {
                    return Some(Verdict::foreign(name, feature));
                }
            }
            if let Some((name, feature)) = pstate_foreign(op1, op2) {
                return Some(Verdict::foreign(format!("msr {name}, #{crm}"), feature));
            }
            if let Some(name) = pstate_privileged(op1, op2) {
                return Some(Verdict::privileged(format!("msr {name}, #{crm}")));
            }
        }
        return Some(Verdict::foreign(format!("system-class {generic}"), "UNALLOCATED"));
    }

    let key = (op1, crn, crm, op2);
    if op0 == 1 {
        if !load {
            if let Some((name, control)) = sys_native(key) {
                return Some(Verdict::native(name, Some(control)));
            }
        }
        // Only GCSPOPM and GCSSS2 are SYSL; every other foreign form is SYS.
        if let Some((name, feature)) = sys_foreign(key) {
            if load == matches!(key, (3, 7, 7, 1) | (3, 7, 7, 3)) {
                return Some(Verdict::foreign(name, feature));
            }
        }
        let op = if load { "sysl" } else { "sys" };
        return Some(Verdict::privileged(format!("{op} {generic}")));
    }

    let operation = if load { "mrs" } else { "msr" };
    if op0 == 3 {
        if let Some((name, writable, control)) = reg_native(key) {
            if load || writable {
                return Some(Verdict::native(format!("{operation} {name}"), control));
            }
            return Some(Verdict::privileged(format!("{operation} {name}")));
        }
        if let Some(name) = reg_privileged(key) {
            return Some(Verdict::privileged(format!("{operation} {name}")));
        }
        if let Some((name, feature)) = reg_foreign(key) {
            return Some(Verdict::foreign(format!("{operation} {name}"), feature));
        }
        // Checked before op1, so the IMPLEMENTATION DEFINED space at EL1 and
        // above is reported foreign rather than privileged, as in Python.
        if crn == 11 || crn == 15 {
            return Some(Verdict::foreign(format!("{operation} {generic}"), "IMPLEMENTATION_DEFINED"));
        }
        if op1 == 3 {
            return Some(Verdict::foreign(format!("{operation} {generic}"), "UNALLOCATED"));
        }
    }
    Some(Verdict::privileged(format!("{operation} {generic}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::{hex_encode_32, Sha256};

    /// Streams one "word<TAB>status<TAB>name<TAB>feature<TAB>requires\n" line per
    /// class word (word as 8 lowercase hex digits, None as an empty field) into
    /// SHA-256.
    fn class_digest() -> String {
        let mut hasher = Sha256::new();
        let mut line = String::new();
        for low in 0..(1u32 << 22) {
            let word = VALUE | low;
            let v = classify(word).unwrap();
            line.clear();
            line.push_str(&format!(
                "{word:08x}\t{}\t{}\t{}\t{}\n",
                v.status.as_str(),
                v.name,
                v.feature.unwrap_or(""),
                v.requires.unwrap_or("")
            ));
            hasher.update(line.as_bytes());
        }
        String::from(core::str::from_utf8(&hex_encode_32(&hasher.finalize())).unwrap())
    }

    /// The digest is Python's: with `sys.path.insert(0, 'scripts')` and
    /// `from sosetta.system import classify`, hash
    /// `f"{w:08x}\t{v.status}\t{v.name}\t{v.feature or ''}\t{v.requires or ''}\n"`
    /// for `w` in `range(0xD5000000, 0xD5400000)`.
    #[test]
    fn every_class_word_matches_python() {
        assert_eq!(class_digest(), "7199f860523229861116b5ef6efd5d2de0a9aac9f25b8e22b87c373ec0e2f117");
    }

    #[test]
    fn class_boundary() {
        for word in [0xD4FF_FFFFu32, 0xD540_0000, 0x0000_0000, 0xFFFF_FFFF, 0xD580_0000] {
            assert!(!in_class(word) && classify(word).is_none(), "{word:#010x}");
        }
        assert!(in_class(0xD500_0000) && in_class(0xD53F_FFFF));
    }
}
