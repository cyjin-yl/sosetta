// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Whole-instruction-set classification of proven code for `sm8250-kryo585`.
//!
//! Ported from the retired Python `scripts/sosetta/classify.py`. The result is an allow-list
//! decision for every word:
//!
//! * native: decodes with only the target's features (LLVM's feature-gated
//!   decoder, as recorded in the target table), or is an allow-listed system form;
//! * foreign: needs a feature the target lacks, which is named;
//! * privileged: valid A64 that an EL0 program cannot execute;
//! * unknown: no decoder recognizes it; it is treated as not native.
//!
//! Nothing here decides whether a word is code: callers pass only words that
//! the code proof reached.

use std::sync::OnceLock;

use crate::a64::{self, TargetStatus};
use crate::system;
use crate::tables::sm8250_names_table;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Status {
    Native,
    Foreign,
    Privileged,
    Unknown,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Native => "native",
            Status::Foreign => "foreign",
            Status::Privileged => "privileged",
            Status::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    pub status: Status,
    /// The instruction's name. For a native word outside the system class it
    /// is empty: the reference keeps LLVM's mnemonic there, which no report uses.
    pub name: String,
    pub feature: Option<&'static str>,
    pub requires: Option<&'static str>,
}

/// Exception-generating and return forms only higher exception levels may
/// execute. SVC, BRK and UDF trap by design at EL0 and stay native.
const PRIVILEGED: [(u32, u32, &str); 8] = [
    (0xFFE0_001F, 0xD400_0002, "hvc"), (0xFFE0_001F, 0xD400_0003, "smc"),
    (0xFFE0_001F, 0xD440_0000, "hlt"), (0xFFE0_001F, 0xD4A0_0001, "dcps1"),
    (0xFFE0_001F, 0xD4A0_0002, "dcps2"), (0xFFE0_001F, 0xD4A0_0003, "dcps3"),
    (0xFFFF_FFFF, 0xD69F_03E0, "eret"), (0xFFFF_FFFF, 0xD6BF_03E0, "drps"),
];

/// The explicitly decoded FEAT_S1POE2 forms (`poe2_instruction` in the walk).
pub fn tchange_name(word: u32) -> Option<&'static str> {
    match word {
        _ if word & 0xFFFD_FC00 == 0xD580_0000 || word & 0xFFFD_F000 == 0xD590_0000 => Some("tchangef"),
        _ if word & 0xFFFD_FC00 == 0xD584_0000 || word & 0xFFFD_F000 == 0xD594_0000 => Some("tchangeb"),
        _ => None,
    }
}

/// The mnemonic LLVM prints for a word the target table calls foreign by name.
fn foreign_name(word: u32) -> &'static str {
    static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
    let names = NAMES.get_or_init(|| sm8250_names_table().legend("name"));
    names[sm8250_names_table().lookup(word) as usize]
}

/// Native by the target table alone, with no EL0 system policy or
/// additional requirement. Only this case can skip a full verdict.
pub(crate) fn plain_native(word: u32) -> bool {
    !system::in_class(word) && a64::sm8250_status(word) == TargetStatus::Native
}

/// `classify_words` for one word on `sm8250-kryo585`.
pub fn classify(word: u32) -> Verdict {
    if let Some(verdict) = system::classify(word) {
        let status = match verdict.status {
            system::Status::Native => Status::Native,
            system::Status::Foreign => Status::Foreign,
            system::Status::Privileged => Status::Privileged,
        };
        return Verdict { status, name: verdict.name, feature: verdict.feature, requires: verdict.requires };
    }
    let verdict = |status, name: &str, feature| Verdict { status, name: name.to_owned(), feature, requires: None };
    match a64::sm8250_status(word) {
        TargetStatus::Native => verdict(Status::Native, "", None),
        TargetStatus::Privileged => {
            let name = PRIVILEGED.iter().find(|(mask, value, _)| word & mask == *value).map_or("", |entry| entry.2);
            verdict(Status::Privileged, name, None)
        }
        TargetStatus::Foreign(feature) => {
            let name = match word {
                _ if tchange_name(word).is_some() => tchange_name(word).unwrap(),
                _ if word & 0xFFFF_F000 == 0x0020_1000 => "amx",
                0xDAC1_BBFE => "autia171615",
                0xDAC1_BFFE => "autib171615",
                _ => foreign_name(word),
            };
            verdict(Status::Foreign, name, Some(feature))
        }
        TargetStatus::Unknown => verdict(Status::Unknown, &format!(".word {word:#010x}"), Some("UNKNOWN_ENCODING")),
        TargetStatus::System => unreachable!("the system class is classified above"),
    }
}

#[test]
fn plain_native_preserves_system_policy_and_full_verdicts() {
    assert!(plain_native(0x8B01_0000)); // add
    assert!(!plain_native(0xD503_201F)); // nop belongs to the system class
    assert!(!plain_native(0x1E7E_00A3)); // foreign
    assert!(!plain_native(0xD400_0002)); // privileged
    assert!(!plain_native(0xFFFF_FFFF)); // unknown
    for high in 0u32..=0xffff {
        let word = (high << 16) | (high.wrapping_mul(0x9e37) & 0xffff);
        let full = classify(word);
        let expected = !system::in_class(word) && full.status == Status::Native && full.requires.is_none();
        assert_eq!(plain_native(word), expected, "{word:#010x}");
    }
}
