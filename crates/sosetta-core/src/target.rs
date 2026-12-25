// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Target CPU descriptions, ported from the retired Python `scripts/sosetta/target.py`.
//!
//! A target is the set of AArch64 EL0 instructions every core of one SoC
//! implements; heterogeneous cores are intersected, because a thread can
//! migrate. The description separates what was observed on the device from
//! what vendor documents state, and the declared features must equal both the
//! observed `AT_HWCAP` decode and the intersection of the documented cores'
//! ID-register fields. Neither is upgraded by a successful translation.
//!
//! The catalog is `configs/sosetta-targets.json`. The decision tables record
//! the digest of the record they were derived from, so a catalog edit without
//! regenerated tables is refused.

use std::collections::{BTreeMap, BTreeSet};

use crate::json::Json;
use crate::sha256::sha256_hex;

pub const SCHEMA: &str = "sosetta-targets-v1";
pub const CATALOG: &str = include_str!("../../../configs/sosetta-targets.json");

/// Linux `arch/arm64/include/uapi/asm/hwcap.h` AT_HWCAP bits 0-31 and the Arm
/// feature that grants instructions. EVTSTRM (2) and CPUID (11) are kernel
/// services, not instruction-set features, and are absent.
const HWCAP_FEATURES: [(u32, &str); 30] = [
    (0, "FEAT_FP"), (1, "FEAT_AdvSIMD"), (3, "FEAT_AES"), (4, "FEAT_PMULL"), (5, "FEAT_SHA1"),
    (6, "FEAT_SHA256"), (7, "FEAT_CRC32"), (8, "FEAT_LSE"), (9, "FEAT_FP16"), (10, "FEAT_FP16"),
    (12, "FEAT_RDM"), (13, "FEAT_JSCVT"), (14, "FEAT_FCMA"), (15, "FEAT_LRCPC"), (16, "FEAT_DPB"),
    (17, "FEAT_SHA3"), (18, "FEAT_SM3"), (19, "FEAT_SM4"), (20, "FEAT_DotProd"), (21, "FEAT_SHA512"),
    (22, "FEAT_SVE"), (23, "FEAT_FHM"), (24, "FEAT_DIT"), (25, "FEAT_LSE2"), (26, "FEAT_LRCPC2"),
    (27, "FEAT_FlagM"), (28, "FEAT_SSBS"), (29, "FEAT_SB"), (30, "FEAT_PAuth"), (31, "FEAT_PAuth"),
];

/// ID register fields that grant EL0 instructions: (register, field, minimum, feature).
const ID_FIELD_FEATURES: &[(&str, &str, i128, &str)] = &[
    ("ID_AA64ISAR0_EL1", "AES", 1, "FEAT_AES"), ("ID_AA64ISAR0_EL1", "AES", 2, "FEAT_PMULL"),
    ("ID_AA64ISAR0_EL1", "SHA1", 1, "FEAT_SHA1"), ("ID_AA64ISAR0_EL1", "SHA2", 1, "FEAT_SHA256"),
    ("ID_AA64ISAR0_EL1", "SHA2", 2, "FEAT_SHA512"), ("ID_AA64ISAR0_EL1", "CRC32", 1, "FEAT_CRC32"),
    ("ID_AA64ISAR0_EL1", "Atomic", 2, "FEAT_LSE"), ("ID_AA64ISAR0_EL1", "RDM", 1, "FEAT_RDM"),
    ("ID_AA64ISAR0_EL1", "SHA3", 1, "FEAT_SHA3"), ("ID_AA64ISAR0_EL1", "SM3", 1, "FEAT_SM3"),
    ("ID_AA64ISAR0_EL1", "SM4", 1, "FEAT_SM4"), ("ID_AA64ISAR0_EL1", "DP", 1, "FEAT_DotProd"),
    ("ID_AA64ISAR0_EL1", "TS", 1, "FEAT_FlagM"), ("ID_AA64ISAR0_EL1", "TS", 2, "FEAT_FlagM2"),
    ("ID_AA64ISAR1_EL1", "DPB", 1, "FEAT_DPB"), ("ID_AA64ISAR1_EL1", "DPB", 2, "FEAT_DPB2"),
    ("ID_AA64ISAR1_EL1", "APA", 1, "FEAT_PAuth"), ("ID_AA64ISAR1_EL1", "API", 1, "FEAT_PAuth"),
    ("ID_AA64ISAR1_EL1", "GPA", 1, "FEAT_PAuth"), ("ID_AA64ISAR1_EL1", "GPI", 1, "FEAT_PAuth"),
    ("ID_AA64ISAR1_EL1", "JSCVT", 1, "FEAT_JSCVT"), ("ID_AA64ISAR1_EL1", "FCMA", 1, "FEAT_FCMA"),
    ("ID_AA64ISAR1_EL1", "LRCPC", 1, "FEAT_LRCPC"), ("ID_AA64ISAR1_EL1", "LRCPC", 2, "FEAT_LRCPC2"),
    ("ID_AA64ISAR1_EL1", "SB", 1, "FEAT_SB"), ("ID_AA64ISAR1_EL1", "FRINTTS", 1, "FEAT_FRINTTS"),
    // FP/AdvSIMD use 0 for "implemented" and 1 for "with half precision".
    ("ID_AA64PFR0_EL1", "FP", 0, "FEAT_FP"), ("ID_AA64PFR0_EL1", "FP", 1, "FEAT_FP16"),
    ("ID_AA64PFR0_EL1", "AdvSIMD", 0, "FEAT_AdvSIMD"),
    ("ID_AA64PFR0_EL1", "DIT", 1, "FEAT_DIT"), ("ID_AA64PFR0_EL1", "SVE", 1, "FEAT_SVE"),
    // SSBS == 1 provides PSTATE.SSBS without the MSR/MRS forms; only 2 grants instructions.
    ("ID_AA64PFR1_EL1", "SSBS", 2, "FEAT_SSBS"), ("ID_AA64PFR1_EL1", "MTE", 1, "FEAT_MTE"),
    ("ID_AA64MMFR2_EL1", "AT", 1, "FEAT_LSE2"),
];

/// Instruction-set features asserted by an `AT_HWCAP` value.
pub fn hwcap_features(value: u64) -> Result<BTreeSet<&'static str>, String> {
    if value >> 32 != 0 {
        return Err("AT_HWCAP must be an unsigned 32-bit value".into());
    }
    Ok(HWCAP_FEATURES.iter().filter(|(bit, _)| value >> bit & 1 != 0).map(|&(_, feature)| feature).collect())
}

/// Features one documented core grants, from its listed ID register fields.
pub fn described_features(core: &Json) -> Result<BTreeSet<&'static str>, String> {
    let mut found = BTreeSet::new();
    for &(register, field, minimum, feature) in ID_FIELD_FEATURES {
        let value = match core.get(register) {
            Some(fields @ Json::Object(_)) => fields.get(field),
            _ => None,
        };
        let Some(value) = value else { return Err(format!("documented core lacks {register}.{field}")) };
        let Json::Int(value) = *value else { return Err(format!("invalid {register}.{field}")) };
        if !(0..=15).contains(&value) {
            return Err(format!("invalid {register}.{field}"));
        }
        if value >= minimum && value != 15 {
            found.insert(feature);
        }
    }
    Ok(found)
}

#[derive(Debug, Clone)]
pub struct Target {
    pub name: String,
    pub features: BTreeSet<String>,
    pub llvm_mattr: String,
    pub record: Json,
    pub digest: String,
}

impl Target {
    pub fn summary(&self) -> Json {
        let text = |path: &[&str]| path.iter().try_fold(&self.record, |value, key| value.get(key)).cloned().unwrap_or(Json::Null);
        Json::object()
            .with("name", self.name.as_str())
            .with("sha256", self.digest.as_str())
            .with("architecture", text(&["architecture"]))
            .with("features", Json::List(self.features.iter().map(|feature| feature.as_str().into()).collect()))
            .with("llvm_mattr", self.llvm_mattr.as_str())
            .with("observed_grade", text(&["observed", "grade"]))
            .with("described_grade", text(&["described", "grade"]))
            .with("physical_execution_verified", false)
    }
}

fn hex_value(text: &Json, label: &str) -> Result<u64, String> {
    match text {
        Json::Str(text) => u64::from_str_radix(text.trim_start_matches("0x").trim_start_matches("0X"), 16)
            .map_err(|_| format!("{label} is not hexadecimal")),
        _ => Err(format!("{label} is not hexadecimal")),
    }
}

fn validate(name: &str, record: &Json) -> Result<Target, String> {
    let Some(Json::List(listed)) = record.get("features") else {
        return Err(format!("{name}: features must be a sorted, unique list"));
    };
    let listed: Vec<String> = listed.iter().map(|feature| match feature {
        Json::Str(text) => Ok(text.clone()),
        _ => Err(format!("{name}: features must be a sorted, unique list")),
    }).collect::<Result<_, _>>()?;
    let declared: BTreeSet<String> = listed.iter().cloned().collect();
    if declared.iter().cloned().collect::<Vec<_>>() != listed {
        return Err(format!("{name}: features must be a sorted, unique list"));
    }
    let observed = record.get("observed").ok_or_else(|| format!("{name}: no observed record"))?;
    let seen: BTreeSet<String> = hwcap_features(hex_value(observed.get("at_hwcap").unwrap_or(&Json::Null), "at_hwcap")?)?
        .into_iter().map(str::to_owned).collect();
    if hex_value(observed.get("at_hwcap2").unwrap_or(&Json::Null), "at_hwcap2")? != 0 {
        return Err(format!("{name}: AT_HWCAP2 features are not modelled"));
    }
    if seen != declared {
        let difference: Vec<&String> = seen.symmetric_difference(&declared).collect();
        return Err(format!("{name}: declared features differ from the observed AT_HWCAP: {difference:?}"));
    }
    let cores = match record.get("described").and_then(|described| described.get("cores")) {
        Some(Json::Object(cores)) if !cores.is_empty() => cores,
        _ => return Err(format!("{name}: no documented cores")),
    };
    let mut common: Option<BTreeSet<String>> = None;
    for core in cores.values() {
        let granted: BTreeSet<String> = described_features(core)?.into_iter().map(str::to_owned).collect();
        common = Some(match common {
            None => granted,
            Some(previous) => previous.intersection(&granted).cloned().collect(),
        });
    }
    if common.as_ref() != Some(&declared) {
        let difference: Vec<&String> = common.as_ref().unwrap().symmetric_difference(&declared).collect();
        return Err(format!("{name}: declared features differ from the documented core intersection: {difference:?}"));
    }
    let mattr = match record.get("llvm_mattr") {
        Some(Json::Str(text)) if text.split(',').all(|part| part.len() > 1 && part.starts_with('+')) => text.clone(),
        _ => return Err(format!("{name}: llvm_mattr must only enable features")),
    };
    let digest = sha256_hex(record.canonical().as_bytes());
    Ok(Target { name: name.to_owned(), features: declared, llvm_mattr: mattr, record: record.clone(), digest })
}

/// Every target of a catalog, validated.
pub fn catalog_from(text: &str) -> Result<BTreeMap<String, Target>, String> {
    let data = Json::parse(text)?;
    let targets = match (data.get("schema"), data.get("targets")) {
        (Some(Json::Str(schema)), Some(Json::Object(targets))) if schema == SCHEMA => targets,
        _ => return Err("unsupported Sosetta target catalog".into()),
    };
    targets.iter().map(|(name, record)| validate(name, record).map(|target| (name.clone(), target))).collect()
}

/// A validated target of the built-in catalog whose decision tables this build carries.
pub fn load(name: &str) -> Result<Target, String> {
    let mut targets = catalog_from(CATALOG)?;
    let known: Vec<String> = targets.keys().cloned().collect();
    let target = targets.remove(name)
        .ok_or_else(|| format!("unknown Sosetta target '{name}'; known: {}", known.join(", ")))?;
    let tables = crate::tables::sm8250_table();
    if tables.header("target").next() != Some(name) {
        return Err(format!("this build carries decision tables for {}, not {name}",
                           tables.header("target").next().unwrap_or("no target")));
    }
    if tables.header("target-sha256").next() != Some(target.digest.as_str()) {
        return Err(format!("the decision tables were derived from another version of target {name}; regenerate them"));
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_validates_and_matches_the_tables() {
        let target = load("sm8250-kryo585").unwrap();
        assert_eq!(target.features.len(), 13);
        assert_eq!(hwcap_features(0x119fff).unwrap().len(), 13);
        assert!(load("other").is_err());
        // A declared feature the device does not report is refused.
        let edited = CATALOG.replacen("\"FEAT_RDM\", ", "\"FEAT_RDM\", \"FEAT_SB\", ", 1);
        assert!(catalog_from(&edited).unwrap_err().contains("observed AT_HWCAP"));
        assert!(!target.features.contains("FEAT_PAuth") && !target.features.contains("FEAT_LRCPC2"));
        assert_eq!(target.summary().get("physical_execution_verified"), Some(&Json::Bool(false)));
        // One core gaining a feature must not widen the target: threads migrate.
        let widened = CATALOG.replacen("\"JSCVT\": 0", "\"JSCVT\": 1", 1);
        assert!(widened.find("\"JSCVT\": 1") < widened.find("cortex-a55"), "the edit must land in cortex-a77");
        assert_eq!(catalog_from(&widened).unwrap()["sm8250-kryo585"].features, target.features);
        // Each binding alone refuses a change: observed, one documented core, declared.
        let (head, a55) = CATALOG.split_at(CATALOG.find("\"cortex-a55\"").unwrap());
        let narrowed = format!("{head}{}", a55.replacen("{\"LRCPC\": 1", "{\"LRCPC\": 0", 1));
        for (edited, reason) in [
            (CATALOG.replacen("\"at_hwcap\": \"0x119fff\"", "\"at_hwcap\": \"0x11bfff\"", 1), "observed AT_HWCAP"),
            (narrowed, "documented core intersection"),
            (CATALOG.replacen("\"FEAT_LRCPC\", ", "", 1), "observed AT_HWCAP"),
        ] {
            assert_ne!(edited, CATALOG);
            assert!(catalog_from(&edited).unwrap_err().contains(reason), "{reason}");
        }
    }
}
