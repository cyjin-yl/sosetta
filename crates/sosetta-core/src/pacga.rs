// SPDX-License-Identifier: BSD-2-Clause-Patent
//! The explicit PACGA compatibility ABI and its target-kernel admission.
//!
//! Ported from `scripts/arm64_lowering/pacga.py`. The default policy rejects
//! PACGA. `qarma5-svc-v1` is a whole-process ordinary-pointer contract: PACGA
//! becomes an SVC whose immediate carries the three register numbers, and a
//! matching kernel computes QARMA-64 under one boot key. It preserves
//! generic-signature computation and recomputation, not Apple PAC
//! authentication or the value of signatures made under another key.

use std::collections::BTreeSet;

use crate::image;
use crate::json::{hex, Json};
use crate::proof::Proof;
use crate::sha256::sha256_hex;

pub const ABI: &str = "qarma5-svc-v1";
pub const SVC_MASK: u32 = 0xFFF0_001F;
pub const SVC_WORD: u32 = 0xD410_0001;
pub const XNU_COMMIT: &str = "ac9718fb1af618d5ce8678d0dc6e8a58f252216f";

/// The sources whose bytes make up the runtime identity, as the reference names them.
const SOURCES: [(&str, &[u8]); 3] = [
    ("scripts/arm64_lowering/runtime/pacga_qarma5.h",
     include_bytes!("../runtime/pacga_qarma5.h")),
    ("patches/route-a-pacga-svc-12377.patch",
     include_bytes!("../runtime/route-a-pacga-svc-12377.patch")),
    ("scripts/arm64_lowering/runtime/route_a_pacga_abi.h",
     include_bytes!("../runtime/route_a_pacga_abi.h")),
];

/// The PACGA policy a translation runs under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Reject,
    Qarma5Svc,
}

impl Policy {
    pub fn parse(text: &str) -> Result<Policy, String> {
        match text {
            "reject" => Ok(Policy::Reject),
            ABI => Ok(Policy::Qarma5Svc),
            _ => Err("unsupported PACGA policy".into()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Policy::Reject => "reject",
            Policy::Qarma5Svc => ABI,
        }
    }
}

pub fn is_pacga(word: u32) -> bool {
    word & 0xFFE0_FC00 == 0x9AC0_3000
}

pub fn is_svc(word: u32) -> bool {
    word & SVC_MASK == SVC_WORD
}

/// The SVC that stands for one PACGA: Rd, Rn and Rm in the immediate.
pub fn encode(word: u32) -> u32 {
    debug_assert!(is_pacga(word));
    SVC_WORD | (word & 0x3FF) << 5 | (word >> 16 & 31) << 15
}

pub fn contract() -> Json {
    Json::object()
        .with("abi", ABI)
        .with("algorithm", "QARMA-64-5/Arm-S-box")
        .with("input_bits", Json::List(vec![64.into(), 64.into()]))
        .with("key_bits", 128)
        .with("result_mask", "0xffffffff00000000")
        .with("register_31", Json::object().with("destination", "discard").with("source", "zero").with("modifier", "sp"))
        .with("svc_mask", hex(SVC_MASK))
        .with("svc_word", hex(SVC_WORD))
        .with("key_scope", "one random kernel boot key shared by tasks and threads")
        .with("key_source", "read_random after provider POST and register_and_init_prng")
        .with("key_startup", "EARLY_BOOT/FIRST after source-provider SYSCTL/LAST")
        .with("exception_return", Json::object()
            .with("marker", "arm_saved_state64.reserved")
            .with("entry_reset", "every SPILL_REGISTERS")
            .with("consume", "once on final AArch64 EL0t return")
            .with("x18", "restore completed saved value")
            .with("arm_kernel_protect", false))
        .with("pointer_authentication_preserved", false)
        .with("apple_signature_values_preserved", false)
        .with("exclusive_reservation", "reject PACGA with a live reservation and any unsupported live-state escape")
        .with("requires", "all signature producers and consumers use this ABI; no imported old-key tags")
}

/// The runtime identity: the contract, the XNU commit and the source digests, with their digest.
pub fn implementation() -> Json {
    let sources = Json::Object(SOURCES.iter().map(|(name, bytes)| (name.to_string(), Json::from(sha256_hex(bytes)))).collect());
    let value = Json::object().with("contract", contract()).with("xnu_commit", XNU_COMMIT).with("sources", sources);
    let digest = sha256_hex(value.canonical().as_bytes());
    value.with("sha256", digest)
}

/// The exact public, non-secret descriptor a matching linked kernel carries.
pub fn descriptor() -> Vec<u8> {
    let digest = match implementation().get("sha256") {
        Some(Json::Str(text)) => text.clone(),
        _ => unreachable!("implementation() always records its digest"),
    };
    let mut text = format!("UNIXNU-PACGA-SVC-QARMA5-V1\nimpl-sha256:{digest}\nkey:boot/read_random\nresult:hi32/zero32\n\
                            return:handled-marker/x18/non-protect\n").into_bytes();
    text.push(0);
    text
}

/// Bind a linked ordinary-arm64 kernel that carries this exact runtime identity.
///
/// The descriptor is a reproducible build contract, not an attestation and not
/// evidence that the kernel has booted.
pub fn runtime_kernel(raw: &[u8]) -> Result<Json, String> {
    let kernel = image::parse(raw).map_err(|error| error.to_string())?;
    if kernel.file_type != 2 || kernel.subtype_raw != 0 || !kernel.blockers.is_empty() {
        return Err("PACGA runtime must be a supported linked ordinary-arm64 kernel".into());
    }
    if kernel.candidate_ranges.is_empty() {
        return Err("PACGA runtime has no executable code".into());
    }
    let found: Vec<(&image::Segment, &image::Section)> = kernel.segments.iter()
        .flat_map(|segment| segment.sections.iter().map(move |section| (segment, section)))
        .filter(|(_, section)| section.name == "__unixnu_pacga").collect();
    let [(segment, section)] = found[..] else { return Err("PACGA runtime descriptor is missing or duplicated".into()) };
    if segment.name != "__DATA_CONST" || section.segment != "__DATA_CONST" || section.zero_fill() || segment.initprot & 4 != 0 {
        return Err("PACGA runtime descriptor is not non-executable file-backed constant data".into());
    }
    let bytes = raw.get(section.offset as usize..(section.offset + section.size) as usize).unwrap_or_default();
    if bytes != descriptor().as_slice() {
        return Err("PACGA runtime implementation identity differs".into());
    }
    Ok(Json::object()
        .with("schema", "route-a-pacga-runtime-v1")
        .with("abi", ABI)
        .with("kernel", Json::object().with("bytes", raw.len()).with("sha256", sha256_hex(raw)))
        .with("implementation", implementation())
        .with("runtime_boot_verified", false))
}

/// One unresolved transfer with a live reservation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Escape {
    va: u64,
    reason: &'static str,
    target: Option<i128>,
}

/// `pacga.exclusive_analysis`: PACGA words inside a load-exclusive interval, and the escapes.
///
/// It starts after each proven load-exclusive and follows both conditional
/// edges and decoded jump-table targets. A call does not clear the
/// reservation: it is an escape and the caller's fallthrough stays live.
/// Returns, unknown indirect branches and edges out of proven code escape too.
pub fn exclusive_analysis(proof: &Proof) -> (BTreeSet<u64>, Vec<Json>) {
    use crate::a64::{branch_target, Exclusive, Flow};
    let insns = &proof.insns;
    let jumps: std::collections::HashMap<u64, &Vec<i128>> =
        proof.tables.iter().map(|table| (table.dispatch, &table.targets)).collect();
    let mut work: Vec<(i128, u64)> = insns.iter()
        .filter(|&(index, _)| proof.code[index].is_some() && insns.seen(index).exclusive() == Exclusive::Load)
        .map(|(_, pc)| (i128::from(pc) + 4, pc)).collect();
    let (mut visited, mut hazards, mut escaped) = (std::collections::HashSet::new(), BTreeSet::new(), BTreeSet::new());
    while let Some((pc, source)) = work.pop() {
        let index = u64::try_from(pc).ok().and_then(|pc| insns.index(pc)).filter(|&index| proof.code[index].is_some());
        let Some(index) = index else {
            escaped.insert(Escape { va: source, reason: "leaves proven instruction owner", target: Some(pc) });
            continue;
        };
        let address = pc as u64;
        if !visited.insert(address) {
            continue;
        }
        let (word, seen) = (insns.word(index), insns.seen(index));
        if seen.pac_name() == Some("pacga") {
            hazards.insert(address);
        }
        if seen.exclusive() == Exclusive::End {
            continue;
        }
        let flow = seen.flow();
        match flow {
            Flow::Call | Flow::IndirectCall => {
                let target = (flow == Flow::Call).then(|| i128::from(branch_target(word, address, flow)));
                escaped.insert(Escape { va: address, reason: "call with live reservation", target });
                work.push((pc + 4, address));
            }
            Flow::Stop | Flow::Udf => {
                escaped.insert(Escape { va: address, reason: "return with live reservation", target: None });
            }
            Flow::Indirect => match jumps.get(&address) {
                Some(targets) => work.extend(targets.iter().map(|&target| (target, address))),
                None => {
                    escaped.insert(Escape { va: address, reason: "unknown indirect branch with live reservation", target: None });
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
    let mut escapes: Vec<Escape> = escaped.into_iter().collect();
    escapes.sort_by(|a, b| (a.va, a.reason, a.target.unwrap_or(-1)).cmp(&(b.va, b.reason, b.target.unwrap_or(-1))));
    let escapes = escapes.into_iter().map(|escape| {
        let mut entry = Json::object().with("va", hex(escape.va))
            .with("reason", format!("unsupported exclusive-state escape: {}", escape.reason));
        if let Some(target) = escape.target {
            entry.set("target", hex(target));
        }
        entry
    }).collect();
    (hazards, escapes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_and_encoding_match_the_reference() {
        // python3 -c "from arm64_lowering import pacga; print(pacga.implementation()['sha256'], hex(pacga.encode(0x9ac23020)))"
        let digest = match implementation().get("sha256") { Some(Json::Str(text)) => text.clone(), _ => String::new() };
        assert_eq!(digest, "bed008530e4f96999ee8a9440011fe7c726a2cda6c15acdf8baf2e4e72bb680d");
        assert_eq!(encode(0x9AC2_3020), 0xD411_0401);
        assert!(is_svc(encode(0x9AC2_3020)));
    }
}
