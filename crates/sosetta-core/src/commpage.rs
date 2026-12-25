// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Observe CPU-capability tests that surround retained instructions.
//!
//! Ported from the retired Python `scripts/sosetta/commpage.py`. Apple user code selects optional
//! instruction paths by testing bits of the 64-bit capability word the kernel
//! publishes on the commpage. Seeing such a test in the function that holds a
//! retained instruction is evidence for the runtime-dispatch contract. It is an
//! observation of nearby code, not a dominance proof, and says nothing about
//! what a kernel actually publishes.
//!
//! Addresses and bit names are from xnu-12377.121.6
//! (ac9718fb1af618d5ce8678d0dc6e8a58f252216f), osfmk/arm/cpu_capabilities.h,
//! SHA-256 8936b19289b96b6249719fa641c29d31a2050cd7db39e4dc0e8b741b14f2975d:
//! `_COMM_PAGE64_BASE_ADDRESS` 0x0000000FFFFFC000, `_COMM_PAGE_CPU_CAPABILITIES64` +0x010.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::a64::{self, Form};
use crate::proof::Proof;

pub const CAPABILITIES64: u64 = 0x0000_000F_FFFF_C010;
pub const SOURCE_REPOSITORY: &str = "https://github.com/apple-oss-distributions/xnu";
pub const SOURCE_COMMIT: &str = "ac9718fb1af618d5ce8678d0dc6e8a58f252216f";
pub const SOURCE_PATH: &str = "osfmk/arm/cpu_capabilities.h";
pub const SOURCE_SHA256: &str = "8936b19289b96b6249719fa641c29d31a2050cd7db39e4dc0e8b741b14f2975d";

pub fn bit_name(bit: u32) -> Option<&'static str> {
    Some(match bit {
        3 => "kHasFeatFP16", 14 => "kHasFeatFHM", 24 => "kHasARMv8Crypto", 25 => "kHasFeatLSE",
        26 => "kHasARMv8Crc32", 31 => "kHasFeatSHA512", 32 => "kHasFeatSHA3", 33 => "kHasFeatFCMA",
        34 => "kHasFeatAFP", 40 => "kHasFEATFlagM", 41 => "kHasFEATFlagM2", 42 => "kHasFeatDotProd",
        43 => "kHasFeatRDM", 44 => "kHasFeatSPECRES", 45 => "kHasFeatSB", 46 => "kHasFeatFRINTTS",
        47 => "kHasArmv8GPI", 48 => "kHasFeatLRCPC", 49 => "kHasFeatLRCPC2", 50 => "kHasFeatJSCVT",
        51 => "kHasFeatPAuth", 52 => "kHasFeatDPB", 53 => "kHasFeatDPB2", 54 => "kHasFeatLSE2",
        55 => "kHasFeatCSV2", 56 => "kHasFeatCSV3", 57 => "kHasFeatDIT", 58 => "kHasFP_SyncExceptions",
        59 => "kHasFeatSME", 60 => "kHasFeatSME2", 61 => "kHasFeatSME2p1",
        _ => return None,
    })
}

/// Capability bit numbers tested by TBZ/TBNZ in one function's proven code.
///
/// Only the literal `mov`/`movk` address, an `ldr xN, [xM]` through it and bit
/// tests on the loaded register are followed, in address order, until that
/// register is written again by one of these forms. Anything else is left
/// unreported. The forms are the ones `commpage.capability_tests` matches as
/// text: 64-bit registers x0-x30 only, a non-negative `mov` constant.
pub fn capability_tests(proof: &Proof, start: u64, end: u64) -> Vec<u32> {
    let (mut constant, mut loaded, mut bits): (HashMap<u32, u64>, HashSet<u32>, BTreeSet<u32>) =
        (HashMap::new(), HashSet::new(), BTreeSet::new());
    let mut pc = start;
    while pc < end {
        if let Some(index) = proof.insns.index(pc).filter(|&index| proof.code[index].is_some()) {
            let (word, seen) = (proof.insns.word(index), proof.insns.seen(index));
            let (rd, rn) = (word & 31, word >> 5 & 31);
            if seen.form() == Form::MoveConstant {
                if let Some((register, 64, value)) = a64::move_constant(word) {
                    constant.insert(register, value);
                    loaded.remove(&register);
                }
            } else if word & 0xFF80_0000 == 0xF280_0000 && rd != 31 {
                // movk xN, #imm16[, lsl #shift]
                if let Some(value) = constant.get_mut(&rd) {
                    let shift = 16 * (word >> 21 & 3);
                    *value = *value & !(0xFFFFu64 << shift) | u64::from(word >> 5 & 0xFFFF) << shift;
                }
            } else if word & 0xFFFF_FC00 == 0xF940_0000 && rd != 31 && rn != 31 {
                // ldr xT, [xN]
                let is_capabilities = constant.get(&rn) == Some(&CAPABILITIES64);
                constant.remove(&rd);
                if is_capabilities {
                    loaded.insert(rd);
                } else {
                    loaded.remove(&rd);
                }
            } else if word & 0x7E00_0000 == 0x3600_0000 && rd != 31 {
                // tbz/tbnz on any view of the register: the bit number is b5:b40.
                if loaded.contains(&rd) {
                    bits.insert((word >> 31) << 5 | (word >> 19 & 31));
                }
            }
        }
        pc = match pc.checked_add(4) { Some(next) => next, None => break };
    }
    bits.into_iter().collect()
}
