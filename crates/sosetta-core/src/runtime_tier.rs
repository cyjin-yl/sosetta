// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Exact four-way runtime disposition classifier for retained / overflow sites.
//!
//! Forms a tight `#![no_std]` contract between the static compiler
//! (`sosetta-core`) and the kernel/EL0 runtime (`libsosetta_rt.a` / `sosetta-rt`):
//!
//! 1. `tier2_jit_eligible` — lowerable by `rules::lower_sm8250`, outside any
//!    active exclusive reservation, retained statically only because static
//!    zero-slack pool capacity or `±128 MiB` `B` branch range was exhausted;
//!    eligible for single-trap lazy self-patching in `SosettaJitPool` (or
//!    Tier 1 fallback in EL1).
//! 2. `tier1_emulate_only` — not statically/JIT island-lowerable (no static
//!    lowering rule, or rejected by red-zone stack constraints such as
//!    `sp_relative_access_below_red_zone`), but implemented bit-for-bit by the
//!    zero-FP `libsosetta_rt.a` EL1 trap emulator (`FEAT_SHA512`, `FEAT_DIT`, `FEAT_SSBS`, and red-zone
//!    `LDAPUR`/`STLUR`).
//! 3. `exclusive_blocked` — has a static island lowering rule, but lies inside
//!    a load-exclusive/store-exclusive window, or in an image whose live
//!    reservation escapes while one of its store-exclusives is open
//!    (`islands::consumer_closure`); must never be patched with branches/stack
//!    spills and routes to single-insn Tier 1 emulation only when
//!    architecturally safe.
//! 4. `architectural_unlowerable` — neither static lowering nor the zero-FP EL1
//!    `libsosetta_rt.a` emulator implements this instruction (`FEAT_MTE`,
//!    `FEAT_S1POE2`, `IMPLEMENTATION_DEFINED` sysregs, `FEAT_SVE_OR_SME`,
//!    `APPLE_AMX`, rejected `PACGA`, `PRIVILEGED`,
//!    or `UNKNOWN_ENCODING`).

use crate::rules;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RuntimeTier {
    Tier2JitEligible,
    Tier1EmulateOnly,
    ExclusiveBlocked,
    ArchitecturalUnlowerable,
}

impl RuntimeTier {
    pub const ALL: [RuntimeTier; 4] = [
        RuntimeTier::Tier2JitEligible,
        RuntimeTier::Tier1EmulateOnly,
        RuntimeTier::ExclusiveBlocked,
        RuntimeTier::ArchitecturalUnlowerable,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            RuntimeTier::Tier2JitEligible => "tier2_jit_eligible",
            RuntimeTier::Tier1EmulateOnly => "tier1_emulate_only",
            RuntimeTier::ExclusiveBlocked => "exclusive_blocked",
            RuntimeTier::ArchitecturalUnlowerable => "architectural_unlowerable",
        }
    }
}

/// Exact encoding match against the zero-FP `libsosetta_rt.a` (`sosetta_rt::emulate::emulate`
/// under `SOSETTA_RT_FEAT_ALL & ~SOSETTA_RT_FEAT_FCMA`) EL1 dispatcher.
///
/// Uses pure integer masks only (`#![no_std]`, zero FP/SIMD instructions).
#[inline]
pub fn is_el1_tier1_emulatable(word: u32) -> bool {
    // 1. FEAT_LRCPC2: LDAPUR* / STLUR*
    if (word & 0x3F20_0C00) == 0x1900_0000 {
        let size = word >> 30;
        let opc = (word >> 22) & 3;
        if !((opc == 2 && size == 3) || (opc == 3 && size >= 2)) {
            return true;
        }
    }
    // 2. FEAT_JSCVT: FJCVTZS
    if (word & 0xFFFF_FC00) == 0x1E7E_0000 {
        return true;
    }
    // 3. FEAT_FlagM & FEAT_FlagM2: CFINV, XAFLAG, AXFLAG, RMIF, SETF8/SETF16
    if word == 0xD500_401F
        || word == 0xD500_403F
        || word == 0xD500_405F
        || (word & 0xFFE0_7C10) == 0xBA00_0400
        || (word & 0xFFFF_BC1F) == 0x3A00_080D
    {
        return true;
    }
    // 4. FEAT_SHA3: EOR3, BCAX, RAX1, XAR
    if (word & 0xFF00_0000) == 0xCE00_0000
        && ((word & 0xFFE0_8000) == 0xCE00_0000
            || (word & 0xFFE0_8000) == 0xCE20_0000
            || (word & 0xFFE0_FC00) == 0xCE60_8C00
            || (word & 0xFFE0_0000) == 0xCE80_0000)
    {
        return true;
    }
    // 5. FEAT_SHA512: SHA512H, SHA512H2, SHA512SU0, SHA512SU1
    if (word & 0xFFE0_FC00) == 0xCE60_8000
        || (word & 0xFFE0_FC00) == 0xCE60_8400
        || (word & 0xFFFF_FC00) == 0xCEC0_8000
        || (word & 0xFFE0_FC00) == 0xCE60_8800
    {
        return true;
    }
    // 6. FEAT_FRINTTS: scalar & vector FRINT{32,64}{Z,X} (softfloat in EL1)
    if (word & 0xFFBE_7C00) == 0x1E28_4000 {
        return true;
    }
    if (word & 0x9FBF_EC00) == 0x0E21_E800 {
        let q = ((word >> 30) & 1) != 0;
        let is_double = ((word >> 22) & 1) != 0;
        if !(is_double && !q) {
            return true;
        }
    }
    // 7. System instructions: FEAT_SB, FEAT_ECV, FEAT_DIT, FEAT_SSBS
    if word == 0xD503_30FF {
        return true;
    }
    if matches!(
        word & 0xFFFF_FFE0,
        0xD53B_E0C0 | 0xD53B_E040 | 0xD53B_E0A0 | 0xD53B_E020
    ) {
        return true;
    }
    if (word & 0xFFFF_F0FF) == 0xD503_405F
        || matches!(word & 0xFFFF_FFE0, 0xD53B_42A0 | 0xD51B_42A0)
    {
        return true;
    }
    if (word & 0xFFFF_F0FF) == 0xD503_403F
        || matches!(word & 0xFFFF_FFE0, 0xD53B_42C0 | 0xD51B_42C0)
    {
        return true;
    }
    // 8. FEAT_CSSC: CTZ, CNT, ABS, SMAX/UMAX/SMIN/UMIN (reg & imm)
    if matches!(word & 0x7FFF_FC00, 0x5AC0_1800 | 0x5AC0_1C00 | 0x5AC0_2000)
        || (word & 0x7FE0_F000) == 0x1AC0_6000
        || (word & 0x7FF0_0000) == 0x11C0_0000
    {
        return true;
    }
    false
}

/// Classify a retained instruction word together with the static planner's retention `reason`.
#[inline]
pub fn classify_retained(word: u32, reason: &str) -> RuntimeTier {
    if matches!(reason, "inside_exclusive_sequence" | "unresolved_exclusive_state_escape") {
        return RuntimeTier::ExclusiveBlocked;
    }
    if matches!(
        reason,
        "no_island_pool" | "island_pool_exhausted" | "island_out_of_branch_range"
    ) && matches!(rules::lower_sm8250(word), Ok(Some(_)))
    {
        return RuntimeTier::Tier2JitEligible;
    }
    if is_el1_tier1_emulatable(word) {
        return RuntimeTier::Tier1EmulateOnly;
    }
    RuntimeTier::ArchitecturalUnlowerable
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_way_tier_classification_covers_overflow_emulate_exclusive_and_unlowerable() {
        // Pool exhaustion on FJCVTZS and SHA3 EOR3 -> tier2_jit_eligible
        assert_eq!(
            classify_retained(0x1E7E_00A3, "island_pool_exhausted"),
            RuntimeTier::Tier2JitEligible
        );
        assert_eq!(
            classify_retained(0xCE03_1041, "island_out_of_branch_range"),
            RuntimeTier::Tier2JitEligible
        );
        assert_eq!(
            classify_retained(0xD503_30FF, "no_island_pool"),
            RuntimeTier::Tier2JitEligible
        );
        // CSSC CNT / ABS / SMAX / UMIN are now Tier-2 JIT eligible when retained for pool/range.
        assert_eq!(
            classify_retained(0xDAC0_2020, "island_pool_exhausted"),
            RuntimeTier::Tier2JitEligible
        );
        assert_eq!(
            classify_retained(0x9AC2_6020, "island_pool_exhausted"),
            RuntimeTier::Tier2JitEligible
        );
        assert_eq!(
            classify_retained(0x91CC_0420, "no_island_pool"),
            RuntimeTier::Tier2JitEligible
        );

        assert_eq!(
            classify_retained(0xDAC0_1C20, "island_pool_exhausted"),
            RuntimeTier::Tier2JitEligible
        );

        // Inside a window, or an escape with an open store-exclusive -> exclusive_blocked
        assert_eq!(
            classify_retained(0x1E7E_00A3, "inside_exclusive_sequence"),
            RuntimeTier::ExclusiveBlocked
        );
        assert_eq!(
            classify_retained(0xD940_8041, "unresolved_exclusive_state_escape"),
            RuntimeTier::ExclusiveBlocked
        );

        for word in [0x1E68_C020, 0x1E28_4020, 0x1E69_43FF, 0x0E21_E800, 0x6E61_FBFF] {
            assert_eq!(classify_retained(word, "no_island_pool"), RuntimeTier::Tier2JitEligible);
            assert_eq!(classify_retained(word, "inside_exclusive_sequence"), RuntimeTier::ExclusiveBlocked);
        }
        // Tier 1 with a historical no-rule reason: SHA512H, FRINT32Z, MSR DIT #1, red-zone STLUR [sp, #-200]
        assert_eq!(
            classify_retained(0xCE60_8020, "no_lowering_rule"),
            RuntimeTier::Tier1EmulateOnly
        );
        assert_eq!(
            classify_retained(0x1E28_4020, "no_lowering_rule"),
            RuntimeTier::Tier1EmulateOnly
        );
        assert_eq!(
            classify_retained(0xD503_415F, "no_lowering_rule"),
            RuntimeTier::Tier1EmulateOnly
        );
        assert_eq!(
            classify_retained(0xDAC0_1C20, "no_lowering_rule"),
            RuntimeTier::Tier1EmulateOnly
        );
        assert_eq!(
            classify_retained(0xD913_83E0, "sp_relative_access_below_red_zone"),
            RuntimeTier::Tier1EmulateOnly
        );

        // The AOT compiler can emit FCMLA even though EL1 lacks a Tier 1 fallback.
        assert_eq!(classify_retained(0x6E82_C420, "island_pool_exhausted"), RuntimeTier::Tier2JitEligible);
        // Retained without a rule: MTE, S1POE2, Apple sysreg, FCMA on old images, HVC, PACGA.
        assert_eq!(
            classify_retained(0x9AC0_1020, "no_lowering_rule"),
            RuntimeTier::ArchitecturalUnlowerable
        );
        assert_eq!(
            classify_retained(0xD590_0040, "no_lowering_rule"),
            RuntimeTier::ArchitecturalUnlowerable
        );
        assert_eq!(
            classify_retained(0xD51E_F1A0, "no_lowering_rule"),
            RuntimeTier::ArchitecturalUnlowerable
        );
        assert_eq!(
            classify_retained(0x6E82_C420, "no_lowering_rule"),
            RuntimeTier::ArchitecturalUnlowerable
        );
        assert_eq!(
            classify_retained(0xD400_0002, "privileged"),
            RuntimeTier::ArchitecturalUnlowerable
        );
        assert_eq!(
            classify_retained(0x9AC2_3020, "generic_signature_requires_a_separate_abi"),
            RuntimeTier::ArchitecturalUnlowerable
        );
        assert_eq!(
            classify_retained(0xFFFF_FFFF, "unknown"),
            RuntimeTier::ArchitecturalUnlowerable
        );
    }
}
