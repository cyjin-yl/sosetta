// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Pure-Rust, zero-dependency, `#![no_std]` A64 whole-ISA classifier, PAuth
//! equal-width lowerer, and CFG control-flow / exclusive-access decoder.

use crate::encode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictKind {
    Native,
    Foreign,
    Privileged,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verdict {
    pub status: VerdictKind,
    pub name: &'static str,
    pub feature: Option<&'static str>,
    pub requires: Option<&'static str>,
}

impl Verdict {
    const fn native(name: &'static str, requires: Option<&'static str>) -> Self {
        Self { status: VerdictKind::Native, name, feature: None, requires }
    }
    const fn foreign(name: &'static str, feature: &'static str) -> Self {
        Self { status: VerdictKind::Foreign, name, feature: Some(feature), requires: None }
    }
    const fn privileged(name: &'static str) -> Self {
        Self { status: VerdictKind::Privileged, name, feature: None, requires: None }
    }
}

/// Exact EL0 system-instruction allow-list (matching the retired Python `scripts/sosetta/system.py`).
pub fn classify_system(word: u32) -> Option<Verdict> {
    if (word & 0xFFC0_0000) != 0xD500_0000 {
        return None;
    }
    let load = (word >> 21) & 1 != 0;
    let op0 = (word >> 19) & 3;
    let op1 = (word >> 16) & 7;
    let crn = (word >> 12) & 15;
    let crm = (word >> 8) & 15;
    let op2 = (word >> 5) & 7;
    let rt = word & 31;

    if op0 == 0 {
        if load {
            if (op1, crn, op2) == (3, 3, 3) && (crm == 0 || crm == 1) {
                return Some(Verdict::foreign(if crm == 0 { "tstart" } else { "ttest" }, "FEAT_TME"));
            }
            return Some(Verdict::foreign("sysl-class", "UNALLOCATED"));
        }
        if rt != 31 {
            if (op1, crn, crm) == (3, 1, 0) && (op2 == 0 || op2 == 1) {
                return Some(Verdict::foreign(if op2 == 0 { "wfet" } else { "wfit" }, "FEAT_WFxT"));
            }
            return Some(Verdict::foreign("system-class", "UNALLOCATED"));
        }
        if op1 == 3 && crn == 2 {
            let num = (crm << 3) | op2;
            let name = match num {
                0 => "nop", 1 => "yield", 2 => "wfe", 3 => "wfi", 4 => "sev", 5 => "sevl",
                6 => "dgh", 7 => "xpaclri", 8 => "pacia1716", 10 => "pacib1716",
                12 => "autia1716", 14 => "autib1716", 16 => "esb", 17 => "psb csync",
                18 => "tsb csync", 19 => "gcsb dsync", 20 => "csdb", 22 => "clrbhb",
                24 => "paciaz", 25 => "paciasp", 26 => "pacibz", 27 => "pacibsp",
                28 => "autiaz", 29 => "autiasp", 30 => "autibz", 31 => "autibsp",
                32 => "bti", 34 => "bti c", 36 => "bti j", 38 => "bti jc",
                39 => "pacm", 40 => "chkfeat x16",
                _ => "hint",
            };
            if num == 3 {
                return Some(Verdict::native(name, Some("kernel WFI policy at EL0")));
            }
            let pauth_hint = matches!(num, 7 | 8 | 10 | 12 | 14 | 24..=31 | 39);
            return Some(Verdict::native(name, if pauth_hint { Some("plain-pointer ABI") } else { None }));
        }
        if op1 == 3 && crn == 3 {
            return Some(match (op2, crm) {
                (2, _) => Verdict::native("clrex", None),
                (4, _) => Verdict::native("dsb", None),
                (5, _) => Verdict::native("dmb", None),
                (6, _) => Verdict::native("isb", None),
                (7, 0) => Verdict::foreign("sb", "FEAT_SB"),
                (1, c) if (c & 3) == 2 => Verdict::foreign("dsb nxs", "FEAT_XS"),
                (3, 0) => Verdict::foreign("tcommit", "FEAT_TME"),
                _ => Verdict::foreign("barrier-class", "UNALLOCATED"),
            });
        }
        if crn == 4 {
            if op1 == 0 && crm == 0 {
                return Some(match op2 {
                    0 => Verdict::foreign("cfinv", "FEAT_FlagM"),
                    1 => Verdict::foreign("xaflag", "FEAT_FlagM2"),
                    2 => Verdict::foreign("axflag", "FEAT_FlagM2"),
                    _ => Verdict::foreign("system-class", "UNALLOCATED"),
                });
            }
            return Some(match (op1, op2) {
                (3, 1) => Verdict::foreign("msr ssbs", "FEAT_SSBS"),
                (3, 2) => Verdict::foreign("msr dit", "FEAT_DIT"),
                (3, 3) => Verdict::foreign("msr svcr", "FEAT_SME"),
                (3, 4) => Verdict::foreign("msr tco", "FEAT_MTE"),
                (0, 3) | (0, 4) | (0, 5) | (1, 0) | (3, 6) | (3, 7) => Verdict::privileged("msr pstate"),
                _ => Verdict::foreign("system-class", "UNALLOCATED"),
            });
        }
        return Some(Verdict::foreign("system-class", "UNALLOCATED"));
    }

    if op0 == 1 {
        if !load {
            return Some(match (op1, crn, crm, op2) {
                (3, 7, 4, 1) => Verdict::native("dc zva", Some("SCTLR_EL1.DZE")),
                (3, 7, 5, 1) => Verdict::native("ic ivau", Some("SCTLR_EL1.UCI")),
                (3, 7, 10, 1) => Verdict::native("dc cvac", Some("SCTLR_EL1.UCI")),
                (3, 7, 11, 1) => Verdict::native("dc cvau", Some("SCTLR_EL1.UCI")),
                (3, 7, 12, 1) => Verdict::native("dc cvap", Some("SCTLR_EL1.UCI")),
                (3, 7, 14, 1) => Verdict::native("dc civac", Some("SCTLR_EL1.UCI")),
                (3, 7, 13, 1) => Verdict::foreign("dc cvadp", "FEAT_DPB2"),
                (3, 7, 3, 4) | (3, 7, 3, 5) | (3, 7, 3, 7) => Verdict::foreign("specres", "FEAT_SPECRES"),
                (3, 7, 3, 6) => Verdict::foreign("cosp rctx", "FEAT_SPECRES2"),
                (3, 7, 4, 3) | (3, 7, 4, 4) | (3, 7, 10, 3) | (3, 7, 10, 5) |
                (3, 7, 12, 3) | (3, 7, 12, 5) | (3, 7, 13, 3) | (3, 7, 13, 5) |
                (3, 7, 14, 3) | (3, 7, 14, 5) => Verdict::foreign("dc mte", "FEAT_MTE"),
                (3, 7, 7, 0) | (3, 7, 7, 2) => Verdict::foreign("gcs", "FEAT_GCS"),
                _ => Verdict::privileged("sys"),
            });
        } else {
            return Some(match (op1, crn, crm, op2) {
                (3, 7, 7, 1) | (3, 7, 7, 3) => Verdict::foreign("gcspopm/gcsss2", "FEAT_GCS"),
                _ => Verdict::privileged("sysl"),
            });
        }
    }

    if op0 == 3 {
        let native_reg = match (op1, crn, crm, op2) {
            (3, 4, 2, 0) => Some(("NZCV", true, None)),
            (3, 4, 4, 0) => Some(("FPCR", true, None)),
            (3, 4, 4, 1) => Some(("FPSR", true, None)),
            (3, 13, 0, 2) => Some(("TPIDR_EL0", true, None)),
            (3, 13, 0, 3) => Some(("TPIDRRO_EL0", false, None)),
            (3, 0, 0, 7) => Some(("DCZID_EL0", false, None)),
            (3, 0, 0, 1) => Some(("CTR_EL0", false, Some("SCTLR_EL1.UCT"))),
            (3, 14, 0, 0) => Some(("CNTFRQ_EL0", false, Some("CNTKCTL_EL1.EL0VCTEN"))),
            (3, 14, 0, 1) => Some(("CNTPCT_EL0", false, Some("CNTKCTL_EL1.EL0PCTEN"))),
            (3, 14, 0, 2) => Some(("CNTVCT_EL0", false, Some("CNTKCTL_EL1.EL0VCTEN"))),
            _ => None,
        };
        if let Some((name, rw, req)) = native_reg {
            return Some(if load || rw {
                Verdict::native(name, req)
            } else {
                Verdict::privileged(name)
            });
        }
        if (op1, crn, crm, op2) == (3, 4, 2, 1) {
            return Some(Verdict::privileged("DAIF"));
        }
        let foreign_reg = match (op1, crn, crm, op2) {
            (3, 4, 2, 2) => Some(("SVCR", "FEAT_SME")),
            (3, 4, 2, 5) => Some(("DIT", "FEAT_DIT")),
            (3, 4, 2, 6) => Some(("SSBS", "FEAT_SSBS")),
            (3, 4, 2, 7) => Some(("TCO", "FEAT_MTE")),
            (3, 4, 4, 2) => Some(("FPMR", "FEAT_FPMR")),
            (3, 4, 0, 3) => Some(("TINDEX_EL0", "FEAT_S1POE2")),
            (3, 2, 4, 0) | (3, 2, 4, 1) => Some(("RNDR", "FEAT_RNG")),
            (3, 2, 5, 1) => Some(("GCSPR_EL0", "FEAT_GCS")),
            (3, 10, 2, 4) => Some(("POR_EL0", "FEAT_S1POE")),
            (3, 13, 0, 0) => Some(("TPIDR3_EL0", "FEAT_S1POE2")),
            (3, 13, 0, 5) => Some(("TPIDR2_EL0", "FEAT_SME")),
            (3, 13, 0, 7) => Some(("SCXTNUM_EL0", "FEAT_CSV2_2")),
            (3, 14, 0, 5) => Some(("CNTPCTSS_EL0", "FEAT_ECV")),
            (3, 14, 0, 6) => Some(("CNTVCTSS_EL0", "FEAT_ECV")),
            _ => None,
        };
        if let Some((name, feat)) = foreign_reg {
            return Some(Verdict::foreign(name, feat));
        }
        if crn == 11 || crn == 15 {
            return Some(Verdict::foreign("impl-defined", "IMPLEMENTATION_DEFINED"));
        }
        if op1 == 3 {
            return Some(Verdict::foreign("unallocated-sysreg", "UNALLOCATED"));
        }
    }
    Some(Verdict::privileged("privileged-sysreg"))
}

/// Pure-Rust whole-ISA classification for `sm8250-kryo585` (Armv8.2-A + LRCPC + FP16 + DotProd + RDM + Crypto).
pub fn classify_sm8250(word: u32) -> Verdict {
    if let Some(v) = classify_system(word) {
        return v;
    }

    // Privileged exception-generating & return forms
    if (word & 0xFFE0_001F) == 0xD400_0002 { return Verdict::privileged("hvc"); }
    if (word & 0xFFE0_001F) == 0xD400_0003 { return Verdict::privileged("smc"); }
    if (word & 0xFFE0_001F) == 0xD440_0000 { return Verdict::privileged("hlt"); }
    if (word & 0xFFE0_001F) == 0xD4A0_0001 { return Verdict::privileged("dcps1"); }
    if (word & 0xFFE0_001F) == 0xD4A0_0002 { return Verdict::privileged("dcps2"); }
    if (word & 0xFFE0_001F) == 0xD4A0_0003 { return Verdict::privileged("dcps3"); }
    if word == 0xD69F_03E0 { return Verdict::privileged("eret"); }
    if word == 0xD6BF_03E0 { return Verdict::privileged("drps"); }

    // Apple AMX (0x0020_1000..0x0020_1FFF)
    if (word & 0xFFFF_F000) == 0x0020_1000 {
        return Verdict::foreign("amx", "APPLE_AMX");
    }

    // FEAT_S1POE2: TCHANGEF / TCHANGEB (0xD590_0000 / 0xD594_0000)
    if (word & 0xFFFC_0000) == 0xD590_0000 || (word & 0xFFFC_0000) == 0xD594_0000 {
        return Verdict::foreign("tchange", "FEAT_S1POE2");
    }

    // FEAT_PAuth (non-HINT, including fixed-register PAuth-LR AUTIA171615/AUTIB171615)
    if is_non_hint_pauth(word) {
        return Verdict::foreign("pauth", "FEAT_PAuth");
    }

    // Other FEAT_PAuth_LR forms not lowered by plain-pointer Stage 1
    if (word & 0xFFFF_FC00) == 0xDAC1_9800
        || (word & 0xFFFF_FC00) == 0xDAC1_9C00
        || (word & 0xFF00_0000) == 0x5500_0000
    {
        return Verdict::foreign("pauth_lr", "FEAT_PAuth_LR");
    }

    // FEAT_LRCPC2: LDAPUR* / STLUR*
    if (word & 0x3F20_0C00) == 0x1900_0000 {
        let size = word >> 30;
        let opc = (word >> 22) & 3;
        if !((opc == 2 && size == 3) || (opc == 3 && size >= 2)) {
            return Verdict::foreign(if opc == 0 { "stlur" } else { "ldapur" }, "FEAT_LRCPC2");
        }
    }

    // FEAT_JSCVT: FJCVTZS
    if (word & 0xFFFF_FC00) == 0x1E7E_0000 {
        return Verdict::foreign("fjcvtzs", "FEAT_JSCVT");
    }

    // FEAT_FlagM: RMIF, SETF8, SETF16
    if (word & 0xFFE0_7C10) == 0xBA00_0400 {
        return Verdict::foreign("rmif", "FEAT_FlagM");
    }
    if (word & 0xFFFF_BC1F) == 0x3A00_080D {
        return Verdict::foreign(if (word >> 14) & 1 != 0 { "setf16" } else { "setf8" }, "FEAT_FlagM");
    }

    // FEAT_SHA3, FEAT_SHA512, FEAT_SM4 & FEAT_SM3
    if (word & 0xFF00_0000) == 0xCE00_0000 {
        if (word & 0xFFE0_8000) == 0xCE00_0000 { return Verdict::foreign("eor3", "FEAT_SHA3"); }
        if (word & 0xFFE0_8000) == 0xCE20_0000 { return Verdict::foreign("bcax", "FEAT_SHA3"); }
        if (word & 0xFFE0_FC00) == 0xCE60_8C00 { return Verdict::foreign("rax1", "FEAT_SHA3"); }
        if (word & 0xFFE0_0000) == 0xCE80_0000 { return Verdict::foreign("xar", "FEAT_SHA3"); }
        if (word & 0xFFE0_FC00) == 0xCE60_8000 { return Verdict::foreign("sha512h", "FEAT_SHA512"); }
        if (word & 0xFFE0_FC00) == 0xCE60_8400 { return Verdict::foreign("sha512h2", "FEAT_SHA512"); }
        if (word & 0xFFFF_FC00) == 0xCEC0_8000 { return Verdict::foreign("sha512su0", "FEAT_SHA512"); }
        if (word & 0xFFE0_FC00) == 0xCE60_8800 { return Verdict::foreign("sha512su1", "FEAT_SHA512"); }
        if (word & 0xFFFF_FC00) == 0xCEC0_8400 || (word & 0xFFE0_FC00) == 0xCE60_C800 {
            return Verdict::foreign("sm4", "FEAT_SM4");
        }
        if (word & 0xFFE0_0000) == 0xCE40_0000 || (word & 0xFFE0_0000) == 0xCE60_0000 {
            return Verdict::foreign("sm3", "FEAT_SM3");
        }
    }

    // FEAT_FRINTTS: scalar and vector FRINT32Z/X, FRINT64Z/X
    if (word & 0xFFBE_7C00) == 0x1E28_4000 {
        return Verdict::foreign("frintts", "FEAT_FRINTTS");
    }
    if (word & 0x9FBF_EC00) == 0x0E21_E800 {
        let q = (word >> 30) & 1;
        let sz = (word >> 22) & 1;
        if !(sz == 1 && q == 0) {
            return Verdict::foreign("frintts", "FEAT_FRINTTS");
        }
    }

    if let Some(name) = fcma_mnemonic(word) {
        return Verdict::foreign(name, "FEAT_FCMA");
    }

    // FEAT_CSSC: CTZ, CNT, ABS, SMAX/UMAX/SMIN/UMIN (reg & imm)
    if (word & 0x7FFF_FC00) == 0x5AC0_1800 { return Verdict::foreign("ctz", "FEAT_CSSC"); }
    if (word & 0x7FFF_FC00) == 0x5AC0_1C00 { return Verdict::foreign("cnt", "FEAT_CSSC"); }
    if (word & 0x7FFF_FC00) == 0x5AC0_2000 { return Verdict::foreign("abs", "FEAT_CSSC"); }
    if (word & 0x7FE0_F000) == 0x1AC0_6000 { return Verdict::foreign("minmax", "FEAT_CSSC"); }
    if (word & 0x7FF0_0000) == 0x11C0_0000 { return Verdict::foreign("minmax_imm", "FEAT_CSSC"); }

    // FEAT_MTE: IRG, GMI, ADDG, SUBG, SUBP/S, STG/STZG/ST2G/STZ2G/LDG/STGP/LDGM/STGM/STZGM
    if (word & 0xFFE0_FC00) == 0x9AC0_1000 { return Verdict::foreign("irg", "FEAT_MTE"); }
    if (word & 0xFFE0_FC00) == 0x9AC0_1400 { return Verdict::foreign("gmi", "FEAT_MTE"); }
    if (word & 0xFFC0_C000) == 0x9180_0000 || (word & 0xFFC0_C000) == 0xD180_0000 {
        return Verdict::foreign("addg/subg", "FEAT_MTE");
    }
    if (word & 0xDFE0_FC00) == 0x9AC0_0000 { return Verdict::foreign("subp", "FEAT_MTE"); }
    if (word & 0xFF20_0000) == 0xD920_0000
        || ((word & 0xFE40_0000) == 0x6800_0000 && (word & 0x0180_0000) != 0)
    {
        return Verdict::foreign("mte_mem", "FEAT_MTE");
    }

    // FEAT_HBC: BC.cond (bit 4 == 1, cond != 0b1111)
    if (word & 0xFF00_0010) == 0x5400_0010 && (word & 0x0F) != 0x0F {
        return Verdict::foreign("bc.cond", "FEAT_HBC");
    }

    // FEAT_TME: TCANCEL #imm16
    if (word & 0xFFE0_001F) == 0xD460_0000 {
        return Verdict::foreign("tcancel", "FEAT_TME");
    }

    // FEAT_MOPS: CPY* / SET*
    if (word & 0x3F20_0C00) == 0x1900_0400 {
        return Verdict::foreign("mops", "FEAT_MOPS");
    }

    // FEAT_LS64: LD64B / ST64B / ST64BV / ST64BV0
    if (word & 0xFFFF_FC00) == 0xF83F_D000
        || (word & 0xFFFF_FC00) == 0xF83F_9000
        || (word & 0xFFE0_FC00) == 0xF820_B000
        || (word & 0xFFE0_FC00) == 0xF820_A000
    {
        return Verdict::foreign("ls64", "FEAT_LS64");
    }

    // FEAT_FHM: FMLAL / FMLSL / FMLAL2 / FMLSL2 (vector & indexed)
    if (word & 0xBF60_FC00) == 0x0E20_EC00
        || (word & 0xBF60_FC00) == 0x2E20_CC00
        || ((word & 0x2000_0000) == 0 && (word & 0xBF80_B400) == 0x0F80_0000)
        || ((word & 0x2000_0000) != 0 && (word & 0xBF80_B400) == 0x2F80_8000)
    {
        return Verdict::foreign("fmlal", "FEAT_FHM");
    }

    // FEAT_BF16: BFDOT, BFMMLA, BFMLALB/T, BFCVT, BFCVTN/2
    if (word & 0xBFE0_FC00) == 0x2E40_FC00
        || (word & 0xBFC0_F400) == 0x0F40_F000
        || (word & 0xFFE0_FC00) == 0x6E40_EC00
        || (word & 0xBFE0_FC00) == 0x2EC0_FC00
        || (word & 0xBFC0_B400) == 0x0FC0_B000
        || (word & 0xFFFF_FC00) == 0x1E63_4000
        || (word & 0xBFFF_FC00) == 0x0EA1_6800
    {
        return Verdict::foreign("bf16", "FEAT_BF16");
    }

    // FEAT_I8MM: SMMLA, UMMLA, USMMLA, USDOT, SUDOT
    if (word & 0xFFE0_FC00) == 0x4E80_A400
        || (word & 0xFFE0_FC00) == 0x6E80_A400
        || (word & 0xFFE0_FC00) == 0x4E80_AC00
        || (word & 0xBFE0_FC00) == 0x0E80_9C00
        || (word & 0xBFC0_F400) == 0x0F80_F000
        || (word & 0xBFC0_F400) == 0x0F00_F000
    {
        return Verdict::foreign("i8mm", "FEAT_I8MM");
    }

    // FEAT_SVE / FEAT_SME (op0 = 0b0010, bits[28:25] == 0b0010 -> bits[31:25] & 0x1E == 0x04)
    if (word & 0x1E00_0000) == 0x0400_0000 {
        return Verdict::foreign("sve/sme", "FEAT_SVE_OR_SME");
    }

    // Unallocated top-level encoding groups (op0 = 0b0000 except UDF 0x0000_xxxx, op0 = 0b0001, or 0xFFFF_FFFF)
    if word == 0xFFFF_FFFF
        || ((word & 0x1E00_0000) == 0x0000_0000 && (word & 0xFFFF_0000) != 0x0000_0000)
        || (word & 0x1E00_0000) == 0x0200_0000
    {
        return Verdict { status: VerdictKind::Unknown, name: "unknown", feature: Some("UNKNOWN_ENCODING"), requires: None };
    }

    Verdict::native("a64", None)
}

#[inline]
pub fn is_non_hint_pauth(word: u32) -> bool {
    // Fixed-register FEAT_PAuth_LR auth forms lowered under plain-pointer ABI:
    // AUTIA171615 (0xDAC1_BBFE) / AUTIB171615 (0xDAC1_BFFE)
    if word == 0xDAC1_BBFE || word == 0xDAC1_BFFE {
        return true;
    }
    // Data-processing 1-source PAC*/AUT*/XPAC* (exact forms in instructions.py)
    let reg_op = word & 0xFFFF_FC00;
    if matches!(
        reg_op,
        0xDAC1_0000 | 0xDAC1_0400 | 0xDAC1_0800 | 0xDAC1_0C00
        | 0xDAC1_1000 | 0xDAC1_1400 | 0xDAC1_1800 | 0xDAC1_1C00
    ) {
        return true;
    }
    let zero_op = word & 0xFFFF_FFE0;
    if matches!(
        zero_op,
        0xDAC1_23E0 | 0xDAC1_27E0 | 0xDAC1_2BE0 | 0xDAC1_2FE0
        | 0xDAC1_33E0 | 0xDAC1_37E0 | 0xDAC1_3BE0 | 0xDAC1_3FE0
        | 0xDAC1_43E0 | 0xDAC1_47E0
    ) {
        return true;
    }
    // PACGA (0x9AC0_3000)
    if (word & 0xFFE0_FC00) == 0x9AC0_3000 {
        return true;
    }
    // BRAAZ/BRABZ, BLRAAZ/BLRABZ, RETAA/RETAB, ERETAA/ERETAB, BRAA/BRAB, BLRAA/BLRAB
    // Note: key A vs key B is bit 10 (0x0000_0400)!
    if (word & 0xFFFF_F81F) == 0xD61F_081F
        || (word & 0xFFFF_F81F) == 0xD63F_081F
        || (word & 0xFFFF_FBFF) == 0xD65F_0BFF
        || (word & 0xFFFF_FBFF) == 0xD69F_0BFF
        || (word & 0xFFFF_F800) == 0xD71F_0800
        || (word & 0xFFFF_F800) == 0xD73F_0800
    {
        return true;
    }
    // LDRAA / LDRAB (0xF820_0400, mask 0xFF20_0400)
    if (word & 0xFF20_0400) == 0xF820_0400 {
        return true;
    }
    false
}

/// Equal-width plain-pointer PAuth lowering (mirrors `arm64_lowering/instructions.py`).
/// Returns `Ok(Some(replacement))` if edited, `Ok(None)` if not PAuth, or `Err(reason)` if rejected (e.g. PACGA, ERETAA).
pub fn lower_pauth_plain(word: u32) -> Result<Option<u32>, &'static str> {
    if !is_non_hint_pauth(word) {
        return Ok(None);
    }
    // PACGA -> rejected under default plain-pointer policy
    if (word & 0xFFE0_FC00) == 0x9AC0_3000 {
        return Err("pacga_rejected");
    }
    // ERETAA / ERETAB -> privileged, rejected
    if (word & 0xFFFF_FBFF) == 0xD69F_0BFF {
        return Err("ereta_rejected");
    }
    // PAC*/AUT*/XPAC* + AUTIA171615/AUTIB171615 -> NOP
    if word == 0xDAC1_BBFE || word == 0xDAC1_BFFE || (word & 0xFFFF_8000) == 0xDAC1_0000 {
        return Ok(Some(encode::NOP));
    }
    // RETAA / RETAB -> RET
    if (word & 0xFFFF_FBFF) == 0xD65F_0BFF {
        return Ok(Some(encode::RET));
    }
    // BRAAZ / BRABZ / BRAA / BRAB -> BR Xn
    if (word & 0xFFFF_F81F) == 0xD61F_081F || (word & 0xFFFF_F800) == 0xD71F_0800 {
        let rn = (word >> 5) & 31;
        return Ok(Some(0xD61F_0000 | (rn << 5)));
    }
    // BLRAAZ / BLRABZ / BLRAA / BLRAB -> BLR Xn
    if (word & 0xFFFF_F81F) == 0xD63F_081F || (word & 0xFFFF_F800) == 0xD73F_0800 {
        let rn = (word >> 5) & 31;
        return Ok(Some(0xD63F_0000 | (rn << 5)));
    }
    // LDRAA / LDRAB Xt, [Xn, #simm10*8]{!} -> LDR Xt, [Xn, #simm9]{!} or LDUR / LDR unsigned
    if (word & 0xFF20_0400) == 0xF820_0400 {
        let s = (word >> 22) & 1;
        let imm9 = (word >> 12) & 0x1FF;
        let w = (word >> 11) & 1;
        let rn = (word >> 5) & 31;
        let rt = word & 31;
        let raw10 = ((s << 9) | imm9) as i32;
        let signed10 = if (raw10 & 0x200) != 0 { raw10 - 0x400 } else { raw10 };
        let byte_off = signed10 * 8;
        if w != 0 {
            if rt == rn && rn != 31 {
                return Err("ldra_writeback_overlap");
            }
            if (-256..=255).contains(&byte_off) {
                // LDR Xt, [Xn, #byte_off]! (pre-indexed)
                return Ok(Some(0xF840_0C00 | (((byte_off as u32) & 0x1FF) << 12) | (rn << 5) | rt));
            }
            return Err("ldra_writeback_offset_out_of_range");
        } else if byte_off >= 0 && byte_off <= 32760 && (byte_off & 7) == 0 {
            // LDR Xt, [Xn, #byte_off] (unsigned scaled)
            return Ok(Some(0xF940_0000 | (((byte_off as u32) / 8) << 10) | (rn << 5) | rt));
        } else if (-256..=255).contains(&byte_off) {
            // LDUR Xt, [Xn, #byte_off]
            return Ok(Some(0xF840_0000 | (((byte_off as u32) & 0x1FF) << 12) | (rn << 5) | rt));
        } else {
            return Err("ldra_offset_out_of_range");
        }
    }
    Err("unsupported_pauth")
}

/// Control-flow classification for CFG code proof and exclusive-state analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    Fallthrough,
    DirectBranch(u64),
    CondBranch(u64),
    DirectCall(u64),
    IndirectCall,
    IndirectBranch,
    ReturnOrStop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExclusiveOp {
    None,
    LoadExclusive,
    EndExclusive,
}

pub fn decode_exclusive(word: u32) -> ExclusiveOp {
    // CLREX: 0xD503_305F | (CRm << 8)
    if (word & 0xFFFF_F0FF) == 0xD503_305F {
        return ExclusiveOp::EndExclusive;
    }
    // Load/Store Exclusive single (C4.1.4: bits[29:24]==001000, o2=0, o1=0):
    //   L=1 (0x0840_0000): LDXR/LDAXR (rs==31, rt2==31)
    //   L=0 (0x0800_0000): STXR/STLXR (rt2==31)
    if (word & 0x3FA0_0000) == 0x0800_0000 {
        let l = (word >> 22) & 1;
        let rs = (word >> 16) & 31;
        let rt2 = (word >> 10) & 31;
        if l != 0 {
            if rs == 31 && rt2 == 31 {
                return ExclusiveOp::LoadExclusive;
            }
        } else if rt2 == 31 {
            return ExclusiveOp::EndExclusive;
        }
        return ExclusiveOp::None;
    }
    // Load/Store Exclusive pair (C4.1.4: size=10/11, bits[29:24]==001000, o2=0, o1=1):
    //   L=1: LDXP/LDAXP (rs==31), L=0: STXP/STLXP
    if (word & 0xBFA0_0000) == 0x8820_0000 {
        let l = (word >> 22) & 1;
        let rs = (word >> 16) & 31;
        if l != 0 {
            if rs == 31 {
                return ExclusiveOp::LoadExclusive;
            }
        } else {
            return ExclusiveOp::EndExclusive;
        }
        return ExclusiveOp::None;
    }
    // Exception-generating instructions terminate local exclusive monitor:
    // SVC / HVC / SMC / BRK / HLT / UDF
    if (word & 0xFFE0_001F) == 0xD400_0001
        || (word & 0xFFE0_001F) == 0xD400_0002
        || (word & 0xFFE0_001F) == 0xD400_0003
        || (word & 0xFFE0_001F) == 0xD420_0000
        || (word & 0xFFE0_001F) == 0xD440_0000
        || (word & 0xFFFF_0000) == 0x0000_0000
    {
        return ExclusiveOp::EndExclusive;
    }
    ExclusiveOp::None
}

/// True for explicit Load-Exclusive / Store-Exclusive (single or pair) and `CLREX` words.
#[inline]
pub fn is_exclusive_access_word(word: u32) -> bool {
    if (word & 0xFFFF_F0FF) == 0xD503_305F {
        return true;
    }
    if (word & 0x3FA0_0000) == 0x0800_0000 {
        let l = (word >> 22) & 1;
        let rs = (word >> 16) & 31;
        let rt2 = (word >> 10) & 31;
        return (l != 0 && rs == 31 && rt2 == 31) || (l == 0 && rt2 == 31);
    }
    if (word & 0xBFA0_0000) == 0x8820_0000 {
        let l = (word >> 22) & 1;
        let rs = (word >> 16) & 31;
        return l == 0 || rs == 31;
    }
    false
}

pub fn decode_flow(word: u32, pc: u64) -> Flow {
    // B imm26
    if (word & 0xFC00_0000) == 0x1400_0000 {
        let mut imm = (word & 0x03FF_FFFF) as i64;
        if (imm & 0x0200_0000) != 0 { imm -= 0x0400_0000; }
        return Flow::DirectBranch(pc.wrapping_add((imm * 4) as u64));
    }
    // BL imm26
    if (word & 0xFC00_0000) == 0x9400_0000 {
        let mut imm = (word & 0x03FF_FFFF) as i64;
        if (imm & 0x0200_0000) != 0 { imm -= 0x0400_0000; }
        return Flow::DirectCall(pc.wrapping_add((imm * 4) as u64));
    }
    // B.cond (bit 4 == 0) or BC.cond (bit 4 == 1, cond != 0xF) imm19
    if (word & 0xFF00_0000) == 0x5400_0000 && ((word & 0x10) == 0 || (word & 0x0F) != 0x0F) {
        let mut imm = ((word >> 5) & 0x7FFFF) as i64;
        if (imm & 0x40000) != 0 { imm -= 0x80000; }
        return Flow::CondBranch(pc.wrapping_add((imm * 4) as u64));
    }
    // CBZ / CBNZ imm19
    if (word & 0x7E00_0000) == 0x3400_0000 {
        let mut imm = ((word >> 5) & 0x7FFFF) as i64;
        if (imm & 0x40000) != 0 { imm -= 0x80000; }
        return Flow::CondBranch(pc.wrapping_add((imm * 4) as u64));
    }
    // TBZ / TBNZ imm14
    if (word & 0x7E00_0000) == 0x3600_0000 {
        let mut imm = ((word >> 5) & 0x3FFF) as i64;
        if (imm & 0x2000) != 0 { imm -= 0x4000; }
        return Flow::CondBranch(pc.wrapping_add((imm * 4) as u64));
    }
    // RET / RETAA / RETAB / ERET / ERETAA / ERETAB / DRPS / HVC / SMC / BRK / HLT / TCANCEL / UDF
    if (word & 0xFFFF_FC1F) == 0xD65F_0000
        || (word & 0xFFFF_FBFF) == 0xD65F_0BFF
        || word == 0xD69F_03E0
        || word == 0xD6BF_03E0
        || (word & 0xFFFF_FBFF) == 0xD69F_0BFF
        || (word & 0xFFE0_001F) == 0xD400_0002
        || (word & 0xFFE0_001F) == 0xD400_0003
        || (word & 0xFFE0_001F) == 0xD420_0000
        || (word & 0xFFE0_001F) == 0xD440_0000
        || (word & 0xFFE0_001F) == 0xD460_0000
        || (word & 0xFFFF_0000) == 0x0000_0000
    {
        return Flow::ReturnOrStop;
    }
    // BLR / BLRAA* / BLRAB*
    if (word & 0xFFFF_FC1F) == 0xD63F_0000
        || (word & 0xFFFF_F81F) == 0xD63F_081F
        || (word & 0xFFFF_F800) == 0xD73F_0800
    {
        return Flow::IndirectCall;
    }
    // BR / BRAA* / BRAB*
    if (word & 0xFFFF_FC1F) == 0xD61F_0000
        || (word & 0xFFFF_F81F) == 0xD61F_081F
        || (word & 0xFFFF_F800) == 0xD71F_0800
    {
        return Flow::IndirectBranch;
    }
    Flow::Fallthrough
}

/// Decode allocated complex arithmetic encodings for the classifier and both translators.
#[inline]
pub fn fcma_mnemonic(word: u32) -> Option<&'static str> {
    // FEAT_FCMA: FCADD / FCMLA (vector and indexed)
    if (word & 0xBF20_EC00) == 0x2E00_E400 {
        let q = (word >> 30) & 1;
        let sz = (word >> 22) & 3;
        if sz != 0 && !(sz == 3 && q == 0) {
            return Some("fcadd");
        }
    }
    if (word & 0xBF20_E400) == 0x2E00_C400 {
        let q = (word >> 30) & 1;
        let sz = (word >> 22) & 3;
        if sz != 0 && !(sz == 3 && q == 0) {
            return Some("fcmla");
        }
    }
    if (word & 0xBF00_9400) == 0x2F00_1000 {
        let q = (word >> 30) & 1;
        let sz = (word >> 22) & 3;
        let lbit = (word >> 21) & 1;
        let mbit = (word >> 20) & 1;
        let hbit = (word >> 11) & 1;
        if (sz == 1 && mbit == 0 && (q == 1 || hbit == 0)) || (sz == 2 && q == 1 && lbit == 0) {
            return Some("fcmla");
        }
    }
    None
}
