// SPDX-License-Identifier: BSD-2-Clause-Patent
//! What the pinned decoders say about one A64 instruction word.
//!
//! The classes come from the decision tables (`tables`), which record what
//! Capstone and LLVM answered for every word. Operand values are read from the
//! encoding here; for each such field the table generator rendered the text it
//! expected from the same field and compared it with the decoder's output for
//! every word, and the table header carries sample values that the tests of
//! this module read back.

use std::sync::OnceLock;

use crate::tables::{sm8250_table, walk_table, writes_table, Table};

/// How the control-flow walk treats a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    /// No decoder the walk trusts decodes it, or it is a transaction instruction.
    Undecodable,
    Straight,
    /// `add sp, sp, #imm`: a call's stack cleanup still counts as following the call.
    AddSp,
    Udf,
    Branch,
    Call,
    /// `b.cond` and `bc.cond`.
    Conditional,
    /// `cbz`, `cbnz`, `tbz`, `tbnz`.
    CompareBranch,
    /// `ret`, `retaa`, `retab`, `eret`, `brk`, `hlt`.
    Stop,
    /// `br`, `braa`, `braaz`, `brab`, `brabz`.
    Indirect,
    /// `blr`, `blraa`, `blraaz`, `blrab`, `blrabz`.
    IndirectCall,
}

const FLOWS: [(Flow, &str); 11] = [
    (Flow::Undecodable, "undecodable"), (Flow::Straight, "straight"), (Flow::AddSp, "add_sp"),
    (Flow::Udf, "udf"), (Flow::Branch, "b"), (Flow::Call, "bl"), (Flow::Conditional, "bcond"),
    (Flow::CompareBranch, "cbz"), (Flow::Stop, "stop"), (Flow::Indirect, "indirect"),
    (Flow::IndirectCall, "call_indirect"),
];

impl Flow {
    /// A call: the instruction after it is reached only if the callee returns.
    pub fn is_call(self) -> bool {
        matches!(self, Flow::Call | Flow::IndirectCall)
    }
    /// A direct transfer whose target the encoding holds.
    pub fn is_direct(self) -> bool {
        matches!(self, Flow::Branch | Flow::Call | Flow::Conditional | Flow::CompareBranch)
    }
    /// Ends a straight-line run for the gap search: a stop, `udf`, an indirect branch or `b`.
    pub fn ends_run(self) -> bool {
        matches!(self, Flow::Stop | Flow::Udf | Flow::Indirect | Flow::Branch)
    }
}

/// The exact operand forms the walk looks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    None,
    /// `adr xN, #label`.
    Adr,
    /// `adrp xN, #page`.
    Adrp,
    /// `add xN, xN, #imm[, lsl #12]` with N below 31.
    AddSameImmediate,
    /// `ldrsw x16, [x17, x16, lsl #2]`.
    DispatchLoad,
    /// `add x16, x17, x16`.
    DispatchAdd,
    /// `br x16`.
    DispatchBranch,
    /// `csel x16, x16, xzr, ls` or `csneg x16, x16, xzr, ls`.
    ClampSelect,
    /// `cmp x16, #imm[, lsl #12]`.
    CompareIndexImmediate,
    /// `cmp x16, xM` (xzr included).
    CompareIndexRegister,
    /// `mov <w or x register>, #<non-negative constant>`.
    MoveConstant,
    /// The SVE address-generation `adr`, which has no label.
    AdrWithoutLabel,
}

const FORMS: [(Form, &str); 12] = [
    (Form::None, "none"), (Form::Adr, "adr"), (Form::Adrp, "adrp"), (Form::AddSameImmediate, "add_x_imm"),
    (Form::DispatchLoad, "ldrsw_dispatch"), (Form::DispatchAdd, "add_dispatch"), (Form::DispatchBranch, "br_x16"),
    (Form::ClampSelect, "clamp_select"), (Form::CompareIndexImmediate, "cmp_x16_imm"),
    (Form::CompareIndexRegister, "cmp_x16_reg"), (Form::MoveConstant, "mov_const"),
    (Form::AdrWithoutLabel, "adr_other"),
];

/// A word's part in a load-exclusive/store-exclusive sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exclusive {
    None,
    /// A load-exclusive: a reservation is live after it.
    Load,
    /// A store-exclusive, `clrex` or an exception-generating instruction.
    End,
}

const EXCLUSIVES: [(Exclusive, &str); 3] = [(Exclusive::None, "none"), (Exclusive::Load, "load"), (Exclusive::End, "end")];

struct WalkView {
    table: &'static Table,
    pac_names: Vec<&'static str>,
}

fn expect_legend(table: &Table, field: &str, wanted: &[&str]) {
    assert!(table.legend(field) == wanted, "the {field} legend of an embedded table differs from this build");
}

fn walk_view() -> &'static WalkView {
    static VIEW: OnceLock<WalkView> = OnceLock::new();
    VIEW.get_or_init(|| {
        let table = walk_table();
        assert!(table.header("layout").eq(["flow:4 form:4 exclusive:2 pac-name:8"]), "unexpected walk table layout");
        expect_legend(table, "flow", &FLOWS.map(|(_, name)| name));
        expect_legend(table, "form", &FORMS.map(|(_, name)| name));
        expect_legend(table, "exclusive", &EXCLUSIVES.map(|(_, name)| name));
        WalkView { table, pac_names: table.legend("pac-name") }
    })
}

/// How the walk's decoder sees one word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seen(u32);

impl Seen {
    #[inline]
    pub fn of(word: u32) -> Seen {
        Seen(walk_view().table.lookup(word))
    }
    #[inline]
    pub fn flow(self) -> Flow {
        FLOWS[(self.0 & 15) as usize].0
    }
    #[inline]
    pub fn form(self) -> Form {
        FORMS[(self.0 >> 4 & 15) as usize].0
    }
    #[inline]
    pub fn exclusive(self) -> Exclusive {
        EXCLUSIVES[(self.0 >> 8 & 3) as usize].0
    }
    #[inline]
    pub fn decoded(self) -> bool {
        self.flow() != Flow::Undecodable
    }
    /// The decoder's mnemonic when it starts with `pac`, `aut`, `xpac`, `bra`, `blra`, `reta` or `ldra`.
    pub fn pac_name(self) -> Option<&'static str> {
        match self.0 >> 10 {
            0 => None,
            index => Some(walk_view().pac_names[index as usize]),
        }
    }
}

/// General registers and flags one word writes; `None` when the effect is unknown.
///
/// Bits 0-30 stand for x0-x30 (a write to the W view counts) and bit 31 for NZCV.
pub fn writes(word: u32) -> Option<u32> {
    struct View {
        table: &'static Table,
        values: Vec<Option<u32>>,
    }
    static VIEW: OnceLock<View> = OnceLock::new();
    let view = VIEW.get_or_init(|| {
        let table = writes_table();
        assert!(table.header("layout").eq(["value:16"]), "unexpected writes table layout");
        let values = table.legend("value").iter().map(|text| {
            let mask = u64::from_str_radix(text, 16).expect("writes legend value");
            assert!(mask >> 33 == 0, "writes legend value is too wide");
            (mask >> 32 != 0).then_some(mask as u32)
        }).collect();
        View { table, values }
    });
    view.values[view.table.lookup(word) as usize]
}

pub const NZCV: u32 = 1 << 31;

/// Whether a target CPU can run a word, as the table for that target records it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetStatus {
    Native,
    Foreign(&'static str),
    Privileged,
    Unknown,
    /// The system-instruction class, which the EL0 allow-list classifies.
    System,
}

/// The `sm8250-kryo585` verdict for a word outside the system-instruction class.
pub fn sm8250_status(word: u32) -> TargetStatus {
    struct View {
        table: &'static Table,
        features: Vec<&'static str>,
    }
    static VIEW: OnceLock<View> = OnceLock::new();
    let view = VIEW.get_or_init(|| {
        let table = sm8250_table();
        assert!(table.header("layout").eq(["status:3 feature:8"]), "unexpected target table layout");
        expect_legend(table, "status", &["native", "foreign", "privileged", "unknown", "system"]);
        View { table, features: table.legend("feature") }
    });
    let leaf = view.table.lookup(word);
    match leaf & 7 {
        0 => TargetStatus::Native,
        1 => TargetStatus::Foreign(view.features[(leaf >> 3) as usize]),
        2 => TargetStatus::Privileged,
        3 => TargetStatus::Unknown,
        _ => TargetStatus::System,
    }
}

fn sign_extend(value: u64, bits: u32) -> u64 {
    (((value << (64 - bits)) as i64) >> (64 - bits)) as u64
}

/// Target of a direct transfer at `pc`. Like the decoder, this wraps at 2^64.
pub fn branch_target(word: u32, pc: u64, flow: Flow) -> u64 {
    let offset = match flow {
        Flow::Branch | Flow::Call => sign_extend(u64::from(word & 0x03FF_FFFF), 26),
        // tbz and tbnz hold fourteen bits; cbz, cbnz and the conditional branches nineteen.
        Flow::CompareBranch if word & 0x7E00_0000 == 0x3600_0000 => sign_extend(u64::from(word >> 5 & 0x3FFF), 14),
        _ => sign_extend(u64::from(word >> 5 & 0x7_FFFF), 19),
    };
    pc.wrapping_add(offset.wrapping_mul(4))
}

fn adr_offset(word: u32) -> u64 {
    sign_extend(u64::from(word >> 5 & 0x7_FFFF) << 2 | u64::from(word >> 29 & 3), 21)
}

/// The address `adr` forms at `pc`.
pub fn adr_target(word: u32, pc: u64) -> u64 {
    pc.wrapping_add(adr_offset(word))
}

/// The page address `adrp` forms at `pc`.
pub fn adrp_page(word: u32, pc: u64) -> u64 {
    (pc & !0xFFF).wrapping_add(adr_offset(word) << 12)
}

/// Destination register of `adr`, `adrp`, `add xN, xN, #imm` and `mov`.
pub fn rd(word: u32) -> u32 {
    word & 31
}

/// Second source register of `cmp x16, xM`.
pub fn rm(word: u32) -> u32 {
    word >> 16 & 31
}

/// The twelve-bit immediate of `add` or `cmp`, with its optional `lsl #12` applied.
pub fn shifted_immediate(word: u32) -> u64 {
    u64::from(word >> 10 & 0xFFF) << if word >> 22 & 1 != 0 { 12 } else { 0 }
}

/// Whether `add xN, xN, #imm` carries `lsl #12`.
pub fn immediate_is_shifted(word: u32) -> bool {
    word >> 22 & 1 != 0
}

fn ones(count: u32) -> u64 {
    if count >= 64 { u64::MAX } else { (1u64 << count) - 1 }
}

/// DecodeBitMasks of a logical immediate (Arm DDI 0487, shared pseudocode).
fn logical_immediate(n: u32, imms: u32, immr: u32, width: u32) -> Option<u64> {
    let combined = n << 6 | (!imms & 0x3F);
    if combined == 0 {
        return None;
    }
    let length = 31 - combined.leading_zeros();
    let size = 1u32 << length;
    if length < 1 || size > width {
        return None;
    }
    let (levels, s, r) = (size - 1, imms & (size - 1), immr & (size - 1));
    if s == levels {
        return None;
    }
    let mut pattern = ones(s + 1);
    if r != 0 {
        pattern = (pattern >> r | pattern << (size - r)) & ones(size);
    }
    let mut value = 0u64;
    let mut at = 0;
    while at < width {
        value |= pattern << at;
        at += size;
    }
    Some(value)
}

/// (register, register width, constant) of a `Form::MoveConstant` word.
pub fn move_constant(word: u32) -> Option<(u32, u32, u64)> {
    let width = if word >> 31 != 0 { 64 } else { 32 };
    let immediate = u64::from(word >> 5 & 0xFFFF) << (16 * (word >> 21 & 3));
    let value = if word & 0x7F80_0000 == 0x5280_0000 {
        immediate                                   // MOVZ
    } else if word & 0x7F80_0000 == 0x1280_0000 {
        !immediate & ones(width)                    // MOVN
    } else if word & 0x7F80_03E0 == 0x3200_03E0 {
        logical_immediate(word >> 22 & 1, word >> 10 & 0x3F, word >> 16 & 0x3F, width)?    // ORR with the zero register
    } else {
        return None;
    };
    Some((word & 31, width, value))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The address the generator decoded every word at.
    const SCAN_PC: u64 = 0x4000_0000;

    #[test]
    fn tables_cover_every_word_and_agree_with_their_recorded_counts() {
        let table = walk_table();
        assert_eq!(table.count(0, 0, |_| true), 1 << 32);
        for (field, shift, width) in [("flow", 0, 15u32), ("form", 4, 15)] {
            for entry in table.header("count").filter(|entry| entry.starts_with(field)) {
                let parts: Vec<&str> = entry.split(' ').collect();
                let (index, words): (u32, u64) = (parts[1].parse().unwrap(), parts[2].parse().unwrap());
                assert_eq!(table.count(0, 0, |leaf| leaf >> shift & width == index), words, "{entry}");
            }
        }
        assert_eq!(writes_table().count(0, 0, |_| true), 1 << 32);
        assert_eq!(sm8250_table().count(0, 0, |_| true), 1 << 32);
    }

    #[test]
    fn forms_are_exactly_the_encodings_the_field_readers_assume() {
        let table = walk_table();
        let form = |wanted: Form| move |leaf: u32| FORMS[(leaf >> 4 & 15) as usize].0 == wanted;
        // (form, mask, value, registers excluded by name): every word of the encoding has the form, and no other word.
        let exact: [(Form, u32, u32); 9] = [
            (Form::Adr, 0x9F00_0000, 0x1000_0000),
            (Form::Adrp, 0x9F00_0000, 0x9000_0000),
            (Form::DispatchLoad, u32::MAX, 0xB8B0_7A30),
            (Form::DispatchAdd, u32::MAX, 0x8B10_0230),
            (Form::DispatchBranch, u32::MAX, 0xD61F_0200),
            (Form::CompareIndexImmediate, 0xFF80_03FF, 0xF100_021F),
            (Form::CompareIndexRegister, 0xFFE0_FFFF, 0xEB00_021F),
            (Form::ClampSelect, 0xBFFF_F3FF, 0x9A9F_9210),
            (Form::AdrWithoutLabel, 0xFF20_F000, 0x0420_A000),
        ];
        for (wanted, mask, value) in exact {
            let inside = table.count(mask, value, form(wanted));
            let everywhere = table.count(0, 0, form(wanted));
            if wanted == Form::ClampSelect {
                // csel 0x9A9F9210 and csneg 0xDA9F9610 differ in bits 30 and 10 together.
                assert_eq!(everywhere, 2);
                assert!(Seen::of(0x9A9F_9210).form() == wanted && Seen::of(0xDA9F_9610).form() == wanted);
            } else if wanted == Form::AdrWithoutLabel {
                assert_eq!(inside, everywhere, "{wanted:?}");
            } else {
                assert_eq!(inside, 1u64 << mask.count_zeros(), "{wanted:?}");
                assert_eq!(inside, everywhere, "{wanted:?}");
            }
        }
        // add xN, xN, #imm[, lsl #12] for every N below 31: 31 registers, 2^13 immediates.
        assert_eq!(table.count(0, 0, form(Form::AddSameImmediate)), 31 << 13);
        for register in 0..31u32 {
            let value = 0x9100_0000 | register << 5 | register;
            assert_eq!(table.count(0xFF80_03FF, value, form(Form::AddSameImmediate)), 1 << 13);
        }
        // Every constant move is one of the three encodings move_constant reads.
        let moves = table.count(0, 0, form(Form::MoveConstant));
        let known = table.count(0x7F80_0000, 0x5280_0000, form(Form::MoveConstant))
            + table.count(0x7F80_0000, 0x1280_0000, form(Form::MoveConstant))
            + table.count(0x7F80_03E0, 0x3200_03E0, form(Form::MoveConstant));
        assert_eq!(moves, known);
    }

    #[test]
    fn field_readers_reproduce_the_operands_the_decoder_printed() {
        let table = walk_table();
        let mut checked = 0;
        for entry in table.header("vector") {
            let parts: Vec<&str> = entry.split(' ').collect();
            let number = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).unwrap();
            let (word, first, second) = (number(parts[1]) as u32, number(parts[2]), number(parts[3]));
            let seen = Seen::of(word);
            match parts[0] {
                "adr" => assert!(seen.form() == Form::Adr && adr_target(word, SCAN_PC) == first && u64::from(rd(word)) == second),
                "adrp" => assert!(seen.form() == Form::Adrp && adrp_page(word, SCAN_PC) == first && u64::from(rd(word)) == second),
                "add_x_imm" => assert!(seen.form() == Form::AddSameImmediate && shifted_immediate(word) == first
                                       && u64::from(rd(word)) == second),
                "cmp_x16_imm" => assert!(seen.form() == Form::CompareIndexImmediate && shifted_immediate(word) == first),
                "cmp_x16_reg" => assert!(seen.form() == Form::CompareIndexRegister && u64::from(rm(word)) == first),
                "mov_const" => {
                    let (register, width, value) = move_constant(word).unwrap();
                    assert!(seen.form() == Form::MoveConstant && value == first
                            && u64::from(width) << 8 | u64::from(register) == second, "{entry}");
                }
                other => panic!("unexpected vector {other}"),
            }
            checked += 1;
        }
        assert!(checked > 100, "the walk table carries too few operand vectors");
    }

    #[test]
    fn known_words_decode_as_the_walk_expects() {
        assert_eq!(Seen::of(0xD503_201F).flow(), Flow::Straight);                  // nop
        assert_eq!(Seen::of(0x1400_0001).flow(), Flow::Branch);
        assert_eq!(branch_target(0x17FF_FFFF, 0x1000, Flow::Branch), 0xFFC);
        assert_eq!(Seen::of(0x9400_0000).flow(), Flow::Call);
        assert_eq!(Seen::of(0x5400_0040).flow(), Flow::Conditional);
        assert_eq!(branch_target(0x5400_0040, 0x1000, Flow::Conditional), 0x1008);
        assert_eq!(Seen::of(0x3600_0020).flow(), Flow::CompareBranch);              // tbz w0, #0, +4
        assert_eq!(branch_target(0x3600_0020, 0x1000, Flow::CompareBranch), 0x1004);
        assert_eq!(Seen::of(0xD65F_0BFF).flow(), Flow::Stop);                       // retaa
        assert_eq!(Seen::of(0xD65F_0BFF).pac_name(), Some("retaa"));
        assert_eq!(Seen::of(0xD73F_0A00).flow(), Flow::IndirectCall);               // blraa x16, x0
        assert_eq!(Seen::of(0xD73F_0A00).pac_name(), Some("blraa"));
        assert_eq!(Seen::of(0x0000_0000).flow(), Flow::Udf);
        assert_eq!(Seen::of(0xFFFF_FFFF).flow(), Flow::Undecodable);
        assert_eq!(Seen::of(0x9100_43FF).flow(), Flow::AddSp);                      // add sp, sp, #0x10
        assert_eq!(Seen::of(0xC85F_7C20).exclusive(), Exclusive::Load);             // ldxr x0, [x1]
        assert_eq!(Seen::of(0xC803_7C20).exclusive(), Exclusive::End);              // stxr w3, x0, [x1]
        assert_eq!(Seen::of(0xD400_0001).exclusive(), Exclusive::End);              // svc #0
        assert_eq!(Seen::of(0xDAC1_BBFE).pac_name(), Some("autia171615"));
        assert_eq!(Seen::of(0xD590_0000).flow(), Flow::Straight);                   // tchangef (FEAT_S1POE2)
        assert_eq!(Seen::of(0x0020_1000).flow(), Flow::Straight);                   // Apple AMX
        assert_eq!(Seen::of(0xD503_307F).flow(), Flow::Undecodable);                // tcommit: never modeled
        // Capstone 5.0.6 reports cmp x16, #5 as writing x16 as well as the flags; the
        // table keeps that answer, because the walk it replaces relied on it.
        assert_eq!(writes(0xF100_161F), Some(NZCV | 1 << 16));
        assert_eq!(writes(0x5280_00B1), Some(1 << 17));
        assert_eq!(writes(0xD61F_0200), None);                                       // br x16: control flow
        assert_eq!(writes(0xFFFF_FFFF), None);
        assert_eq!(sm8250_status(0x1E7E_00A3), TargetStatus::Foreign("FEAT_JSCVT"));
        assert_eq!(sm8250_status(0xD940_8041), TargetStatus::Foreign("FEAT_LRCPC2"));
        assert_eq!(sm8250_status(0x9AC0_1020), TargetStatus::Foreign("FEAT_MTE"));
        assert_eq!(sm8250_status(0xD400_0002), TargetStatus::Privileged);
        assert_eq!(sm8250_status(0xD503_201F), TargetStatus::System);
        assert_eq!(sm8250_status(0x8B01_0000), TargetStatus::Native);
        assert_eq!(sm8250_status(0xFFFF_FFFF), TargetStatus::Unknown);
    }
}
