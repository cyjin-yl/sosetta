// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Lowering rules: one foreign instruction to target-native instructions.
//!
//! The original Python rules plus Rust-specific CSSC, FRINTTS and FCMA rules, shared by static translation
//! (`sosetta-cli`) and the real-time JIT (`sosetta-rt`). The contracts every
//! island body keeps (final state, the 128-byte red zone, no calls) are
//! documented there.

use crate::encode::{self as e, EncodeError, SysReg};

pub const FRAME: u32 = 0xA0; // 128 bytes of red zone kept clear, then 32 bytes of spill
pub const RED_ZONE: i32 = 128;
pub const VECTOR_SLOT: u32 = 0;
pub const PAIR_SLOT: u32 = 16;
/// Longest body any rule emits is 36 words (FJCVTZS with WZR destination).
pub const MAX_BODY_WORDS: usize = 48;

const GPR_SCRATCH: [u8; 4] = [16, 17, 15, 14];
const VECTOR_SCRATCH: [u8; 4] = [31, 30, 29, 28];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweringKind {
    Inline,
    Island,
}

impl LoweringKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            LoweringKind::Inline => "inline",
            LoweringKind::Island => "island",
        }
    }
}

/// `rules.Reject.reason`. `replacement_needs_*` has no variant: sm8250 has
/// every feature a replacement needs, so `lower` never raises it there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    SpRelativeAccessBelowRedZone,
    NoScratchRegister,
    InvalidBodyLength,
    BodyCapacity,
    InvalidLabel,
    Encoding,
}

impl RejectReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            RejectReason::SpRelativeAccessBelowRedZone => "sp_relative_access_below_red_zone",
            RejectReason::NoScratchRegister => "no_scratch_register",
            RejectReason::InvalidBodyLength => "invalid_lowering_body_length",
            RejectReason::BodyCapacity => "lowering_body_capacity_exceeded",
            RejectReason::InvalidLabel => "invalid_lowering_label",
            RejectReason::Encoding => "instruction_encoding_failed",
        }
    }
}

/// `rules.Lowering`; `words` is a fixed buffer so the type stays `no_std` and `Copy`.
#[derive(Debug, Clone, Copy)]
pub struct Lowering {
    pub rule: &'static str,
    pub feature: &'static str,
    pub kind: LoweringKind,
    pub strategy: &'static str,
    pub stack_bytes: u32,
    pub needs: &'static [&'static str],
    pub len: u8,
    pub words: [u32; MAX_BODY_WORDS],
}

impl Lowering {
    /// Validate public metadata before exposing bytes; never clamp a bad length.
    pub fn words(&self) -> Result<&[u32], RejectReason> {
        let len = self.len as usize;
        if len == 0 || (self.kind == LoweringKind::Inline && len != 1) {
            return Err(RejectReason::InvalidBodyLength);
        }
        self.words.get(..len).ok_or(RejectReason::InvalidBodyLength)
    }

    fn new(
        rule: &'static str,
        feature: &'static str,
        kind: LoweringKind,
        src: &[u32],
        strategy: &'static str,
        stack_bytes: u32,
        needs: &'static [&'static str],
    ) -> Result<Self, RejectReason> {
        if src.is_empty() || src.len() > MAX_BODY_WORDS ||
            (kind == LoweringKind::Inline && src.len() != 1) {
            return Err(RejectReason::InvalidBodyLength);
        }
        let mut words = [0u32; MAX_BODY_WORDS];
        for (slot, &word) in words.iter_mut().zip(src) { *slot = word; }
        Ok(Self { rule, feature, kind, strategy, stack_bytes, needs, len: src.len() as u8, words })
    }
}

fn encoded(word: Result<u32, EncodeError>) -> Result<u32, RejectReason> {
    word.map_err(|_| RejectReason::Encoding)
}
fn prefix(words: &[u32], len: usize) -> Result<&[u32], RejectReason> {
    words.get(..len).ok_or(RejectReason::InvalidBodyLength)
}
fn put(words: &mut [u32], index: usize, value: u32) -> Result<(), RejectReason> {
    *words.get_mut(index).ok_or(RejectReason::BodyCapacity)? = value;
    Ok(())
}

#[derive(Clone, Copy)]
enum Jump {
    B,
    BCond(u8),
    /// TBNZ Xt, #bit.
    Tbnz(u8, u8),
    /// CBNZ with (sf, Rt).
    Cbnz(u8, u8),
}

#[derive(Clone, Copy)]
enum Item {
    Word(u32),
    Jump(Jump, usize),
}

const LABELS: usize = 8;

/// Port of `rules._Body`: instruction list with forward labels for the short
/// branches in a body. Labels are small indices instead of Python's names.
struct Body {
    items: [Item; MAX_BODY_WORDS],
    len: usize,
    labels: [Option<usize>; LABELS],
    error: Option<RejectReason>,
}

impl Body {
    fn new() -> Self {
        Self { items: [Item::Word(0); MAX_BODY_WORDS], len: 0, labels: [None; LABELS], error: None }
    }
    // Preserve the first construction error. No partial body leaves words().
    fn append(&mut self, item: Item) {
        if self.error.is_some() { return; }
        match self.items.get_mut(self.len) {
            Some(slot) => { *slot = item; self.len += 1; }
            None => self.error = Some(RejectReason::BodyCapacity),
        }
    }
    fn add(&mut self, words: &[u32]) -> &mut Self {
        for &word in words { self.append(Item::Word(word)); }
        self
    }
    fn label(&mut self, name: usize) -> &mut Self {
        if self.error.is_none() {
            match self.labels.get_mut(name) {
                Some(slot @ None) => *slot = Some(self.len),
                _ => self.error = Some(RejectReason::InvalidLabel),
            }
        }
        self
    }
    fn jump(&mut self, make: Jump, name: usize) -> &mut Self {
        if self.error.is_none() && name >= LABELS {
            self.error = Some(RejectReason::InvalidLabel);
        }
        self.append(Item::Jump(make, name));
        self
    }
    fn words(&self) -> Result<([u32; MAX_BODY_WORDS], usize), RejectReason> {
        if let Some(error) = self.error { return Err(error); }
        if self.len == 0 { return Err(RejectReason::InvalidBodyLength); }
        let items = self.items.get(..self.len).ok_or(RejectReason::BodyCapacity)?;
        let mut out = [0u32; MAX_BODY_WORDS];
        for (index, (slot, item)) in out.iter_mut().zip(items).enumerate() {
            *slot = match *item {
                Item::Word(word) => word,
                Item::Jump(make, name) => {
                    let label = self.labels.get(name).copied().flatten()
                        .filter(|&at| at <= self.len).ok_or(RejectReason::InvalidLabel)?;
                    let n = label as i32 - index as i32;
                    encoded(match make {
                        Jump::B => e::b_rel(n),
                        Jump::BCond(cond) => e::b_cond(cond, n),
                        Jump::Tbnz(rt, bit) => e::tbz(rt, bit, n, true),
                        Jump::Cbnz(sf, rt) => e::cbz(sf, rt, n, true),
                    })?
                }
            };
        }
        Ok((out, self.len))
    }
}

/// Port of `rules._scratch`: the first `N` pool registers not in `used` (a bit set).
fn pick_scratch<const N: usize>(pool: &[u8], used: u32) -> Result<[u8; N], RejectReason> {
    let mut out = [0u8; N];
    let mut got = 0usize;
    if N == 0 { return Ok(out); }
    for &r in pool {
        if used & (1u32 << r) == 0 {
            *out.get_mut(got).ok_or(RejectReason::NoScratchRegister)? = r;
            got += 1;
            if got == N {
                return Ok(out);
            }
        }
    }
    Err(RejectReason::NoScratchRegister)
}

/// Port of `rules._signed` for a `bits`-wide field.
fn signed(value: u32, bits: u32) -> i32 {
    if value >> (bits - 1) != 0 { value as i32 - (1i32 << bits) } else { value as i32 }
}

/// Port of `rules.lower(word, target)` for target `sm8250-kryo585`. That
/// target has none of the eight rule features, so every rule is tried in the
/// order of Python's `RULES`, and it has every feature a replacement needs
/// (FEAT_LRCPC, FEAT_FP, FEAT_AdvSIMD, FEAT_FP16), so the needs check never rejects.
pub fn lower_sm8250(word: u32) -> Result<Option<Lowering>, RejectReason> {
    if let Some(l) = lrcpc2(word)? {
        return Ok(Some(l));
    }
    if let Some(l) = jscvt(word)? {
        return Ok(Some(l));
    }
    if let Some(l) = flag_conversion(word)? {
        return Ok(Some(l));
    }
    if let Some(l) = flag_manipulation(word)? {
        return Ok(Some(l));
    }
    if let Some(l) = sha3(word)? {
        return Ok(Some(l));
    }
    if let Some(l) = sb(word)? {
        return Ok(Some(l));
    }
    if let Some(l) = ecv(word)? {
        return Ok(Some(l));
    }
    if word & 0xffbe_7c00 == 0x1e28_4000 {
        return scalar_frintts(word).map(Some);
    }
    if word & 0x9fbf_ec00 == 0x0e21_e800 && word & 0x4040_0000 != 0x0040_0000 {
        return vector_frintts(word).map(Some);
    }
    if let Some(rule) = crate::decode::fcma_mnemonic(word) {
        return fcma(word, rule).map(Some);
    }
    cssc(word)
}

// Python builds the name as ("stlur", "ldapur", "ldapurs", "ldapurs")[opc] + "bhwx"[size].
const LRCPC2_RULES: [[&str; 4]; 4] = [
    ["stlurb", "stlurh", "stlurw", "stlurx"],
    ["ldapurb", "ldapurh", "ldapurw", "ldapurx"],
    ["ldapursb", "ldapursh", "ldapursw", "ldapursx"],
    ["ldapursb", "ldapursh", "ldapursw", "ldapursx"],
];

/// Port of `rules._lrcpc2` (FEAT_LRCPC2: LDAPUR* / STLUR*).
fn lrcpc2(word: u32) -> Result<Option<Lowering>, RejectReason> {
    if word & 0x3F20_0C00 != 0x1900_0000 {
        return Ok(None);
    }
    let (size, opc) = ((word >> 30) as u8, (word >> 22 & 3) as u8);
    if (opc == 2 && size == 3) || (opc == 3 && size >= 2) {
        return Ok(None);
    }
    let offset = signed(word >> 12 & 0x1FF, 9);
    let (rn, rt) = ((word >> 5 & 31) as u8, (word & 31) as u8);
    let (store, is_signed) = (opc == 0, opc >= 2);
    let rule = LRCPC2_RULES[opc as usize][size as usize];
    let needs: &'static [&'static str] = if store { &[] } else { &["FEAT_LRCPC"] };
    let access: fn(u8, u8, u8) -> Result<u32, EncodeError> = if store { e::stlr } else { e::ldapr };
    let island = |words: &[u32], strategy, stack| {
        Lowering::new(rule, "FEAT_LRCPC2", LoweringKind::Island, words, strategy, stack, needs)
    };

    let extend = if is_signed && rt != 31 { Some(encoded(e::sign_extend(rt, rt, 8 << size, opc == 2))?) } else { None };
    if offset == 0 && extend.is_none() {
        let words = [encoded(access(size, rt, rn))?];
        return Ok(Some(Lowering::new(rule, "FEAT_LRCPC2", LoweringKind::Inline, &words, "same_address", 0, needs)?));
    }
    if !store && rt != 31 {
        // The destination is dead before the load, so it can hold the address.
        let mut words = [0u32; 3];
        let mut n = 0;
        if offset != 0 {
            put(&mut words, n, encoded(e::add_imm(rt, rn, offset, 1))?)?;
            n += 1;
        }
        put(&mut words, n, encoded(e::ldapr(size, rt, if offset != 0 { rt } else { rn }))?)?;
        n += 1;
        if let Some(x) = extend {
            put(&mut words, n, x)?;
            n += 1;
        }
        return Ok(Some(island(prefix(&words, n)?, "destination_as_address", 0)?));
    }
    if rn != 31 && (rt != rn || rt == 31) {
        let words = [encoded(e::add_imm(rn, rn, offset, 1))?, encoded(access(size, rt, rn))?, encoded(e::add_imm(rn, rn, -offset, 1))?];
        return Ok(Some(island(&words, "base_adjust", 0)?));
    }
    if rn == 31 && offset < -RED_ZONE {
        // The access would land in the frame this body is about to use.
        return Err(RejectReason::SpRelativeAccessBelowRedZone);
    }
    let [scratch] = pick_scratch::<1>(&GPR_SCRATCH, 1 << rt | 1 << rn)?;
    let (base, delta) = if rn == 31 { (31, FRAME as i32 + offset) } else { (rn, offset) };
    let words = [
        encoded(e::add_imm(31, 31, -(FRAME as i32), 1))?,
        encoded(e::str_sp(scratch, PAIR_SLOT))?,
        encoded(e::add_imm(scratch, base, delta, 1))?,
        encoded(access(size, rt, scratch))?,
        encoded(e::ldr_sp(scratch, PAIR_SLOT))?,
        encoded(e::add_imm(31, 31, FRAME as i32, 1))?,
    ];
    Ok(Some(island(&words, "stack_scratch", FRAME)?))
}

/// FRINT{32,64}{Z,X} on an S or D register. FCVTZS into ZR contributes
/// the cumulative IOC/IXC/IDC flags. FRINTZ/I preserves the sign of zero.
/// The exponent check maps both invalid results and the valid negative
/// endpoint to the same floating point bit pattern without touching NZCV.
fn scalar_frintts(word: u32) -> Result<Lowering, RejectReason> {
    let rn = (word >> 5 & 31) as u8;
    let rd = (word & 31) as u8;
    let double = (word >> 22 & 1) as u8;
    let wide = (word >> 16) & 1;
    let current = word & (1 << 15) != 0;
    let rule = match (wide, current) {
        (0, false) => "frint32z", (0, true) => "frint32x",
        (_, false) => "frint64z", (_, true) => "frint64x",
    };
    let s = GPR_SCRATCH[0];
    let (frac, width, bias) = if double != 0 { (52, 11, 1023) } else { (23, 8, 127) };
    let limit = bias + 31 + 32 * wide;
    let min_top = 0x8000 | ((limit as u16) << (15 - width));
    let size = u32::from(double) << 22;
    let transfer = size | u32::from(double) << 31;
    let fcvtzs = |src: u8| 0x1e38_001f | size | (wide << 31) | u32::from(src) << 5;
    let round = |base: u32, dst: u8| base | size | u32::from(rn) << 5 | u32::from(dst);
    let read = |src: u8| 0x1e26_0000 | transfer | u32::from(src) << 5 | u32::from(s);
    let write = 0x1e27_0000 | transfer | u32::from(s) << 5 | u32::from(rd);
    let negative_min = encoded(e::movz(s, min_top, 1 + 2 * double, double))?;
    let exponent = encoded(e::ubfx(s, s, frac, width, double))?;
    let subtract = encoded(e::add_imm(s, s, -(limit as i32), 0))?;
    let mut b = Body::new();
    b.add(&[encoded(e::str_sp_pre(s, -(FRAME as i32)))?]);
    if double == 1 && wide == 0 && current {
        // Only D -> 32 can have fractions at the range boundary. Round
        // quietly before testing range, then raise IXC only on valid inputs,
        // including values that round to exactly -2^31. Keep Rn alive for
        // FRINTX even when Rd aliases it.
        const VALID: usize = 0;
        const INVALID: usize = 1;
        const DONE: usize = 2;
        let [t] = pick_scratch::<1>(&VECTOR_SCRATCH, (1 << rn) | (1 << rd))?;
        b.add(&[
            encoded(e::str_q_sp(t, PAIR_SLOT))?,
            round(0x1e27_c000, t), fcvtzs(t), read(t), exponent, subtract,
        ]).jump(Jump::Tbnz(s, 31), VALID)
          .add(&[
              read(t),
              encoded(e::eor_imm(s, s, 0xc000_0000_0000_0000, 1))?,
              encoded(e::eor_imm(s, s, 0x01e0_0000_0000_0000, 1))?,
          ]).jump(Jump::Cbnz(1, s), INVALID)
          .label(VALID).add(&[round(0x1e27_4000, rd)]).jump(Jump::B, DONE)
          .label(INVALID).add(&[negative_min, write])
          .label(DONE).add(&[encoded(e::ldr_q_sp(t, PAIR_SLOT))?]);
    } else {
        const DONE: usize = 0;
        b.add(&[
            fcvtzs(rn), round(if current { 0x1e27_c000 } else { 0x1e25_c000 }, rd),
            read(rd), exponent, subtract,
        ]).jump(Jump::Tbnz(s, 31), DONE)
          .add(&[negative_min, write]).label(DONE);
    }
    b.add(&[encoded(e::ldr_sp_post(s, FRAME as i32))?]);
    let (words, n) = b.words()?;
    Lowering::new(rule, "FEAT_FRINTTS", LoweringKind::Island, prefix(&words, n)?,
        "scalar_round_range", FRAME, &["FEAT_FP"])
}

/// Vector FRINTTS. Keep the two spill slots below the 128-byte red zone.
/// Reconstruct the signed minimum from the same magnitude threshold that
/// selects invalid lanes. The mask runs at full width even for .2s, whose
/// inactive lanes have already been cleared by the rounding instruction.
fn vector_frintts(word: u32) -> Result<Lowering, RejectReason> {
    let rn = word >> 5 & 31;
    let rd = word & 31;
    let [tmp, mask] = pick_scratch::<2>(&VECTOR_SCRATCH, (1 << rn) | (1 << rd))?;
    let (t, m) = (u32::from(tmp), u32::from(mask));
    let pair = (m << 10) | t;
    let shape = word & 0x4040_0000;
    let double = shape & (1 << 22) != 0;
    let wide = word & (1 << 12) != 0;
    let current = word & (1 << 29) != 0;
    let rule = match (wide, current) {
        (false, false) => "frint32z_vec", (false, true) => "frint32x_vec",
        (true, false) => "frint64z_vec", (true, true) => "frint64x_vec",
    };
    let mut b = Body::new();
    b.add(&[0xadbb_03e0 | pair]); // stp qt,qm,[sp,#-160]!
    let boundary = double && !wide && current;
    if double && !wide {
        // Convert both lanes to WZR for cumulative exceptions. With
        // FPCR rounding, D -> 32 is the only form with fractional values
        // at the limit. Test the rounded lanes before raising inexact.
        let src = if boundary {
            b.add(&[0x6ee1_9800 | rn << 5 | t]); // frinti
            t
        } else { rn };
        b.add(&[
            0x1e78_001f | src << 5,
            0x5e18_0400 | src << 5 | m, // dup dm,vsrc.d[1]
            0x1e78_001f | m << 5,
        ]);
    } else if !double && wide {
        // Widen before conversion so large, valid S inputs never set IOC.
        for half in 0..=shape >> 30 {
            b.add(&[0x0e61_7800 | half << 30 | rn << 5 | t, 0x4ee1_b800 | t << 5 | t]);
        }
    } else {
        b.add(&[0x0ea1_b800 | shape | rn << 5 | t]); // fcvtzs
    }
    if boundary {
        // Compare (magnitude bits << 1) + (rounded > 0) strictly above
        // the threshold. This keeps -2^31 valid and rejects +2^31.
        b.add(&[
            0x4ee0_c800 | t << 5 | m, // fcmgt #0
            0x4f41_5400 | t << 5 | t,
            0x6ee0_8400 | m << 16 | t << 5 | t,
        ]);
    } else {
        let round = if current { 0x2ea1_9800 } else { 0x0ea1_9800 };
        let shift = if double { 0x4f41_5400 } else { 0x4f21_5400 };
        b.add(&[round | shape | rn << 5 | rd, shift | rd << 5 | t]);
    }
    if double {
        let hi = if wide { 0x4f04_24e0 } else { 0x4f04_2460 };
        b.add(&[hi | m, 0x4f06_1400 | m, 0x4f70_5400 | m << 5 | m]);
    } else {
        let hi = if wide { 0x4f05_67c0 } else { 0x4f04_67c0 };
        b.add(&[hi | m]);
    }
    let size = shape & (1 << 22);
    let cmp = if boundary { 0x6ea0_3400 } else { 0x6ea0_3c00 };
    b.add(&[cmp | size | m << 16 | t << 5 | t]);
    if boundary {
        // Only valid lanes may contribute IXC. Read Rn before clobbering Rd.
        b.add(&[0x4e60_1c00 | t << 16 | rn << 5 | rd, 0x6e61_9800 | rd << 5 | rd]);
    }
    b.add(&[
        0x4f3f_0400 | size | m << 5 | m, // sshr #1
        0x6ea0_1c00 | t << 16 | m << 5 | rd, // bit
        0xacc5_03e0 | pair, // ldp qt,qm,[sp],#160
    ]);
    let (words, n) = b.words()?;
    Lowering::new(rule, "FEAT_FRINTTS", LoweringKind::Island, prefix(&words, n)?,
        "vector_round_range", FRAME, &["FEAT_AdvSIMD"])
}

/// Convert complex vector arithmetic into one native floating-point
/// operation per lane. Shuffles and sign flips preserve payloads.
/// Never split the multiply-add or modify an operand before its last use.
fn fcma(word: u32, rule: &'static str) -> Result<Lowering, RejectReason> {
    let q = word & (1 << 30);
    let size = (word >> 22) & 3;
    let rd = word & 31;
    let rn = word >> 5 & 31;
    let rm = word >> 16 & 31;
    let indexed = word & (1 << 24) != 0;
    let add = rule == "fcadd";
    let rot = if add { 1 | ((word >> 11) & 2) }
        else if indexed { word >> 13 & 3 } else { word >> 11 & 3 };
    let [tmp, scratch] = pick_scratch::<2>(&[31, 30, 29, 28, 27], (1 << rd) | (1 << rn) | (1 << rm))?;
    let (t, s) = (u32::from(tmp), u32::from(scratch));
    let pair = (s << 10) | t;
    let mut b = Body::new();
    // FCADD uses only t. Unindexed FCMLA #0 uses only s. Keep the same
    // 160-byte frame and red zone, but spill only the live scratch vectors.
    let (save, restore) = if add || (!indexed && rot == 0) {
        let reg = if add { t } else { s };
        (0x3c96_0fe0 | reg, 0x3cca_07e0 | reg) // str/ldr q[reg]
    } else {
        (0xadbb_03e0 | pair, 0xacc5_03e0 | pair)
    };
    b.add(&[save]);
    let mut rhs = rm;
    if indexed {
        // Broadcast one complete complex pair as S or D before rotating.
        let h = word >> 11 & 1;
        let lane = if size == 1 { 4 | (word >> 21 & 1) << 3 | h << 4 } else { 8 | h << 4 };
        b.add(&[0x4e00_0400 | lane << 16 | rm << 5 | t]);
        rhs = t;
    }
    let neg = match size { 1 => 0x6ef8_f800, 2 => 0x6ea0_f800, _ => 0x6ee0_f800 };
    if rot & 1 != 0 {
        // FCADD needs just one scratch: combine (-b,-a) with (a,b).
        // FCMLA can negate and reverse independently, then interleave
        // (-a,-b) and (b,a) using the opposite TRN lane.
        let (v, swap_src, other) = if add { (t, t, rhs) } else { (s, rhs, t) };
        let swap = match size {
            1 => 0x6e60_0800, // rev32 .8h
            2 => 0x4ea0_0800, // rev64 .4s
            _ => 0x6e00_4000 | swap_src << 16, // ext #8
        };
        let (lo, hi) = if rot == 1 { (v, other) } else { (other, v) };
        let trn = if (rot == 1) == add { 0x4e00_2800 } else { 0x4e00_6800 };
        b.add(&[neg | rhs << 5 | v, swap | swap_src << 5 | t,
                trn | size << 22 | hi << 16 | lo << 5 | t]);
        rhs = t;
    } else if rot == 2 {
        b.add(&[neg | rhs << 5 | t]);
        rhs = t;
    }
    let fp = match size { 1 => 0x0e40_0c00, 2 => 0x0e20_cc00, _ => 0x0e60_cc00 };
    if add {
        b.add(&[(fp + 0x800) | q | rhs << 16 | rn << 5 | rd]);
    } else {
        // TRN1/2 duplicates the real/imaginary part of each left operand.
        b.add(&[0x4e00_2800 | size << 22 | rn << 16 | (rot & 1) << 14 | rn << 5 | s,
               fp | q | rhs << 16 | s << 5 | rd]);
    }
    b.add(&[restore]);
    let (words, n) = b.words()?;
    let needs: &'static [&str] = if size == 1 { &["FEAT_AdvSIMD", "FEAT_FP16"] } else { &["FEAT_AdvSIMD"] };
    Lowering::new(rule, "FEAT_FCMA", LoweringKind::Island, prefix(&words, n)?,
        "complex_simd", FRAME, needs)
}

/// Port of `rules._jscvt` (FEAT_JSCVT: FJCVTZS).
fn jscvt(word: u32) -> Result<Option<Lowering>, RejectReason> {
    if word & 0xFFFF_FC00 != 0x1E7E_0000 {
        return Ok(None);
    }
    const MODULAR: usize = 0;
    const INEXACT: usize = 1;
    const EXACT: usize = 2;
    const DONE: usize = 3;
    const ZERO: usize = 4;
    const RIGHT: usize = 5;
    const SIGN: usize = 6;
    let (rn, rd) = ((word >> 5 & 31) as u8, (word & 31) as u8);
    let [a, b, spare] = pick_scratch::<3>(&GPR_SCRATCH, 1 << rd)?;
    let d = if rd == 31 { spare } else { rd };
    let mut body = Body::new();
    body.add(&[encoded(e::add_imm(31, 31, -(FRAME as i32), 1))?, encoded(e::stp_sp(a, b, PAIR_SLOT))?]);
    if rd == 31 {
        body.add(&[encoded(e::str_sp(d, VECTOR_SLOT))?]);
    }
    // Run the saturating conversion with a cleared FPSR: its new flags are
    // exactly FJCVTZS's (IOC for NaN or out of range, IXC for an inexact value
    // in range), and they also tell the cases apart. FPSR ends as old | new.
    body.add(&[
        encoded(e::mrs(a, SysReg::Fpsr))?,
        encoded(e::msr(SysReg::Fpsr, 31))?,
        encoded(e::fcvtzs_w_d(d, rn))?,
        encoded(e::mrs(b, SysReg::Fpsr))?,
        encoded(e::orr_reg(a, a, b, 1))?,
        encoded(e::msr(SysReg::Fpsr, a))?,
        encoded(e::fmov_x_d(a, rn))?,
    ]);
    body.jump(Jump::Tbnz(b, 0), MODULAR);
    body.jump(Jump::Tbnz(b, 4), INEXACT);
    body.jump(Jump::Cbnz(0, d), EXACT);
    // A zero result is exact only for +0.0; -0.0 and a flushed denormal clear Z.
    body.jump(Jump::Cbnz(1, a), INEXACT);
    body.label(EXACT).add(&[encoded(e::adds_reg(31, 31, 31, 1))?]).jump(Jump::B, DONE);
    // Out of int32 range: the low 32 bits of the truncated integer, taken from
    // the bit pattern. They are zero from 2^84 up, and for infinities and NaNs.
    body.label(MODULAR);
    body.add(&[encoded(e::ubfx(b, a, 52, 11, 1))?, encoded(e::add_imm(b, b, -1075, 1))?, encoded(e::cmp_imm(b, 31, 1))?]);
    body.jump(Jump::BCond(e::CC_GT), ZERO);
    body.add(&[encoded(e::and_imm(d, a, (1 << 52) - 1, 1))?, encoded(e::orr_imm(d, d, 1 << 52, 1))?]);
    body.jump(Jump::Tbnz(b, 63), RIGHT);
    body.add(&[encoded(e::shift_variable(d, d, b, false, 1))?]).jump(Jump::B, SIGN);
    body.label(RIGHT).add(&[encoded(e::neg(b, b, 1))?, encoded(e::shift_variable(d, d, b, true, 1))?]);
    body.label(SIGN).add(&[encoded(e::cmp_imm(a, 0, 1))?, encoded(e::csneg(d, d, d, e::CC_GE, 1))?, encoded(e::mov_reg(d, d, 0))?]);
    body.jump(Jump::B, INEXACT);
    body.label(ZERO).add(&[encoded(e::mov_reg(d, 31, 0))?]);
    body.label(INEXACT).add(&[encoded(e::msr(SysReg::Nzcv, 31))?]);
    body.label(DONE);
    if rd == 31 {
        body.add(&[encoded(e::ldr_sp(d, VECTOR_SLOT))?]);
    }
    body.add(&[encoded(e::ldp_sp(a, b, PAIR_SLOT))?, encoded(e::add_imm(31, 31, FRAME as i32, 1))?]);
    let (words, n) = body.words()?;
    Ok(Some(Lowering::new(
        "fjcvtzs", "FEAT_JSCVT", LoweringKind::Island, prefix(&words, n)?, "stack_scratch", FRAME, &["FEAT_FP"],
    )?))
}

/// Port of `rules._flag_conversion`: AXFLAG / XAFLAG as a branch tree; NZCV is
/// the only state involved. `ccmp xzr, xzr, #flags, cond` with a condition
/// known to be false on that path writes `flags`; `cmp xzr, xzr` writes 0110.
fn flag_conversion(word: u32) -> Result<Option<Lowering>, RejectReason> {
    const Z: usize = 0;
    const C: usize = 1;
    const ZC: usize = 2;
    const V: usize = 3;
    const DONE: usize = 4;
    let flags_word = |flags: u8, false_condition: u8| encoded(e::ccmp_reg(31, 31, flags, false_condition, 1));
    let mut body = Body::new();
    let rule = if word == 0xD500_403F {
        // XAFLAG: (Z,C) 00->1000 01->0010 10->0011 11->0110
        body.jump(Jump::BCond(e::CC_EQ), Z).jump(Jump::BCond(e::CC_CS), C);
        body.add(&[flags_word(0b1000, e::CC_EQ)?]).jump(Jump::B, DONE);
        body.label(C).add(&[flags_word(0b0010, e::CC_EQ)?]).jump(Jump::B, DONE);
        body.label(Z).jump(Jump::BCond(e::CC_CS), ZC);
        body.add(&[flags_word(0b0011, e::CC_NE)?]).jump(Jump::B, DONE);
        body.label(ZC).add(&[encoded(e::subs_reg(31, 31, 31, 1))?]);
        "xaflag"
    } else if word == 0xD500_405F {
        // AXFLAG: N=0, Z=Z|V, C=C&~V, V=0
        body.jump(Jump::BCond(e::CC_VS), V).jump(Jump::BCond(e::CC_EQ), Z);
        body.jump(Jump::BCond(e::CC_CS), C);
        body.add(&[flags_word(0b0000, e::CC_EQ)?]).jump(Jump::B, DONE);
        body.label(C).add(&[flags_word(0b0010, e::CC_EQ)?]).jump(Jump::B, DONE);
        body.label(Z).jump(Jump::BCond(e::CC_CS), ZC);
        body.add(&[flags_word(0b0100, e::CC_NE)?]).jump(Jump::B, DONE);
        body.label(ZC).add(&[encoded(e::subs_reg(31, 31, 31, 1))?]).jump(Jump::B, DONE);
        body.label(V).add(&[flags_word(0b0100, e::CC_VC)?]);
        "axflag"
    } else {
        return Ok(None);
    };
    body.label(DONE);
    let (words, n) = body.words()?;
    Ok(Some(Lowering::new(rule, "FEAT_FlagM2", LoweringKind::Island, prefix(&words, n)?, "flag_branch_tree", 0, &[])?))
}

/// Port of `rules._flag_manipulation` (FEAT_FlagM: CFINV, RMIF, SETF8, SETF16).
fn flag_manipulation(word: u32) -> Result<Option<Lowering>, RejectReason> {
    // Python's `framed`: spill the scratch registers below the moved SP.
    let framed = |rule: &'static str, scratch: &[u8], words: &[u32]| -> Result<Lowering, RejectReason> {
        let (save, restore) = match scratch {
            [a] => (encoded(e::str_sp(*a, PAIR_SLOT))?, encoded(e::ldr_sp(*a, PAIR_SLOT))?),
            [a, b] => (encoded(e::stp_sp(*a, *b, PAIR_SLOT))?, encoded(e::ldp_sp(*a, *b, PAIR_SLOT))?),
            _ => return Err(RejectReason::NoScratchRegister),
        };
        let mut body = Body::new();
        body.add(&[encoded(e::add_imm(31, 31, -(FRAME as i32), 1))?, save])
            .add(words)
            .add(&[restore, encoded(e::add_imm(31, 31, FRAME as i32, 1))?]);
        let (out, n) = body.words()?;
        Lowering::new(rule, "FEAT_FlagM", LoweringKind::Island, prefix(&out, n)?, "stack_scratch", FRAME, &[])
    };

    if word == 0xD500_401F {
        // CFINV
        let [a] = pick_scratch::<1>(&GPR_SCRATCH, 0)?;
        let words = [encoded(e::mrs(a, SysReg::Nzcv))?, encoded(e::eor_imm(a, a, 1 << 29, 1))?, encoded(e::msr(SysReg::Nzcv, a))?];
        return Ok(Some(framed("cfinv", &[a], &words)?));
    }
    if word & 0xFFE0_7C10 == 0xBA00_0400 {
        // RMIF Xn, #shift, #mask
        let (shift, rn, mask) = ((word >> 15 & 63) as u8, (word >> 5 & 31) as u8, (word & 15) as u8);
        if mask == 0 {
            let nop = Lowering::new("rmif", "FEAT_FlagM", LoweringKind::Inline, &[e::NOP], "empty_mask", 0, &[])?;
            return Ok(Some(nop));
        }
        let [a, b] = pick_scratch::<2>(&GPR_SCRATCH, 1 << rn)?;
        let mut words = [0u32; 6];
        words[0] = encoded(e::mrs(a, SysReg::Nzcv))?;
        let (mut n, mut low) = (1usize, 0u8);
        while low < 4 {
            // one insertion per run of mask bits
            if mask >> low & 1 == 0 {
                low += 1;
                continue;
            }
            let mut width = 1;
            while low + width < 4 && mask >> (low + width) & 1 != 0 {
                width += 1;
            }
            put(&mut words, n, encoded(e::extr(b, rn, rn, (shift + low) % 64, 1))?)?;
            put(&mut words, n + 1, encoded(e::bfi(a, b, 28 + low, width, 1))?)?;
            n += 2;
            low += width;
        }
        put(&mut words, n, encoded(e::msr(SysReg::Nzcv, a))?)?;
        return Ok(Some(framed("rmif", &[a, b], prefix(&words, n + 1)?)?));
    }
    if word & 0xFFFF_BC1F == 0x3A00_080D {
        // SETF8 / SETF16 Wn
        let (wide, rn) = (word >> 14 & 1 != 0, (word >> 5 & 31) as u8);
        let [a, b] = pick_scratch::<2>(&GPR_SCRATCH, 1 << rn)?;
        // x = Wn << (31 - msb - 1); x + x sets N, Z and V as specified. C is restored.
        let words = [
            encoded(e::mrs(a, SysReg::Nzcv))?,
            encoded(e::lsl_imm(b, rn, if wide { 15 } else { 23 }, 0))?,
            encoded(e::adds_reg(b, b, b, 0))?,
            encoded(e::mrs(b, SysReg::Nzcv))?,
            encoded(e::ubfx(a, a, 29, 1, 1))?,
            encoded(e::bfi(b, a, 29, 1, 1))?,
            encoded(e::msr(SysReg::Nzcv, b))?,
        ];
        return Ok(Some(framed(if wide { "setf16" } else { "setf8" }, &[a, b], &words)?));
    }
    Ok(None)
}

/// Port of `rules._sha3` (FEAT_SHA3: EOR3 / BCAX / RAX1 / XAR).
fn sha3(word: u32) -> Result<Option<Lowering>, RejectReason> {
    if word & 0xFF00_0000 != 0xCE00_0000 {
        return Ok(None);
    }
    let (rm, rn, rd) = ((word >> 16 & 31) as u8, (word >> 5 & 31) as u8, (word & 31) as u8);
    let result = |rule, kind, words: &[u32], strategy, stack| {
        Lowering::new(rule, "FEAT_SHA3", kind, words, strategy, stack, &["FEAT_AdvSIMD"])
    };
    // Python's `spilled`, after its `_scratch(VECTOR_SCRATCH, used)` picked `s`:
    // `s` is saved below the moved SP around `body`.
    let spilled = |rule, s: u8, words: &[u32]| -> Result<Lowering, RejectReason> {
        let mut body = Body::new();
        body.add(&[encoded(e::add_imm(31, 31, -(FRAME as i32), 1))?, encoded(e::str_q_sp(s, VECTOR_SLOT))?])
            .add(words)
            .add(&[encoded(e::ldr_q_sp(s, VECTOR_SLOT))?, encoded(e::add_imm(31, 31, FRAME as i32, 1))?]);
        let (out, n) = body.words()?;
        result(rule, LoweringKind::Island, prefix(&out, n)?, "stack_scratch", FRAME)
    };

    if word & 0xFFE0_8000 == 0xCE00_0000 {
        // EOR3 Vd = Vn ^ Vm ^ Va
        let ra = (word >> 10 & 31) as u8;
        for (last, first, second) in [(ra, rn, rm), (rm, rn, ra), (rn, rm, ra)] {
            if last != rd {
                let words = [encoded(e::eor_v(rd, first, second))?, encoded(e::eor_v(rd, rd, last))?];
                return Ok(Some(result("eor3", LoweringKind::Island, &words, "two_step", 0)?));
            }
        }
        return Ok(Some(result("eor3", LoweringKind::Inline, &[e::NOP], "identity", 0)?));
    }
    if word & 0xFFE0_8000 == 0xCE20_0000 {
        // BCAX Vd = Vn ^ (Vm & ~Va)
        let ra = (word >> 10 & 31) as u8;
        if rd != rn {
            let words = [encoded(e::bic_v(rd, rm, ra))?, encoded(e::eor_v(rd, rd, rn))?];
            return Ok(Some(result("bcax", LoweringKind::Island, &words, "two_step", 0)?));
        }
        let [s] = pick_scratch::<1>(&VECTOR_SCRATCH, 1 << rd | 1 << rn | 1 << rm | 1 << ra)?;
        return Ok(Some(spilled("bcax", s, &[encoded(e::bic_v(s, rm, ra))?, encoded(e::eor_v(rd, rn, s))?])?));
    }
    if word & 0xFFE0_FC00 == 0xCE60_8C00 {
        // RAX1 Vd = Vn ^ ROL64(Vm, 1)
        if rd != rn && rd != rm {
            let words = [encoded(e::shl_2d(rd, rm, 1))?, encoded(e::sri_2d(rd, rm, 63))?, encoded(e::eor_v(rd, rd, rn))?];
            return Ok(Some(result("rax1", LoweringKind::Island, &words, "destination_as_temporary", 0)?));
        }
        let [s] = pick_scratch::<1>(&VECTOR_SCRATCH, 1 << rd | 1 << rn | 1 << rm)?;
        let body = [encoded(e::shl_2d(s, rm, 1))?, encoded(e::sri_2d(s, rm, 63))?, encoded(e::eor_v(rd, rn, s))?];
        return Ok(Some(spilled("rax1", s, &body)?));
    }
    if word & 0xFFE0_0000 == 0xCE80_0000 {
        // XAR Vd = ROR64(Vn ^ Vm, #imm6)
        let rotate = (word >> 10 & 63) as u8;
        if rotate == 0 || rn == rm {
            return Ok(Some(result("xar", LoweringKind::Inline, &[encoded(e::eor_v(rd, rn, rm))?], "no_rotation", 0)?));
        }
        if rd != rn && rd != rm {
            // Vn holds Vn ^ Vm for two instructions and is then restored exactly.
            let words = [
                encoded(e::eor_v(rn, rn, rm))?,
                encoded(e::shl_2d(rd, rn, 64 - rotate))?,
                encoded(e::sri_2d(rd, rn, rotate))?,
                encoded(e::eor_v(rn, rn, rm))?,
            ];
            return Ok(Some(result("xar", LoweringKind::Island, &words, "reversible_source", 0)?));
        }
        let [s] = pick_scratch::<1>(&VECTOR_SCRATCH, 1 << rd | 1 << rn | 1 << rm)?;
        let body = [encoded(e::eor_v(s, rn, rm))?, encoded(e::shl_2d(rd, s, 64 - rotate))?, encoded(e::sri_2d(rd, s, rotate))?];
        return Ok(Some(spilled("xar", s, &body)?));
    }
    Ok(None)
}

/// Port of `rules._sb` (FEAT_SB): the speculation-barrier fallback for pre-Armv8.5 cores.
fn sb(word: u32) -> Result<Option<Lowering>, RejectReason> {
    if word != 0xD503_30FF {
        return Ok(None);
    }
    Ok(Some(Lowering::new("sb", "FEAT_SB", LoweringKind::Island, &[e::DSB_SY, e::ISB], "barrier_pair", 0, &[])?))
}

/// Port of `rules._ecv` (FEAT_ECV): MRS Xt, CNTVCTSS_EL0 only. Python has no
/// rule for CNTPCTSS_EL0, so it is not lowered here either.
fn ecv(word: u32) -> Result<Option<Lowering>, RejectReason> {
    if word & 0xFFFF_FFE0 != 0xD53B_E0C0 {
        return Ok(None);
    }
    let rt = (word & 31) as u8;
    // Self-synchronized view of CNTVCT_EL0 is ISB followed by MRS Xt, CNTVCT_EL0.
    let words = [e::ISB, encoded(e::mrs(rt, SysReg::Cntvct))?];
    Ok(Some(Lowering::new("cntvctss", "FEAT_ECV", LoweringKind::Island, &words, "isb_mrs_cntvct", 0, &[])?))
}

/// Scalar CNT on Armv8.2-A. Form per-byte population counts, then
/// horizontally sum them. No byte can exceed 64. The high bits of each
/// group are masked *before* the shifted ADD/SUB, so Rd may alias Rn.
fn scalar_cnt(sf: u8, rn: u8, rd: u8) -> Result<Lowering, RejectReason> {
    if rd == 31 || rn == 31 {
        let insn = if rd == 31 { e::NOP } else { encoded(e::mov_reg(rd, 31, sf))? };
        return Lowering::new("cnt", "FEAT_CSSC", LoweringKind::Inline,
            &[insn], "zero_operand", 0, &[]);
    }
    let [s] = pick_scratch::<1>(&GPR_SCRATCH, (1 << rd) | (1 << rn))?;
    let mask = if sf == 1 { u64::MAX } else { u32::MAX as u64 };
    let and = |d, n, bits| encoded(e::and_imm(d, n, bits & mask, sf));
    let add = |r, shift| encoded(e::add_sub_lsr(rd, rd, r, shift, sf, false));
    let mut words = [
        encoded(e::str_sp_pre(s, -(FRAME as i32)))?,
        and(s, rn, 0xAAAA_AAAA_AAAA_AAAA)?,
        encoded(e::add_sub_lsr(rd, rn, s, 1, sf, true))?,
        and(s, rd, 0xCCCC_CCCC_CCCC_CCCC)?,
        and(rd, rd, 0x3333_3333_3333_3333)?,
        add(s, 2)?,
        add(rd, 4)?,
        and(rd, rd, 0x0F0F_0F0F_0F0F_0F0F)?,
        add(rd, 8)?,
        add(rd, 16)?,
        0, 0, 0,
    ];
    let mut n = 10;
    if sf == 1 {
        words[n] = add(rd, 32)?;
        n += 1;
    }
    words[n] = and(rd, rd, 0x7F)?;
    words[n + 1] = encoded(e::ldr_sp_post(s, FRAME as i32))?;
    Lowering::new("cnt", "FEAT_CSSC", LoweringKind::Island,
        prefix(&words, n + 2)?, "scalar_swar", FRAME, &[])
}

/// Scalar CSSC: CTZ, CNT, ABS, and SMAX/UMAX/SMIN/UMIN (register & immediate forms).
/// All sequences preserve PSTATE.NZCV, keep the 128-byte red zone intact, and use
/// zero FP/SIMD instructions.
fn cssc(word: u32) -> Result<Option<Lowering>, RejectReason> {
    let (sf, rn, rd) = ((word >> 31) as u8, (word >> 5 & 31) as u8, (word & 31) as u8);
    if (word & 0x7FFF_FC00) == 0x5AC0_1C00 {
        return scalar_cnt(sf, rn, rd).map(Some);
    }
    if (word & 0x7FFF_FC00) == 0x5AC0_2000 {
        if rd == 31 || rn == 31 {
            let insn = if rd == 31 { e::NOP } else { encoded(e::mov_reg(rd, 31, sf))? };
            return Ok(Some(Lowering::new("abs", "FEAT_CSSC", LoweringKind::Inline,
                &[insn], "zero_operand", 0, &[])?));
        }
        // Even Wd == Wn needs the MOV to clear the upper 32 bits.
        // TBZ skips NEG to the common return branch. Neither sets flags.
        // Plain NEG wraps on INT_MIN, as required by scalar ABS.
        let words = [
            encoded(e::mov_reg(rd, rn, sf))?,
            encoded(e::tbz(rd, if sf == 1 { 63 } else { 31 }, 2, false))?,
            encoded(e::neg(rd, rd, sf))?,
        ];
        return Ok(Some(Lowering::new("abs", "FEAT_CSSC", LoweringKind::Island,
            &words, "mov_tbz_neg", 0, &[])?));
    }
    if (word & 0x7FFF_FC00) == 0x5AC0_1800 {
        if rd == 31 {
            return Ok(Some(Lowering::new("ctz", "FEAT_CSSC", LoweringKind::Inline, &[e::NOP], "zero_destination", 0, &[])?));
        }
        let words = [encoded(e::rbit(rd, rn, sf))?, encoded(e::clz(rd, rd, sf))?];
        return Ok(Some(Lowering::new("ctz", "FEAT_CSSC", LoweringKind::Island, &words, "rbit_clz", 0, &[])?));
    }
    // Register SMAX(0), UMAX(1), SMIN(2), UMIN(3): 0x1AC0_6000
    if (word & 0x7FE0_F000) == 0x1AC0_6000 {
        let rm = (word >> 16 & 31) as u8;
        let op = (word >> 10 & 3) as u8;
        let (rule, cond) = match op {
            0 => ("smax", e::CC_GT),
            1 => ("umax", e::CC_HI),
            2 => ("smin", e::CC_LT),
            _ => ("umin", e::CC_CC),
        };
        if rd == 31 {
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[e::NOP], "zero_destination", 0, &[])?));
        }
        if rn == rm {
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[encoded(e::mov_reg(rd, rn, sf))?], "identity_operand", 0, &[])?));
        }
        if op == 1 && rn == 31 {
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[encoded(e::mov_reg(rd, rm, sf))?], "identity_operand", 0, &[])?));
        }
        if op == 1 && rm == 31 {
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[encoded(e::mov_reg(rd, rn, sf))?], "identity_operand", 0, &[])?));
        }
        if op == 3 && (rn == 31 || rm == 31) {
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[encoded(e::mov_reg(rd, 31, sf))?], "zero_operand", 0, &[])?));
        }
        let [s] = pick_scratch::<1>(&GPR_SCRATCH, (1u32 << rd) | (1u32 << rn) | (1u32 << rm))?;
        let words = [
            encoded(e::add_imm(31, 31, -(FRAME as i32), 1))?,
            encoded(e::str_sp(s, PAIR_SLOT))?,
            encoded(e::mrs(s, SysReg::Nzcv))?,
            encoded(e::subs_reg(31, rn, rm, sf))?,
            encoded(e::csel(rd, rn, rm, cond, sf))?,
            encoded(e::msr(SysReg::Nzcv, s))?,
            encoded(e::ldr_sp(s, PAIR_SLOT))?,
            encoded(e::add_imm(31, 31, FRAME as i32, 1))?,
        ];
        return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Island,
            &words, "cmp_csel_reg", FRAME, &[])?));
    }
    // Immediate SMAX(0), UMAX(1), SMIN(2), UMIN(3): 0x11C0_0000 | op<<18
    if (word & 0x7FF0_0000) == 0x11C0_0000 {
        let op = (word >> 18 & 3) as u8;
        let imm8 = (word >> 10 & 0xFF) as u8;
        let (rule, cond) = match op {
            0 => ("smax", e::CC_GT),
            1 => ("umax", e::CC_HI),
            2 => ("smin", e::CC_LT),
            _ => ("umin", e::CC_CC),
        };
        if rd == 31 {
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[e::NOP], "zero_destination", 0, &[])?));
        }
        if op == 1 && imm8 == 0 {
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[encoded(e::mov_reg(rd, rn, sf))?], "identity_operand", 0, &[])?));
        }
        if op == 3 && imm8 == 0 {
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[encoded(e::mov_reg(rd, 31, sf))?], "zero_operand", 0, &[])?));
        }
        if rn == 31 {
            let insn = match op {
                0 => {
                    let simm = imm8 as i8;
                    if simm > 0 { encoded(e::movz(rd, simm as u16, 0, sf))? } else { encoded(e::mov_reg(rd, 31, sf))? }
                }
                1 => encoded(e::movz(rd, imm8 as u16, 0, sf))?,
                2 => {
                    let simm = imm8 as i8;
                    if simm < 0 { encoded(e::movn(rd, (!(simm as i16)) as u16, 0, sf))? } else { encoded(e::mov_reg(rd, 31, sf))? }
                }
                _ => encoded(e::mov_reg(rd, 31, sf))?,
            };
            return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Inline,
                &[insn], "const_immediate", 0, &[])?));
        }
        let [s0, s1] = pick_scratch::<2>(&GPR_SCRATCH, (1u32 << rd) | (1u32 << rn))?;
        let load_imm = if op == 0 || op == 2 {
            let simm = imm8 as i8;
            if simm < 0 {
                encoded(e::movn(s1, (!(simm as i16)) as u16, 0, sf))?
            } else {
                encoded(e::movz(s1, simm as u16, 0, sf))?
            }
        } else {
            encoded(e::movz(s1, imm8 as u16, 0, sf))?
        };
        let words = [
            encoded(e::add_imm(31, 31, -(FRAME as i32), 1))?,
            encoded(e::stp_sp(s0, s1, PAIR_SLOT))?,
            encoded(e::mrs(s0, SysReg::Nzcv))?,
            load_imm,
            encoded(e::subs_reg(31, rn, s1, sf))?,
            encoded(e::csel(rd, rn, s1, cond, sf))?,
            encoded(e::msr(SysReg::Nzcv, s0))?,
            encoded(e::ldp_sp(s0, s1, PAIR_SLOT))?,
            encoded(e::add_imm(31, 31, FRAME as i32, 1))?,
        ];
        return Ok(Some(Lowering::new(rule, "FEAT_CSSC", LoweringKind::Island,
            &words, "cmp_csel_imm", FRAME, &[])?));
    }
    Ok(None)
}

/// Port of `rules.shared_helper_body`: the callee body (without trailing RET)
/// for a shared X30-saving trampoline, or `None`. Only islands longer than 5
/// words that never touch X30 and never use stack slots below PAIR_SLOT are
/// eligible, so [SP, #0..#7] can hold the saved X30 above the red zone.
pub fn shared_helper_slice(word: u32, lowering: &Lowering) -> Result<Option<&[u32]>, RejectReason> {
    let words = lowering.words()?;
    if lowering.kind != LoweringKind::Island || words.len() <= 5 { return Ok(None); }
    let framed = || -> Result<Option<&[u32]>, RejectReason> {
        let first = words.first().copied().ok_or(RejectReason::InvalidBodyLength)?;
        let last = words.last().copied().ok_or(RejectReason::InvalidBodyLength)?;
        if first != encoded(e::add_imm(31, 31, -(FRAME as i32), 1))? ||
            last != encoded(e::add_imm(31, 31, FRAME as i32, 1))? {
            return Ok(None);
        }
        Ok(Some(words.get(1..words.len() - 1).ok_or(RejectReason::InvalidBodyLength)?))
    };
    match lowering.rule {
        "fjcvtzs" => {
            let rd = word & 31;
            if rd == 30 || rd == 31 { return Ok(None); }
            framed()
        }
        "cfinv" | "rmif" | "setf8" | "setf16" => {
            let rn = word >> 5 & 31;
            if lowering.rule != "cfinv" && rn == 30 { return Ok(None); }
            framed()
        }
        "axflag" | "xaflag" => Ok(Some(words)),
        "smax" | "umax" | "smin" | "umin" => {
            let rd = word & 31;
            let rn = word >> 5 & 31;
            let is_reg = (word & 0x7FE0_F000) == 0x1AC0_6000;
            let rm = if is_reg { word >> 16 & 31 } else { 0 };
            if rd == 30 || rn == 30 || (is_reg && rm == 30) {
                return Ok(None);
            }
            framed()
        }
        _ => Ok(None),
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::sha256::{hex_encode_32, sha256, Sha256};
    use std::io::Write;

    // (name, mask, value) of every word family rules.py's rules accept, in `RULES` order.
    const FAMILIES: [(&str, u32, u32); 11] = [
        ("lrcpc2", 0x3F20_0C00, 0x1900_0000),
        ("jscvt", 0xFFFF_FC00, 0x1E7E_0000),
        ("xaflag", 0xFFFF_FFFF, 0xD500_403F),
        ("axflag", 0xFFFF_FFFF, 0xD500_405F),
        ("cfinv", 0xFFFF_FFFF, 0xD500_401F),
        ("rmif", 0xFFE0_7C10, 0xBA00_0400),
        ("setf", 0xFFFF_BC1F, 0x3A00_080D),
        ("sha3", 0xFF00_0000, 0xCE00_0000),
        ("sb", 0xFFFF_FFFF, 0xD503_30FF),
        ("ecv", 0xFFFF_FFE0, 0xD53B_E0C0),
        ("cssc", 0x7FFF_FC00, 0x5AC0_1800),
    ];

    fn hex_list(out: &mut Vec<u8>, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            write!(out, "{}{w:08x}", if i == 0 { "" } else { "," }).unwrap();
        }
    }

    // One line per word, none when `lower` returns None (format in the digest test).
    fn render(word: u32, out: &mut Vec<u8>) -> bool {
        match lower_sm8250(word) {
            Ok(None) => return false,
            Err(reason) => write!(out, "{word:08x} reject {}", reason.as_str()).unwrap(),
            Ok(Some(l)) => {
                let needs = if l.needs.is_empty() { "-".into() } else { l.needs.join("+") };
                let (kind, stack) = (l.kind.as_str(), l.stack_bytes);
                write!(out, "{word:08x} {kind} {} {} {} {stack} {needs} ", l.rule, l.feature, l.strategy).unwrap();
                hex_list(out, l.words().unwrap());
                out.push(b' ');
                match shared_helper_slice(word, &l).unwrap() {
                    Some(body) => hex_list(out, body),
                    None => out.push(b'-'),
                }
            }
        }
        out.push(b'\n');
        true
    }

    // Every word of one family, in increasing order.
    fn family(mask: u32, value: u32) -> impl Iterator<Item = u32> {
        let free = !mask;
        let mut next = Some(0u32);
        core::iter::from_fn(move || {
            let sub = next?;
            next = if sub == free { None } else { Some(sub.wrapping_sub(free) & free) };
            Some(value | sub)
        })
    }

    /// All 25,201,764 words of the 11 families (11,078,756 with a result), every field.
    /// Each word with a result renders as one line (words and helper words as %08x):
    ///   "{word} reject {reason}" or
    ///   "{word} {kind} {rule} {feature} {strategy} {stack_bytes} {needs joined by '+', or -}
    ///    {words joined by ','} {shared_helper_body joined by ',', or -}"
    /// Each family then gives "{name} {mask:08x} {value:08x} {words} {None count} {SHA-256
    /// of its lines}", and the pinned digest is SHA-256 of those 11 lines. Python gave the
    /// same 11 lines: `rules.lower(word, target.load('sm8250-kryo585'))`, catching
    /// `rules.Reject`, and `rules.shared_helper_body(word, lowering)`, rendered in this
    /// format over this enumeration (scripts/sosetta at d707251).
    #[test]
    fn lowering_matches_python_rules_exhaustively() {
        let mut summary = Vec::new();
        let mut buf = Vec::with_capacity(1 << 21);
        for (name, mask, value) in FAMILIES {
            let (mut hash, mut total, mut none) = (Sha256::new(), 0u64, 0u64);
            for word in family(mask, value) {
                total += 1;
                if !render(word, &mut buf) {
                    none += 1;
                }
                if buf.len() > 1 << 20 {
                    hash.update(&buf);
                    buf.clear();
                }
            }
            hash.update(&buf);
            buf.clear();
            let digest = hex_encode_32(&hash.finalize());
            let digest = core::str::from_utf8(&digest).unwrap();
            writeln!(summary, "{name} {mask:08x} {value:08x} {total} {none} {digest}").unwrap();
        }
        let digest = hex_encode_32(&sha256(&summary));
        assert_eq!(
            core::str::from_utf8(&digest).unwrap(),
            "57de30666306ea6c5a3668e317c391a0957d8762a11a8ada53171c6060531739",
            "{}",
            String::from_utf8_lossy(&summary)
        );
    }

    // Keep the legacy eleven-family parity digest intact. ABS has a separate oracle.
    #[test]
    fn cssc_abs_all_registers_and_widths() {
        for word in family(0x7FFF_FC00, 0x5AC0_2000) {
            let l = lower_sm8250(word).unwrap().unwrap();
            let (sf, rn, rd) = (word & 0x8000_0000, word >> 5 & 31, word & 31);
            assert_eq!((l.rule, l.feature, l.stack_bytes), ("abs", "FEAT_CSSC", 0));
            assert!(l.needs.is_empty());
            assert!(shared_helper_slice(word, &l).unwrap().is_none());
            let mov = sf | 0x2A00_03E0 | rn << 16 | rd;
            if rn == 31 || rd == 31 {
                assert_eq!(l.kind, LoweringKind::Inline);
                assert_eq!(l.words().unwrap(), &[if rd == 31 { e::NOP } else { mov }]);
            } else {
                assert_eq!(l.kind, LoweringKind::Island);
                let tbz = sf | 0x36F8_0040 | rd;
                let neg = sf | 0x4B00_03E0 | rd << 16 | rd;
                assert_eq!(l.words().unwrap(), &[mov, tbz, neg], "{word:#010x}");
            }
        }
        for other in [0x5AC0_2400, 0xDAC0_2400] {
            assert!(matches!(lower_sm8250(other), Ok(None)));
        }
    }

    #[test]
    fn cssc_cnt_all_registers_and_widths() {
        for word in family(0x7FFF_FC00, 0x5AC0_1C00) {
            let l = lower_sm8250(word).unwrap().unwrap();
            let (rn, rd) = (word >> 5 & 31, word & 31);
            assert_eq!((l.rule, l.feature), ("cnt", "FEAT_CSSC"));
            assert!(l.needs.is_empty() && shared_helper_slice(word, &l).unwrap().is_none());
            let body = l.words().unwrap();
            if rd == 31 || rn == 31 {
                assert_eq!((l.kind, l.stack_bytes), (LoweringKind::Inline, 0));
                let zero = (word & 0x8000_0000) | 0x2A1F_03E0 | rd;
                assert_eq!(body, &[if rd == 31 { e::NOP } else { zero }]);
            } else {
                assert_eq!((l.kind, l.stack_bytes), (LoweringKind::Island, FRAME));
                assert_eq!(body.len(), 12 + (word >> 31) as usize);
                let scratch = body[0] & 31;
                assert!(scratch != rn && scratch != rd && scratch != 31);
                assert_eq!(body.last().unwrap() & 31, scratch);
                for &w in body {
                    assert_eq!(crate::decode::classify_sm8250(w).status, crate::decode::VerdictKind::Native);
                }
            }
        }
    }

    #[test]
    fn scalar_frintts_all_operands_use_only_native_words() {
        use crate::verdict::{classify, Status};
        let mut total = 0;
        for word in family(0xFFBE_7C00, 0x1E28_4000) {
            let l = lower_sm8250(word).unwrap().unwrap();
            assert_eq!(l.feature, "FEAT_FRINTTS");
            assert_eq!(l.stack_bytes, FRAME);
            assert_eq!(l.kind, LoweringKind::Island);
            assert_eq!(l.needs, &["FEAT_FP"]);
            assert!(shared_helper_slice(word, &l).unwrap().is_none());
            for &w in l.words().unwrap() {
                assert_eq!(classify(w).status, Status::Native, "{word:#010x} emitted {w:#010x}");
            }
            total += 1;
        }
        assert_eq!(total, 8192);
    }

    #[test]
    fn vector_frintts_all_operands_and_reserved_shapes() {
        use crate::verdict::{classify, Status};
        let mut total = 0;
        for word in family(0x9FBF_EC00, 0x0E21_E800) {
            let l = lower_sm8250(word).unwrap();
            if word & 0x4040_0000 == 0x0040_0000 {
                assert!(l.is_none());
                continue;
            }
            let l = l.unwrap();
            assert_eq!(l.feature, "FEAT_FRINTTS");
            assert_eq!(l.stack_bytes, FRAME);
            assert_eq!(l.kind, LoweringKind::Island);
            assert_eq!(l.needs, &["FEAT_AdvSIMD"]);
            assert!(shared_helper_slice(word, &l).unwrap().is_none());
            for &w in l.words().unwrap() {
                assert_eq!(classify(w).status, Status::Native, "{word:#010x} emitted {w:#010x}");
            }
            total += 1;
        }
        assert_eq!(total, 12288);
    }

    /// Keep the stride sample outside the Python families and Rust CSSC, FRINTTS and FCMA rules.
    #[test]
    fn words_outside_the_families_are_not_lowered() {
        let outside = |w: u32| {
            !matches!(w & 0x7FFF_FC00, 0x5AC0_1C00 | 0x5AC0_2000)
                && (w & 0x9FBF_EC00 != 0x0E21_E800 || w & 0x4040_0000 == 0x0040_0000)
                && crate::decode::fcma_mnemonic(w).is_none()
                && w & 0xFFBE_7C00 != 0x1E28_4000
                && w & 0x7FE0_F000 != 0x1AC0_6000
                && w & 0x7FF0_0000 != 0x11C0_0000
                && FAMILIES.iter().all(|&(_, m, v)| w & m != v)
        };
        let mut word = 0u32;
        while let Some(next) = word.checked_add(7919) {
            if outside(word) {
                assert!(matches!(lower_sm8250(word), Ok(None)), "{word:#010x}");
            }
            word = next;
        }
        for rt in 0..32 {
            assert!(matches!(lower_sm8250(0xD53B_E0A0 | rt), Ok(None)));
        }
    }

    /// encode.py rejects these; the Rust encoder used to return a word for them.
    #[test]
    fn encoder_rejects_what_python_rejects() {
        assert_eq!(e::rbit(1, 2, 2), Err(EncodeError::FieldOutOfRange));
        assert_eq!(e::clz(1, 2, 2), Err(EncodeError::FieldOutOfRange));
        assert_eq!(e::bfi(0, 1, 250, 10, 1), Err(EncodeError::FieldOutOfRange));
        assert_eq!(e::bfi(0, 1, 0, 64, 1), Ok(0xB340_FC20));
        assert_eq!(e::branch(0, u64::MAX - 3), Err(EncodeError::BranchOutOfRange));
    }
    #[test]
    fn invalid_public_body_metadata_is_rejected() {
        let mut lowering = lower_sm8250(0xD503_30FF).unwrap().unwrap();
        for len in [0, 49, 255] {
            lowering.len = len;
            assert_eq!(lowering.words(), Err(RejectReason::InvalidBodyLength));
            assert_eq!(shared_helper_slice(0xD503_30FF, &lowering), Err(RejectReason::InvalidBodyLength));
        }
        lowering.len = 2;
        lowering.kind = LoweringKind::Inline;
        assert_eq!(lowering.words(), Err(RejectReason::InvalidBodyLength));
        assert!(matches!(Lowering::new("test", "test", LoweringKind::Island,
            &[e::NOP; MAX_BODY_WORDS + 1], "test", 0, &[]), Err(RejectReason::InvalidBodyLength)));
    }

    #[test]
    fn cssc_minmax_reg_and_imm_are_native_and_preserve_contracts() {
        use crate::verdict::{classify, Status};

        // Check register forms across widths, ops, ZR, aliasing, and X30.
        let reg_samples: &[u32] = &[
            // 32-bit & 64-bit SMAX/UMAX/SMIN/UMIN normal (shared-helper eligible)
            0x1AC2_6020, 0x9AC2_6020, // smax w0/x0, w1/x1, w2/x2
            0x1AC2_6420, 0x9AC2_6420, // umax
            0x1AC2_6820, 0x9AC2_6820, // smin
            0x1AC2_6C20, 0x9AC2_6C20, // umin
            // Aliasing rd == rn, rd == rm, rn == rm, rd == 31, rn == 31, rm == 31
            0x9AC2_6000, 0x9AC0_6020, 0x9AC1_6020,
            0x9AC2_603F, 0x9AC2_63E0, 0x9ADF_6020,
            0x9AC2_67E0, 0x9ADF_6420, 0x9AC2_6FE0, 0x9ADF_6C20,
            // Scratch register collisions (x14, x15, x16, x17)
            0x9AD0_6231, 0x9AD1_61EF,
            // X30 operands must NOT be shared-helper eligible
            0x9AC2_603E, 0x9AC2_63C0, 0x9ADE_6020,
        ];
        for &word in reg_samples {
            let l = lower_sm8250(word).unwrap().unwrap();
            assert_eq!(l.feature, "FEAT_CSSC");
            let words = l.words().unwrap();
            for &w in words {
                assert_eq!(
                    classify(w).status,
                    Status::Native,
                    "emitted non-native word {w:#010x} for reg CSSC {word:#010x}"
                );
            }
            let rd = word & 31;
            let rn = (word >> 5) & 31;
            let rm = (word >> 16) & 31;
            let helper = shared_helper_slice(word, &l).unwrap();
            if l.kind == LoweringKind::Island {
                assert_eq!(l.stack_bytes, FRAME);
                assert_eq!(words.len(), 8);
                if rd == 30 || rn == 30 || rm == 30 {
                    assert!(helper.is_none(), "X30 reg CSSC {word:#010x} must not share helper");
                } else {
                    assert_eq!(helper.unwrap().len(), 6);
                }
            } else {
                assert_eq!(l.stack_bytes, 0);
                assert!(helper.is_none());
            }
        }

        // Check immediate forms across widths, ops, negative/zero/positive imm8, ZR, aliasing, and X30.
        let mut imm_samples = Vec::new();
        for sf in [0u32, 1u32] {
            for op in 0u32..4 {
                for imm8 in [0u32, 1, 127, 128, 255] {
                    for &(rd, rn) in &[(0u32, 1u32), (0, 0), (31, 1), (0, 31), (16, 17), (30, 1), (0, 30)] {
                        imm_samples.push(0x11C0_0000 | (sf << 31) | (op << 18) | (imm8 << 10) | (rn << 5) | rd);
                    }
                }
            }
        }
        for word in imm_samples {
            let l = lower_sm8250(word).unwrap().unwrap();
            assert_eq!(l.feature, "FEAT_CSSC");
            let words = l.words().unwrap();
            for &w in words {
                assert_eq!(
                    classify(w).status,
                    Status::Native,
                    "emitted non-native word {w:#010x} for imm CSSC {word:#010x}"
                );
            }
            let rd = word & 31;
            let rn = (word >> 5) & 31;
            let helper = shared_helper_slice(word, &l).unwrap();
            if l.kind == LoweringKind::Island {
                assert_eq!(l.stack_bytes, FRAME);
                assert_eq!(words.len(), 9);
                if rd == 30 || rn == 30 {
                    assert!(helper.is_none(), "X30 imm CSSC {word:#010x} must not share helper");
                } else {
                    assert_eq!(helper.unwrap().len(), 7);
                }
            } else {
                assert_eq!(l.stack_bytes, 0);
                assert!(helper.is_none());
            }
        }
    }

    #[test]
    fn body_failures_never_return_a_partial_lowering() {
        let mut body = Body::new();
        body.add(&[e::NOP; MAX_BODY_WORDS]).add(&[e::RET]).add(&[e::NOP]);
        assert!(matches!(body.words(), Err(RejectReason::BodyCapacity)));
        let mut body = Body::new(); body.jump(Jump::B, 0);
        assert!(matches!(body.words(), Err(RejectReason::InvalidLabel)));
        let mut body = Body::new(); body.label(0).label(0).add(&[e::NOP]);
        assert!(matches!(body.words(), Err(RejectReason::InvalidLabel)));
        let mut body = Body::new(); body.jump(Jump::B, LABELS).add(&[e::NOP]);
        assert!(matches!(body.words(), Err(RejectReason::InvalidLabel)));
        let mut body = Body::new(); body.jump(Jump::BCond(255), 0).label(0);
        assert!(matches!(body.words(), Err(RejectReason::Encoding)));
        assert_eq!(encoded(Err(EncodeError::RegisterOutOfRange)), Err(RejectReason::Encoding));
    }
}
