// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Sosetta core library (`#![no_std]` core + optional `std` Mach-O & shared-cache engine).

#![cfg_attr(not(feature = "std"), no_std)]

pub mod decode;
pub mod encode;
pub mod rules;
pub mod runtime_tier;
pub mod aot_cache;
pub mod page_patch;
pub mod sha256;

#[cfg(feature = "std")]
pub mod a64;
#[cfg(feature = "std")]
pub mod cache;
#[cfg(feature = "std")]
pub mod cache_audit;
#[cfg(feature = "std")]
pub mod commpage;
#[cfg(feature = "std")]
pub mod dyld_cache;
#[cfg(feature = "std")]
pub mod entries;
#[cfg(feature = "std")]
pub mod image;
#[cfg(feature = "std")]
pub mod input;
#[cfg(feature = "std")]
pub mod islands;
#[cfg(feature = "std")]
pub mod json;
#[cfg(feature = "std")]
pub mod macho;
#[cfg(feature = "std")]
pub mod pauth;
#[cfg(feature = "std")]
pub mod pacga;
#[cfg(feature = "std")]
pub mod proof;
#[cfg(feature = "std")]
pub mod roots;
#[cfg(feature = "std")]
pub mod stage1;
#[cfg(feature = "std")]
pub mod stage2;
#[cfg(feature = "std")]
pub mod system;
#[cfg(feature = "std")]
pub mod verdict;
#[cfg(feature = "std")]
pub mod tables;
#[cfg(feature = "std")]
pub mod target;
#[cfg(feature = "std")]
pub mod trust;

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::json::Json;
    use crate::decode::{classify_sm8250, VerdictKind};
    use crate::macho::{thin_arm64e, verify_code_pages, CodeSigRange};
    use crate::rules::{lower_sm8250, LoweringKind, RejectReason};
    use crate::sha256::sha256;
    use crate::stage2::{translate, RetainedPolicy};
    use crate::verdict::{classify, Status};

    fn signed_fixture(words: &[u32], page_shift: u8, pages: usize, cms: &[u8]) -> Vec<u8> {
        let base: u64 = 0x1_0000_0000;
        let text_off: usize = 0x400;
        let const_off: usize = 0x500;
        let page_size: usize = 1usize << page_shift;
        let sig_off: usize = page_size * pages;
        let ident = b"route-a.rust-synthetic\0";
        let version: u32 = 0x20400;
        let ident_off: usize = 88;
        let hash_off: usize = ((ident_off + ident.len() + 7) / 8) * 8;
        let mut cd = vec![0u8; hash_off + 32 * pages];
        let cd_flags: u32 = if cms.is_empty() { 2 } else { 0 };
        let cd_len = cd.len() as u32;
        cd[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes());
        cd[4..8].copy_from_slice(&cd_len.to_be_bytes());
        cd[8..12].copy_from_slice(&version.to_be_bytes());
        cd[12..16].copy_from_slice(&cd_flags.to_be_bytes());
        cd[16..20].copy_from_slice(&(hash_off as u32).to_be_bytes());
        cd[20..24].copy_from_slice(&(ident_off as u32).to_be_bytes());
        cd[28..32].copy_from_slice(&(pages as u32).to_be_bytes());
        cd[32..36].copy_from_slice(&(sig_off as u32).to_be_bytes());
        cd[36] = 32;
        cd[37] = 2;
        cd[39] = page_shift;
        cd[ident_off..ident_off + ident.len()].copy_from_slice(ident);

        let (sb_hdr_len, cms_blob) = if cms.is_empty() {
            (20usize, Vec::new())
        } else {
            let mut b = Vec::with_capacity(8 + cms.len());
            b.extend_from_slice(&0xFADE_0B01u32.to_be_bytes());
            b.extend_from_slice(&((8 + cms.len()) as u32).to_be_bytes());
            b.extend_from_slice(cms);
            (28usize, b)
        };
        let sig_size = sb_hdr_len + cd.len() + cms_blob.len();

        let make_sec = |name: &[u8], off: usize, sz: usize, flags: u32| -> Vec<u8> {
            let mut s = vec![0u8; 80];
            s[..name.len()].copy_from_slice(name);
            s[16..22].copy_from_slice(b"__TEXT");
            s[32..40].copy_from_slice(&(base + off as u64).to_le_bytes());
            s[40..48].copy_from_slice(&(sz as u64).to_le_bytes());
            s[48..52].copy_from_slice(&(off as u32).to_le_bytes());
            s[52..56].copy_from_slice(&2u32.to_le_bytes());
            s[64..68].copy_from_slice(&flags.to_le_bytes());
            s
        };

        let mut text_cmd = vec![0u8; 72];
        text_cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes());
        text_cmd[4..8].copy_from_slice(&232u32.to_le_bytes());
        text_cmd[8..14].copy_from_slice(b"__TEXT");
        text_cmd[24..32].copy_from_slice(&base.to_le_bytes());
        text_cmd[32..40].copy_from_slice(&(sig_off as u64).to_le_bytes());
        text_cmd[48..56].copy_from_slice(&(sig_off as u64).to_le_bytes());
        text_cmd[56..60].copy_from_slice(&5u32.to_le_bytes());
        text_cmd[60..64].copy_from_slice(&5u32.to_le_bytes());
        text_cmd[64..68].copy_from_slice(&2u32.to_le_bytes());
        text_cmd.extend_from_slice(&make_sec(b"__text", text_off, words.len() * 4, 0x8000_0400));
        text_cmd.extend_from_slice(&make_sec(b"__const", const_off, 16, 0));

        let mut le_cmd = vec![0u8; 72];
        le_cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes());
        le_cmd[4..8].copy_from_slice(&72u32.to_le_bytes());
        le_cmd[8..18].copy_from_slice(b"__LINKEDIT");
        le_cmd[24..32].copy_from_slice(&(base + sig_off as u64).to_le_bytes());
        le_cmd[32..40].copy_from_slice(&(page_size.max(0x1000) as u64).to_le_bytes());
        le_cmd[40..48].copy_from_slice(&(sig_off as u64).to_le_bytes());
        le_cmd[48..56].copy_from_slice(&(sig_size as u64).to_le_bytes());
        le_cmd[56..60].copy_from_slice(&1u32.to_le_bytes());
        le_cmd[60..64].copy_from_slice(&1u32.to_le_bytes());

        let mut main_cmd = vec![0u8; 24];
        main_cmd[0..4].copy_from_slice(&0x8000_0028u32.to_le_bytes());
        main_cmd[4..8].copy_from_slice(&24u32.to_le_bytes());
        main_cmd[8..16].copy_from_slice(&(text_off as u64).to_le_bytes());

        let mut cs_cmd = vec![0u8; 16];
        cs_cmd[0..4].copy_from_slice(&0x1Du32.to_le_bytes());
        cs_cmd[4..8].copy_from_slice(&16u32.to_le_bytes());
        cs_cmd[8..12].copy_from_slice(&(sig_off as u32).to_le_bytes());
        cs_cmd[12..16].copy_from_slice(&(sig_size as u32).to_le_bytes());

        let cmds = [text_cmd, le_cmd, main_cmd, cs_cmd];
        let sizeofcmds: usize = cmds.iter().map(|c| c.len()).sum();

        let mut data = vec![0u8; sig_off + sig_size];
        data[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
        data[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
        data[8..12].copy_from_slice(&0x8000_0002u32.to_le_bytes());
        data[12..16].copy_from_slice(&2u32.to_le_bytes());
        data[16..20].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
        data[20..24].copy_from_slice(&(sizeofcmds as u32).to_le_bytes());
        let mut at = 32;
        for c in &cmds {
            data[at..at + c.len()].copy_from_slice(c);
            at += c.len();
        }
        for (i, &w) in words.iter().enumerate() {
            data[text_off + 4 * i..text_off + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        for p in 0..pages {
            let chunk = &data[p * page_size..((p + 1) * page_size).min(sig_off)];
            let d = sha256(chunk);
            cd[hash_off + 32 * p..hash_off + 32 * (p + 1)].copy_from_slice(&d);
        }
        let mut sb = Vec::with_capacity(sig_size);
        sb.extend_from_slice(&0xFADE_0CC0u32.to_be_bytes());
        sb.extend_from_slice(&(sig_size as u32).to_be_bytes());
        if cms.is_empty() {
            sb.extend_from_slice(&1u32.to_be_bytes());
            sb.extend_from_slice(&0u32.to_be_bytes());
            sb.extend_from_slice(&20u32.to_be_bytes());
            sb.extend_from_slice(&cd);
        } else {
            sb.extend_from_slice(&2u32.to_be_bytes());
            sb.extend_from_slice(&0u32.to_be_bytes());
            sb.extend_from_slice(&28u32.to_be_bytes());
            sb.extend_from_slice(&0x10000u32.to_be_bytes());
            sb.extend_from_slice(&((28 + cd.len()) as u32).to_be_bytes());
            sb.extend_from_slice(&cd);
            sb.extend_from_slice(&cms_blob);
        }
        data[sig_off..].copy_from_slice(&sb);
        data
    }

    fn field<'a>(report: &'a Json, path: &[&str]) -> &'a Json {
        path.iter().fold(report, |value, key| value.get(key).unwrap_or_else(|| panic!("no {key} in report")))
    }

    #[test]
    fn rules_and_classification_match_sm8250() {
        assert_eq!(classify(0xD503_30FF).feature, Some("FEAT_SB"));
        assert_eq!(classify(0xD53B_E0C8).feature, Some("FEAT_ECV"));
        assert_eq!(classify(0xDAC0_1820).feature, Some("FEAT_CSSC"));
        assert_eq!(classify(0x9AC0_1020).feature, Some("FEAT_MTE"));
        assert_eq!(classify(0xD400_0002).status, Status::Privileged);
        assert_eq!(lower_sm8250(0xD940_0041).unwrap().unwrap().kind, LoweringKind::Inline);
        assert_eq!(lower_sm8250(0x1E7E_00A3).unwrap().unwrap().words().unwrap().len(), 34);
        assert_eq!(lower_sm8250(0xD503_30FF).unwrap().unwrap().words().unwrap(), &[encode::DSB_SY, encode::ISB]);
        assert_eq!(lower_sm8250(0xD913_83E0).unwrap_err(), RejectReason::SpRelativeAccessBelowRedZone);
    }

    #[test]
    fn macos_16k_universal_cms_and_shared_helpers_translate_and_verify() {
        let mut words = vec![0xD503_233F, 0xD940_8041, 0xD503_30FF, 0xD53B_E0C8, 0xDAC0_1820];
        words.extend([0x1E7E_00A3; 30]); // 30x FJCVTZS share one helper: 132 + 30 * 16 bytes
        words.push(0xD65F_0BFF); // RETAA
        let thin = signed_fixture(&words, 14, 2, b"MACOSCMS12345678");
        let mut fat = Vec::new();
        for value in [0xCAFE_BABEu32, 1, 0x0100_000C, 0x8000_0002, 0x4000, thin.len() as u32, 14] {
            fat.extend_from_slice(&value.to_be_bytes());
        }
        fat.resize(0x4000, 0);
        fat.extend_from_slice(&thin);

        let (slice, meta) = thin_arm64e(&fat).unwrap();
        assert_eq!(meta.unwrap().offset, 0x4000);
        // Without CMS staging the CMS-signed image is refused.
        assert!(translate(slice, RetainedPolicy::Report, true, false, &Default::default()).is_err());

        let (out, report) = translate(slice, RetainedPolicy::Reject, true, true, &Default::default()).unwrap();
        assert_eq!(out.len(), thin.len());
        assert_eq!(field(&report, &["sosetta", "native_on_target"]), &Json::Bool(true));
        assert_eq!(field(&report, &["cms_staging", "stripped_cms_payload_bytes"]), &Json::Int(16));
        assert_eq!(field(&report, &["independent_signature", "code_page_shift"]), &Json::Int(14));
        assert_eq!(field(&report, &["independent_signature", "code_pages_verified"]), &Json::Int(2));
        assert_eq!(field(&report, &["instruction_edits"]), &Json::Int(1));
        let by_rule = field(&report, &["sosetta", "lowered", "by_rule"]);
        for (rule, count) in [("fjcvtzs", 30), ("sb", 1), ("cntvctss", 1), ("ctz", 1)] {
            assert_eq!(by_rule.get(rule), Some(&Json::Int(count)), "{rule}");
        }
        assert!(matches!(field(&report, &["sosetta", "lowered", "shared_helpers"]), Json::List(helpers) if helpers.len() == 1));
        assert_eq!(field(&report, &["sosetta", "native_requires", "CNTKCTL_EL1.EL0VCTEN"]), &Json::Int(1));
        let parsed = image::parse(&out).unwrap();
        assert_eq!(parsed.subtype_raw, 0);
        let region = parsed.code_signature.unwrap();
        let verified = verify_code_pages(&out, CodeSigRange { offset: region.offset, size: region.size }).unwrap();
        assert_eq!(&Json::Str(verified.cdhash), field(&report, &["cdhash"]));
    }

    #[test]
    fn exclusive_sequence_keeps_islands_out() {
        // LDXR x0, [x1]; LDAPUR x1, [x2, #8]; STXR w3, x0, [x1]; LDAPUR x1, [x2, #8]; RETAA
        let words = [0xC85F_7C20, 0xD940_8041, 0xC803_7C20, 0xD940_8041, 0xD65F_0BFF];
        let bin = signed_fixture(&words, 12, 1, &[]);
        let (_, report) = translate(&bin, RetainedPolicy::Report, false, false, &Default::default()).unwrap();
        assert!(matches!(field(&report, &["sosetta", "lowered", "islands"]), Json::List(islands) if islands.len() == 1));
        let retained = field(&report, &["sosetta", "retained"]);
        let Json::List(groups) = retained else { panic!("retained is not a list") };
        assert_eq!(groups.len(), 1);
        assert_eq!(field(&groups[0], &["reasons", "inside_exclusive_sequence"]), &Json::Int(1));
    }

    #[test]
    fn encoder_overflow_and_extended_classifier_guards() {
        assert_eq!(encode::ubfx(0, 0, 200, 100, 1), Err(encode::EncodeError::FieldOutOfRange));
        assert_eq!(encode::bfi(0, 0, 200, 100, 1), Err(encode::EncodeError::FieldOutOfRange));
        assert_eq!(encode::popcnt64(0xFFFF_FFFF_FFFF_FFFF), 64);

        assert_eq!(classify_sm8250(0x5400_0050).feature, Some("FEAT_HBC"));
        assert_eq!(classify_sm8250(0xCEC0_8420).feature, Some("FEAT_SM4"));
        assert_eq!(classify_sm8250(0xCE62_C820).feature, Some("FEAT_SM4"));
        assert_eq!(classify_sm8250(0xD460_00A0).feature, Some("FEAT_TME"));
        assert_eq!(classify_sm8250(0x4E22_EC20).feature, Some("FEAT_FHM"));
        assert_eq!(classify_sm8250(0x6E42_FC20).feature, Some("FEAT_BF16"));
        assert_eq!(classify_sm8250(0x4E82_A420).feature, Some("FEAT_I8MM"));
        assert_eq!(classify_sm8250(0xF83F_D100).feature, Some("FEAT_LS64"));
        assert_eq!(classify_sm8250(0x1901_0440).feature, Some("FEAT_MOPS"));
        assert_eq!(classify_sm8250(0x0200_1234).status, VerdictKind::Unknown);

        assert!(decode::is_exclusive_access_word(0xC87F_0020));
        assert!(decode::is_exclusive_access_word(0xC822_0020));
        assert!(decode::is_exclusive_access_word(0xD503_3F5F));
        assert!(!decode::is_exclusive_access_word(0xD400_0001));
    }

    /// Build a multi-function, multi-section signed arm64e Mach-O with LC_FUNCTION_STARTS
    /// and __unwind_info, so the `PostRiir` reservation closure and multi-span pools run
    /// end to end through `stage2::translate_with_mode(..., PlanMode::PostRiir)`.
    ///
    /// `__text` is exactly `text_words` at 0x400; `__text_cold` starts at `cold_off`,
    /// which leaves a gap no section owns, and is `cold_sec_size` long, zero after
    /// `cold_words`. `__unwind_info` follows it.
    fn signed_multifunc_fixture(
        text_words: &[u32],
        cold_off: usize,
        cold_words: &[u32],
        cold_sec_size: usize,
        fn_offsets_from_base: &[u64],
        seg_tail_zero_bytes: usize,
    ) -> Vec<u8> {
        let base: u64 = 0x1_0000_0000;
        let text_off: usize = 0x400;
        let text_sec_size = 4 * text_words.len();
        assert!(cold_off >= text_off + text_sec_size && cold_off % 4 == 0);
        let uw_off: usize = (cold_off + cold_sec_size + 15) & !15;

        // Build compact __unwind_info covering every declared function with frameless encoding 0x02000000
        let mut uw = vec![0u8; 28 + 12 + (20 + 8 * fn_offsets_from_base.len())];
        uw[0..4].copy_from_slice(&1u32.to_le_bytes()); // version = 1
        uw[4..8].copy_from_slice(&28u32.to_le_bytes()); // commonEncodingsArraySectionOffset
        uw[8..12].copy_from_slice(&0u32.to_le_bytes());
        uw[12..16].copy_from_slice(&28u32.to_le_bytes()); // personalityArraySectionOffset
        uw[16..20].copy_from_slice(&0u32.to_le_bytes());
        uw[20..24].copy_from_slice(&28u32.to_le_bytes()); // indexSectionOffset
        uw[24..28].copy_from_slice(&2u32.to_le_bytes()); // indexSectionCount (first + sentinel)
        let page_off: u32 = 28 + 24;
        let first_fn = fn_offsets_from_base.first().copied().unwrap_or(text_off as u64) as u32;
        let end_fn = (cold_off + cold_sec_size) as u32;
        // Index entry 0 + sentinel index entry 1 (12 bytes each = 24 bytes total -> adjust uw len)
        uw.resize(28 + 24 + 8 + 8 * fn_offsets_from_base.len(), 0);
        uw[28..32].copy_from_slice(&first_fn.to_le_bytes());
        uw[32..36].copy_from_slice(&page_off.to_le_bytes());
        uw[40..44].copy_from_slice(&end_fn.to_le_bytes());
        let uw_len = uw.len() as u32;
        uw[44..48].copy_from_slice(&uw_len.to_le_bytes());
        // Regular second-level page header (kind=2, entryPageOffset=8, entryCount=N)
        let pbase = page_off as usize;
        uw[pbase..pbase + 4].copy_from_slice(&2u32.to_le_bytes());
        uw[pbase + 4..pbase + 6].copy_from_slice(&8u16.to_le_bytes());
        uw[pbase + 6..pbase + 8].copy_from_slice(&(fn_offsets_from_base.len() as u16).to_le_bytes());
        for (i, &foff) in fn_offsets_from_base.iter().enumerate() {
            let e = pbase + 8 + 8 * i;
            uw[e..e + 4].copy_from_slice(&(foff as u32).to_le_bytes());
            uw[e + 4..e + 8].copy_from_slice(&0x0200_0000u32.to_le_bytes());
        }

        let raw_used_end = uw_off + uw.len() + seg_tail_zero_bytes;
        let sig_off = (raw_used_end + 0xFFF) & !0xFFF; // 4 KiB page-aligned
        let pages = sig_off / 0x1000;

        // Encode LC_FUNCTION_STARTS uleb128 blob in __LINKEDIT right before signature
        let mut fstarts = Vec::new();
        let mut prev = 0u64;
        for &foff in fn_offsets_from_base {
            let mut delta = foff - prev;
            prev = foff;
            loop {
                let mut byte = (delta & 0x7F) as u8;
                delta >>= 7;
                if delta != 0 {
                    byte |= 0x80;
                }
                fstarts.push(byte);
                if delta == 0 {
                    break;
                }
            }
        }
        fstarts.push(0);
        while (fstarts.len() & 7) != 0 {
            fstarts.push(0);
        }
        // Place fstarts at start of __LINKEDIT, and CodeSignature after fstarts? Wait: CodeDirectory code_limit must equal sig_off!
        // Put LC_FUNCTION_STARTS in __LINKEDIT at sig_off, and CodeSignature right after? No — CodeDirectory requires code_limit == sig.offset!
        // So put LC_FUNCTION_STARTS inside a read-only __LINKEDIT range BEFORE sig_off: `__TEXT` ends at `text_seg_end`, `__LINKEDIT` starts at `text_seg_end`!
        let text_seg_end = sig_off;
        let le_start = text_seg_end;
        let actual_sig_off = le_start + 0x1000; // 1 page of __LINKEDIT holding fstarts, then CodeSignature at actual_sig_off!
        let total_pages = actual_sig_off / 0x1000;

        let ident = b"route-a.post-riir-multifunc\0";
        let ident_off: usize = 88;
        let hash_off: usize = ((ident_off + ident.len() + 7) / 8) * 8;
        let mut cd = vec![0u8; hash_off + 32 * total_pages];
        let cd_len = cd.len() as u32;
        cd[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes());
        cd[4..8].copy_from_slice(&cd_len.to_be_bytes());
        cd[8..12].copy_from_slice(&0x20400u32.to_be_bytes());
        cd[12..16].copy_from_slice(&2u32.to_be_bytes()); // CS_ADHOC
        cd[16..20].copy_from_slice(&(hash_off as u32).to_be_bytes());
        cd[20..24].copy_from_slice(&(ident_off as u32).to_be_bytes());
        cd[28..32].copy_from_slice(&(total_pages as u32).to_be_bytes());
        cd[32..36].copy_from_slice(&(actual_sig_off as u32).to_be_bytes());
        cd[36] = 32;
        cd[37] = 2;
        cd[39] = 12;
        cd[ident_off..ident_off + ident.len()].copy_from_slice(ident);
        let sig_size = 20 + cd.len();

        let make_sec = |name: &[u8], off: usize, sz: usize, flags: u32| -> Vec<u8> {
            let mut sc = vec![0u8; 80];
            sc[..name.len()].copy_from_slice(name);
            sc[16..22].copy_from_slice(b"__TEXT");
            sc[32..40].copy_from_slice(&(base + off as u64).to_le_bytes());
            sc[40..48].copy_from_slice(&(sz as u64).to_le_bytes());
            sc[48..52].copy_from_slice(&(off as u32).to_le_bytes());
            sc[52..56].copy_from_slice(&2u32.to_le_bytes());
            sc[64..68].copy_from_slice(&flags.to_le_bytes());
            sc
        };

        let mut secs = Vec::new();
        let mut nsects = 0u32;
        secs.extend_from_slice(&make_sec(b"__text", text_off, text_sec_size, 0x8000_0400));
        nsects += 1;
        if cold_sec_size > 0 {
            secs.extend_from_slice(&make_sec(b"__text_cold", cold_off, cold_sec_size, 0x8000_0400));
            nsects += 1;
        }
        secs.extend_from_slice(&make_sec(b"__unwind_info", uw_off, uw.len(), 0));
        nsects += 1;

        let mut text_cmd = vec![0u8; 72];
        let text_cmd_sz = (72 + secs.len()) as u32;
        text_cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes());
        text_cmd[4..8].copy_from_slice(&text_cmd_sz.to_le_bytes());
        text_cmd[8..14].copy_from_slice(b"__TEXT");
        text_cmd[24..32].copy_from_slice(&base.to_le_bytes());
        text_cmd[32..40].copy_from_slice(&(text_seg_end as u64).to_le_bytes());
        text_cmd[48..56].copy_from_slice(&(text_seg_end as u64).to_le_bytes());
        text_cmd[56..60].copy_from_slice(&5u32.to_le_bytes());
        text_cmd[60..64].copy_from_slice(&5u32.to_le_bytes());
        text_cmd[64..68].copy_from_slice(&nsects.to_le_bytes());
        text_cmd.extend_from_slice(&secs);

        let le_filesize = 0x1000 + sig_size;
        let le_vmsize = (le_filesize + 0xFFF) & !0xFFF;
        let mut le_cmd = vec![0u8; 72];
        le_cmd[0..4].copy_from_slice(&0x19u32.to_le_bytes());
        le_cmd[4..8].copy_from_slice(&72u32.to_le_bytes());
        le_cmd[8..18].copy_from_slice(b"__LINKEDIT");
        le_cmd[24..32].copy_from_slice(&(base + le_start as u64).to_le_bytes());
        le_cmd[32..40].copy_from_slice(&(le_vmsize as u64).to_le_bytes());
        le_cmd[40..48].copy_from_slice(&(le_start as u64).to_le_bytes());
        le_cmd[48..56].copy_from_slice(&(le_filesize as u64).to_le_bytes());
        le_cmd[56..60].copy_from_slice(&1u32.to_le_bytes());
        le_cmd[60..64].copy_from_slice(&1u32.to_le_bytes());

        let mut main_cmd = vec![0u8; 24];
        main_cmd[0..4].copy_from_slice(&0x8000_0028u32.to_le_bytes());
        main_cmd[4..8].copy_from_slice(&24u32.to_le_bytes());
        main_cmd[8..16].copy_from_slice(&(fn_offsets_from_base[0]).to_le_bytes());

        let mut fs_cmd = vec![0u8; 16];
        fs_cmd[0..4].copy_from_slice(&0x26u32.to_le_bytes()); // LC_FUNCTION_STARTS
        fs_cmd[4..8].copy_from_slice(&16u32.to_le_bytes());
        fs_cmd[8..12].copy_from_slice(&(le_start as u32).to_le_bytes());
        fs_cmd[12..16].copy_from_slice(&(fstarts.len() as u32).to_le_bytes());

        let mut cs_cmd = vec![0u8; 16];
        cs_cmd[0..4].copy_from_slice(&0x1Du32.to_le_bytes());
        cs_cmd[4..8].copy_from_slice(&16u32.to_le_bytes());
        cs_cmd[8..12].copy_from_slice(&(actual_sig_off as u32).to_le_bytes());
        cs_cmd[12..16].copy_from_slice(&(sig_size as u32).to_le_bytes());

        let cmds = [text_cmd, le_cmd, main_cmd, fs_cmd, cs_cmd];
        let sizeofcmds: usize = cmds.iter().map(|c| c.len()).sum();
        assert!(32 + sizeofcmds <= text_off);

        let mut data = vec![0u8; actual_sig_off + sig_size];
        data[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
        data[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes());
        data[8..12].copy_from_slice(&0x8000_0002u32.to_le_bytes());
        data[12..16].copy_from_slice(&2u32.to_le_bytes());
        data[16..20].copy_from_slice(&(cmds.len() as u32).to_le_bytes());
        data[20..24].copy_from_slice(&(sizeofcmds as u32).to_le_bytes());
        let mut at = 32;
        for c in &cmds {
            data[at..at + c.len()].copy_from_slice(c);
            at += c.len();
        }
        for (i, &w) in text_words.iter().enumerate() {
            data[text_off + 4 * i..text_off + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, &w) in cold_words.iter().enumerate() {
            data[cold_off + 4 * i..cold_off + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        data[uw_off..uw_off + uw.len()].copy_from_slice(&uw);
        data[le_start..le_start + fstarts.len()].copy_from_slice(&fstarts);

        for p in 0..total_pages {
            let chunk = &data[p * 0x1000..((p + 1) * 0x1000).min(actual_sig_off)];
            let d = sha256(chunk);
            cd[hash_off + 32 * p..hash_off + 32 * (p + 1)].copy_from_slice(&d);
        }
        let mut sb = Vec::with_capacity(sig_size);
        sb.extend_from_slice(&0xFADE_0CC0u32.to_be_bytes());
        sb.extend_from_slice(&(sig_size as u32).to_be_bytes());
        sb.extend_from_slice(&1u32.to_be_bytes());
        sb.extend_from_slice(&0u32.to_be_bytes());
        sb.extend_from_slice(&20u32.to_be_bytes());
        sb.extend_from_slice(&cd);
        data[actual_sig_off..].copy_from_slice(&sb);
        let _ = pages;
        data
    }

    const SB: u32 = 0xD503_30FF;
    const CNTVCTSS_X8: u32 = 0xD53B_E0C8;
    const SHA512H: u32 = 0xCE60_8020;
    const IRG: u32 = 0x9AC0_1020;
    const CTZ_X0_X1: u32 = 0xDAC0_1820;
    const EOR3: u32 = 0xCE03_1041;
    const FJCVTZS: u32 = 0x1E7E_00A3;
    const RET: u32 = 0xD65F_03C0;
    const LDXR_X0_X1: u32 = 0xC85F_7C20;
    const STXR_W2_X0_X1: u32 = 0xC802_7C20;
    const CBNZ_W0_PLUS8: u32 = 0x3500_0040;

    /// fn0 at 0x400 holds the sites; fn1 at 0x418 is libsyscall's `__getpid`
    /// shape with a lowerable site inside its window; `tail` follows at 0x42c.
    /// The cold function at 0x480 is all the image has after a 0x54..0x80 gap.
    fn reservation_fixture(tail: &[u32], starts: &[u64]) -> Vec<u8> {
        let mut text = vec![
            SB,                                                         // 0x400
            CNTVCTSS_X8,                                                // 0x404
            encode::branch_link(0x1_0000_0408, 0x1_0000_0418).unwrap(), // 0x408: bl fn1
            SHA512H,                                                    // 0x40c
            IRG,                                                        // 0x410
            RET,                                                        // 0x414
            LDXR_X0_X1,                                                 // 0x418 fn1
            CTZ_X0_X1,                                                  // 0x41c: inside the window
            CBNZ_W0_PLUS8,                                              // 0x420: early exit to 0x428
            STXR_W2_X0_X1,                                              // 0x424
            RET,                                                        // 0x428: the reservation may be set here
        ];
        text.extend_from_slice(tail);
        // `__text_cold` is 0x480..0xf88, zero after its three words, and
        // `__unwind_info` ends within 16 bytes of the segment end, so the
        // segment has no tail pool and the only bytes no section owns are the
        // gap before 0x480.
        signed_multifunc_fixture(&text, 0x480, &[EOR3, FJCVTZS, RET], 0xF88 - 0x480, starts, 0)
    }

    fn post_riir(image: &[u8]) -> (Vec<u8>, Json) {
        use crate::stage2::{translate_with_mode, PlanMode};
        let (output, report) = translate_with_mode(image, RetainedPolicy::Report, true, false, &Default::default(),
                                                   PlanMode::PostRiir).unwrap();
        let signature = image::parse(&output).unwrap().code_signature.unwrap();
        let verified = verify_code_pages(&output, CodeSigRange { offset: signature.offset, size: signature.size }).unwrap();
        assert_eq!(&Json::Str(verified.cdhash), field(&report, &["cdhash"]));
        (output, report)
    }

    fn tiers(report: &Json) -> [i128; 4] {
        ["tier2_jit_eligible", "tier1_emulate_only", "exclusive_blocked", "architectural_unlowerable"].map(|tier| {
            match field(report, &["sosetta", "retained_runtime_tiers", tier]) {
                Json::Int(count) => *count,
                other => panic!("{tier}: {other:?}"),
            }
        })
    }

    #[test]
    fn complex_aot_preserves_exclusives_and_copes_with_three_scratch_collisions() {
        let words = [0x6E9D_E7DF, 0x6E82_C420, 0x6F60_7800, RET];
        let (_, report) = post_riir(&signed_fixture(&words, 14, 1, &[]));
        assert_eq!(tiers(&report), [0; 4]);
        for (rule, count) in [("fcadd", 1), ("fcmla", 2)] {
            assert_eq!(field(&report, &["sosetta", "lowered", "by_rule", rule]), &Json::Int(count));
        }
        let locked = signed_fixture(&[LDXR_X0_X1, words[1], STXR_W2_X0_X1, RET], 14, 1, &[]);
        let (out, report) = post_riir(&locked);
        assert_eq!(tiers(&report), [0, 0, 1, 0]);
        assert_eq!(&out[0x404..0x408], &locked[0x404..0x408]);
    }

    #[test]
    fn scalar_frintts_aot_uses_islands_only_outside_reservations() {
        let image = signed_fixture(&[0x1E68_C3FF, 0x1E29_4000, RET], 14, 1, &[]);
        let (_, report) = post_riir(&image);
        assert_eq!(tiers(&report), [0; 4]);
        for rule in ["frint32x", "frint64z"] {
            assert_eq!(field(&report, &["sosetta", "lowered", "by_rule", rule]), &Json::Int(1));
        }
        let locked = signed_fixture(&[LDXR_X0_X1, 0x1E68_4000, STXR_W2_X0_X1, RET], 14, 1, &[]);
        let (out, report) = post_riir(&locked);
        assert_eq!(tiers(&report), [0, 0, 1, 0]);
        assert_eq!(&out[0x404..0x408], &locked[0x404..0x408]);
    }

    #[test]
    fn cssc_cnt_aot_islands_respect_exclusive_regions() {
        let image = signed_fixture(&[0xDAC0_1C00, 0x5AC0_1C20, 0xDAC0_1FE2, RET], 14, 1, &[]);
        let (out, report) = post_riir(&image);
        assert_eq!(tiers(&report), [0; 4]);
        assert_eq!(field(&report, &["sosetta", "lowered", "by_rule", "cnt"]), &Json::Int(3));
        let read = |p: usize| u32::from_le_bytes(out[p..p + 4].try_into().unwrap());
        for (site, len) in [(0x400usize, 13), (0x404, 12)] {
            let island = encode::branch_target(read(site), site as u64).unwrap() as usize;
            let back = island + len * 4;
            assert_eq!(encode::branch_target(read(back), back as u64), Some((site + 4) as u64));
        }
        assert_eq!(read(0x408), 0xAA1F_03E2);
        let locked = signed_fixture(&[LDXR_X0_X1, 0xDAC0_1C63, STXR_W2_X0_X1, RET], 14, 1, &[]);
        let (out, report) = post_riir(&locked);
        assert_eq!(tiers(&report), [0, 0, 1, 0]);
        assert_eq!(&out[0x404..0x408], &locked[0x404..0x408]);
    }

    #[test]
    fn cssc_abs_aot_returns_to_the_next_site() {
        let image = signed_fixture(&[0x5AC0_2000, 0xDAC0_2020, 0xDAC0_23E2, RET], 14, 1, &[]);
        let (out, report) = post_riir(&image);
        assert_eq!(tiers(&report), [0; 4]);
        assert_eq!(field(&report, &["sosetta", "lowered", "by_rule", "abs"]), &Json::Int(3));
        let read = |p: usize| u32::from_le_bytes(out[p..p + 4].try_into().unwrap());
        for (site, body) in [
            (0x400usize, [0x2A00_03E0, 0x36F8_0040, 0x4B00_03E0]),
            (0x404usize, [0xAA01_03E0, 0xB6F8_0040, 0xCB00_03E0]),
        ] {
            let island = encode::branch_target(read(site), site as u64).unwrap() as usize;
            assert_eq!([read(island), read(island + 4), read(island + 8)], body);
            let skip = ((read(island + 4) >> 5) & 0x3FFF) as usize;
            assert_eq!(island + 4 + 4 * skip, island + 12);
            assert_eq!(encode::branch_target(read(island + 12), (island + 12) as u64),
                       Some((site + 4) as u64));
        }
        assert_eq!(read(0x408), 0xAA1F_03E2);
        assert_eq!(read(0x40C), RET);
        let locked = signed_fixture(&[LDXR_X0_X1, 0xDAC0_2063, STXR_W2_X0_X1, RET], 14, 1, &[]);
        let (out, report) = post_riir(&locked);
        assert_eq!(tiers(&report), [0, 0, 1, 0]);
        assert_eq!(&out[0x404..0x408], &locked[0x404..0x408]);
    }

    #[test]
    fn post_riir_lets_a_closed_image_keep_its_islands_and_pools_only_unowned_bytes() {
        let image = reservation_fixture(&[], &[0x400, 0x418, 0x480]);

        // The reference: the early exit's escape blocks every island, and there is no segment-tail pool.
        let (_, reference) = translate(&image, RetainedPolicy::Report, true, false, &Default::default()).unwrap();
        assert_eq!(field(&reference, &["sosetta", "island_pool"]), &Json::Null);
        assert!(matches!(field(&reference, &["sosetta", "lowered", "islands"]), Json::List(islands) if islands.is_empty()));
        assert_eq!(field(&reference, &["sosetta", "exclusive_state", "unresolved_escape_blocks_islands"]), &Json::Bool(true));

        let (_, report) = post_riir(&image);
        let state = field(&report, &["sosetta", "exclusive_state"]);
        assert_eq!(state.get("mode"), Some(&Json::Str("closed-consumers-v1".into())));
        // The escape is still reported; it no longer blocks, because the one store-exclusive is closed.
        let Some(Json::List(escapes)) = state.get("escapes") else { panic!("no escapes") };
        assert_eq!(escapes.len(), 1);
        assert_eq!(escapes[0].get("va"), Some(&Json::Str("0x100000428".into())));
        assert_eq!(state.get("store_exclusives"), Some(&Json::Int(1)));
        assert_eq!(state.get("store_exclusives_closed"), Some(&Json::Bool(true)));
        assert_eq!(state.get("unresolved_escape_blocks_islands"), Some(&Json::Bool(false)));

        // The pool is the gap after `__text` (0x42c + 16 guard, aligned: 0x440..0x480) and
        // nothing of `__text_cold`'s own zero bytes.
        let pool = field(&report, &["sosetta", "island_pool"]);
        assert_eq!(pool.get("va"), Some(&Json::Str("0x100000440".into())));
        assert_eq!((pool.get("bytes"), pool.get("used_bytes"), pool.get("span_count")),
                   (Some(&Json::Int(64)), Some(&Json::Int(36)), Some(&Json::Int(1))));
        assert_eq!(field(&report, &["sosetta", "island_pool", "spans"]).compact().matches("__text").count(), 1);
        let Json::List(islands) = field(&report, &["sosetta", "lowered", "islands"]) else { panic!("no islands") };
        for island in islands {
            let Some(Json::Int(at)) = island.get("island_fileoff") else { panic!("no island offset") };
            assert!((0x440..0x480).contains(at), "island at {at:#x}");
        }
        let by_rule = field(&report, &["sosetta", "lowered", "by_rule"]);
        assert_eq!(by_rule.compact(), r#"{"cntvctss": 1, "eor3": 1, "sb": 1}"#);
        // fjcvtzs no longer fits; sha512h has no rule; ctz sits inside the window; irg is MTE.
        assert_eq!(tiers(&report), [1, 1, 1, 1]);
    }

    #[test]
    fn post_riir_blocks_every_island_while_a_store_exclusive_is_open() {
        // fn2 at 0x42c consumes whatever fn1's early exit left: bl fn1; stxr; ret.
        let tail = [encode::branch_link(0x1_0000_042C, 0x1_0000_0418).unwrap(), STXR_W2_X0_X1, RET];
        let (_, report) = post_riir(&reservation_fixture(&tail, &[0x400, 0x418, 0x42C, 0x480]));
        let state = field(&report, &["sosetta", "exclusive_state"]);
        assert_eq!(state.get("store_exclusives"), Some(&Json::Int(2)));
        assert_eq!(state.get("store_exclusives_closed"), Some(&Json::Bool(false)));
        assert_eq!(state.get("unresolved_escape_blocks_islands"), Some(&Json::Bool(true)));
        assert_eq!(field(state, &["open_store_exclusives"]).compact(),
                   r#"[{"at": "0x100000430", "reason": "reachable from a call return without a load-exclusive", "va": "0x100000430"}]"#);
        assert!(matches!(field(&report, &["sosetta", "lowered", "islands"]), Json::List(islands) if islands.is_empty()));
        // sb, cntvctss, ctz, eor3 and fjcvtzs all wait on the reservation.
        assert_eq!(tiers(&report), [0, 1, 5, 1]);
    }
}
