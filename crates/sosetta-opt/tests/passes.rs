// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use sosetta_opt::{a77_layout::*, loop_simd::*, pauth_fold::*, Error, Region};
const RET: u32 = 0xd65f03c0;
const NOP: u32 = 0xd503201f;
const ADD: u32 = 0x91000400;
const SM: Features = Features {
    pauth: false,
    bti: false,
};
fn region(code: &[u32]) -> Region<'_> {
    Region {
        base: 0x1000,
        code,
        pool: &[],
    }
}
fn fold(code: &[u32]) -> Result<Fold, Error> {
    fold_redundant_pauth(region(code), SM)
}
fn profile(entries: &[(usize, u64)]) -> Vec<Block> {
    entries
        .iter()
        .map(|&(start, count)| Block { start, count })
        .collect()
}
#[test]
fn exact_hints_and_target() {
    let hints = [
        0xd503231f, 0xd503233f, 0xd503235f, 0xd503237f, 0xd503239f, 0xd50323bf, 0xd50323df,
        0xd50323ff, 0xd50320ff, 0xd503241f, 0xd503245f, 0xd503249f, 0xd50324df, NOP, 0xd503203f,
        RET,
    ];
    let f = fold(&hints).unwrap();
    assert_eq!((f.eliminated, f.bytes_saved), (14, 56));
    assert_eq!(f.image.words, [0xd503203f, RET]);
    for features in [
        Features {
            pauth: true,
            bti: false,
        },
        Features {
            pauth: false,
            bti: true,
        },
    ] {
        assert_eq!(
            fold_redundant_pauth(region(&hints), features).unwrap_err(),
            Error::Unsupported
        );
    }
}
#[test]
fn signed_branch_fields_and_hint_targets() {
    for (op, bits, shift) in [
        (0x14000000, 26, 0),
        (0x94000000, 26, 0),
        (0x54000001, 19, 5),
        (0xb4000007, 19, 5),
        (0x35000005, 19, 5),
        (0xb6380003, 14, 5),
        (0x37180004, 14, 5),
    ] {
        let enc = |v: i32| op | (((v as u32) & ((1u32 << bits) - 1)) << shift);
        let f = fold(&[enc(3), NOP, enc(-2), NOP, RET]).unwrap();
        assert_eq!(f.image.words, [enc(2), enc(-1), RET]);
        assert_eq!(f.image.relocated_branches, 2);
    }
}
#[test]
fn data_targets_and_page_crossing() {
    // ADR to word 3 and back to 0, and LDR X0 to the pool across four holes.
    let code = [0x10000060, NOP, NOP, 0x10ffffa1, 0x58000080, NOP, NOP, RET];
    let f = fold_redundant_pauth(
        Region {
            pool: &[NOP, 42],
            ..region(&code)
        },
        SM,
    )
    .unwrap();
    assert_eq!(
        f.image.words,
        [0x10000020, 0x10ffffe1, 0x58000040, RET, NOP, 42]
    );
    // Old PC 0x1ff0 addresses 0x2008. After compaction, target is 0x1ff8.
    for (low, new) in [
        (0x91002042, 0x913fe042),
        (0xf9400442, 0xf947fc42),
        (0xb9400842, 0xb94ff842),
    ] {
        let code = [0xb0000002, low, NOP, NOP, NOP, NOP, RET];
        let add = low == 0x91002042;
        let r = Region {
            base: if add { 0x1ff0 } else { 0x1fec },
            code: &code,
            pool: &[7, 8],
        };
        let f = fold_redundant_pauth(r, SM).unwrap();
        assert_eq!(f.image.pool_start, 3);
        assert_eq!(&f.image.words[..2], &[0x90000002, new]);
    }
}
#[test]
fn unresolved_or_computed_edges_fail_closed() {
    for code in [
        &[0xd61f0020, RET][..],
        &[0xd63f0000, RET],
        &[0xd65f0020],
        &[0x14000002, RET],
        &[0x54000050, RET],
        &[0x58000020, RET],
        &[0x10000040, RET],
        &[0x90000001, RET],
        &[0x14000002, 0x90000001, 0x91000021, RET],
        &[ADD],
    ] {
        assert!(fold(code).is_err());
        assert!(layout(region(code), &profile(&[(0, 1)]), 10, 12).is_err());
    }
    assert_eq!(fold(&[0x94000002, RET]).unwrap_err(), Error::External);
}
#[test]
fn hot_trace_inverts_and_repairs_fallthrough() {
    for (op, flipped) in [
        (0x54000040, 0x54000001),
        (0xb4000041, 0xb5000001),
        (0x35000042, 0x34000002),
    ] {
        let code = [op, RET, ADD, RET];
        let l = layout(
            region(&code),
            &profile(&[(0, 100), (1, 1), (2, 99)]),
            10,
            12,
        )
        .unwrap();
        assert_eq!(l.inverted, 1);
        assert_eq!(l.image.words, [flipped | 3 << 5, ADD, RET, RET]);
    }
    let code = [0x54000040, ADD, RET];
    let l = layout(
        region(&code),
        &profile(&[(0, 100), (1, 1), (2, 100)]),
        10,
        12,
    )
    .unwrap();
    assert_eq!(l.bridges, 1);
    assert_eq!(l.image.words, [0x54000041, RET, ADD, 0x17fffffe]);
    assert_eq!(
        layout(region(&code), &profile(&[(0, 1), (1, 1)]), 1, 12).unwrap_err(),
        Error::BadProfile
    );
}
#[test]
fn align_only_on_cold_acyclic_entry() {
    let code = [ADD, ADD, 0xb5ffffe1, RET];
    let b = profile(&[(0, 1), (1, 900), (3, 1)]);
    let l = layout(region(&code), &b, 10, 12).unwrap();
    assert_eq!(l.image.words, [ADD, NOP, NOP, NOP, ADD, 0xb5ffffe1, RET]);
    assert_eq!(l.image.map[1] * 4 % 16, 0);
    assert_eq!(layout(region(&code), &b, 10, 8).unwrap().padding_bytes, 0);
    assert_eq!(layout(region(&code), &b, 1, 12).unwrap().padding_bytes, 0);
    let cycle = [ADD, ADD, 0xb5ffffc1, RET];
    assert_eq!(layout(region(&cycle), &b, 10, 12).unwrap().padding_bytes, 0);
}
#[test]
fn layout_repairs_addresses_and_rejects_expanded_tbz() {
    let code = [0x54000040, RET, 0x10ffffe0, RET];
    let l = layout(region(&code), &profile(&[(0, 10), (1, 1), (2, 9)]), 5, 12).unwrap();
    assert_eq!(l.image.words, [0x54000061, 0x10000040, RET, RET]);
    let mut far = vec![ADD; 8200];
    far[0] = 0x36000040;
    far[1] = RET;
    far[8199] = RET;
    assert_eq!(
        layout(region(&far), &profile(&[(0, 100), (1, 1), (2, 99)]), 10, 0).unwrap_err(),
        Error::OutOfRange
    );
}
#[test]
fn complete_loop_or_skip() {
    let target = Target {
        dotprod: true,
        fp16: true,
    };
    for k in [
        Kind::I8,
        Kind::U8,
        Kind::F16,
        Kind::F32,
        Kind::AxpyF16,
        Kind::AxpyF32,
    ] {
        let src = scalar(k);
        let Upgrade::Rewritten { kind, words } = upgrade_hot_loop(src, target) else {
            panic!()
        };
        assert_eq!(kind, k);
        assert_ne!(src, words);
        for i in 0..src.len() {
            for bad in [0x94000000, 0xf9000020, NOP, src[i] ^ 1] {
                let mut changed = src.to_vec();
                changed[i] = bad;
                assert_eq!(
                    upgrade_hot_loop(&changed, target),
                    Upgrade::Skipped(Reason::UnknownLoop)
                );
            }
        }
        if !matches!(k, Kind::F32 | Kind::AxpyF32) {
            assert_eq!(
                upgrade_hot_loop(
                    src,
                    Target {
                        dotprod: false,
                        fp16: false
                    }
                ),
                Upgrade::Skipped(Reason::MissingFeature)
            );
        }
    }
}

#[test]
fn a_join_is_not_a_loop_header() {
    // The direct and fallthrough paths both reach word 2, but neither recurs.
    let code = [0x54000040, ADD, RET];
    let b = profile(&[(0, 1), (1, 1), (2, 2)]);
    let l = layout(region(&code), &b, 2, 12).unwrap();
    assert_eq!(l.padding_bytes, 0);
    assert_eq!(l.image.map[2], 1);
}
