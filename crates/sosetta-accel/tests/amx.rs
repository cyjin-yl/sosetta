// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
mod support;
use sosetta_accel::amx_block::*;
use support::*;
#[test]
fn machine_matches_batch() {
    verify_amx()
}
#[test]
fn reserved_and_non_amx() {
    use Op::*;
    for (code, op) in [
        (0, Ldx),
        (1, Ldy),
        (2, Stx),
        (3, Sty),
        (4, Ldz),
        (5, Stz),
        (10, Fma64),
        (12, Fma32),
        (14, Mac16),
        (15, Fma16),
        (18, VecInt),
        (19, VecFp),
        (20, MatInt),
        (21, MatFp),
    ] {
        assert_eq!(decode(word(code, 7)), Some(op))
    }
    assert_eq!(decode(word(17, 0)), Some(Set));
    assert_eq!(decode(word(17, 1)), Some(Clr));
    assert_eq!(decode(word(17, 2)), Some(Unknown));
    assert_eq!(decode(0x201fff), Some(Unknown));
    assert_eq!(decode(0x202000), None);
    assert_eq!(decode(0x200fff), None);
}
fn reject(mut f: Fixture) {
    let original = (f.mem.clone(), f.regs);
    assert!(matches!(
        AmxBlockRecognizer::recognize(&f.words, 0, &mut f.mem, &mut f.regs),
        Err(FallbackToTier1)
    ));
    assert_eq!((f.mem, f.regs), original);
}
#[test]
fn reject_before_side_effects() {
    for i in 0..Fixture::new(12).words.len() {
        let mut f = Fixture::new(12);
        f.words.truncate(i);
        reject(f);
        for bad in [0x14000003, 0xd65f03c0, 0x201fff, word(19, 2)] {
            let mut f = Fixture::new(12);
            f.words[i] = bad;
            reject(f)
        }
    }
    for bit in 0..64 {
        let mut f = Fixture::new(15);
        f.regs[24] = 1 << bit;
        reject(f)
    }
    for (r, v) in [
        (25, 64),
        (25, 1),
        (26, 64),
        (0, 1 << 62),
        (1, 1 << 56),
        (2, 0),
        (0, (1 << 56) - 64),
    ] {
        let mut f = Fixture::new(12);
        f.regs[r] = v;
        reject(f)
    }
    let mut f = Fixture::new(14);
    f.mem.pop();
    reject(f);
    let mut f = Fixture::new(15);
    f.words[6] = word(14, 24);
    reject(f);
    let mut f = Fixture::new(15);
    f.words[3] = word(15, 31);
    reject(f);
    let mut f = Fixture::new(15);
    f.words.remove(37);
    reject(f);
    reject(Fixture::new(10));
}
