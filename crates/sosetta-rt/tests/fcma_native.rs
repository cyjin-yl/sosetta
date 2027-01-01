// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Differential EL0 test. Run on a CPU with FCMA and FP16, or use
//! CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="qemu-aarch64 -cpu max"
//! cargo test -p sosetta-rt --target aarch64-unknown-linux-musl --test fcma_native -- --ignored
#![cfg(all(target_arch = "aarch64", target_os = "linux"))]
use sosetta_core::{encode::RET, rules::lower_sm8250};
use sosetta_rt::jit::flush_icache;
use std::arch::{asm, is_aarch64_feature_detected};

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

// The two snippets each end in RET. Both preserve GPRs and SP. Restore
// host floating-point state before making any calls or assertions.
unsafe fn execute(code: *const u32, regs: &mut [u128; 32], mut fpcr: u64) -> (u64, u64) {
    let mut fpsr = 1u64 << 27;
    asm!(
        "mrs x13, fpcr", "mrs x14, fpsr", "msr fpcr, x11", "msr fpsr, x12",
        "ldp q0, q1, [x9]",       "ldp q2, q3, [x9, #32]",
        "ldp q4, q5, [x9, #64]",  "ldp q6, q7, [x9, #96]",
        "ldp q8, q9, [x9, #128]", "ldp q10, q11, [x9, #160]",
        "ldp q12, q13, [x9, #192]", "ldp q14, q15, [x9, #224]",
        "ldp q16, q17, [x9, #256]", "ldp q18, q19, [x9, #288]",
        "ldp q20, q21, [x9, #320]", "ldp q22, q23, [x9, #352]",
        "ldp q24, q25, [x9, #384]", "ldp q26, q27, [x9, #416]",
        "ldp q28, q29, [x9, #448]", "ldp q30, q31, [x9, #480]",
        "blr x10",
        "stp q0, q1, [x9]",       "stp q2, q3, [x9, #32]",
        "stp q4, q5, [x9, #64]",  "stp q6, q7, [x9, #96]",
        "stp q8, q9, [x9, #128]", "stp q10, q11, [x9, #160]",
        "stp q12, q13, [x9, #192]", "stp q14, q15, [x9, #224]",
        "stp q16, q17, [x9, #256]", "stp q18, q19, [x9, #288]",
        "stp q20, q21, [x9, #320]", "stp q22, q23, [x9, #352]",
        "stp q24, q25, [x9, #384]", "stp q26, q27, [x9, #416]",
        "stp q28, q29, [x9, #448]", "stp q30, q31, [x9, #480]",
        "mrs x11, fpcr", "mrs x12, fpsr", "msr fpcr, x13", "msr fpsr, x14",
        in("x9") regs.as_mut_ptr(), in("x10") code,
        inout("x11") fpcr, inout("x12") fpsr, clobber_abi("C"),
    );
    (fpcr, fpsr)
}

fn check(word: u32) -> usize {
    let Some(lowering) = lower_sm8250(word).unwrap() else { return 0 };
    assert_eq!(lowering.feature, "FEAT_FCMA");
    let body = lowering.words().unwrap();
    let mut code = vec![word, RET];
    code.extend_from_slice(body);
    code.push(RET);
    let size = code.len() * 4;
    let addr = unsafe { mmap(std::ptr::null_mut(), size, 3, 0x22, -1, 0) };
    assert_ne!(addr as usize, usize::MAX);
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), addr.cast::<u32>(), code.len());
        assert_eq!(mprotect(addr, size, 5), 0);
        flush_icache(addr as u64, size);
    }
    let mut random = 0x3243_f6a8_885a_308du64;
    for i in 0..32 {
        let init = std::array::from_fn(|r| {
            let mut next = || {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                random as u128
            };
            match i {
                0..=15 => next() | next() << 64,
                _ => {
                    let values = [
                        0, 0x8000_0000_8000_0000, 0x3ff0_0000_3c00_4000, 0xfff0_0000_fc00_0000,
                        1, 0xffc0_0bee_fe00_7e01, 0x7ff0_0000_7f80_7c01, 0x7ff8_0000_7fc0_0002,
                    ];
                    values[(r + i) % 8] | values[(r + i + 3) % 8] << 64
                }
            }
        });
        let fpcr = ((i & 15) << 22) as u64; // RMode, FZ and DN
        let mut expected = init;
        let mut actual = init;
        let reference = unsafe { execute(addr.cast(), &mut expected, fpcr) };
        let lowered = unsafe { execute(addr.add(8).cast(), &mut actual, fpcr) };
        assert_eq!(reference, lowered, "{word:#010x} i={i}");
        for r in 0..32 {
            assert_eq!(expected[r], actual[r], "{word:#010x} i={i} v{r}");
        }
    }
    assert_eq!(unsafe { munmap(addr, size) }, 0);
    32
}

#[test]
#[ignore = "requires native FCMA, FP16 and executable test pages"]
fn native_and_lowered_fcma_match() {
    assert!(is_aarch64_feature_detected!("fcma") && is_aarch64_feature_detected!("fp16"));
    let mut cases = 0;
    for (d, n, m) in [(0, 1, 2), (31, 30, 29), (0, 0, 16), (31, 1, 31), (7, 7, 7), (17, 31, 31)] {
        for q in [0, 1 << 30] {
            for size in 1..=3 {
                let fields = q | size << 22 | m << 16 | n << 5 | d;
                for rot in 0..2 {
                    cases += check(0x2e00_e400 | fields | rot << 12);
                }
                for rot in 0..4 {
                    cases += check(0x2e00_c400 | fields | rot << 11);
                    for h in 0..2 {
                        for l in 0..2 {
                            cases += check(0x2f00_1000 | fields | rot << 13 | h << 11 | l << 21);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(cases, 6 * 62 * 32);
}
