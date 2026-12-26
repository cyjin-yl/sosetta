// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Only execute the synthetic, fixed kernels below. Never load input files.
use sosetta_opt::{a77_layout::*, loop_simd::*, pauth_fold::*, Region};
use std::{arch::asm, ptr, time::Instant};

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}
struct Code(*mut u8, usize);
impl Drop for Code {
    fn drop(&mut self) {
        unsafe {
            munmap(self.0, self.1);
        }
    }
}
impl Code {
    fn new(words: &[u32]) -> Self {
        let len = std::mem::size_of_val(words);
        // Linux anonymous private mapping. Never writable and executable together.
        unsafe {
            let p = mmap(ptr::null_mut(), len, 3, 0x22, -1, 0);
            assert_ne!(p as isize, -1);
            let code = Self(p, len);
            ptr::copy_nonoverlapping(words.as_ptr().cast(), p, len);
            let ctr: u64;
            asm!("mrs {}, ctr_el0",out(reg) ctr);
            for off in (0..len).step_by(4 << ((ctr >> 16) & 15)) {
                asm!("dc cvau, {}",in(reg) p.add(off));
            }
            asm!("dsb ish");
            for off in (0..len).step_by(4 << (ctr & 15)) {
                asm!("ic ivau, {}",in(reg) p.add(off));
            }
            asm!("dsb ish", "isb");
            assert_eq!(mprotect(p, len, 5), 0);
            code
        }
    }
    // Fixed AAPCS64 leaf ABI. Only read the result register defined by the kernel.
    unsafe fn call(&self, mut x: usize, y: usize, n: usize, a: u32, fp: bool) -> u32 {
        let mut v = f32::from_bits(a);
        asm!("blr x9", in("x9")self.0,inout("x0")x,in("x1")y,in("x2")n,inout("v0")v,clobber_abi("C"));
        if fp {
            v.to_bits()
        } else {
            x as u32
        }
    }
}
fn time(mut invoke: impl FnMut(), iters: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..iters {
        invoke()
    }
    start.elapsed().as_nanos()
}
fn compare(label: &str, pair: &[Code; 2], iters: usize, mut invoke: impl FnMut(&Code)) {
    let mut samples = [[0; 7]; 2];
    for c in pair {
        invoke(c)
    }
    for round in 0..7 {
        for i in [round % 2, 1 - round % 2] {
            samples[i][round] = time(|| invoke(&pair[i]), iters);
        }
    }
    let [old, new] = samples.map(|mut s| {
        s.sort_unstable();
        s[3] as f64 / iters as f64
    });
    println!("{label}: {old:.1} -> {new:.1} ns/call ({:.3}x)", old / new);
}
fn control(bench: bool) {
    let mut hints = Vec::new();
    let mut cfg = Vec::new();
    let mut blocks = Vec::new();
    for _ in 0..64 {
        hints.extend([0xd503245f, 0xd503233f, 0x91000400, 0xd50323bf]);
        blocks.push(Block {
            start: cfg.len(),
            count: 1000,
        });
        cfg.push(0xb5000200); // cbnz x0, +64
        blocks.push(Block {
            start: cfg.len(),
            count: 1,
        });
        cfg.extend([0x91000800; 14]);
        cfg.push(0xd65f03c0);
        blocks.push(Block {
            start: cfg.len(),
            count: 999,
        });
        cfg.push(0x91000400);
    }
    hints.push(0xd65f03c0);
    cfg.push(0xd65f03c0);
    let fold = fold_redundant_pauth(
        Region {
            code: &hints,
            base: 0,
            pool: &[],
        },
        Features {
            pauth: false,
            bti: false,
        },
    )
    .unwrap();
    let l = layout(
        Region {
            code: &cfg,
            base: 0,
            pool: &[],
        },
        &blocks,
        10,
        12,
    )
    .unwrap();
    assert_eq!((fold.eliminated, l.inverted), (192, 64));
    for (label, src, dst) in [
        ("fold", hints, fold.image.words),
        ("layout", cfg, l.image.words),
    ] {
        let pair = [Code::new(&src), Code::new(&dst)];
        for x in [0, 1, 2, usize::MAX] {
            let out = pair
                .each_ref()
                .map(|c| unsafe { c.call(x, 0, 0, 0, false) });
            assert_eq!(out[0], out[1], "{label} x={x}");
            if x == 1 {
                assert_eq!(out[0], 65)
            }
        }
        if bench {
            compare(label, &pair, 5000, |c| unsafe {
                c.call(1, 0, 0, 0, false);
            });
        }
    }
}
fn pair(k: Kind) -> [Code; 2] {
    let src = scalar(k);
    let target = Target {
        dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
        fp16: std::arch::is_aarch64_feature_detected!("fp16"),
    };
    let Upgrade::Rewritten { words, .. } = upgrade_hot_loop(src, target) else {
        panic!("missing CPU feature for {k:?}")
    };
    [Code::new(src), Code::new(words)]
}
fn integer(k: Kind, bench: bool) {
    let pair = pair(k);
    let x: Vec<u8> = (0..1000).map(|i| (i * 83 + 9) as u8).collect();
    let y: Vec<u8> = (0..1000).map(|i| (i * 157 + 128) as u8).collect();
    let val = |b: u8| {
        if k == Kind::I8 {
            b as i8 as i32
        } else {
            b as i32
        }
    };
    for n in LENGTHS {
        for rhs in [&x, &y] {
            let expected = (0..n).map(|i| val(x[i]) * val(rhs[i])).sum::<i32>() as u32;
            for code in &pair {
                assert_eq!(
                    unsafe { code.call(x.as_ptr() as usize, rhs.as_ptr() as usize, n, 0, false) },
                    expected,
                    "{k:?} n={n}"
                )
            }
        }
    }
    if bench {
        compare(&format!("{k:?}"), &pair, 500, |c| unsafe {
            c.call(x.as_ptr() as usize, y.as_ptr() as usize, 1000, 0, false);
        });
    }
}
fn floating(k: Kind, bench: bool) {
    let pair = pair(k);
    let half = matches!(k, Kind::F16 | Kind::AxpyF16);
    let dot = matches!(k, Kind::F16 | Kind::F32);
    let step = if half { 2 } else { 4 };
    let one: u32 = if half { 0x3c00 } else { 1.0f32.to_bits() };
    let sign = 1 << (step * 8 - 1);
    let mut buf = vec![0u8; step * 2010];
    for (i, chunk) in buf.chunks_exact_mut(step).enumerate() {
        let x = if i % 13 == 0 {
            0
        } else if i % 5 == 1 {
            one | sign
        } else {
            one
        };
        chunk.copy_from_slice(&x.to_le_bytes()[..step]);
    }
    for n in LENGTHS {
        // Adjacent in either order, exact alias, forward RAW dependence, reverse
        // overlap and separated buffers. Compare all bytes including sentinels.
        for (a, b) in [(0, n), (n, 0), (0, 0), (0, 1), (1, 0), (0, 1004)] {
            for multiplier in [one, one - 1] {
                let results = pair.each_ref().map(|c| {
                    let mut data = buf.clone();
                    if multiplier != one {
                        data[0] ^= 1;
                        data[step * 3] ^= 3;
                    }
                    let p = data.as_mut_ptr() as usize;
                    let result = unsafe { c.call(p + a * step, p + b * step, n, multiplier, dot) };
                    (if dot { result } else { 0 }, data)
                });
                assert!(
                    results[0] == results[1],
                    "{k:?} n={n} offsets={a},{b} multiplier={multiplier:x} results={:x},{:x}",
                    results[0].0,
                    results[1].0
                );
            }
        }
    }
    if bench {
        let p = buf.as_mut_ptr() as usize;
        compare(&format!("{k:?}"), &pair, 500, |c| unsafe {
            c.call(p, p + 1004 * step, 1000, one, dot);
        });
    }
}
const LENGTHS: [usize; 11] = [0, 1, 7, 8, 15, 16, 17, 31, 63, 64, 1000];
pub fn run(bench: bool) {
    control(bench);
    for k in [Kind::I8, Kind::U8] {
        integer(k, bench)
    }
    for k in [Kind::F32, Kind::F16, Kind::AxpyF32, Kind::AxpyF16] {
        floating(k, bench)
    }
    println!("bit-exact: fold, layout, 6 SIMD kernels, lengths {LENGTHS:?}, overlap and fallback");
}
