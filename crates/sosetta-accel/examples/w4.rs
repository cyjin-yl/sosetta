// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Linux/AArch64 projection sweep. See docs/SM8250_W4A16.md.
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
fn main() {
    eprintln!("requires Linux/AArch64");
}
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn main() {
    bench::run()
}
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod bench {
    use core::arch::{aarch64::*, asm};
    use sosetta_accel::{
        float::{narrow, widen},
        w4::*,
    };
    use std::{
        hint::black_box,
        sync::atomic::{AtomicUsize, Ordering},
        thread,
        time::Instant,
    };

    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, len: usize, mask: *const u64) -> i32;
    }
    fn pin(cpu: usize) -> bool {
        let mut mask = [0u64; 16];
        mask[0] = 1 << cpu;
        unsafe { sched_setaffinity(0, 128, mask.as_ptr()) == 0 }
    }

    struct Layer {
        k: usize,
        n: usize,
        x: Vec<u16>,
        xf: Vec<f32>,
        w: Vec<BlockQ4_0>,
        packed: Vec<u8>,
        wf: Vec<f32>,
        wh: Vec<u16>,
        wb: Vec<i8>,
    }
    impl Layer {
        fn new(k: usize, n: usize, m: usize) -> Self {
            let mut state = 47u32;
            let mut random = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            };
            let x: Vec<_> = (0..k * m)
                .map(|_| narrow((random() as f32 - 128.) / 128.))
                .collect();
            let xf = x.iter().copied().map(widen).collect();
            let w: Vec<_> = (0..n * k / 32)
                .map(|_| BlockQ4_0 {
                    scale: narrow(0.125),
                    qs: core::array::from_fn(|_| random()),
                })
                .collect();
            let mut wf = vec![0.; n * k];
            dequantize_q4_0(&w, &mut wf).unwrap();
            let wh = wf.iter().copied().map(narrow).collect();
            let wb = wf.iter().map(|v| (v * 8.) as i8).collect();
            let mut packed = vec![0; sm8250_w4_bytes(n, k).unwrap() + 63];
            let off = packed.as_ptr().align_offset(64);
            repack_q4_0_to_sm8250_w4(&w, n, k, &mut packed[off..]).unwrap();
            Self {
                k,
                n,
                x,
                xf,
                w,
                packed,
                wf,
                wh,
                wb,
            }
        }
        fn project(
            &self,
            mode: &str,
            m: usize,
            j: usize,
            n: usize,
            out: &mut [f32],
            q: &mut [BlockQ8_0],
        ) {
            let k = self.k;
            let d = Projection {
                m,
                n,
                k,
                lda: k,
                ldc: n,
            };
            let raw = Weights::Raw(&self.w[j * (k / 32)..]);
            let off =
                self.packed.as_ptr().align_offset(64) + j / 4 * sm8250_w4_panel_bytes(k).unwrap();
            let packed = Weights::Packed(&self.packed[off..]);
            let half = Activation::Half(&self.x);
            let quant = Activation::Quantize(&self.x);
            let (a, w, method) = match mode {
                "f32" => {
                    for t in 0..m {
                        for r in 0..n {
                            let x = &self.xf[t * k..][..k];
                            let w = &self.wf[(j + r) * k..][..k];
                            out[t * n + r] = x.iter().zip(w).fold(0., |s, (a, b)| s + a * b);
                        }
                    }
                    return;
                }
                "w16" | "w8h" | "w8d" => {
                    if mode == "w8d" {
                        quantize_f16_to_q8_0(&self.x[..m * k], q).unwrap();
                    }
                    for r in 0..n {
                        let pos = (j + r) * k;
                        for t in 0..m {
                            let x = &self.x[t * k..];
                            out[t * n + r] = unsafe {
                                match mode {
                                    "w16" => dense::<false>(
                                        k,
                                        x.as_ptr(),
                                        self.wh.as_ptr().add(pos),
                                        self.wb.as_ptr().add(pos),
                                    ),
                                    "w8h" => {
                                        dense::<true>(
                                            k,
                                            x.as_ptr(),
                                            self.wh.as_ptr().add(pos),
                                            self.wb.as_ptr().add(pos),
                                        ) * 0.125
                                    }
                                    _ => byte_dot(
                                        &q[t * (k / 32)..][..k / 32],
                                        self.wb.as_ptr().add(pos),
                                    ),
                                }
                            };
                        }
                    }
                    return;
                }
                "quant" => {
                    quantize_f16_to_q8_0(&self.x[..m * k], q).unwrap();
                    black_box(q);
                    return;
                }
                "rawH" => (half, raw, Kernel::Auto),
                "rawD" => (quant, raw, Kernel::Auto),
                "exp" => (half, packed, Kernel::Exponent),
                "cvt" => (half, packed, Kernel::Convert),
                "fold" => (quant, packed, Kernel::Fold),
                "sub" => (quant, packed, Kernel::Subtract),
                _ => unreachable!(),
            };
            d.run(a, w, out, method).unwrap();
        }
    }

    #[target_feature(enable = "fp16")]
    unsafe fn dense<const BYTE: bool>(k: usize, x: *const u16, h: *const u16, w: *const i8) -> f32 {
        let mut total = vdupq_n_f32(0.);
        for p in (0..k).step_by(32) {
            let mut s = vdupq_n_u16(0);
            for r in 0..4 {
                let i = p + r * 8;
                let v = vld1q_u16(x.add(i));
                let weight: uint16x8_t;
                if BYTE {
                    let temp = vmovl_s8(vld1_s8(w.add(i)));
                    asm!("scvtf {out:v}.8h, {q:v}.8h",out=out(vreg)weight,q=in(vreg)temp,options(nomem,nostack,pure));
                } else {
                    weight = vld1q_u16(h.add(i));
                }
                asm!("fmla {s:v}.8h, {v:v}.8h, {w:v}.8h",s=inout(vreg)s,v=in(vreg)v,w=in(vreg)weight,options(nomem,nostack,pure));
            }
            let lo: float32x4_t;
            let hi: float32x4_t;
            asm!("fcvtl {l:v}.4s, {s:v}.4h","fcvtl2 {h:v}.4s, {s:v}.8h",l=out(vreg)lo,h=out(vreg)hi,s=in(vreg)s,options(nomem,nostack,pure));
            total = vaddq_f32(total, vaddq_f32(lo, hi));
        }
        vaddvq_f32(total)
    }
    #[target_feature(enable = "dotprod")]
    unsafe fn byte_dot(q: &[BlockQ8_0], w: *const i8) -> f32 {
        let mut total = vdupq_n_f32(0.);
        for (b, v) in q.iter().enumerate() {
            let mut s = vdupq_n_s32(0);
            for r in [0, 16] {
                let x = vld1q_s8(v.qs.as_ptr().add(r));
                let y = vld1q_s8(w.add(b * 32 + r));
                asm!("sdot {s:v}.4s, {x:v}.16b, {y:v}.16b",s=inout(vreg)s,x=in(vreg)x,y=in(vreg)y,options(nomem,nostack,pure));
            }
            total = vfmaq_n_f32(total, vcvtq_f32_s32(s), v.scale * 0.125);
        }
        vaddvq_f32(total)
    }

    fn measure(layer: &Layer, m: usize, cpus: &[usize], modes: &[&str], reps: usize) {
        let share = |cpu: usize| match cpu {
            0..=3 => 1,
            7 => 6,
            _ => 5,
        };
        let total: usize = cpus.iter().copied().map(share).sum();
        let mut prefix = 0;
        // All threads are pinned to distinct cores. A futex wake can take
        // longer than a small projection, so use a monotonic arrival count.
        let gate = &AtomicUsize::new(0);
        let failed = &AtomicUsize::new(0);
        thread::scope(|scope| {
            let mut workers = vec![];
            for &cpu in cpus {
                let j = layer.n / 4 * prefix / total * 4;
                prefix += share(cpu);
                let n = layer.n / 4 * prefix / total * 4 - j;
                workers.push(scope.spawn(move || {
                    if !pin(cpu) {
                        failed.store(cpu + 1, Ordering::Release);
                        return vec![];
                    }
                    let mut out = vec![0.; m * n];
                    let mut q = vec![BlockQ8_0::default(); m * layer.k / 32];
                    let mut times = Vec::with_capacity(modes.len() * (reps + 1));
                    for &mode in modes {
                        for _ in 0..=reps {
                            let goal = (times.len() + 1) * cpus.len();
                            gate.fetch_add(1, Ordering::AcqRel);
                            while gate.load(Ordering::Acquire) < goal {
                                if failed.load(Ordering::Acquire) != 0 {
                                    return vec![];
                                }
                                core::hint::spin_loop();
                            }
                            let start = Instant::now();
                            layer.project(mode, m, j, n, &mut out, &mut q);
                            black_box(&out);
                            let end = Instant::now();
                            times.push((start, end));
                        }
                    }
                    times
                }));
            }
            let runs: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
            assert_eq!(
                failed.load(Ordering::Acquire),
                0,
                "affinity failure (cpu + 1)"
            );
            print!(
                "{},{},{},{}",
                layer.k,
                layer.n,
                m,
                cpus.iter().fold(0usize, |mask, c| mask | (1 << c))
            );
            for idx in 0..modes.len() {
                let mut samples = vec![];
                for r in 1..=reps {
                    let i = idx * (reps + 1) + r;
                    let first = runs.iter().map(|x| x[i].0).min().unwrap();
                    let last = runs.iter().map(|x| x[i].1).max().unwrap();
                    samples.push(last - first);
                }
                samples.sort();
                print!(",{:.6}", samples[reps / 2].as_secs_f64() * 1e3);
            }
            println!();
        });
    }
    pub fn run() {
        let caps = W4Caps::detect();
        assert!(
            caps.fp16 && caps.dotprod,
            "build with --features std on FP16 + DotProd hardware"
        );
        let arg = std::env::args().nth(1).unwrap_or_else(|| "tune".into());
        let tune = arg == "tune";
        let modes: &[&str] = if tune {
            &["cvt", "exp", "sub", "fold", "quant"]
        } else {
            &[
                "f32", "w16", "w8h", "w8d", "rawH", "cvt", "exp", "rawD", "sub", "fold", "quant",
            ]
        };
        println!("K,N,M,mask,{}", modes.join(","));
        let choices: &[&[usize]] = &[
            &[7],
            &[4],
            &[0],
            &[4, 5, 6, 7],
            &[1, 2, 3, 4, 5, 6, 7],
            &[0, 1, 2, 3, 4, 5, 6, 7],
        ];
        for (k, n) in [(2048, 2048), (2048, 5632), (4096, 4096), (4096, 11008)] {
            if !tune && arg != "all" && arg != n.to_string() {
                continue;
            }
            let layer = Layer::new(k, n, 8);
            // Compare one panel from every implementation outside timing.
            let mut q = vec![BlockQ8_0::default(); 8 * k / 32];
            let mut gold = [0.; 32];
            let mut out = gold;
            layer.project("f32", 8, 0, 4, &mut gold, &mut q);
            for mode in [
                "w16", "w8h", "w8d", "rawH", "cvt", "exp", "rawD", "sub", "fold",
            ] {
                layer.project(mode, 8, 0, 4, &mut out, &mut q);
                for (x, y) in out.iter().zip(gold) {
                    assert!((x - y).abs() < 0.5, "{mode} {x} vs {y}");
                }
            }
            for &cpus in choices {
                for m in [1, 4, 8] {
                    if !tune && m == 8 {
                        continue;
                    }
                    measure(&layer, m, cpus, modes, if tune { 7 } else { 3 });
                }
                if tune {
                    break;
                }
            }
            if tune {
                break;
            }
        }
    }
}
