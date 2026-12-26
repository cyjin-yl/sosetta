// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
//! Independent interpreter for the synthetic instruction corpus.
use sosetta_accel::{
    amx_block::*,
    float::{fma16, narrow},
};

pub fn word(code: u32, r: u32) -> u32 {
    0x201000 | (code << 5) | r
}
pub struct Fixture {
    pub words: Vec<u32>,
    pub mem: Vec<u32>,
    pub regs: [u64; 31],
}
impl Fixture {
    pub fn new(code: u32) -> Self {
        let mut words = vec![word(17, 0)];
        let mut regs = [0; 31];
        let n = if code == 12 { 16 } else { 32 };
        for p in 0..12 {
            regs[2 * p] = 64 * p as u64;
            regs[2 * p + 1] = 64 * (p + 12) as u64;
            words.extend([
                word(0, 2 * p as u32),
                word(1, 2 * p as u32 + 1),
                word(code, 24),
            ]);
        }
        regs[25] = 24 * 64;
        regs[26] = ((64 / n) << 56) + 64;
        for j in 0..n {
            if j != 0 {
                words.push(0x8b000000 | (26 << 16) | (25 << 5) | 25)
            }
            words.push(word(5, 25))
        }
        words.push(word(17, 1));
        let mut mem = vec![0xdeadbeef; 16 * (24 + n as usize)];
        for (i, v) in mem[..384].iter_mut().enumerate() {
            let x = ((i * 17 % 103) as f32 - 50.0) / 17.0;
            *v = match code {
                12 => x.to_bits(),
                15 => narrow(x) as u32 | ((narrow(x + 0.3) as u32) << 16),
                _ => 0x8001_ffffu32.wrapping_mul(i as u32 + 1),
            };
        }
        Self { words, mem, regs }
    }
    pub fn lower(&mut self) {
        let plan =
            AmxBlockRecognizer::recognize(&self.words, 0, &mut self.mem, &mut self.regs).unwrap();
        execute_amx_tile_plan(plan).unwrap();
    }
    pub fn interpret(&mut self) {
        let mut x = [[0u32; 16]; 8];
        let mut y = [[0u32; 16]; 8];
        let mut z = [[0u32; 16]; 64];
        for &inst in &self.words {
            let reg = (inst & 31) as usize;
            if inst >> 24 == 0x8b {
                self.regs[reg] = self.regs[((inst >> 5) & 31) as usize]
                    .wrapping_add(self.regs[((inst >> 16) & 31) as usize]);
                continue;
            }
            let val = self.regs[reg];
            let addr = (val & 0x00ff_ffff_ffff_ffff) as usize / 4;
            let row = (val >> 56) as usize;
            match (inst >> 5) & 31 {
                17 => {}
                0 => x[row].copy_from_slice(&self.mem[addr..addr + 16]),
                1 => y[row].copy_from_slice(&self.mem[addr..addr + 16]),
                5 => self.mem[addr..addr + 16].copy_from_slice(&z[row]),
                12 => {
                    for j in 0..16 {
                        for i in 0..16 {
                            let dst = &mut z[4 * j][i];
                            *dst = f32::from_bits(x[0][i])
                                .mul_add(f32::from_bits(y[0][j]), f32::from_bits(*dst))
                                .to_bits();
                        }
                    }
                }
                op @ (14 | 15) => {
                    for j in 0..32 {
                        for i in 0..32 {
                            let lane = |v: &[u32; 16], a: usize| (v[a / 2] >> (a % 2 * 16)) as u16;
                            let (a, b, c) = (lane(&x[0], i), lane(&y[0], j), lane(&z[2 * j], i));
                            let d = if op == 14 {
                                a.wrapping_mul(b).wrapping_add(c)
                            } else {
                                fma16(a, b, c)
                            };
                            let dst = &mut z[2 * j][i / 2];
                            let shift = i % 2 * 16;
                            *dst = (*dst & !(65535 << shift)) | ((d as u32) << shift);
                        }
                    }
                }
                _ => panic!("outside fixture language"),
            }
        }
    }
}
pub fn verify_amx() {
    for code in [12, 15, 14] {
        let mut expected = Fixture::new(code);
        let mut got = Fixture::new(code);
        expected.interpret();
        got.lower();
        assert_eq!(got.mem, expected.mem);
        assert_eq!(got.regs, expected.regs);
    }
}
