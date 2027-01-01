// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Time the PostRiir cache pool planner on synthetic arm64e images.
//! Each image owns one page and has one eligible gap. No Apple inputs.
//! Pass --audit to time a complete image audit with repeated or distinct ADDs.
use sosetta_core::{cache_audit::subcache_pools, dyld_cache::Cache, islands::Allocator};
use std::time::Instant;

const BASE: u64 = 0x180000000;
const PAGE: usize = 4096;
fn fixture(n: usize, stride: usize) -> Vec<u8> {
    let start = (0x400 + 64 * n).next_multiple_of(stride);
    let end = start + n * stride;
    let mut data = vec![0; end + 16];
    macro_rules! put {
        ($i:expr, $v:expr) => {{
            let b = ($v).to_le_bytes();
            let offset = $i;
            data[offset..offset + b.len()].copy_from_slice(&b);
        }};
    }
    data[..16].copy_from_slice(b"dyld_v1  arm64e\0");
    put!(0x10, 0x200u32);
    put!(0x14, 1u32);
    put!(0x28, end as u64);
    put!(0x30, 16u64);
    put!(0x1c0, 0x400u32);
    put!(0x1c4, n as u32);
    put!(0x200, BASE);
    put!(0x208, end as u64);
    put!(0x218, 5u32);
    put!(0x21c, 5u32);
    for i in 0..n {
        let file = start + stride * i;
        let addr = BASE + file as u64;
        let path = 0x400 + 32 * (n + i);
        let name = format!("/synthetic/lib{i}.dylib");
        data[path..path + name.len()].copy_from_slice(name.as_bytes());
        put!(0x400 + 32 * i, addr);
        put!(0x418 + 32 * i, path as u32);
        put!(file, 0xfeedfacfu32);
        put!(file + 4, 0x0100000cu32);
        put!(file + 8, 2u32);
        put!(file + 12, 6u32);
        put!(file + 16, 1u32);
        put!(file + 20, 152u32);
        let cmd = file + 32;
        put!(cmd, 0x19u32);
        put!(cmd + 4, 152u32);
        data[cmd + 8..cmd + 14].copy_from_slice(b"__TEXT");
        put!(cmd + 24, addr);
        put!(cmd + 32, stride as u64);
        put!(cmd + 40, file as u64);
        put!(cmd + 48, stride as u64);
        put!(cmd + 56, 5u32);
        put!(cmd + 60, 5u32);
        put!(cmd + 64, 1u32);
        let section = cmd + 72;
        data[section..section + 6].copy_from_slice(b"__text");
        data[section + 16..section + 22].copy_from_slice(b"__TEXT");
        put!(section + 32, addr + 256);
        put!(section + 40, (stride - 512) as u64);
        put!(section + 48, (file + 256) as u32);
        put!(section + 64, 0x80000400u32);
        for insn in data[file + 256..file + stride - 256].chunks_exact_mut(4) {
            insn.copy_from_slice(&0xd503201fu32.to_le_bytes());
        }
    }
    data
}

fn audit(mask: u32) {
    use sosetta_core::{cache_audit::audit_image, json::Json};
    const N: usize = 1 << 18;
    let stride = 4 * N + 512;
    let mut data = fixture(1, stride);
    let offset = stride + 256;
    for (i, word) in data[offset..offset + N * 4].chunks_exact_mut(4).enumerate() {
        let instruction = match i % 512 {
            _ if i + 1 == N => 0xd65f03c0, // RET
            0 => 0xd50b7420,               // DC ZVA with an EL0 requirement
            1 => 0x1e7e00a3,               // FJCVTZS, foreign
            _ => 0x91000000 | (i as u32 & mask),
        };
        word.copy_from_slice(&instruction.to_le_bytes());
    }
    let mut input = Some(data);
    let cache = Cache::load("synthetic", |_| Ok(input.take().unwrap())).unwrap();
    let roots = [BASE + offset as u64];
    let run = || audit_image(&cache, "/synthetic/lib0.dylib", true, Some(&roots), None).unwrap();
    let expected = run();
    assert_eq!(expected.get("proven_instructions"), Some(&Json::from(N)));
    let census = expected.get("census").unwrap();
    assert_eq!(census.get("native"), Some(&Json::from(N - N / 512)));
    assert_eq!(census.get("foreign"), Some(&Json::from(N / 512)));
    let requires = expected.get("native_requires").unwrap();
    assert_eq!(requires.get("SCTLR_EL1.DZE"), Some(&Json::from(N / 512)));
    let mut samples = [0; 7];
    for sample in &mut samples {
        let before = Instant::now();
        let result = run();
        *sample = before.elapsed().as_micros();
        assert_eq!(result, expected);
    }
    samples.sort_unstable();
    println!(
        "{N} instructions, ADD mask {mask:#x}, median {} us",
        samples[3]
    );
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--audit") {
        audit(0xfff);
        audit(0x3f_ffff);
        return;
    }
    for n in [32, 512, 2048, 4096, 8192] {
        let mut data = Some(fixture(n, PAGE));
        let before = Instant::now();
        let cache = Cache::load("synthetic", |_| Ok(data.take().unwrap())).unwrap();
        let load = before.elapsed();
        let spans = subcache_pools(&cache).unwrap().pop().unwrap();
        let plan = before.elapsed();
        let alloc = Allocator::with_spans(spans);
        let total = before.elapsed();
        assert_eq!(alloc.spans.len(), n);
        for (i, span) in alloc.spans.iter().enumerate() {
            let offset = (0x400 + 64 * n).next_multiple_of(PAGE) + i * PAGE + 3856;
            assert_eq!(span.pool.fileoff, offset as u64);
            assert_eq!(span.pool.vmaddr, BASE + offset as u64);
            assert_eq!(span.pool.size, 240);
            assert_eq!(
                span.section.as_deref().unwrap(),
                format!("/synthetic/lib{i}.dylib:__text")
            );
        }
        println!(
            "{} {} {} {} {}",
            n,
            load.as_nanos(),
            (plan - load).as_nanos(),
            (total - plan).as_nanos(),
            total.as_nanos()
        );
    }
}
