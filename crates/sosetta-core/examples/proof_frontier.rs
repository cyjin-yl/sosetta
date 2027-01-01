// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Compare a long dependency chain with ordinary independent functions.
//! cargo run --release -p sosetta-core --example proof_frontier -- 16384 3
use sosetta_core::image::Section;
use sosetta_core::proof::{prove_roots, FileBacked, Grade, Insns, Roots};
use std::time::Instant;

struct NoTables;
impl FileBacked for NoTables {
    fn offset_of(&self, _: u64, _: u64) -> Option<u64> {
        None
    }
}

fn main() {
    let arg = |i, default| {
        std::env::args()
            .nth(i)
            .map_or(default, |x| x.parse::<usize>().unwrap())
    };
    let n = arg(1, 4096);
    assert!(n > 0);
    let base = 0x1000;
    for chain in [false, true] {
        let mut data = Vec::new();
        let mut roots = Roots {
            strong: [base].into(),
            pointers: Default::default(),
            starts: Default::default(),
            weak: Default::default(),
            guard_entries: Default::default(),
            ordered: vec![],
            external: vec![],
        };
        for i in 0..n {
            // ADR X0, .+8; RET. The last pair and the independent control use NOP; RET.
            let word: u32 = if chain && i + 1 < n {
                0x10000040
            } else {
                0xd503201f
            };
            if !chain {
                roots.strong.insert(base + 8 * i as u64);
            }
            data.extend(word.to_le_bytes());
            data.extend(0xd65f03c0u32.to_le_bytes());
        }
        let text = Section {
            name: "__text".into(),
            segment: "__TEXT".into(),
            addr: base,
            offset: 0,
            size: data.len() as u64,
            flags: 0x80000400,
            align: 2,
            reloff: 0,
            nreloc: 0,
            reserved2: 0,
        };
        for _ in 0..arg(2, 3) {
            let words = Insns::new(&data, &[&text]);
            let start = Instant::now();
            let proof = prove_roots(words, &NoTables, &roots, false).unwrap();
            let elapsed = start.elapsed();
            assert_eq!(proof.proven(), n * 2);
            assert_eq!(proof.roots.pointer_accepted, if chain { n - 1 } else { 0 });
            assert!(proof.roots.rejected.is_empty() && proof.anomalies.is_empty());
            for (i, &grade) in proof.code.iter().enumerate() {
                assert_eq!(
                    grade,
                    Some(if chain && i >= 2 {
                        Grade::Pointer
                    } else {
                        Grade::Unwind
                    })
                );
            }
            println!(
                "chain={chain} functions={n} prove_roots_us={}",
                elapsed.as_micros()
            );
        }
    }
}
