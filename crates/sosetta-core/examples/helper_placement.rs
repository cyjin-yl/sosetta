// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Time shared island placement separately from instruction lowering.
//! Run with cargo run --release -p sosetta-core --example helper_placement
use sosetta_core::{
    islands::{Allocator, Pool},
    rules::{lower_sm8250, shared_helper_slice, FRAME},
};
use std::time::Instant;

fn main() {
    // Valid X-register SMAX/UMAX forms. Exclude LR, ZR and equal inputs.
    let mut inputs = Vec::new();
    for op in 0..2 {
        for n in 0..30 {
            for m in 0..30 {
                if n == m { continue; }
                for d in 0..30 {
                    let word = 0x9ac0_6000 | op << 10 | m << 16 | n << 5 | d;
                    let l = lower_sm8250(word).unwrap().unwrap();
                    let body = shared_helper_slice(word, &l).unwrap().unwrap();
                    inputs.push((word, body.to_vec()));
                }
            }
        }
    }
    for count in [32, 256, 2048, 8192, 32768] {
        let mut alloc = Allocator::new(Some(Pool {
            segment: "__TEXT".into(),
            vmaddr: 0x0100_0000,
            fileoff: 0,
            size: 0x0040_0000,
        }));
        // First emit each helper once, then reuse the set in a new order.
        // Include full trampoline construction in both timings.
        for pass in 0..2 {
            let mut checksum = 0u64;
            let start = Instant::now();
            for i in 0..count {
                let idx = if pass == 0 { i } else { (i * 719) % count };
                let (word, body) = &inputs[idx];
                let pc = 0x1000 + 4 * (pass * count + i) as u64;
                let island = alloc.place_shared(pc, *word, body, FRAME).unwrap();
                checksum = checksum.rotate_left(7) ^ island.helper_va.unwrap()
                    ^ u64::from(island.words[1]) ^ u64::from(island.site_word);
            }
            let ns = start.elapsed().as_nanos();
            assert_eq!(alloc.all_helpers.len(), count);
            println!("{count} {pass} {ns} {checksum:016x} {}", alloc.used);
        }
    }
}
