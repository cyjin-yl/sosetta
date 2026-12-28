<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Scalar CNT on SM8250

Scalar population count previously returned to the trap handler on every
execution. With a usable island, the first SIGILL can now patch the site.
Offline translation can emit the same code before the first execution.
The W and X forms use 12 and 13 integer instructions respectively, plus
entry and return branches. The code preserves NZCV and saves one GPR
below the 128-byte red zone. It does not enable page warmup or change
fallback policy. The measurements below concern this operation only.

## Reproduction

Build a static Linux user executable and run on a model without CSSC.

```sh
cargo build --release --locked --target aarch64-unknown-linux-musl -p sosetta-cli
for cpu in cortex-a55 cortex-a76; do
    qemu-aarch64 -cpu "$cpu" target/aarch64-unknown-linux-musl/release/sosetta \
        rt-bench --tier1-iters 2000 --tier2-iters 16384
done
```

The 32 KiB bitmap routine reads 4,096 consecutive u64s in one guest call.
Each iteration loads a word, counts its bits, accumulates and branches.
The expected result is 131,112. The first timed scan includes the first
trap and patch. The warm measurement covers four complete scans. Buffer
initialization, code loading and handler setup are outside both timings.

For the baseline, use a separate checkout of `a56eaed` with only
`crates/sosetta-cli/src/rt_bench.rs` copied from this revision. The
old binary reports failure on the three new warm-trap assertions.
Check the result values and trap counts in its diagnostic JSON.
A successful result in the current tree requires the old checks too.

## QEMU user results

Rust 1.100.1 and QEMU 10.0.13 on an x86-64 cloud host, 2026-12-28.
Seven paired launches alternated old and new first. Ratios use medians.
Both binaries ran with Tier 2 enabled. The instruction model for A76
stands in for A77. TCG timing includes host scheduling and translation.

| CPU model | First scan, old → new | First scan speedup | Warm ns/word, old → new | Warm speedup |
| --- | ---: | ---: | ---: | ---: |
| Cortex-A55 | 13.069 → 0.311 ms | 42.0× | 3,289.70 → 40.03 | 82.2× |
| Cortex-A76 | 13.133 → 0.314 ms | 41.8× | 3,078.38 → 43.17 | 71.3× |

The old first scan trapped 4,096 times and the new first scan trapped once.
The four warm scans trapped 16,384 and zero times respectively. Every sum
matched. There was substantial timing noise, including one A55 warm sample
of 2,035 ns/word on the new binary. These are emulator measurements.

## A conditional estimate for a single hot CNT X0, X0

No physical device was used for these runs. To estimate a warm single-site
cost, use the existing Linux EL0 CTZ trap and warm results on TB371FC as
proxies. Both CTZ and CNT are integer CSSC operations. CTZ has a short
two-instruction island. The model assumes the same trap cost and call and
branch overhead for CNT, hot instruction and stack caches, and the recorded
frequency ceiling. It adds the difference in modeled execution cycles to
the measured warm CTZ time.

For each of `0xdac01800` and `0xdac01c00`, run `sosetta lower` with
`--target sm8250-kryo585 --site-va 0x1000 --pool-va 0x2000 --pool-bytes 4096`.
Disassemble the site word followed by the island words in execution order.
Feed the resulting trace to LLVM 19.1.7
`llvm-mca -mtriple=aarch64 -mcpu=cortex-a77 -iterations=1000`, and repeat
with `-mcpu=cortex-a55`. Total cycles for CTZ/CNT were 2,003/16,006 on
the A77 model and 4,001/23,001 on A55. This models dependent iterations,
without modeling kernel entry, branch prediction or cache misses.

Predicted warm ns = measured warm CTZ ns + extra cycles / GHz.
Speedup = measured trapped CTZ ns / predicted warm ns.
The final column doubles only the extra cycle cost as a sensitivity test.

| TB371FC reference | GHz ceiling | Trapped/warm CTZ ns | Estimated warm CNT ns | Estimated speedup | Twice the extra cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dec 1 Silver | 1.7088 | 5777.85 / 8.14 | 19.26 | 300× | 190× |
| Dec 1 Gold | 2.3424 | 1170.38 / 2.14 | 8.12 | 144× | 83× |
| Dec 1 Prime | 2.8416 | 955.17 / 1.76 | 6.69 | 143× | 82× |
| Dec 3 Silver | 1.5168 | 6215.00 / 7.25 | 19.78 | 314× | 192× |
| Dec 3 Gold | 0.7104 | 3903.13 / 7.04 | 26.75 | 146× | 84× |
| Dec 3 Prime | 0.8448 | 3330.21 / 5.92 | 22.50 | 148× | 85× |

Reference data from the older Linux EL0 harness
([Dec 1](https://github.com/cyjin-yl/UniXNU-tb371fc/blob/9775112e750297ccbb5a60086b3c88397323e3a4/docs/evidence/sosetta-rust-tb371fc-20261201.json),
[Dec 3](https://github.com/cyjin-yl/UniXNU-tb371fc/blob/9775112e750297ccbb5a60086b3c88397323e3a4/docs/evidence/sosetta-rust-tb371fc-20261203.json)).
The 100× threshold depends on the assumptions and can be missed on the
big cores. XNU trap costs, full applications and system startup require
separate measurements. For a physical check run the same binaries on each
cluster, log actual frequency and thermal state, and compare identical
inputs on baseline and candidate.
