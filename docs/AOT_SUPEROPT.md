<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
<!-- SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors -->
# Offline AArch64 optimization for SM8250

`sosetta-opt` is a standalone Rust library using `no_std` and `alloc`. All inputs and measurements below are synthetic. The crate has no third-party dependencies. Only the Linux AArch64 execution harness needs executable memory.

## Input boundary

The caller supplies a fully linked, closed region, its actual four-byte-aligned virtual base and its code/pool split. Word zero is the sole outside entry. Code and data must be valid for the execution target. The caller must rule out outstanding symbol relocations, escaped interior addresses, code inspection, self-modification, unwinding or exception tables tied to old PCs, and any use of LR other than ordinary call/return. Only ordinary AAPCS64 RET X30 returns are supported. These properties cannot be inferred from raw words. If the producer cannot establish them, keep the original function. Preserve the base when installing the result. Re-run analysis after each rewrite, including regeneration of the block profile.

The library decodes all direct edges before editing. It rejects out-of-region targets, final fallthrough, computed jumps/calls, unsupported branch/system forms and entry into the low instruction of a page pair. The optional trailing pool contains immutable pointer-free data. Literal loads must fit entirely in it. ADR and ADD address materializations identify local labels, with code references used only as relocatable labels. The pool moves as a unit and retains alignment modulo 16. A second pass uses a complete old-to-new word map and range-checks every signed immediate. Errors return no partial image.

### Folding

Call `pauth_fold::fold_redundant_pauth` only for a target where both PAuth and BTI are absent. The allowlist covers NOP, XPACLRI, PACIA/PACIB/AUTIA/AUTIB with SP or Z and BTI with no operand, c, j or jc. A branch to a removed hint lands on the next surviving instruction. The report counts eliminated words, net bytes after pool alignment and branches whose displacement changed.

The shared relocator handles B, BL, B.cond, CBZ/CBNZ, TBZ/TBNZ, ADR, ADRP and integer or SIMD literal loads. Supported ADRP pairs use adjacent unshifted 64-bit ADD or unsigned-offset LDR W/X. Both operations must write the page register, consuming the old page completely. Other pair shapes and misaligned new scaled offsets are rejected. The decoder is a relocation classifier, not an ISA validity checker.

### Layout

Supply `a77_layout::layout` with sorted block starts in words and execution counts. Include every direct target and the word after each terminator. The entry stays first. Each trace follows the highest-count eligible unplaced successor, preferring fallthrough on ties. Cold successors wait until the hot traces finish. Counts approximate edge frequency. Invert ordinary conditions or toggle CB/TB sense when the taken successor becomes fallthrough. Insert B for a displaced fallthrough, including a call continuation. Reject an overflowing displacement instead of silently truncating it.

The fetch target is 16 bytes within 64-byte instruction lines. The pass permits at most the specified byte budget (naturally at most 12) before a hot block reached by cold fallthrough with a returning edge. No padding is allowed when the preheader can recur or the region contains a call. All incoming branches bypass the padding. There is no cycle or cache model.

### Scalar loop upgrade

`loop_simd::upgrade_hot_loop` matches exactly one of six complete leaf functions exposed by `scalar(Kind)`. The canonical encodings fix the zero-trip check, two strides, registers, decrement by one, latch and single exit. Any change including a store, call, altered count, additional entry code or unrecognized instruction skips the upgrade. The target must have baseline FP/ASIMD and the indicated DotProd or FP16 capability. The embedding program must supply valid stable arrays of X2 elements at X0 and X1, ordinary nonvolatile memory, no second virtual mapping of the same backing store and only ABI-visible live outputs. Scratch registers, flags and intermediate PCs are dead.

* Signed/unsigned byte dots use two read-only streams, 16-byte SDOT/UDOT groups and ADDV. Integer MADD and the vector sum both wrap modulo 2^32. Aliasing the inputs is harmless.
* FP32 and FP16 dots start at positive zero. A sequential fused dot cannot generally be reassociated without rounding changes. With FPCR zero the vector path first verifies that full input vectors contain only signed zeros and signed ones and that the count is at most 2^24 or 2^11 respectively. Every partial sum is then an exactly representable integer. Two independent FMLA accumulators reduce before the original scalar tail. On failed proof, run sequential FMADD from the original pointers. The speed figures apply only to the proved data class.
* AXPY takes the multiplier in S0/H0 and computes fused x times a plus y. Both byte lengths and end addresses are checked for overflow. Tagged addresses, overlapping half-open ranges, nonzero FPCR and short counts take the original scalar path before any vector store. Disjoint ranges use two vectors per iteration and the original FMADD order within each element. No speculative out-of-bounds vector loads are required.

## Reproduction

~~~sh
cargo test --workspace
cargo check -p sosetta-opt --no-default-features --target aarch64-unknown-none
cargo build --release --workspace
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER='qemu-aarch64 -cpu cortex-a76' cargo test -p sosetta-opt --target aarch64-unknown-linux-musl
cargo build --release -p sosetta-opt --features bench --example sosetta-opt-bench --target aarch64-unknown-linux-musl
bench=target/aarch64-unknown-linux-musl/release/examples/sosetta-opt-bench
for cpu in cortex-a76 max max,pauth=off; do timeout 30 qemu-aarch64 -cpu "$cpu" "$bench"; done
~~~

The AArch64 integration test and benchmark map authored words RW, perform DC CVAU, DSB ISH, IC IVAU, DSB ISH and ISB, then switch to RX. They compare scalar and rewritten results bitwise at lengths 0, 1, 7, 8, 15, 16, 17, 31, 63, 64 and 1000. AXPY checks the entire allocation for adjacent, separate, equal and both directions of partially overlapping ranges. A one-element forward overlap makes later loads depend on earlier stores. Dots also exercise inputs outside the exact vector domain.

## Measurements on 2026-12-26

Speedup is median original time divided by median rewritten time across seven alternating rounds. Control fixtures use 5,000 calls per round with 64 balanced hint groups or 64 hot branches past cold blocks. Loop fixtures use 500 calls of 1,000 elements. Inputs are cache-resident. The tablet ran the static musl binary with `timeout 30 taskset -c CPU` on each core without changing the governor. QEMU user mode 8.2.2 timings include translation and helper overhead. All five primary runs and the PAuth-disabled control passed bitwise comparisons.

| Operation | TB371FC CPU 7 ns/call | CPU 7 | CPU 4 | CPU 0 | QEMU A76 | QEMU max | max,pauth=off |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fold | 21.6 → 14.9 | 1.450× | 1.460× | 3.894× | 1.004× | 2800.367× | 0.996× |
| Layout | 37.5 → 20.3 | 1.845× | 1.842× | 3.139× | 1.073× | 1.052× | 1.058× |
| I8 | 502.5 → 50.4 | 9.967× | 9.934× | 9.191× | 4.623× | 4.026× | 4.034× |
| U8 | 500.7 → 50.4 | 9.932× | 9.933× | 9.130× | 4.398× | 3.905× | 3.896× |
| F32 dot | 807.3 → 613.6 | 1.316× | 1.316× | 0.831× | 0.951× | 0.916× | 0.836× |
| F16 dot | 749.3 → 299.8 | 2.499× | 2.501× | 1.947× | 0.926× | 0.943× | 0.954× |
| F32 AXPY | 552.6 → 107.4 | 5.146× | 5.147× | 3.835× | 1.009× | 1.008× | 1.005× |
| F16 AXPY | 535.5 → 67.7 | 7.909× | 7.939× | 7.118× | 0.984× | 1.036× | 1.043× |

QEMU max executes real emulated PAuth for the balanced PACIASP/AUTIASP fixture. Its exceptional folding ratio measures the cost of those helpers. Only the PAuth-disabled control models hint semantics. Never apply this transform to protected code on a PAuth-capable target. The validation scan costs more than the F32 dot savings on CPU 0 and on both emulators. Use per-core profiles when choosing whether to upgrade.
