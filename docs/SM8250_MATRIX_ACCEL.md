<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
<!-- SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors -->

# SM8250 matrix acceleration

The allocation-free `sosetta-accel` crate defaults to compile-time features.
Hosted AArch64 builds with `--features std` also detect FP16 for HGEMM at runtime.
Select FP16 and DotProd only on a compatible CPU. The Kryo 585 target lists
both on every core. The caller must enable SIMD and preserve its state.
Use round-to-nearest, ties-to-even, with gradual underflow and traps disabled.

## Interface

[The C11 header](../crates/sosetta-accel/include/sosetta_accel.h) defines the ABI.
Use row-major strides in elements, 0/1 transpose flags, valid aligned spans
and exclusive C. A and B may share reads. Zero output dimensions do no work.
Zero alpha or K bypasses A/B, and zero beta bypasses old C. Half storage is
IEEE binary16. Select half or FP32 accumulation, then apply alpha/beta in FP32.
Signed and unsigned byte GEMM accumulate modulo 2^32, subtract both zero
points, and optionally apply column bias, signed 64-bit multiplication,
arithmetic shift and clamp. Status calls return 0 on success or -1 for invalid
arguments. Callers are responsible for pointer validity and allocation sizes.

FP32 and FP16 use 32×32 blocks with 4×4 and 4×8 register tiles. At K=128,
two FP32 panels and one output block occupy 36 KiB of the A77's 64 KiB L1D.
DotProd packs four columns in groups of four bytes for up to 32 rows at a
time, with K panels of 128 and row/column zero-point compensation. FP16 accumulation handles one to four rows and either B orientation
in eight-column tiles, preserving the order of the fused additions along K.
It gathers transposed weights directly without allocating packed panels.
Partial columns, transposed B with FP32 accumulation, transposed integer A
and unavailable extensions use scalar paths. The Rust scalar selector
forces the reference path.

Run `cargo run -p sosetta-accel --example projection --release --features std`
on AArch64 to compare small batches against the ordered half-precision reference.
The final column is elapsed nanoseconds per complete projection, excluding
allocation, warmup and reference calculation.

The CBLAS SGEMM shim handles row/column order and real N/T/C operations.
The BNNS adapter accepts a dense product plus optional column bias. Bind
these explicitly in the embedding runtime. No private framework ABI, loader
patch or system interposition is installed. Optional per-call SGEMM offload
ops receive eligible nonempty products at or above `min_macs`. Complete
synchronously and return zero, or leave C unchanged for CPU fallback.

## AMX admission

The decoder classifies the reserved window using public [AMX instruction
notes](https://github.com/corsix/amx/blob/main/Instructions.md). Synthetic
fixtures supply instruction words, 31 GPRs and a flat, pinned, little-endian
RAM mapping. Only call the recognizer at a single-entry block with AMX off,
no stepping, no MMIO/faults and no observable floating exception state.

Accept SET, one or more unrolled LDX X0 / LDY Y0 / multiply-add triples,
a full sequence of STZ rows and CLR. The arithmetic operand must be zero.
X/Y panels advance by 64 bytes per pair. FP32 stores rows 0,4,…,60 of Z.
FP16 and wrapping MAC16 store 0,2,…,62. Between stores an unshifted
`ADD Xd, Xd, Xm` may advance the same tagged pointer. All addresses and
row tags must match the dense tile. Only aligned 64-byte transfers qualify.

A plan borrows RAM and GPRs exclusively and executes one YᵀX tile, then
commits GPR changes. Partial blocks, masked/skipped lanes, FMA64, mixed
modes, branches, unknown instructions, out-of-range spans and output/input
overlap return `FallbackToTier1` without modifying guest state. The caller
must keep the original Tier 1 path for these cases.

## Verification and TB371FC measurements

~~~sh
cargo test --workspace
cargo check -p sosetta-accel --no-default-features --target aarch64-unknown-none
RUSTFLAGS='-C target-feature=+crt-static,+v8.2a,+neon,+fp16,+dotprod -C link-self-contained=yes' \
  cargo build --release --target aarch64-unknown-linux-musl -p sosetta-accel --example sosetta-accel-bench
exe=target/aarch64-unknown-linux-musl/release/examples/sosetta-accel-bench
aarch64-linux-gnu-objdump -d "$exe" | grep -E 'fmla|sdot|udot'
for cpu in cortex-a76 cortex-a55 max; do qemu-aarch64 -cpu "$cpu" "$exe" --verify; done
~~~

Rust 1.101 warns that the explicit architecture feature `+v8.2a` is unstable.
The static executable contains FMLA .4s and .8h, SDOT and UDOT. QEMU 8.2.2
on all three models and the physical tablet matched the synthetic references
exactly, including all three AMX modes. No Apple input data was used.

Single pinned EL0 run per core on 2026-12-26, one warmup per path, default
frequency scaling. Rates use two operations per MAC, GFLOP/s for floating
point and GOP/s for integers. SGEMM and integer GEMM use 12 repetitions of
128³, HGEMM uses four. Half scalar timing includes software IEEE rounding.
AMX32 compares 4096 iterations of a 16×16×12 instruction state machine
against recognition plus lowering. Neither path includes a hardware trap.

| CPU | Kernel | Reference | Native | Ratio |
|---:|---|---:|---:|---:|
| 7 | sgemm | 0.973611 | 20.882656 | 21.4487x |
| 7 | hgemm | 0.101540 | 22.279848 | 219.4184x |
| 7 | igemm_s8 | 1.960369 | 29.543438 | 15.0703x |
| 7 | igemm_u8 | 1.998750 | 29.735256 | 14.8769x |
| 7 | amx32 | 8.484932 | 15.095696 | 1.7791x |
| 4 | sgemm | 0.738745 | 15.781003 | 21.3619x |
| 4 | hgemm | 0.076950 | 16.870323 | 219.2370x |
| 4 | igemm_s8 | 1.478980 | 22.553346 | 15.2493x |
| 4 | igemm_u8 | 1.505803 | 22.512360 | 14.9504x |
| 4 | amx32 | 6.384721 | 11.483033 | 1.7985x |
| 0 | sgemm | 0.278245 | 2.747386 | 9.8740x |
| 0 | hgemm | 0.026746 | 4.388044 | 164.0619x |
| 0 | igemm_s8 | 0.437108 | 4.323514 | 9.8912x |
| 0 | igemm_u8 | 0.436925 | 4.290268 | 9.8192x |
| 0 | amx32 | 1.883181 | 2.540794 | 1.3492x |

CPU 7 is Prime, 4 is Gold and 0 is Silver. The stripped executable SHA-256 was
`68c409092701b0208ce6586a8c43474746b716ea25262993c20e77f26eaf5fb0`.

See [the standalone RGBA8 glass-filter baseline and public offload feasibility](GLASS_FILTER_OFFLOAD.md)
for a separate synthetic image workload.
