# Sosetta (v0.6.0)

Pure-Rust, **zero-dependency** AArch64 static/real-time instruction translator, `dyld_shared_cache` trimmer/sealer, offline AOT superoptimizer, SM8250 NEON matrix accelerator, and decision-table builder for running `arm64e` Darwin binaries at near-native (and on matrix/AOT hot paths, faster-than-stock) speed on Armv8.2-A CPUs such as **Qualcomm Snapdragon 870 (Kryo 585 / Lenovo TB371FC)**.

Extracted from [`cyjin-yl/UniXNU-tb371fc`](https://github.com/cyjin-yl/UniXNU-tb371fc) as an independent public workspace with **zero Python** and **zero third-party Cargo crate dependencies**.

- Cross-repository overview: [`cyjin-yl/tb371fc-index`](https://github.com/cyjin-yl/tb371fc-index)
- Consumer XNU / macOS 27 tree: [`cyjin-yl/UniXNU-tb371fc`](https://github.com/cyjin-yl/UniXNU-tb371fc)

---

## Highlights & Measured Speedups (2026-12-26)

| Component | Key Capabilities | Verified Results |
| --- | --- | --- |
| **Transparent Runtime & Page-Batch Warmup (`v0.6.0`)** | Integer-only zero-FP-copy trap fast path (`emulate_int_only` / `sosetta_rt_emulate_int_only_rs`), proven-code page-batch JIT warmup (`warmup_page` with CFG reachability + literal-pool exclusion), pre-warmed shared helpers (`prewarm_helpers`), and deterministic `cdhash` AOT cache key (`sosetta aot-cache-key`). | `sosetta rt-bench`: **32.0× fewer traps** & **31.0× fewer icache flushes** per 4 KiB page (`32 → 1` traps, `24.13 µs/page`); **2.43× Tier-1 speedup** (`emulate_int_only` 272 B vs `emulate` 800 B); **1.29× faster** pre-warmed helper cold start; **0 / 12,907** FP/SIMD instructions in Mach-O `libsosetta_rt.a` ([docs/TRANSPARENT_RUNTIME.md](docs/TRANSPARENT_RUNTIME.md)). |
| **SM8250 Matrix Acceleration (`crates/sosetta-accel`)** | `#![no_std]` cache-tiled Kryo 585 NEON microkernels (`FP32 FMLA`, `FEAT_FP16 FMLA.H`, `FEAT_DotProd SDOT/UDOT`), fail-closed AMX macro-block recognizer (`AMX_SET..AMX_CLR` → NEON tile lowering), single-source C11 header (`sosetta_accel.h`), CBLAS interpose shims, and heterogeneous offload hooks. | Physical Lenovo TB371FC (CPU 7 / 4 / 0, bit/ULP-exact): **FP32 21.45× / 21.36× / 9.87×**, **FP16 219.42× / 219.24× / 164.06×** vs software rounding, **INT8 `SDOT` 15.07× / 15.25× / 9.89×**, **UINT8 `UDOT` 14.88× / 14.95× / 9.82×**, **AMX32 macro-block 1.78× / 1.80× / 1.35×** vs software tile sim ([docs/SM8250_MATRIX_ACCEL.md](docs/SM8250_MATRIX_ACCEL.md)). |
| **Offline AOT Superoptimizer (`crates/sosetta-opt`)** | `#![no_std]` closed-region passes with exact PC-relative relocation & fail-closed guards: redundant `arm64e` PAUTH/HINT-NOP folding, Cortex-A77 PGO hot/cold basic-block layout & 16 B loop alignment, and guarded scalar hot-loop SIMD upgrades (`SDOT`/`UDOT`/`FMLA.H`/`FMLA.4S`). | Physical Lenovo TB371FC Prime core (CPU 7, bit-exact): **PAUTH fold 1.45×**, **A77 layout 1.85×**, **I8/U8 `SDOT`/`UDOT` loops 9.97× / 9.93×**, **FP32/FP16 AXPY 5.15× / 7.91×**, **FP32/FP16 dot 1.32× / 2.50×** ([docs/AOT_SUPEROPT.md](docs/AOT_SUPEROPT.md)). |
| **Shared-Cache & Mach-O Pipeline (`sosetta-cli`)** | Deterministic multi-threaded `cache-cut --report-sizes` (page-aligned counterfactual `--without-lazy` hints), `cache-translate --threads <N>`, `cache-seal --threads <N>` (`1 == 4` byte-identical), `cache-soft-links`, and pure-Rust zero-FP Mach-O `build-macho-rt` (including `-fcommon` archive symbol indexing). | 180+ workspace unit, C11 `-std=c11 -Wall -Wextra -Werror` header ABI, `no_std`, and static `musl` CI checks green. |

---

## Workspace Layout & Licensing

Sosetta enforces a strict split licensing boundary in CI so kernel-linkable core, runtime, matrix, and AOT library crates remain compatible with APSL-2.0 XNU static linking while CLI and offline table-generation tools are copyleft under `AGPL-3.0-only`:

| Path | Role | License | `#![no_std]` |
| --- | --- | --- | --- |
| [`crates/sosetta-core`](crates/sosetta-core) | A64 ISA classifier, lowering rules, island allocator, Mach-O/CodeDirectory signer, split dyld shared cache reader/translator, and `aot_cache` key builder | `BSD-2-Clause-Patent` | Yes (`--no-default-features`) |
| `crates/sosetta-core/tables/*.table` | Pre-derived reduced BDD decision tables (`walk`, `writes`, `sm8250-kryo585`, `sm8250-kryo585.names`) | `BSD-2-Clause-Patent` | — |
| [`configs/sosetta-targets.json`](configs/sosetta-targets.json) | Hardware-verified SoC capability catalog (`sm8250-kryo585`) | `BSD-2-Clause-Patent` | — |
| [`crates/sosetta-rt`](crates/sosetta-rt) | Tier 1 trap emulator (`emulate` + zero-FP-copy `emulate_int_only`), Tier 2 lazy/page-batch warmup JIT (`warmup_page`, `prewarm_helpers`), C FFI, and public C11 headers (`include/sosetta_rt_{emulate,ffi,jit}.h`) | `BSD-2-Clause-Patent` | Yes |
| [`crates/sosetta-accel`](crates/sosetta-accel) | SM8250 NEON FP32/FP16/`SDOT`/`UDOT` GEMM microkernels, AMX macro-block lowering, C11 header (`include/sosetta_accel.h`), and CBLAS/offload shims | `BSD-2-Clause-Patent` | Yes |
| [`crates/sosetta-opt`](crates/sosetta-opt) | Closed-region offline AOT superoptimizer: PAUTH/HINT-NOP folding, Cortex-A77 PGO layout/alignment, and alias-guarded scalar hot-loop SIMD upgrades | `BSD-2-Clause-Patent` | Yes |
| [`crates/sosetta-el1-probe`](crates/sosetta-el1-probe) | Bare-metal AArch64 EL1→EL0→EL1 exception roundtrip verifier linking `sosetta-rt` | `BSD-2-Clause-Patent` | Yes |
| [`crates/sosetta-cli`](crates/sosetta-cli) | Standalone `sosetta` CLI (`targets`, `targets-path`, `include-dir`, `paths`, `audit`, `translate`, `verify`, `cache-audit`, `cache-cut`, `cache-translate`, `cache-seal`, `cache-soft-links`, `build-macho-rt`, `aot-cache-key`, `lower`, `classify`, `rt-bench`) | `AGPL-3.0-only` | No (`std`) |
| [`crates/sosetta-tables`](crates/sosetta-tables) | Offline 32-bit A64 encoding scanner (`scanner/scan.c`) + parallel BDD reducer (`sosetta-tables`) | `AGPL-3.0-only` | No (`std`) |

Full license texts: [`LICENSE-BSD-2-Clause-Patent`](LICENSE-BSD-2-Clause-Patent), [`LICENSE-AGPL-3.0-only`](LICENSE-AGPL-3.0-only), [`LICENSES/`](LICENSES/), [`REUSE.toml`](REUSE.toml), and [`NOTICE.md`](NOTICE.md).

---

## Building & Testing

```sh
# Full workspace test suite (core, rt, accel, opt, cli, tables + C11 header ABI)
cargo test --workspace

# Verify no_std kernel / bare-metal targets
cargo check -p sosetta-core --no-default-features --target aarch64-unknown-none
cargo check -p sosetta-rt --no-default-features --target aarch64-unknown-none
cargo check -p sosetta-accel --no-default-features --target aarch64-unknown-none
cargo check -p sosetta-opt --no-default-features --target aarch64-unknown-none
cargo check --manifest-path crates/sosetta-el1-probe/Cargo.toml --target aarch64-unknown-none-softfloat --release

# Self-contained static musl CLI binaries (uses rust-lld via .cargo/config.toml)
cargo build --release -p sosetta-cli --target x86_64-unknown-linux-musl
cargo build --release -p sosetta-cli --target aarch64-unknown-linux-musl
```

## Shared Cache, AOT Cache Key & XNU Runtime Commands

```sh
# 1. Cut a private split dyld shared cache with per-root attribution & page-aligned --without-lazy hints
sosetta cache-cut --cache <private-cache-dir> --program <bin> --image <install-name> --plan plan.json \
  --report-sizes --report-sizes-json sizes.json

# 2. Deterministic multi-threaded lowering & sealing
sosetta cache-translate --cache <private-cache-dir>/dyld_shared_cache_arm64e \
  --image <install-name> --apply-pauth --threads 4 --output-dir <out-dir> --report rep.json
sosetta cache-seal --cache <private-cache-dir> --translated <out-dir> \
  --plan plan.json --output <final-dir> --report seal.json --threads 4

# 3. Deterministic transparent AOT cache key (/var/db/sosetta/<aa>/<bb>/<hash>.aot)
sosetta aot-cache-key --target sm8250-kryo585 --cdhash <hex>

# 4. Build & audit zero-FP Mach-O libsosetta_rt.a for XNU 12377 + asset discovery
sosetta build-macho-rt --output /tmp/macho-rt --jobs 2
sosetta paths

# 5. Run Tier-1 / Tier-2 / page-warmup / pre-warmed helper benchmarks
sosetta rt-bench
```

## Offline Decision Table Generation (`sosetta-tables`)

```sh
cc -O2 -o scan crates/sosetta-tables/scanner/scan.c -I/usr/include -lcapstone \
  -L"$(llvm-config --libdir)" -lLLVM -Wl,-rpath,"$(llvm-config --libdir)"
cargo run --release -p sosetta-tables -- --scanner ./scan --work /tmp/sosetta-scan --target sm8250-kryo585
```

## Proprietary Content Policy

This repository contains **no Apple binaries, no dyld shared caches, no firmware images, and no derived Apple artifacts**. All unit, differential, and benchmark tests operate exclusively on synthetic authored fixtures.
