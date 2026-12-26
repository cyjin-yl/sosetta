# Sosetta (v0.5.0)

Pure-Rust, zero-dependency AArch64 static/real-time instruction translator, dyld shared cache trimmer/sealer, and offline decision-table builder for running arm64e Darwin binaries on Armv8.2-A CPUs such as Snapdragon 870 (Kryo 585 / Lenovo TB371FC).

Extracted from [`cyjin-yl/UniXNU-tb371fc`](https://github.com/cyjin-yl/UniXNU-tb371fc) as a standalone pure-Rust workspace with **zero Python** and **zero third-party Cargo crate dependencies**.

## Workspace Layout & Licensing

Sosetta uses a split licensing boundary so kernel-linkable core libraries remain compatible with APSL-2.0 XNU static linking while standalone CLI and offline table-generation tools are copyleft under AGPL-3.0-only:

| Path | Role | License | `#![no_std]` |
| --- | --- | --- | --- |
| `crates/sosetta-core` | A64 ISA classifier, lowering rules, island allocator, Mach-O/CodeDirectory signer, split dyld shared cache reader & translator | `BSD-2-Clause-Patent` | Yes (`--no-default-features`) |
| `crates/sosetta-core/tables/*.table` | Pre-derived reduced BDD decision tables (`walk`, `writes`, `sm8250-kryo585`, `sm8250-kryo585.names`) | `BSD-2-Clause-Patent` | — |
| `configs/sosetta-targets.json` | Target SoC capability catalog (`sm8250-kryo585`) | `BSD-2-Clause-Patent` | — |
| `crates/sosetta-rt` | Real-time Tier 1 A64 trap emulator & Tier 2 lazy self-patching JIT translator with C FFI and single-source-of-truth public C headers (`include/sosetta_rt_{emulate,ffi,jit}.h`) for XNU EL1/EL0 | `BSD-2-Clause-Patent` | Yes |
| `crates/sosetta-el1-probe` | Bare-metal AArch64 EL1→EL0→EL1 exception roundtrip verifier linking `sosetta-rt` | `BSD-2-Clause-Patent` | Yes |
| `crates/sosetta-cli` | Standalone `sosetta` CLI (`targets`, `targets-path`, `include-dir`, `paths`, `audit`, `translate`, `verify`, `cache-audit`, `cache-cut`, `cache-translate`, `cache-seal`, `cache-soft-links`, `build-macho-rt`, `lower`, `classify`, `rt-bench`) | `AGPL-3.0-only` | No (`std`) |
| `crates/sosetta-tables` | Offline decision-table scanner orchestrator, LLVM mnemonic feature mapper, BDD reducer (`sosetta-tables`), and C decoder scanner (`scanner/scan.c`) | `AGPL-3.0-only` | No (`std`) |

Full license texts are provided in [`LICENSE-BSD-2-Clause-Patent`](LICENSE-BSD-2-Clause-Patent), [`LICENSE-AGPL-3.0-only`](LICENSE-AGPL-3.0-only), [`LICENSES/`](LICENSES/), [`REUSE.toml`](REUSE.toml), and [`NOTICE.md`](NOTICE.md).

## Building & Testing

```sh
# Run the full workspace test suite (core, rt, cli, tables)
cargo test --workspace

# Verify no_std kernel/bare-metal targets
cargo check -p sosetta-core --no-default-features --target aarch64-unknown-none
cargo check -p sosetta-rt --no-default-features --target aarch64-unknown-none
cargo check --manifest-path crates/sosetta-el1-probe/Cargo.toml --target aarch64-unknown-none-softfloat --release

# Build self-contained static musl CLI binaries (uses rust-lld via .cargo/config.toml)
cargo build --release -p sosetta-cli --target x86_64-unknown-linux-musl
cargo build --release -p sosetta-cli --target aarch64-unknown-linux-musl
```

## Shared Cache Bring-up Pipeline (`sosetta`)

```sh
# 1. Cut a private copy of a split dyld shared cache (with optional size, per-root attribution & --without-lazy hints)
sosetta cache-cut --cache <private-cache-dir> --program <bin> --image <install-name> --plan plan.json \
  --report-sizes --report-sizes-json sizes.json

# 2. Lower kept images for Snapdragon 870 (deterministic multi-threaded translation)
sosetta cache-translate --cache <private-cache-dir>/dyld_shared_cache_arm64e \
  --image <install-name> --apply-pauth --threads 4 --output-dir <out-dir> --report rep.json

# 3. Strip symbols/unused headers and apply 4 KiB ad-hoc CodeDirectory signatures (deterministic parallel hashing)
sosetta cache-seal --cache <private-cache-dir> --translated <out-dir> \
  --plan plan.json --output <final-dir> --report seal.json --threads 4

# Optional: scan kept __TEXT segments for soft-linked framework/library candidates
sosetta cache-soft-links --cache <private-cache-dir> --plan plan.json --program <bin>
```

## XNU Mach-O Runtime Archive & Asset Discovery

```sh
# Build and audit deterministic zero-FP Mach-O libsosetta_rt.a for XNU 12377
sosetta build-macho-rt --output /tmp/macho-rt --jobs 2

# Discover target catalog and sosetta-rt C header directory without hardcoding paths
sosetta targets-path
sosetta include-dir
sosetta paths
```

## Offline Decision Table Generation (`sosetta-tables`)

`crates/sosetta-tables/scanner/scan.c` queries Capstone and libLLVM over the 32-bit A64 encoding space per 2²⁰-word chunk. `sosetta-tables` orchestrates parallel scan workers, verifies zero consistency mismatches, reduces the chunks into canonical BDDs, and writes `walk.table`, `writes.table`, `<target>.table`, and `<target>.names.table`:

```sh
cc -O2 -o scan crates/sosetta-tables/scanner/scan.c -I/usr/include -lcapstone \
  -L"$(llvm-config --libdir)" -lLLVM -Wl,-rpath,"$(llvm-config --libdir)"
cargo run --release -p sosetta-tables -- --scanner ./scan --work /tmp/sosetta-scan --target sm8250-kryo585
```

## Proprietary Content Policy

This repository contains **no Apple binaries, no dyld shared caches, no firmware images, and no derived Apple artifacts**. All unit and integration tests operate exclusively on synthetic authored fixtures.
