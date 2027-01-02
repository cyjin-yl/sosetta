# Sosetta

Sosetta translates `arm64e` instructions for Armv8.2-A CPUs such as the Snapdragon 870 in the Lenovo TB371FC. It supports offline translation, trap handling and trimming and sealing split `dyld_shared_cache` files. Separate libraries provide AOT optimization and SM8250 NEON matrix kernels.

Extracted from [`cyjin-yl/UniXNU-tb371fc`](https://github.com/cyjin-yl/UniXNU-tb371fc) as an independent public workspace with **zero Python** and **zero third-party Cargo crate dependencies**.

- Cross-repository overview: [`cyjin-yl/tb371fc-index`](https://github.com/cyjin-yl/tb371fc-index)
- Consumer XNU / macOS 27 tree: [`cyjin-yl/UniXNU-tb371fc`](https://github.com/cyjin-yl/UniXNU-tb371fc)

---

## Which revision to use

- For XNU use the exact commit in the [UniXNU source lock](https://github.com/cyjin-yl/UniXNU-tb371fc/blob/main/upstream/sources.lock.json). Build the CLI, runtime and headers from the same checkout. [Page warmup](https://github.com/cyjin-yl/UniXNU-tb371fc/blob/main/docs/SOSETTA.md) is disabled by default and requires a trusted VM provider.
- [`0092f63`](https://github.com/cyjin-yl/sosetta/tree/0092f63fd456960c23ac78a9f3fbda224ac77e2e) includes [scalar CNT translation and its 32 KiB bitmap benchmark](docs/SM8250_CNT.md), indexed offline helper placement and faster proven-page traversal. The [TB371FC firmware comparison](https://github.com/cyjin-yl/tb371fc-windows/tree/64b4a2e622251c4151384aaf3d9cd13406d292ee/lab/cnt) exercises the AOT output on QEMU at EL1.
- [`v0.6.0`](https://github.com/cyjin-yl/sosetta/tree/v0.6.0) (`b0a5657`) includes the integer trap path, page warmup API, `sosetta-accel` and `sosetta-opt`.
- On `main`, [#7](https://github.com/cyjin-yl/sosetta/pull/7) added the missing `sosetta-opt` entry to `Cargo.lock`. On the tag, use `cargo build --offline --release -p sosetta-cli` in a writable checkout so Cargo can refresh the lockfile.
- [#8](https://github.com/cyjin-yl/sosetta/pull/8) added **W4A16 and W4A8** on `main` after the tag. The workspace version is still `0.6.0`. For reproducible four-bit builds use [`20494e5`](https://github.com/cyjin-yl/sosetta/tree/20494e55963174de75b008d1a65a0a576d37448e) or a later revision containing #8.

## Four-bit CPU projections on main

Use [`sosetta_accel::w4`](crates/sosetta-accel/src/w4.rs) or the [C11 API](crates/sosetta-accel/include/sosetta_accel.h) with raw GGUF Q4_0 weights or repack them once at load time. `K` must be a multiple of 32. Choose FP16 activations for W4A16 or quantize to Q8 for the W4A8 DotProd path. Both write FP32 output. Default builds are `no_std` with scalar fallback. Enable `std` for runtime feature detection on hosted AArch64.

```sh
cargo test --locked -p sosetta-accel --test w4 --test header_abi
```

The [Linux EL0 benchmark](docs/SM8250_W4A16.md) on TB371FC CPUs 4–7 measured **1.671 ms W4A16**, **0.918 ms W4A8** and **3.652 ms dense FP16** per synthetic projection (`M=1, K=4096, N=11008`). These medians exclude weight repacking and thread setup. They measure CPU kernels only. Model latency, GPU/NPU execution and XNU integration are outside this benchmark.

## Runtime and library measurements (2026-12-26)

| Component | Key Capabilities | Verified Results |
| --- | --- | --- |
| **Transparent runtime (`v0.6.0`)** | Integer-only trap handling, proven-code page warmup, shared helper prewarming and deterministic AOT cache keys. | [Runtime ABI and safety conditions](docs/TRANSPARENT_RUNTIME.md). `sosetta rt-bench` compares synthetic workloads on the host where it runs. |
| **SM8250 Matrix Acceleration (`crates/sosetta-accel`)** | `#![no_std]` cache-tiled Kryo 585 NEON microkernels (`FP32 FMLA`, `FEAT_FP16 FMLA.H`, `FEAT_DotProd SDOT/UDOT`), fail-closed AMX macro-block recognizer (`AMX_SET..AMX_CLR` → NEON tile lowering), single-source C11 header (`sosetta_accel.h`), CBLAS interpose shims, and heterogeneous offload hooks. | Physical Lenovo TB371FC (CPU 7 / 4 / 0, bit/ULP-exact): **FP32 21.45× / 21.36× / 9.87×**, **FP16 219.42× / 219.24× / 164.06×** vs software rounding, **INT8 `SDOT` 15.07× / 15.25× / 9.89×**, **UINT8 `UDOT` 14.88× / 14.95× / 9.82×**, **AMX32 macro-block 1.78× / 1.80× / 1.35×** vs software tile sim ([docs/SM8250_MATRIX_ACCEL.md](docs/SM8250_MATRIX_ACCEL.md)). |
| **Offline AOT Superoptimizer (`crates/sosetta-opt`)** | `#![no_std]` closed-region passes with exact PC-relative relocation & fail-closed guards: redundant `arm64e` PAUTH/HINT-NOP folding, Cortex-A77 PGO hot/cold basic-block layout & 16 B loop alignment, and guarded scalar hot-loop SIMD upgrades (`SDOT`/`UDOT`/`FMLA.H`/`FMLA.4S`). | Physical Lenovo TB371FC Prime core (CPU 7, bit-exact): **PAUTH fold 1.45×**, **A77 layout 1.85×**, **I8/U8 `SDOT`/`UDOT` loops 9.97× / 9.93×**, **FP32/FP16 AXPY 5.15× / 7.91×**, **FP32/FP16 dot 1.32× / 2.50×** ([docs/AOT_SUPEROPT.md](docs/AOT_SUPEROPT.md)). |
| **Shared cache and Mach-O (`sosetta-cli`)** | `cache-cut` plans retained images and reports sizes. `cache-translate` and `cache-seal` support `--threads`. `build-macho-rt` builds and audits the runtime archive. | [CI](.github/workflows/ci.yml) exercises the workspace, bare-metal checks, static musl builds and Mach-O archive generation. |

---

## Workspace Layout & Licensing

The workspace has six members. The bare-metal EL1 probe has its own manifest and lockfile. The CLI depends on `sosetta-core` and `sosetta-rt`. The accelerator and optimizer are independent libraries. The optional C scanner uses system Capstone and LLVM.

| Path | Role | License | `#![no_std]` |
| --- | --- | --- | --- |
| [`crates/sosetta-core`](crates/sosetta-core) | A64 ISA classifier, lowering rules, island allocator, Mach-O/CodeDirectory signer, split dyld shared cache reader/translator, and `aot_cache` key builder | `BSD-2-Clause-Patent` | Yes (`--no-default-features`) |
| `crates/sosetta-core/tables/*.table` | Pre-derived reduced BDD decision tables (`walk`, `writes`, `sm8250-kryo585`, `sm8250-kryo585.names`) | `BSD-2-Clause-Patent` | — |
| [`configs/sosetta-targets.json`](configs/sosetta-targets.json) | Hardware-verified SoC capability catalog (`sm8250-kryo585`) | `BSD-2-Clause-Patent` | — |
| [`crates/sosetta-rt`](crates/sosetta-rt) | Tier 1 trap emulator (`emulate` + zero-FP-copy `emulate_int_only`), Tier 2 lazy/page-batch warmup JIT (`warmup_page`, `prewarm_helpers`), C FFI, and public C11 headers (`include/sosetta_rt_{emulate,ffi,jit}.h`) | `BSD-2-Clause-Patent` | Yes |
| [`crates/sosetta-accel`](crates/sosetta-accel) | SM8250 NEON FP32/FP16/`SDOT`/`UDOT` GEMM, AMX tile lowering, CBLAS/offload shims and [Q4_0 projections on main](docs/SM8250_W4A16.md) | `BSD-2-Clause-Patent` | Yes (default) |
| [`crates/sosetta-opt`](crates/sosetta-opt) | Closed-region offline AOT superoptimizer: PAUTH/HINT-NOP folding, Cortex-A77 PGO layout/alignment, and alias-guarded scalar hot-loop SIMD upgrades | `BSD-2-Clause-Patent` | Yes |
| [`crates/sosetta-el1-probe`](crates/sosetta-el1-probe) | Bare-metal AArch64 EL1→EL0→EL1 exception roundtrip verifier linking `sosetta-rt` | `BSD-2-Clause-Patent` | Yes |
| [`crates/sosetta-cli`](crates/sosetta-cli) | Standalone `sosetta` CLI (`targets`, `targets-path`, `include-dir`, `paths`, `audit`, `translate`, `verify`, `cache-audit`, `cache-cut`, `cache-translate`, `cache-seal`, `cache-soft-links`, `build-macho-rt`, `aot-cache-key`, `prepare-page-patch`, `lower`, `classify`, `rt-bench`) | `AGPL-3.0-only` | No (`std`) |
| [`crates/sosetta-tables`](crates/sosetta-tables) | Offline 32-bit A64 encoding scanner (`scanner/scan.c`) + parallel BDD reducer (`sosetta-tables`) | `AGPL-3.0-only` | No (`std`) |

Full license texts: [`LICENSE-BSD-2-Clause-Patent`](LICENSE-BSD-2-Clause-Patent), [`LICENSE-AGPL-3.0-only`](LICENSE-AGPL-3.0-only), [`LICENSES/`](LICENSES/), [`REUSE.toml`](REUSE.toml), and [`NOTICE.md`](NOTICE.md).

---

## Building & Testing

```sh
# From the main checkout with Rust and a C11 compiler
cargo test --locked --workspace
cargo build --locked --release -p sosetta-cli
export PATH="$PWD/target/release:$PATH"

# Additional targets for the cross-builds below and build-macho-rt
rustup target add aarch64-unknown-none aarch64-unknown-none-softfloat \
  x86_64-unknown-linux-musl aarch64-unknown-linux-musl aarch64-apple-ios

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

For a private split cache, set `CACHE` to the directory containing `dyld_shared_cache_arm64e` and `IMAGE` to the install name of a root image. Run in Bash with `jq` and fresh output paths. Translate the entire retained set from the plan, including dependencies.

```sh
set -euo pipefail
sosetta cache-cut --cache "$CACHE" --image "$IMAGE" --plan plan.json \
  --report-sizes --report-sizes-json sizes.json
jq -e '.images | length > 0' plan.json >/dev/null
mapfile -t images < <(jq -r '.images[]' plan.json)
args=()
for image in "${images[@]}"; do
  args+=(--image "$image")
done
sosetta cache-translate --cache "$CACHE/dyld_shared_cache_arm64e" \
  "${args[@]}" --apply-pauth --threads 4 --output-dir translated --report rep.json
sosetta cache-seal --cache "$CACHE" --translated translated \
  --plan plan.json --output sealed --report seal.json --threads 4
```

The following commands run independently of the cache pipeline. The sample cdhash only computes a lookup path.

```sh
sosetta aot-cache-key --target sm8250-kryo585 --cdhash 0123456789abcdef0123456789abcdef01234567 --raw-path

# Build and audit the Mach-O runtime archive for XNU 12377
sosetta build-macho-rt --output /tmp/macho-rt --jobs 2
sosetta paths

# Run the host microbenchmarks
sosetta rt-bench
```

For an owned, ad-hoc signed arm64e input, `prepare-page-patch` caches the authenticated
SOSP v1 edit list under the original CDHash. Repeating the command verifies and reuses
the entry. Set `XNU_PAGE_SIZE` to the target kernel's native page size in bytes
(`4096` or `16384`). See [preparation and UniXNU lookup](docs/TRANSPARENT_RUNTIME.md#prepared-sosp-v1-cache).

```sh
sosetta prepare-page-patch --target sm8250-kryo585 --plain-pointer-abi \
  --page-patch-target-cpu 0x585 --page-patch-abi-rev 1 --xnu-page-size "$XNU_PAGE_SIZE" \
  --input "$INPUT" --db-root "$CACHE_ROOT" --page-patch-key-file "$KEY_FILE"
```

## Offline Decision Table Generation (`sosetta-tables`)

```sh
cc -O2 -o scan crates/sosetta-tables/scanner/scan.c -I/usr/include -lcapstone \
  -L"$(llvm-config --libdir)" -lLLVM -Wl,-rpath,"$(llvm-config --libdir)"
cargo run --release -p sosetta-tables -- --scanner ./scan --work /tmp/sosetta-scan --target sm8250-kryo585
```

## Proprietary Content Policy

This repository contains **no Apple binaries, no dyld shared caches, no firmware images, and no derived Apple artifacts**. All unit, differential, and benchmark tests operate exclusively on synthetic authored fixtures.
