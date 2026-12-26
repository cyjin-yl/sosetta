# Notices & Licensing Boundary (Sosetta v0.5.0)

Copyright (c) 2026, Chenye Jin and UniXNU / Sosetta contributors.

## Licensing Boundary

1. **Core libraries, bare-metal probe, decision tables, and target catalog — `BSD-2-Clause-Patent`**
   - `crates/sosetta-core/**` (including `tables/*.table`, `runtime/*`, tests, and examples)
   - `crates/sosetta-rt/**` (including `include/sosetta_rt_{emulate,ffi,jit}.h`)
   - `crates/sosetta-el1-probe/**`
   - `configs/sosetta-targets.json`

   These components retain `BSD-2-Clause-Patent` so `sosetta-core` and `sosetta-rt` can be linked directly into APSL-2.0 XNU kernels and bare-metal AArch64 EL1/EL0 runtimes.

2. **CLI and offline table-building tools — `AGPL-3.0-only`**
   - `crates/sosetta-cli/**` (including `cache-cut`, `cache-seal`, `cache-soft-links`, and `build-macho-rt`)
   - `crates/sosetta-tables/**` (including `scanner/scan.c`)

   Standalone user-facing executables and offline build tooling are licensed under `AGPL-3.0-only`.

## References & Attributions

- **QARMA-64-5** (`crates/sosetta-core/runtime/pacga_qarma5.h`): Independently implemented from Roberto Avanzi, *The QARMA Block Cipher Family*, FSE 2017, IACR ePrint 2016/444 (CC BY).
- **Decision table provenance**: The pre-generated BDD tables in `crates/sosetta-core/tables/` record the exact Capstone and LLVM decoder identities and feature flags used to derive them. Neither Capstone nor LLVM is linked into `sosetta-core`, `sosetta-rt`, `sosetta-el1-probe`, or `sosetta-cli`.
- **No Apple software**: No Apple source code, binaries, shared caches, or extracted proprietary assets are distributed in this repository.
