<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Sosetta Transparent SM8250 Runtime Architecture (v0.6.0)

Sosetta runs unmodified macOS / iPadOS `arm64e` binaries transparently on
Snapdragon 870 (`sm8250-kryo585`, Armv8.2-A + `FEAT_LRCPC` + `FEAT_FP16`) via
three cooperating tiers that amortize trap overhead down to near-native speed
while keeping XNU EL1 (`osfmk/arm64/sleh.c`) strictly `#![no_std]` and zero-FP.

## Three-Tier Transparent Execution Pipeline

```text
  execve / dyld load (arm64e binary or shared cache)
        │
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Tier 0: Persistent cdhash-keyed AOT Cache (/var/db/sosetta)        │
  │   Key = SHA-256(domain || target_id || abi_rev || policy || id)     │
  │   Path = /var/db/sosetta/<aa>/<bb>/<hash>.aot                       │
  │   CLI: `sosetta aot-cache-key --target sm8250-kryo585 --cdhash ...` │
  └───────────────┬───────────────────────────────────┬─────────────────┘
                  │ validated, covered page           │ cache miss / dynamic JIT
                  ▼                                   ▼
           Native SM8250 code          First EL0 SIGILL in XNU `sleh.c`
                                                      │
                                                      ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Tier 2: COW Page-Batch Warmup JIT + Pre-Warmed Shared Helpers       │
  │   1. Process/pool init: `sosetta_jit_prewarm_helpers(pool, ops)`    │
  │      pre-emits 27 hot FlagM/FlagM2/JSCVT/CSSC stubs with 1 flush.   │
  │   2. First trap on page: `sosetta_jit_warmup_page(...)` scans the   │
  │      4 KiB / 16 KiB page via `ops->read_mem`, skips LL/SC exclusive │
  │      windows (`LDXR`/`LDXP`/`STXR`/`STXP`/`CLREX`), emits all       │
  │      islands/trampolines first, runs ONE batched icache flush,      │
  │      writes site words (`fault_va` strictly LAST), and runs ONE     │
  │      batched code-page flush. Collapses cold traps 10x–30x.         │
  └───────────────┬───────────────────────────────────┬─────────────────┘
                  │ `fault_site_patched == 1`         │ unpatchable / exclusive /
                  ▼                                   │ pool full / Tier-1-only
       Resume at `fault_va`                           ▼
       (native SM8250 speed)  ┌─────────────────────────────────────────┐
                              │ Tier 1: Zero-FP-Copy Integer Fast Path  │
                              │   1. `sosetta_rt_emulate_int_only`      │
                              │      (272-byte `sosetta_rt_int_state`,  │
                              │       ZERO 512-byte NEON save/restore). │
                              │      Handles LRCPC2, FlagM/FlagM2, SB,  │
                              │      ECV, DIT, SSBS, CSSC directly.     │
                              │   2. Returns `SOSETTA_RT_NEEDS_FP` (2)  │
                              │      leaving state untouched for JSCVT, │
                              │      SHA3, SHA512, FRINTTS, FCMA ->     │
                              │      lazy full 800B `sosetta_rt_emulate`│
                              │   3. Alignment traps (`SIGBUS`/LSE2):   │
                              │      `sosetta_rt_emulate_align_int_only`│
                              │      with address-striped CAS locks.    │
                              └─────────────────────────────────────────┘
```

## C / Rust ABI Contracts (`sosetta_rt_ffi.h`, `sosetta_rt_emulate.h`, `sosetta_rt_jit.h`)

All FFI types are `#[repr(C)]`, `#![no_std]`, zero-alloc, and pinned by C11
`_Static_assert`s and Rust `header_abi` tests.

| C Struct | Rust Type | Size | Align | Notes |
|---|---|---:|---:|---|
| `struct sosetta_rt_int_state` | `SosettaRtIntState` | **272 B** | 8 | `x[31]`, `sp`, `pc`, `pstate` (@264, preserves bits `[27:0]`), `virt_pstate` (@268). Zero NEON/FP fields. |
| `struct sosetta_rt_state` | `SosettaRtState` | **800 B** | 16 | Full state including `fpcr`, `fpsr`, and 16B-aligned `v[32][16]` (@288). |
| `struct sosetta_rt_ops` | `SosettaRtOps` | **72 B** | 8 | `ctx`, `read_mem`, `write_mem`, `read_cntvct`, `read_cntpct`, `lock`, `unlock`, optional `flush_icache`, optional `is_code_site`. |
| `struct sosetta_jit_helper_entry` | `HelperEntry` | **16 B** | 8 | Open-addressed helper table slot `(word, pad, helper_va)`. |
| `struct sosetta_jit_stats` | `SosettaJitStats` | **104 B** | 8 | 10 original `u64` counters in order + `pages_warmed`, `sites_batch_patched`, `traps_avoided`. |
| `struct sosetta_jit_warmup_stats` | `SosettaJitWarmupStats` | **64 B** | 8 | Per-page warmup counts (including `sites_skipped_unproven`) + exact `island_flush_{start,len}` and `code_flush_{start,len}` ranges. |

### Return Codes

- Emulator (`emulate`, `emulate_int_only`, `emulate_align`, `emulate_align_int_only`):
  - `SOSETTA_RT_UNHANDLED` (`0`): Not a handled instruction under `policy`.
  - `SOSETTA_RT_HANDLED` (`1`): Emulated; `pc` advanced by 4.
  - `SOSETTA_RT_NEEDS_FP` (`2`): Instruction belongs to an enabled FP/SIMD family (`JSCVT`, `SHA3`, `SHA512`, `FRINTTS`, `FCMA`); `sosetta_rt_int_state` is left completely untouched so the caller can lazily load NEON state and call `sosetta_rt_emulate`.
  - `SOSETTA_RT_MEM_FAULT` (`-1`): Guest memory callback returned an error.
- JIT (`handle_sigill`, `handle_sigbus`, `warmup_page`):
  - `SOSETTA_JIT_UNHANDLED` (`0`): No patchable sites / unhandled instruction.
  - `SOSETTA_JIT_PATCHED` (`1`): Site(s) patched in place; resume at `pc` (for `warmup_page`, check `out_stats->fault_site_patched` before resuming vs falling back to Tier 1).
  - `SOSETTA_JIT_EMULATED` (`2`): Handled via Tier 1 fallback; `pc` advanced by 4.
  - `SOSETTA_JIT_MEM_FAULT` (`-1`): Invalid alignment/page size/bounds or memory callback fault.

### Cache Maintenance & Safety Invariants

1. **Proven-instruction-only warmup (zero literal/jump-table corruption)**: `warmup_page` never performs an unchecked linear sweep over data-in-code. When `ops->is_code_site` is supplied (e.g. from Mach-O `Proof` / `LC_DATA_IN_CODE`), only addresses returning non-zero are eligible; when `ops->is_code_site == NULL`, `warmup_page` requires a trapping `fault_va` inside the window and runs bounded intra-page forward CFG reachability (`sosetta_core::decode::decode_flow`) plus `LDR (literal)`/`PRFM (literal)` target exclusion (stopping at `RET`/`BR`/`B`/`BL`/`BLR`/`SVC`/`BRK`/`HLT`/`UDF`) before patching any neighboring word.
2. **Bounded kernel stack**: `warmup_page` streams pages in 64-word (256-byte) chunks via `ops->read_mem` with a `< 2 KiB` stack frame, safe inside XNU 16 KiB EL1 kernel stacks (`require-mem-ops` forbids raw pointer dereferences).
3. **Strict publish ordering**: All newly emitted helpers, trampolines, and islands are written and flushed (`DC CVAU; DSB ISH; IC IVAU; DSB ISH; ISB` via `ops->flush_icache` or inline AArch64 maintenance) strictly **before** any site instruction word is modified. `fault_va` is planned with priority (so tight pools still cover the trapping instruction) and written strictly **last**, followed by a single batched code-page cache flush.
4. **LL/SC exclusive guard**: Any site bracketed within ±64 bytes by exclusive instructions (`LDXR`/`LDAXR`/`LDXP`/`STXR`/`STLXR`/`STXP`/`CLREX`) is never patched and remains untouched for Tier-1 emulation.
5. **Graceful pool exhaustion**: When the island pool cannot satisfy the next site, `warmup_page` commits all previously staged sites cleanly, leaves remaining sites intact for Tier-1 fallback, and never corrupts partial state.
6. **Zero-FP EL1 guarantee**: `sosetta build-macho-rt` compiles `sosetta-core` and `sosetta-rt` with `-C target-feature=-fp-armv8` and audits every executable instruction word in the resulting Mach-O objects for zero FP/SIMD instructions before packing `libsosetta_rt.a`.

## Deterministic AOT Cache Key Format

`sosetta_core::aot_cache::compute_aot_cache_key_bytes` computes:

```text
SHA-256(
  "sosetta-aot-cache-key-v1\0"
  || be64(len(target_id))          || target_id
  || be64(len(translator_abi_rev)) || translator_abi_rev
  || be64(len(lowering_policy))    || lowering_policy
  || be64(len(binary_id_lower))    || binary_id_lower
)
```

where `binary_id_lower` is the lowercase 40-hex-char SHA-256 `CodeDirectory`
`cdhash` (for signed Mach-O inputs) or 64-hex-char `code_sha256` (for unsigned
Mach-O inputs). The resulting 64-char hex digest `H` maps deterministically to
relative path `<H[0..2]>/<H[2..4]>/<H>.aot` under `/var/db/sosetta/`.

## Prepared SOSP v1 cache

Use an owned ad-hoc signed arm64e Mach-O, a private cache root and a key file
containing the exact HMAC key bytes. The key file can also be selected through
`SOSETTA_PAGE_PATCH_KEY_FILE`. Add `--universal-slice` for a universal file with
one page-aligned arm64e slice. Set `XNU_PAGE_SIZE` to the target kernel's native
page size in bytes, either `4096` or `16384`. This example runs in Bash on
macOS and Linux. Linux requires procfs. On macOS, choose a private, user-owned local
directory that supports file locking, hard links and synchronization.

```sh
args=(--target sm8250-kryo585 --plain-pointer-abi --input "$INPUT"
      --page-patch-target-cpu 0x585 --page-patch-abi-rev 1
      --xnu-page-size "$XNU_PAGE_SIZE"
      --db-root "$CACHE_ROOT" --page-patch-key-file "$KEY_FILE")
sosetta prepare-page-patch "${args[@]}"
sosetta prepare-page-patch "${args[@]}" --lookup-only
sosetta aot-cache-key --target sm8250-kryo585 --input "$INPUT" --raw-path
```

`aot-cache-key --raw-path` prints a relative path. It derives the identity
from the CodeDirectory for a signed input. Use `--universal-slice` on both
commands for a universal input. Use `prepare-page-patch --lookup-only` to
verify the signed source pages and the authenticated entry at that path.

For several owned inputs with the same options, replace `--input` with one
`--batch-input` per path. This example requires existing entries. Omit
`--lookup-only` to prepare missing entries as well.

```sh
sosetta prepare-page-patch --target sm8250-kryo585 --plain-pointer-abi \
  --db-root "$CACHE_ROOT" --page-patch-key-file "$KEY_FILE" \
  --xnu-page-size "$XNU_PAGE_SIZE" --lookup-only \
  --batch-input "$FIRST" --batch-input "$SECOND"
```

One process loads the target and reuses its decision tables. It reads and
checks each source, key and bundle independently, including repeated paths.
Each successful input produces the usual JSON object on its own line in
argument order. The first error stops the batch with status 2 and identifies
the one-based item number and path on stderr. Earlier entries stay committed.
A retry verifies them again. Only one image is processed at a time.

On a cold miss the first command plans with the current translator, rejects
retained unsupported instructions, and publishes a mode `0600` bundle. Only
the bundle is published. The original file, Mach-O header and signature stay
intact. A shard lock serializes concurrent misses. A second lookup under the
lock lets other callers reuse the winner. Publication uses a synchronized
staged file and a no-replace hard link. The Linux publisher retains an empty
private staging directory on publication. macOS keeps one private
`.sosetta.lock` per populated shard for producers. It stages and links the
bundle relative to the open shard directory and removes the temporary name.
Paired image and report output from `translate` requires Linux with procfs.

| Result | `cache_hit` | `translated` | Work performed |
|---|---|---|---|
| First preparation | `false` | `true` | Validate source, translate, verify bundle, publish |
| Existing valid entry | `true` | `false` | Validate source and bundle, return the existing path |
| `--lookup-only` with missing entry | — | — | Exit 2 before creating directories or translating |
| Invalid source or existing entry | — | — | Exit 2 and preserve the entry |

Every invocation checks Mach-O admission, the original SHA-256 CodeDirectory
and every signed page hash. It checks SOSP structure, HMAC, original CDHash,
slice offset, CPU, ABI, page size, code limit and original instruction words.
A hit skips the translator, code proof, island planning and JIT warmup. The
JSON result includes `db_path`, `relative_path`, `original_cdhash`, `slice_offset`,
`target_cpu_id`, `translator_abi_rev`, `page_size`, `code_limit`, `edit_count`
and `bundle_len`. The path and JSON are lookup information only.

The file contains the existing 100-byte little-endian SOSP v1 header followed
by `edit_count` sorted 16-byte records. The HMAC covers header bytes `[0,68)`
and every record. TB371FC preparation defaults to `--page-patch-target-cpu
0x585 --page-patch-abi-rev 1`. The path uses `sm8250-kryo585`, `v1`,
`plain-pointer-abi` and the **original** CDHash, matching UniXNU's
`aot_cache_path`. Numeric ABI revision `N` maps to the key tag `vN`.
The existing standalone `translate --page-patch-bundle` defaults to the
Mach-O CPU type `0x0100000c`. Pass `--page-patch-target-cpu 0x585` and
`--page-patch-abi-rev 1 --retained reject` there to compare equivalent plans.
Use separate private roots for distinct CPU IDs or slice offsets sharing a
CDHash, and dedicate the key to the approved translation policy. SOSP v1
binds the numeric CPU and slice in its authenticated header, while the lookup
path omits both.

### Measure preparation and reuse in user space

Build the CLI and [benchmark](../crates/sosetta-cli/examples/aot-cache-bench.rs)
from the same checkout. Each child process runs the public CLI. The benchmark
uses a new private temporary directory, a fixed test key and a synthetic
arm64e fixture with a 64 KiB signed region and 32 KiB of instructions.
The fixture serves as input data only. The benchmark removes its temporary
directory on exit.

```sh
cargo build --locked --release -p sosetta-cli --bin sosetta --example aot-cache-bench
target/release/examples/aot-cache-bench target/release/sosetta 101
```

For the TB371FC ARM64 build, use the [generic Darwin toolchain and rebuilt
standard library](GLASS_FILTER_OFFLOAD.md#standalone-arm64-macos-benchmark-for-tb371fc)
with `-p sosetta-cli --bin sosetta --example aot-cache-bench`. Place both
executables together. Verify and run under the logged-in user on macOS.

```sh
if /usr/bin/codesign --verify --strict --verbose=2 ./sosetta &&
   /usr/bin/codesign --verify --strict --verbose=2 ./aot-cache-bench; then
    ./aot-cache-bench ./sosetta 101
fi
```

Each round starts with an absent SOSP database. The first invocation builds
it. Two more processes alternate the order of a normal hit and `--lookup-only`.
Every round checks the path, original CDHash, page size, hit and translation
flags, five edits and the identical 180-byte bundle. Hits must preserve the
inode and modification time. The reported interval includes process startup,
CLI validation, I/O and process exit. Parent-side checks and cleanup are
outside the timer. Five warm-up rounds precede the nearest-rank percentiles.

Crater CPU `sg-jincy26-261230-a250e-default0-0`, x86-64 Linux, logical CPU 2,
Rust nightly `a69a63265`, release build `0c38411`, 2027-01-02 UTC. Each cell gives
p50 / p99 in milliseconds over 101 samples. Both cases reported `exact=true`.

| Signing page | Cold preparation | Normal hit | Lookup only |
|---|---:|---:|---:|
| 4 KiB | 61.8111 / 74.1839 | 5.0323 / 7.7539 | 5.0185 / 7.8093 |
| 16 KiB | 61.8570 / 62.1002 | 5.0161 / 5.2518 | 5.0036 / 5.2807 |

Cold refers to a missing SOSP entry. OS filesystem caches can stay warm.
The two page sizes exercise fixture geometry on the same host. The tablet
measurements below also cover CLI latency. Application launch needs its own test.
`rt-bench` times synthetic runtime operations, including helper prewarming.
The [offline optimizer measurements](AOT_SUPEROPT.md) time code execution
in selected loops.

### Reuse eight verified cache entries

Run `./aot-cache-bench ./sosetta --batch 101` with the batch-capable pair.
The benchmark first prepares eight distinct CDHashes using individual CLI
calls. It then alternates eight sequential processes and one batch process
on the same entries. For each route the timer sums child invocation times,
including startup and exit. Each sample covers all eight inputs. Parent-side
checks compare the ordered JSON byte for byte with the expected hits and
verify the source bytes, bundle bytes, inodes and modification times.

The same Crater CPU and toolchain on 2027-01-02 UTC produced these p50 / p99
times in milliseconds for **eight inputs together** after five warm-up
rounds and 101 timed rounds per mode. All runs reported `exact=true`.

| Signing page | Operation | Eight processes | One batch |
|---|---|---:|---:|
| 4 KiB | Normal hit | 40.0124 / 41.7978 | 11.7754 / 12.6865 |
| 4 KiB | Lookup only | 39.9785 / 40.1632 | 11.7771 / 11.9288 |
| 16 KiB | Normal hit | 39.8876 / 40.7304 | 11.6547 / 12.9056 |
| 16 KiB | Lookup only | 39.8723 / 40.0207 | 11.6599 / 11.7529 |

For comparison, individual normal hits in the same build took 5.0042 /
5.2733 ms at 4 KiB and 4.9918 / 5.2947 ms at 16 KiB. Batch preparation
and the previous single-input CLI (`0c38411`) produced identical SOSP
bytes for both fixture sets. Each could verify the other's entries.

### TB371FC running macOS 27.3

On 2027-01-03 (UTC+8), the Snapdragon 870 ran the arm64 release pair
from `58078fb` under the logged-in user on UniXNU `owner-smc-03`.
Both executables passed SHA-256 comparison and `codesign --verify --strict`
after transfer over USB Ethernet. The `--batch 101` run used five warm-up
rounds followed by 101 timed rounds per case. All cases returned `exact=true`
and the benchmark exited with status 0. Times are p50 / p99 in milliseconds.

| Fixture signing page | Cold preparation | Normal hit | Lookup only |
|---|---:|---:|---:|
| 4 KiB | 45.1530 / 106.1293 | 11.5452 / 26.9953 | 11.6317 / 33.4917 |
| 16 KiB | 45.6916 / 92.7234 | 11.6873 / 30.5807 | 11.7204 / 30.3619 |

| Fixture signing page | Eight inputs together | Eight processes | One batch |
|---|---|---:|---:|
| 4 KiB | Normal hit | 89.4070 / 187.3891 | 15.5273 / 37.4185 |
| 4 KiB | Lookup only | 88.6726 / 165.6839 | 15.5038 / 20.5256 |
| 16 KiB | Normal hit | 88.4255 / 144.3672 | 15.6618 / 40.1463 |
| 16 KiB | Lookup only | 88.2014 / 136.3614 | 15.6092 / 23.6276 |

Batching the eight synthetic inputs reduced median elapsed time by a
factor of 5.65–5.76. The timed work ends at user-space CLI exit. Measuring
kernel lookup, first application frame and steady-state execution requires
instrumentation of each of those paths.

### UniXNU page geometry

`prepare-page-patch` derives the bundle page size from the original signing
slots. It excludes edits in the Mach-O header, load commands and any partial
final page. A partial tail outside the edited pages still contributes to the
exact signed `codeLimit`. The optional `--xnu-page-size` check also requires
the TB371FC CPU and ABI, matching signing and VM page sizes, and complete
edited pages within a zero-based CodeDirectory executable segment. A mismatch
fails on both preparation and lookup. Omitting the option leaves the target
VM size and executable segment eligibility for the provider to check.

On the TB371FC with macOS 27.3, `sysctl -n hw.pagesize` returned `4096`.
Use `--xnu-page-size 4096` when checking an input for this kernel. The
16 KiB row of the benchmark above exercises the user-space fixture path.
On 2027-01-03 (UTC+8) a separate launch experiment with the project's
own Pen Pad app on `owner-smc-07` tested two locally signed copies of
the same build. Both passed `codesign --verify --strict`. With default
16384-byte signing pages the launch exited 137 and the loader reported
`load code signature error 4`. With 4096-byte signing pages the app
opened. On `owner-smc-08` the diagnostic version ran with 14 code pages
and three special slots. Check the bundle seal, kernel loading and AOT
eligibility independently. This application was native arm64.

At UniXNU `da80246`, XNU validates every signing slot covering a VM page.
The hook passes the native `PAGE_SIZE` to the cache reader, which compares
it with the bundle. The provider must independently ensure that the signing
granularity matches the target VM page size. Slice offsets count bytes from
the start of the file. Page indices and edit offsets use the selected slice
and its pages as their respective origins.

### Consuming a hit

The trusted provider supplies the original validated identity, key and immutable
bundle to the verifier. Rust callers can retain `page_patch::VerifiedBundle`
while the bytes and binding remain valid. `check_original` takes the signed
slice prefix ending at `code_limit` and the CodeDirectory page size.
`apply_page` binary-searches the records, checks all old words on the page,
then writes to a private copy. Page indexes are relative to the slice.
The existing C ABI authenticates each standalone verify/apply call.

UniXNU registration needs a contiguous span of complete reference pages and
independently approved, sorted, non-overlapping instruction and island ranges.
Use trusted translation and verification results. Preserve every non-edit byte
of the validated source, including the original CPU subtype. Sort descriptors
by the 20 original CDHash bytes and then numeric slice offset, with unique
identities. Keep the descriptors, ranges, bundles and reference pages immutable
and wired for the boot lifetime. These are provider inputs outside SOSP v1.

Registration authenticates the bundles once. On the vnode validation path,
the hook counts successful comparisons of both words at each edit and every
intervening byte, including the page prefix and suffix. The hook is read-only.
Filesystem ingestion and execution authorization are separate responsibilities.
CLI reuse tests exercise preparation and replay on host buffers.

```sh
cargo test --locked -p sosetta-cli --test aot_cache_key prepared::
cargo test --locked -p sosetta-cli --bin sosetta page_patch_cache
cargo test --locked -p sosetta-core --lib page_patch
```

## Shared helper lookup after v0.6.0

The Rust and inline C implementations use the high eight bits of the
wrapping 32-bit product of the instruction and 2654435761. This includes
operand fields above bit 7. For the 27 prewarm keys, successful lookups
now take 28 slot reads in total instead of 110. The longest probe visits
two entries instead of twelve. These are slot counts, not cycle estimates.

An existing helper can still be reached when all 256 entries are occupied.
On a full miss, prewarming stops and a new site uses a direct island subject
to the usual space and range checks. Published helpers stay in place.
The pool layout is unchanged. Reinitialize pools when upgrading and build
the C header and Rust runtime from one revision so they agree on slot order.
