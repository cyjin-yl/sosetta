<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
<!-- SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors -->

# Standalone glass filters and offload measurements

Choose the entry point by the output the application needs. These take
caller-owned resources and require an explicit call.

| Workload | Entry point | Output |
|---|---|---|
| Linux backdrop probe | [`blur::glass_rgba8`](../crates/sosetta-accel/src/blur/glass.rs) | Premultiplied RGBA8, three taps, two byte roundings, translucent tint |
| Retained backdrop with known input damage | [`blur::glass_rgba8_damage`](#retained-rgba8-frames) | Same RGBA8 result, updating only the affected output rectangles |
| Sosetta offscreen renderer | [`createGlassRenderer`](../crates/sosetta-accel/examples/webgpu-glass.mjs) | Opaque `rgba8unorm`, box or discrete Gaussian, one rounding, tinted center rectangle |

## Linux backdrop on CPU and AArch64 NEON

The integer contract comes from `tb371fc-mainline` at `c82233bb7cef`,
`npu/compiler/examples/glass_gles.py` and `glass_blur.rs`. UniXNU at
`1a046f497a42` describes the strip and ownership transfers in
`docs/ROUTE_A_NPU_AND_APP_STORE.md`. Its
`drivers/AdrenoMetal/bridge/quartzcore_blur_host.mm` exercises a separate
seven-tap RGBA16Float workload with a tolerance. This implementation targets
the Linux probe's exact RGBA8 output.

For each channel, including alpha, clamp to the outer image edges and
compute `(a + 2*b + c + 2) >> 2` horizontally, then vertically on the
rounded bytes. Apply `(191*v + 127) / 255` with integer division and add
`[12, 28, 40, 64]`. Treat adjoining tiles as neighbors within the image.
Submit a whole image in one call to preserve neighbors across strip boundaries.
The caller supplies premultiplied input in the intended color space.

~~~rust
use sosetta_accel::blur::{glass_rgba8, BlurLayout};

let layout = BlurLayout { width, height, input_stride, output_stride };
let mut rows = vec![[0u8; 4]; 3 * width]; // allocate once, strides in pixels
glass_rgba8(layout, &input, &mut output, &mut rows)?;
~~~

The `no_std` kernel consumes row-major pixels directly. It rotates three
horizontal rows by reference and writes the vertical result with tint
straight to the destination. This avoids packing a 66×66×32 tensor for
each 512×64 strip, a full blurred image and a separate tint pass.
The portable loop processes four channels in a word. AArch64 builds with
`target_feature="neon"` process four pixels per vector using a halving add
of the outside taps and a rounded halving add with the center. Subtracting
the rounded quarter from each byte exactly implements the 191/255 scale.

### Retained RGBA8 frames

Filter the first frame with `glass_rgba8`. Keep its output and pass the
complete current input plus every changed rectangle to `glass_rgba8_damage`.
For a moving object include both its previous and current bounds. After a
layout change, lost destination or unknown damage, start with a full frame.
The caller supplies damage in image pixels and retains the destination.
The filter allocates nothing and performs no frame comparison.

~~~rust
use sosetta_accel::blur::{glass_rgba8_damage, GlassRect};

// Continue from the full frame above. This edit changes one input pixel.
input[y * input_stride + x] = [16, 32, 48, 64];
let changed = GlassRect { x, y, width: 1, height: 1 };
glass_rgba8_damage(layout, &[changed], &input, &mut output, &mut rows)?;
~~~

`changed.affected_output(layout)?` gives the output rectangle expanded
by one pixel on each side and clipped to the image. The three-tap kernel
reads one further pixel around that rectangle. An interior single-pixel
edit therefore writes 3×3 pixels using a 5×5 input neighborhood. Only
image edges replicate. Three scratch rows of the widest expanded output
suffice. Overlaps can repeat work, so a full pass can be cheaper for
large, overlapping updates. Pixels outside the union and row padding
stay intact.

Each supplied rectangle must fit the image. A zero width or height gives
`None` from `affected_output`. An empty list or all-empty damage needs
no buffers. The filter checks all bounds, strides, buffer lengths and
arithmetic before writing to either scratch or output.

#### Paired damage benchmark on VM100

`--damage WxH` selects a moving input edit, defaulting to a 2944×1840
image and 101 timed pairs. The preset runs all three standard image sizes.
The example initializes the retained frame once, then inverts premultiplied
RGB within alpha in one patch per pair. Its origin advances by 37 and 17
pixels modulo the valid horizontal and vertical positions. Earlier edits
persist. The order alternates between a full rolling pass and an update of
the retained output. After each pair, including five warm-ups, the example
checks every output byte. The timed calls include validation, filtering and
tint. Allocation, initialization, input edits, comparisons and checksums
are outside the timings. Retained MPixels/s counts rewritten output pixels
including the output halo.

~~~sh
cargo test --locked --offline -p sosetta-accel --features std --test glass
cargo build --locked --offline --release -p sosetta-accel --example glass
taskset -c 2 target/release/examples/glass --damage 128x64 --tb371fc
taskset -c 2 target/release/examples/glass --damage 512x256 2944 1840 201
taskset -c 2 target/release/examples/glass --damage 1472x920 2944 1840 201
taskset -c 2 target/release/examples/glass --damage 2944x1840 2944 1840 201
~~~

VM100, x86-64 Linux, AMD EPYC 7302P virtual CPU 2, Rust 1.100.0 release
profile, 2027-01-03 UTC+8. Each row is one paired run, with p50 / p99 in
milliseconds and a common FNV-1a checksum for the two final images.

| Image | Input edit | Pairs | Full ms | Retained ms | Median speedup | FNV-1a 64 |
|---|---|---:|---:|---:|---:|---|
| 512×64 | 128×64 | 501 | 0.0374 / 0.0609 | 0.0099 / 0.0167 | 3.78× | `89d8009b933a654f` |
| 1920×1080 | 128×64 | 101 | 2.9433 / 3.9987 | 0.0286 / 0.0612 | 102.91× | `8e97ce2391df57ab` |
| 2944×1840 | 128×64 | 101 | 8.5818 / 11.3244 | 0.0396 / 0.0754 | 216.71× | `41bd214177ba7244` |
| 2944×1840 | 512×256 | 201 | 6.8116 / 8.6211 | 0.2313 / 0.4336 | 29.45× | `ea9de5207e66d29e` |
| 2944×1840 | 1472×920 | 201 | 9.1107 / 11.9896 | 2.5632 / 4.0637 | 3.55× | `953810e70277a552` |
| 2944×1840 | 2944×1840 | 201 | 8.6952 / 11.9363 | 8.6747 / 11.6454 | 1.00× | `d97113828a6c39a4` |

The 512×256 edit rewrote 132,612 of 5,416,960 pixels per timed update.
Full-frame medians varied across runs on the shared VM. Compare within
each row. These timings cover the standalone single-thread CPU filter.
Device rendering, compositor damage tracking and presentation require
separate measurements.

### Reproduce the byte checks and paired timings

Run from the Sosetta root on a CPU build machine. The optional differential
test takes the path to the Linux compiler's separately built `glass_blur`
executable. It invokes `--strip reference`, supplies eight tiles with real
seam neighbors, and applies the integer tint directly to the tiled reply.

~~~sh
cargo test --locked -p sosetta-accel --test glass --test box_blur
GLASS_BLUR_REFERENCE=/path/to/glass_blur cargo test --locked -p sosetta-accel --test glass -- --include-ignored
cargo build --locked --release -p sosetta-accel --example glass
taskset -c 2 target/release/examples/glass 512 64 501
taskset -c 2 target/release/examples/glass 1920 1080 101
taskset -c 2 target/release/examples/glass 2944 1840 101
~~~

On 2027-01-02 UTC, all 131,072 output bytes matched the Linux strip on
x86-64 and on AArch64 NEON under QEMU user mode. Independent neighborhood
tests cover padded strides, changing inputs, vector tails, image edges,
tile seams and all 256 tint input values. The host and tablet timings
below use native builds.

The [benchmark](../crates/sosetta-accel/examples/glass.rs) compares a
dense staged CPU implementation with two full RGBA8 intermediates against
the rolling kernel. Both operate on the same premultiplied pixels. The
timings include filtering and tint, with allocation, equality checks, tensor
packing and device transfers excluded. Each pair checks the entire output.
Five warm-up pairs precede alternating timed pairs. Percentiles use nearest
rank. Throughput divides total output pixels by summed elapsed time.

Crater CPU `sg-jincy26-261230-a250e-default0-0`, guest-reported Xeon
E5-2650, one logical CPU, Rust 1.98.1 release profile, 2027-01-02 UTC.
Each cell lists staged → rolling for the final run.

| RGBA8 size | Pairs | MPixels/s | p50 ms | p99 ms | Scratch bytes |
|---|---:|---:|---:|---:|---:|
| 512×64 | 501 | 90.66 → 395.26 | 0.3271 → 0.0763 | 0.5208 → 0.1173 | 262,144 → 6,144 |
| 1920×1080 | 101 | 86.98 → 412.73 | 21.9898 → 4.7517 | 29.9432 → 6.6575 | 16,588,800 → 23,040 |
| 2944×1840 | 101 | 88.57 → 420.55 | 59.1532 → 12.3623 | 68.3738 → 16.5612 | 43,335,680 → 35,328 |

Tail latency varied on this shared CPU. An earlier 2944×1840 run of the
same kernel measured 436.37 MPixels/s and 12.7780 ms p99. Both runs
exceeded the 6.944 ms whole-frame budget at that size.

### TB371FC reusable NEON workers on macOS v83, 2027-01-02

The signed `sosetta-glass-mt` executable came from `6a7e97c5c7de26a3f6e50e75cdd0e8e30ee1622c`.
For this build, add `--features std` to the ARM64 build below and install
the example as `sosetta-glass-mt`. The caller counts as one worker.
[`GlassPool`](../crates/sosetta-accel/src/blur/glass_pool.rs) reuses threads
and three scratch rows per worker. Each stripe reads one neighboring row
above and below where available. Small inputs such as 512×64 run on the
caller alone.

The owner ran the benchmark on the physical tablet with the screen locked.
`PerfPowerServices` reported 97–100% CPU during the full-size runs and
99.3% during the 1472×920 run. Each worker count had five warm-ups.
The benchmark rotated the order each round and timed dispatch, filtering,
tint and the wait for all stripes. It compared every output byte against
the staged reference outside the timed interval.

Each cell gives **p50 / p99 in milliseconds**. Sample counts are per worker
count. The first row is the full-size case from the preset.

| RGBA8 size | Run | Samples | 1 worker | 2 workers | 3 workers | 4 workers |
|---|---|---:|---:|---:|---:|---:|
| 2944×1840 | Preset | 101 | 29.7886 / 39.2021 | 15.0004 / 17.1937 | 10.0997 / 12.3928 | 7.6792 / 9.8445 |
| 2944×1840 | Standalone | 201 | 5.7774 / 30.7554 | 3.4646 / 16.9545 | 2.8760 / 19.0205 | 2.8712 / 15.1598 |
| 1472×920 | Standalone | 501 | 1.2213 / 7.3185 | 0.8083 / 3.9799 | 0.6273 / 2.7236 | 1.8765 / 2.2484 |

All three runs reported `exact=true`. Every worker count produced FNV-1a
`d97113828a6c39a4` at 2944×1840 and `b973c1d1b7860850` at 1472×920.
At 1472×920, three workers gave the lowest median and four the lowest p99.
The two full-size runs also differed substantially at the same worker count.
The effects of scheduling across heterogeneous cores and thermal state
still need controlled measurements. The timings cover the standalone CPU
filter only. Compositing and display presentation are outside the interval.

~~~sh
if /usr/bin/codesign --verify --strict --verbose=2 ./sosetta-glass-mt; then
    ./sosetta-glass-mt --workers --tb371fc
    ./sosetta-glass-mt --workers 2944 1840 201
    ./sosetta-glass-mt --workers 1472 920 501
fi
~~~

### Standalone ARM64 macOS benchmark for TB371FC

`./sosetta-glass --tb371fc` runs the three sizes below sequentially.
`./sosetta-glass 512 64 101` runs a shorter single case. Each pair compares
all RGBA bytes. `staged` is the reference and `rolling` uses NEON on ARM64.
Both print p50, p99, throughput and the FNV-1a checksum of the final output.
Checksumming happens after the measurements. The input seed is 8250.

| Size | Timed pairs | Buffer bytes | Expected FNV-1a 64 on both paths |
|---|---:|---:|---|
| 512×64 | 501 | 669,520 | `3fdee866031754bb` |
| 1920×1080 | 101 | 41,496,656 | `d72963ec344a3b2c` |
| 2944×1840 | 101 | 108,376,144 | `d97113828a6c39a4` |

`buffer_bytes` includes five RGBA images, the three rolling rows and two
timing arrays. Custom cases over 4 GiB of buffers fail before allocation.
On 2027-01-02 UTC the complete preset matched on Crater x86-64 Linux and
on the AArch64 Linux build under QEMU, each with a 4,500,000,000-byte
address-space limit.

Use Rust nightly-2026-09-04 with `rust-src` and the bundled `rust-lld`.
Rebuild `std` for generic ARM64 along with the `no_std` filter. Applying
`target-cpu=generic` to the application alone left `ldapur` and `stlurb`
instructions from the prebuilt Apple Silicon runtime in the first build.
The rebuilt executable decoded fully for both Cortex-A55 and Cortex-A77.

From the Sosetta root, set `SDKROOT` to a macOS SDK or a Darwin link root.
The Crater build used Zig 0.14.1's `lib/libc/darwin/libSystem.tbd` under
`usr/lib/` in that root, with `libc.tbd` and `libm.tbd` symlinked to it.
Its SHA-256 is `cdb2217019505764ef1c0ede11f4702e5cbc8900aae7759bd08aed08ba5e6b33`.
Run with the pinned toolchain on `PATH` and a private output directory.

~~~sh
export CARGO_TARGET_DIR=/absolute/path/to/private/build
export MACOSX_DEPLOYMENT_TARGET=11.0
export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=rust-lld
export CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS="-C target-cpu=generic -C linker-flavor=ld64.lld -C link-arg=-adhoc_codesign -C link-arg=-undefined -C link-arg=error -C link-arg=-x"
stdlib="$(rustc --print sysroot)/lib/rustlib/src/rust/library"
cargo --config "$stdlib/.cargo/config.toml" build --locked --offline \
  -Zbuild-std=std,panic_abort --release --target aarch64-apple-darwin \
  -p sosetta-accel --example glass
install -m 700 "$CARGO_TARGET_DIR/aarch64-apple-darwin/release/examples/glass" \
  "$CARGO_TARGET_DIR/sosetta-glass"
sha256sum "$CARGO_TARGET_DIR/sosetta-glass"
~~~

The private build also used `--remap-path-prefix` for its scratch directory.
The Darwin linker emits an ad hoc signature and links to
`/usr/lib/libSystem.B.dylib`. Crater checked the CodeDirectory and every
SHA-256 code page. `rcodesign verify` 0.29.0 expects a CMS signature and
reports its absence for this ad hoc executable. On macOS use the system
verifier and normal launch policy in the directory containing the copy.

~~~sh
if /usr/bin/codesign --verify --strict --verbose=2 ./sosetta-glass; then
    ./sosetta-glass --tb371fc
fi
~~~

### ARM64 retained-frame build, 2027-01-03

Two independent builds of `33f665f023459569f0191876595ccaeb6569201a`
on VM100 produced an identical 358,080-byte macOS ARM64 executable.
The single-thread build used the generic ARM64 standard library recipe
above. The offline verifier checked all 87 SHA-256 code pages, decoded
62,020 instructions for both Cortex-A55 and Cortex-A77 and found the
NEON filter and retained-frame call. The executable SHA-256 was
`43b81eb8a07d0d06468891bdc2fa64fc1a5938c80eaa9bd631fd7414544d3a4e`.

The paired host results above supply the expected final checksums.
Run these four cases on the tablet with a copy named `sosetta-glass-damage`.

~~~sh
set -e
/usr/bin/codesign --verify --strict --verbose=2 ./sosetta-glass-damage
./sosetta-glass-damage --damage 128x64 --tb371fc
./sosetta-glass-damage --damage 512x256 2944 1840 201
./sosetta-glass-damage --damage 1472x920 2944 1840 201
./sosetta-glass-damage --damage 2944x1840 2944 1840 201
~~~

Check `exact=true`, `arch=aarch64`, `neon=true` and both FNV-1a
values before comparing full and retained p50 and p99. On VM100 all
ten filter tests passed with the separately compiled Linux CPU reference.
The ARM64 retained-frame measurements and the compositor integration
remain open.

### TB371FC physical measurements, 2027-01-02

On macOS 27.3 v83, the ARM64 executable built from `796b6ca` passed
`codesign --verify --strict`. It ran under the logged-in user with the
screen locked. The device reported eight CPUs, and `PerfPowerServices`
was using about one core. No CPU affinity was requested. The preset
reported `arch=aarch64 neon=true`, exited 0 and matched every pixel for
each pair and all three expected checksums above.

| Preset size | Pairs | Staged → rolling p50 ms | Staged → rolling p99 ms | Staged → rolling MPixels/s |
|---|---:|---:|---:|---:|
| 512×64 | 501 | 0.2030 → 0.0215 | 0.2085 → 0.0230 | 161.21 → 1515.14 |
| 1920×1080 | 101 | 12.8795 → 1.9652 | 39.6595 → 11.1629 | 147.68 → 842.22 |
| 2944×1840 | 101 | 33.6096 → 5.9980 | 81.2129 → 29.9208 | 154.76 → 834.22 |

Three additional 2944×1840 runs of 101 pairs each measured rolling
p50 of 5.9200, 5.8639 and 5.5369 ms and p99 of 35.0139, 10.8918 and
13.6803 ms. Their staged p50 values were 33.6205, 33.6116 and 28.6960 ms.
All four full-size runs exceeded the 6.94 ms frame budget at p99.
A 1472×920 run of 201 pairs measured 7.1578 → 0.9746 ms p50 and
7.1728 → 1.0840 ms p99 with matching `b973c1d1b7860850` checksums.
This smaller input has one quarter of the pixels and the same tap spacing
in input pixels. Its timing excludes resampling.

The measurement covers the standalone CPU blur and tint. Measuring
Liquid Glass requires the application's actual effect, compositing,
presentation and visible frame intervals. Adreno and NPU performance
remain separate measurements.

## Rolling box filter

`sosetta_accel::blur::box_blur_rgba8` is an allocation-free **box filter on
caller-provided pixels** with replicated edges, independent channels and one
final integer rounding. It is deliberately not a reverse-engineered
compositor, not a Gaussian blur or a complete translucent-glass effect, and
doesn't replace a platform framework. The caller is responsible for color
space and premultiplication. No device driver or system integration is added.

The straightforward separable reference scans both axes, stores a full image
of unrounded 32-bit horizontal sums, and uses O(WHr) operations and 16WH
scratch bytes. The new filter rolls the vertical window over one row of sums,
then rolls the horizontal window through that row. It needs O(WH) work and
16W scratch bytes, even when the radius exceeds either image dimension.
Repeated edge contributions are weighted instead of visited one by one.
For positive radii, one precomputed reciprocal and one integer correction
per channel preserve the exact result (not approximate reciprocal rounding).
Radius zero copies rows without scratch.

## Reproduce

The following commands compare deterministic synthetic input against the
unrounded two-pass reference, use alternating paired timing, assert complete
output equality, and separately measure two host-memory copies. There is no
third-party runtime or asset dependency.

~~~sh
cargo test -p sosetta-accel --lib --test box_blur
cargo build -p sosetta-accel --release --example box_blur
taskset -c 0 target/release/examples/box_blur 1920 1080 4 7
taskset -c 0 target/release/examples/box_blur 1920 1080 12 7
taskset -c 0 target/release/examples/box_blur 2560 1600 24 7
~~~

Cloud x86-64 Xeon Platinum 8573C, Rust 1.101.0, one logical CPU, Jan 1
2027 UTC. These are medians of seven interleaved wall-clock pairs (ratio is
the median of individual paired ratios); allocation and initial correctness
comparison are outside timing. They are **host-only** observations and will
vary with machine load.

| Synthetic shape | Radius | Reference ms | Rolling ms | Paired speedup | Scratch reference / rolling bytes | Host two-copy ms |
|---|---:|---:|---:|---:|---:|---:|
| 1920×1080 | 4 | 61.271 | 16.246 | 3.864× | 33,177,600 / 30,720 | 1.467 |
| 1920×1080 | 12 | 178.061 | 18.274 | 9.701× | 33,177,600 / 30,720 | 1.179 |
| 2560×1600 | 24 | 670.604 | 34.166 | 19.497× | 65,536,000 / 40,960 | 2.898 |

All outputs matched exactly. On AArch64 QEMU user-mode the same correctness
tests, existing numerics and W4 tests passed; no timing claim is made for
that emulator or the physical tablet. The host filter alone takes longer
than the 6.944 ms end-to-end frame budget at 144 Hz. That budget also has to
cover scene composition, color/geometry, other effects and presentation.

## Public accelerator feasibility (not a backend implementation)

For a graphics-driven application, evaluate Vulkan compute first if the
actual target exposes suitable storage image/buffer formats and a supported
compute queue. Two separable passes can keep the intermediate on the GPU;
explicit synchronization between passes and before the final consumer is
required. See the [Vulkan specification](https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html)
for compute, memory and synchronization. Reuse allocated resources, and
compare identical pixels including edges before comparing frame latency.

A convolution graph for a publicly supported Qualcomm runtime is another
candidate, using separable per-channel constant weights (not a neural model
that changes the desired effect). Edge replication, intermediate range,
precision and rounding must be supported without extra conversions that
defeat either correctness or latency. Public [QAIRT overview](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/general_overview.html)
and [benchmark guidance](https://docs.qualcomm.com/nav/home/benchmarking.html?product=924033590759186372)
describe QNN's multiple processor backends, shared buffers and timing that
includes movement costs. Android's [NNAPI guide](https://developer.android.com/ndk/guides/neuralnetworks)
also describes convolution but notes NNAPI deprecation from Android 15.
None of these sources establish that an arbitrary device, OS, firmware,
precision or graph is supported. Query the actual **public** driver/runtime;
do not select a DSP backend merely based on the chip's marketing TOPS.

If a frame is sent to an accelerator and the result copied back, at least
one RGBA8 input and output must cross that interface. For 1920×1080 that is
16.589 MB/frame, or 2.389 GB/s of logical payload at 144 Hz; for 2560×1600,
32.768 MB/frame or 4.719 GB/s. These are arithmetic payload requirements,
not measured accelerator bandwidth. Shared resident surfaces can eliminate
explicit copies; they still incur accesses and synchronization. The separate
host copy probe above is not a DMA or shared-buffer measurement.

Prioritize a resident GPU-only path against the CPU baseline. Consider NPU
only if the public target supports the exact workload and full frame timing
(including queue, mapping, conversions, synchronization and hand-back)
actually improves the result. Compare cold setup, warm p50/p95, and frame
deadline misses with the same images and radius. No NPU or GPU was available
in the cloud environment used here. No 144 Hz, full-system speedup, platform
shader compatibility or rendering integration is claimed.

## Equal-quality GPU reference and tiled candidate

The optional [standalone WebGPU benchmark](../crates/sosetta-accel/examples/webgpu-box-blur.html)
uses public WGSL compute, not a platform-specific graphics interface.
Both kernels implement precisely the same RGBA8 box filter (replicated edges,
integer intermediate, one final rounding). They are separate implementations:
one scans each pixel's row/column directly, the other cooperatively caches
an 8×8 tile and its halo in workgroup memory. The latter is a **candidate**,
not assumed to be faster on any hardware. Its radius is limited to 32 so
the 9,216-byte tile stays inside portable workgroup memory limits. Both keep
the unrounded intermediate on the accelerator during both passes.

Run a local static HTTP server (e.g. from the repository root) and open
`http://127.0.0.1:8000/crates/sosetta-accel/examples/webgpu-box-blur.html`
in a WebGPU-enabled browser using the intended accelerator. No external web
resources are used. For example:

~~~sh
python3 -m http.server 8000 --bind 127.0.0.1
~~~

Enter the same dimensions, radius and odd number of pairs for all devices.
Both implementations warm up, alternate runs, compare every output pixel
against an independent CPU separable reference, and report p50/p95/p99 latency.
Small images additionally compare the rolling and direct CPU references.
Check the reported vendor, architecture, fallback flag, exactness and
timestamp support, and independently identify the actual physical device.
Do not treat an unnamed adapter or a software/fallback adapter as
evidence of GPU hardware acceleration.

Each trial reports:
- upload with queue completion (not an isolated DMA measurement);
- resident command submission and queue wait, including query resolution;
- compute-pass timestamp durations (if the adapter supports timestamp-query);
- readback copy, map and host array copy;
- full staged elapsed time covering upload, dispatch and readback;
- a separate resident device-buffer copy submitted and fenced, with the same
  byte payload. No timestamp support means no compute timestamp result, not zero.
The full staged route intentionally fences each boundary for measurement; it
is neither a native frame compositor nor a model of perfect GPU pipelining.

### What the official graphics reference establishes

Apple's [MPSImageGaussianBlur documentation](https://developer.apple.com/documentation/metalperformanceshaders/mpsimagegaussianblur)
describes an approximate Gaussian with roughly half of copy throughput and
about 10 bits of expected precision or fewer. Its [MPSImageBox documentation](https://developer.apple.com/documentation/metalperformanceshaders/mpsimagebox)
describes an equal-weight separable filter. No fixed device, resolution,
kernel size, version, or absolute throughput for either is specified there.
The approximate Gaussian is not equivalent to our exact box, and the
official relative throughput cannot be turned into an absolute target latency
using the x86 host-copy result.

For the Xiaoxin Pad Pro 12.7-inch Snapdragon 870 configuration,
[Lenovo's own listing](https://item.lenovo.com.cn/product/1031717.html)
identifies the 870, shipping Android 13 and a 144 Hz display; its
[product knowledge page](https://www.lenovo.com.cn/wiki/product-doc-27612.html)
specifies 2944×1840. Qualcomm's [Snapdragon 870 product brief](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/prod_brief_qcom_sd870_5g.pdf)
identifies SM8250-AC, Adreno 650, Hexagon 698 and public Vulkan/OpenCL
capabilities. The earlier Snapdragon 865 is not a substitute for this
target. Verify the actual tablet/model, current OS and public driver/runtime
backend before using any hardware result. Shipping Android or a proxy OS
operator result does not establish availability on an experimental tablet OS.
Display scanout capability does not measure glass composition. Both official
relative copy and actual GPU measurements need separate scopes.

To make the conditional budget explicit, let P be the input-plus-output
payload bytes and B be the *target GPU's measured resident-copy throughput*
in the matching P/time convention. The approximate-Gaussian reference would
then predict a filter time around 2P/B (conditional, not a fixed benchmark).
If that filter alone had all 6.944 ms of the frame budget, this implies
minimum copy throughput of 4.778 GB/s for 1080p and 9.437 GB/s for 2560×1600
based on the above payloads; for the listed 2944×1840 native resolution,
P=43,335,680 bytes, 6.240 GB/s logical payload at 144 Hz or a conditional
12.481 GB/s minimum copy throughput at half-copy filter rate. This is a
conditional arithmetic example, not measured tablet memory bandwidth;
the real compositor has less than the whole frame budget.
For an exact box filter, use the measured exact GPU result instead. Do not
divide the exact CPU box timings by a predicted approximate-Gaussian time.

### NPU admission and break-even

A public SDK implementation would need to accept an NHWC tensor
`[1,H,W,4]` with four independent channels. A box can be represented as
constant-weight depthwise convolution, with explicit replicated-edge padding
and no loss of intermediate integer precision. A separable graph must retain
the first pass's unnormalized sums (up to 255(2r+1)); a single 2D convolution
must retain the full sum (up to 255(2r+1)^2). Do not quantize or round between
passes. Quantized SDK operations that only expose narrower requantized
intermediate outputs, incompatible padding, or different ties/rounding require
a different graph or must fail admission. They are not the exact box
comparison. A Gaussian candidate would have to match its own weights,
edge mode, precision, and output quality across GPU and NPU.

Let G be the equal-quality measured resident GPU duration, F the total
remaining rendering budget, and M the measured mapping, format conversion,
cross-accelerator hand-back and synchronization cost. For a serial NPU
replacement, its compute latency must be smaller than min(G,F)-M.
If that expression is nonpositive, offload cannot speed up that serial path.
If independent GPU work overlaps NPU work, instead measure the actual
dependency critical path and frame deadline misses. Shared-memory support
does not establish zero transfer/sync cost, and TOPS does not establish
latency for this workload. A real NPU comparison remains pending an
authorized, publicly supported target runtime and a genuinely equivalent graph.

For a direct box-filter graph, the public Android
[NNAPI AVERAGE_POOL_2D operation](https://developer.android.com/ndk/reference/group/neural-networks)
is another useful conceptual match: explicitly replicate the halo to a tensor
`[1,H+2r,W+2r,4]`, use stride one, a (2r+1)×(2r+1) pooling window and
valid padding, and compare its single quantization/rounding with the exact
RGBA8 result. That is preferable to two requantized averages if the backend
supports the required window and exact semantics. This describes an operation
contract only; NNAPI is deprecated and does not promise a hardware path on
the intended OS. Any pre-padding/layout conversion and its enlarged payload
count against the break-even budget.

### Cloud functional verification result

On 2027-01-01 UTC, Chromium headless shell 145.0.7632.6 reported WebGPU vendor
Google, architecture SwiftShader, fallback=true and timestamp-query support.
Both GPU-language implementations actually executed; all pixels matched the
independent references for six synthetic shapes:

| Dimensions | Radius | Result |
|---|---:|---|
| 1×1 | 0 | exact |
| 1×7 | 32 | exact |
| 9×1 | 2 | exact |
| 11×13 | 32 | exact |
| 129×71 | 12 | exact |
| 320×180 | 12 | exact |

For the last shape (3 alternating timed pairs), the timing channels were
populated; a **software** example p50 (ms) follows to show measurement scope,
not GPU/NPU performance or frame capacity:

| Scope | Direct | Tiled |
|---|---:|---:|
| Upload + completion | 9.30 | 17.50 |
| Resident submit + wait | 116.80 | 1723.80 |
| Compute timestamps | 102.29 | 1339.64 |
| Readback + map | 13.30 | 9.70 |
| Full staged | 139.40 | 1782.90 |

The separate resident-copy submit-and-fence p50 was 8.10 ms. The tiled
candidate was slower on this shared CPU software stack. It must remain an
optional candidate, not a default optimization justified by these numbers.
No equivalent hardware measurements, matching MPS Gaussian latency or
144 Hz conclusion were established.

## Matched discrete Gaussian workload

Set a positive sigma in the same WebGPU benchmark to run a different,
fixed-weight Gaussian approximation on both implementations. Sigma zero
keeps the box. The Gaussian computes symmetric nonnegative discrete weights
with a largest-remainder quantization to an exact total of 256 per axis.
The coefficients, sigma, radius, effective nonzero radius, and L1 error
against the normalized finite Gaussian are reported, so the same workload
can be reproduced by a public ML runtime. The GPU and graph paths remove
leading/trailing *exact zeros*, checking against the original full
coefficient vector. The two GPU-language paths use these exact integer
weights and a power-of-two shift for their final ties-up division by 256²;
there is no intermediate rounding. This is **not Apple's MPS approximate Gaussian
algorithm**, and its source/edge/quality profile must not be silently
substituted for a different filter in a performance comparison.

For sigma=3 and radius=12 the one-axis coefficient vector is:

~~~text
0 0 0 0 1 2 5 9 14 21 27 32 34 32 27 21 14 9 5 2 1 0 0 0 0
~~~

Its coefficient L1 error versus the normalized finite floating-point
reference is about 0.020102 (one axis, not measured MPS image similarity).
The exact-zero halo reduces effective radius 12 to 8, i.e. 25 to 17 taps
per direction (32% fewer taps, **not** a hardware latency result).
The power-of-two normalization is useful for a matched operator graph:
float32 normalized coefficients are exact binary fractions. The first
pass's numerator is at most 255×256, and all nonnegative second-pass sums
are at most 255×256², below 2²⁴, so unrelaxed binary32 operations and the
final half-unit addition are exact for this workload.

The optional **Run WebNN Gaussian** button builds the same graph with public
[WebNN operations](https://webmachinelearning.github.io/webnn/):
packed RGBA8 interpreted as NHWC `[1,H,W,4]`, cast to float32,
replicated-edge pad and two grouped conv2d operations (groups=4, normalized
constant weights in OIHW layout), then add 0.5, floor and cast to uint8.
Both GPU and graph paths have an RGBA8 input and output. The graph requires
actual operator, padding, data-type and arithmetic support; inability to
build/execute is reported, and any pixel mismatch rejects the result.

WebNN's current accelerated context option requests massively parallel
execution; it does not identify an NPU or guarantee how the operations are
scheduled. Even a successful exact graph must not be called an NPU benchmark
without independently verifying the actual backend with public device/runtime
profiling. Its public host-visible dispatch/read APIs do not provide a
separate hardware timestamp or upload-completion fence here. The example
therefore reports write/dispatch submission times (not completed transfers),
read wait including queued computation/transfer, the whole staged wall time,
and repeated resident dispatches with one final read/transfer (amortized wall
envelope, not pure device compute). This gives comparable whole-path data and
exposes where independent device profiling is still needed.

### Precision counterexamples before hardware deployment

~~~sh
node --test crates/sosetta-accel/examples/gaussian-workload.test.mjs
~~~

For deterministic 11×13 input, radius 12, sigma 3, the opposite-axis
binary32 CPU simulation of the graph is exactly equal to the integer
reference. Just converting the intermediate to binary16 (then using binary32
again) differs in 4 of 572 channel values; first difference at pixel 11,
channel 1, 156 instead of 157. Rounding the intermediate to uint8 differs
in 55 of 572 channels, first at pixel 7, channel 1, 144 instead of 145.
Both have max channel error 1. This is a concrete counterexample to
silently narrowing the intermediate in an otherwise equal-quality graph,
not a measurement of any NPU's actual behavior.

The cloud Chromium public WebNN API was unavailable, so no browser ML
runtime or hardware NPU execution has been established. The same graph can
be implemented in a supported public SDK with equivalent coefficients,
padding, arithmetic and output comparison; a backend selecting relaxed FP16
by default is not admitted by this exact contract unless it actually passes
the equality checks. Retain the official MPS copy-throughput condition
and 6.944 ms whole-frame budget as separate constraints.

Final candidate software verification: Chromium 145 / Google SwiftShader
fallback executed the direct and tiled shaders with exact outputs for all
8 cases: box (1×1 r0, 11×13 r32, 129×71 r12) and Gaussian (1×1 r0 σ1,
1×7 r32 σ3, 11×13 r12 σ3, 32×25 r6 σ1.8, 129×71 r12 σ3).
Node coefficient/precision tests passed 4/4, including full-vs-trimmed
reference exactness across shapes. For the last Gaussian case, three
alternating pairs populated all timing channels; for example software p50
ms direct/tiled upload 0.8/0.5, resident 6.1/78.8, pass timestamps 2.366/73.920,
readback 3.2/4.5, full 10.1/84.1; separate copy submit+fence p50 0.5.
These are software-only functional instrumentation observations and remain
unsuitable for estimating a hardware speedup or full glass frame latency.

## Dependent resident chain vs host roundtrip

Set the optional chain length to 2–8 in the WebGPU benchmark (0 keeps the
single-filter comparison). This is a repeated **dependent filter**: stage i+1
consumes stage i's actual RGBA8 result. It is not a set of independent frames.
Both routes use the same direct separable shader and identical rounding after
each filter; the last output must exactly match the same CPU chain.

- The staged route uploads, dispatches and reads back each filtered image,
  with each stage's returned pixels feeding the next upload.
- The resident route uploads once, records all two-pass filters in one
  encoder, and alternates source/result buffers (even and odd lengths
  select different final buffers). Separate compute passes order producers
  and consumers. Only the last result is read back.
- Both routes time uninterrupted upload/submit/wait/readback and full wall
  time; no timestamp resolves are added to the paired wall benchmarks.
  A *separate* optional resident sample uses first-pass start and final-pass
  end timestamps. It is not p50 or isolated per-pass compute.
- For K stages the logical crossing payload is 2K image sizes versus 2
  image sizes. This counts only input/output handed across the host/device
  boundary, not physical DRAM accesses or the device's local scratch traffic.
  For example four stages at 1080p move 66,355,200 vs 16,588,800 logical
  bytes. On a shared-memory implementation the bus traffic can differ.

The public NPU alternative should compare the same dependency chain and
exact results on its actual authorized backend. If an NPU can keep tensors
resident, measure that path. If GPU→NPU→GPU must go through host or format
conversion, count both directions and synchronization, not only reported
accelerator compute. A resident GPU chain already optimizes away many such
roundtrips, so it is the relevant comparison when the rest of the frame
remains on GPU. This experiment does not claim GPU/NPU interop support.

### Software-only parity and instrumentation

On cloud Chromium 145 / Google SwiftShader fallback, 2027-01-01
UTC, all six checks were exact: single-filter box 11×13 r3 and Gaussian
13×11 r12 σ3; dependent chains box 9×7 r2 K2 and 11×13 r3 K3; Gaussian
17×9 r12 σ3 K4 and 129×71 r12 σ3 K3. This exercises even and odd output
buffer parity and same-input dependence.

For the last shape, three alternating software pairs populated the intended
timing fields (p50 ms below; independent column medians need not sum).
No physical GPU, NPU or full compositor was measured.

| Scope | Host staged | Resident ping-pong |
|---|---:|---:|
| Logical crossing payload bytes | 219,816 | 73,272 |
| Upload + completion | 4.7 | 2.9 |
| Submit + queue wait | 18.4 | 14.8 |
| Readback + map | 11.0 | 3.5 |
| Full staged wall | 32.9 | 21.0 |

Separate resident timestamp sample was 9.823 ms on the software adapter.
These observations validate the measurement plumbing and equal output, not a
hardware speedup or 144 Hz capability.

### Actual renderer acceptance boundary

When an authorized physical target becomes available, identify the exact
OS build, GPU and driver, public ML runtime, available operators, and
observed backend assignment (CPU fallback or mixed execution must be
reported, not counted as NPU). Verify the identical output and color space.
The final comparison must use the same renderer scene and boundary:
GPU-only versus GPU + offload including resource hand-back, synchronization,
composition and presentation. Record warm steady-state **presented-frame**
p50/p95 and deadline misses against 6.944 ms, not only shader/kernel time.
The synthetic chain above verifies transfer instrumentation and equality;
it does not measure display presentation or a platform renderer.

## Offscreen renderer-boundary comparison

The optional renderer comparison executes an actual public WebGPU render pass
to an offscreen rgba8unorm attachment. It is a small synthetic opaque
composition: unchanged background outside a rectangle and a filtered
backdrop with a fixed one-quarter tint inside. It is not a real platform
glass material or a measurement of window-system presentation. The four
routes use identical source, filter/rounding and composition, and all final
render-target pixels must match the independent CPU composite.

All routes start with the same source resident (setup upload timed separately).
The relevant timings end at queue completion of the rendered attachment;
validation copies that attachment back *after* timing.

- **GPU-only**: encode both compute passes and the render pass in a single
  command encoder. There is no intervening host fence.
- **Fused WebGPU** computes horizontal sums for the visible filter region
  and its vertical halo, then completes the vertical filter in the fragment
  shader that applies the tint. Both passes share one command encoder.
- **Host hand-back lower bound**: really read the source to host; supply an
  already prepared identical filter output (zero operator time by design),
  return the pixels and immediately submit the same render pass in queue
  order. The returned upload is not artificially fenced before drawing.
  This is a lower-bound model of the host-mediated hand-back route, not
  an accelerator or NPU execution.
- **Actual host compute proxy**: the same route but actually run the CPU
  reference filter on the read-back source before returning it. CPU compute
  and readback are timed, and all final output pixels match. This is not
  an NPU substitute.

For fair end-boundary timings, the host route's hand-back submission is
reported separately, but queued upload+render completion is one interval;
the latter is not an isolated DMA time. The paired difference of GPU-only
full time minus hand-back lower-bound full time gives the conditional serial
room for omitted offload compute in that *host-mediated route*. It can be
negative, and it depends on the device, driver and runtime. A different
zero-copy/overlap route needs its own measured boundary. None of these
offscreen measurements implies scanout or presented-frame deadlines; the
result explicitly marks presentation as unmeasured and actual NPU as false.
A real renderer still needs the physical target's presented-frame timing.

### Reusable fused WebGPU renderer

Import the module from the examples directory. Supply a dense RGBA8
`GPUBuffer` with `STORAGE` usage, red in the low byte, and an equally sized
`rgba8unorm` render attachment. `r` accepts 0–32. Set `sigma` to zero for
the box or a positive value for the same discrete Gaussian as the benchmark.

~~~js
import {createGlassRenderer} from "./webgpu-glass.mjs";

const glass = await createGlassRenderer(device, {pixels, w, h, r: 12, sigma: 3});
// After the source producer, repeat these calls for each frame.
const encoder = device.createCommandEncoder();
glass.encode(encoder, targetView);
device.queue.submit([encoder.finish()]);
// After submitting the last frame, release the renderer's private buffers.
glass.destroy();
~~~

Pipelines, bindings, coefficients and scratch persist across `encode` calls.
The caller controls submission and can record successive producers and
consumers in one encoder. The renderer performs zero host transfers or
queue waits. Its input buffer and final attachment belong to the caller.

For `ix = floor(w/4)` and `iy = floor(h/4)`, the horizontal pass covers
`w - 2*ix` columns and `h - 2*max(0, iy - effectiveRadius)` rows. Every
tap clamps to the **image** bounds. Each horizontal channel fits in 16 bits
because the axis weight sum is at most 256. Two words store unrounded
RGB, and the opaque output fixes alpha at 255. The fragment pass rounds
once before tinting. Compared with the full renderer, this removes a
full RGBA8 result write and subsequent reads of the filtered rectangle.
Scratch counts below include intermediate images, excluding shared input,
render target, parameters and validation buffers. The comparison harness
allocates both routes so it can alternate them.

Select **Run offscreen renderer comparison** on the WebGPU page above,
or run these calls in its browser console.

~~~js
await runProbe({w: 512, h: 64, r: 12, sigma: 3, n: 101, rendererBoundary: true});
await runProbe({w: 320, h: 180, r: 12, n: 101, rendererBoundary: true});
~~~

Crater CPU, Chromium 145.0.7632.6, Google SwiftShader **software fallback**,
2027-01-02 UTC. Each route warmed once before 101 rotated trials. The
interval covers encoding through queue completion. Validation reads the
mapped rows directly after timing, skipping padding. Throughput uses all
rendered pixels divided by the sum of `fullMs` across trials. Each cell
lists `renderer.gpuOnly` → `renderer.fused` for the final run.

| Offscreen workload | MPixels/s | p50 ms | p99 ms | Scratch bytes |
|---|---:|---:|---:|---:|
| 512×64 Gaussian r12 σ3 | 2.671 → 6.213 | 11.8 → 5.0 | 15.0 → 6.1 | 655,360 → 98,304 |
| 320×180 box r12 | 2.872 → 6.570 | 18.7 → 8.2 | 26.5 → 11.1 | 1,152,000 → 145,920 |

All four routes matched every final CPU composite pixel. Additional cases
covered single rows and columns, odd extents, radius 0 and 32, a trimmed
Gaussian and a halo larger than the image. A separate single-submission
check reused one renderer for four changing 129×71 Gaussian frames and
matched 146,544 bytes. Physical TB371FC CPU, Adreno and NPU230 performance,
GPU/NPU hand-off, platform materials and presentation remain unmeasured.

### Earlier three-route software verification

Chromium 145 / Google SwiftShader fallback on 2027-01-01 UTC actually
executed the compute and render passes for four renderer cases
(1×1 r0, 11×13 box r3, 17×9 Gaussian r12 σ3, 129×71 Gaussian r12 σ3),
plus single-filter and three-step chain regressions; 6/6 cases exact,
including every final composite pixel for all three routes. For the final
129×71 Gaussian example, three rotated-order software trials gave p50
GPU-only full 11.3 ms, hand-back lower-bound full 6.7 ms, actual host proxy
full 12.5 ms (host filter p50 5.4 ms), and p50 paired conditional room 5.1 ms.
Hand-back route has 73,272 logical extra crossing bytes. These are
software-only instrumentation observations, not actual feasibility/speedup
for the intended GPU, NPU or display.
