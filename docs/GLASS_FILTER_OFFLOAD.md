<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
<!-- SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors -->

# Standalone glass-filter baseline and offload feasibility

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
against an independent CPU separable reference, and report p50/p95 latency.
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

Qualcomm's [Snapdragon 865 product brief](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/prod_brief_qcom_sd865_5g.pdf)
lists the Adreno 650, Vulkan 1.1/OpenCL 2.0 FP and QHD+ display support at
144 Hz. Display scanout capability does not measure the actual glass shader.
Both the official relative copy reference and actual GPU baseline need to
be reported with their own measurement scopes.

To make the conditional budget explicit, let P be the input-plus-output
payload bytes and B be the *target GPU's measured resident-copy throughput*
in the matching P/time convention. The approximate-Gaussian reference would
then predict a filter time around 2P/B (conditional, not a fixed benchmark).
If that filter alone had all 6.944 ms of the frame budget, this implies
minimum copy throughput of 4.778 GB/s for 1080p and 9.437 GB/s for 2560×1600
based on the above payloads; the real compositor has less than that budget.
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
