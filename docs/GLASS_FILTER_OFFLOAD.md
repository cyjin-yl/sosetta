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
