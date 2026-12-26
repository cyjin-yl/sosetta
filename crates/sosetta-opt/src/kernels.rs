// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
// A64 little-endian instruction words. Offsets in angle brackets are relative to each kernel.
pub(super) const I8_SCALAR: &[u32] = &[
    0x52800003, // mov w3, #0x0
    0xb40000c2, // cbz x2, <+0x1c>
    0x38c01404, // ldrsb w4, [x0], #1
    0x38c01425, // ldrsb w5, [x1], #1
    0x1b050c83, // madd w3, w4, w5, w3
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff81, // b.ne <+0x8>
    0x2a0303e0, // mov w0, w3
    0xd65f03c0, // ret
];

pub(super) const I8_SIMD: &[u32] = &[
    0x52800003, // mov w3, #0x0
    0xf100405f, // cmp x2, #0x10
    0x54000143, // b.cc <+0x30>
    0x4f000400, // movi v0.4s, #0x0
    0x3cc10401, // ldr q1, [x0], #16
    0x3cc10422, // ldr q2, [x1], #16
    0x4e829420, // sdot v0.4s, v1.16b, v2.16b
    0xd1004042, // sub x2, x2, #0x10
    0xf100405f, // cmp x2, #0x10
    0x54ffff62, // b.cs <+0x10>
    0x4eb1b800, // addv s0, v0.4s
    0x1e260003, // fmov w3, s0
    0xb40000c2, // cbz x2, <+0x48>
    0x38c01404, // ldrsb w4, [x0], #1
    0x38c01425, // ldrsb w5, [x1], #1
    0x1b050c83, // madd w3, w4, w5, w3
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff81, // b.ne <+0x34>
    0x2a0303e0, // mov w0, w3
    0xd65f03c0, // ret
];

pub(super) const U8_SCALAR: &[u32] = &[
    0x52800003, // mov w3, #0x0
    0xb40000c2, // cbz x2, <+0x1c>
    0x38401404, // ldrb w4, [x0], #1
    0x38401425, // ldrb w5, [x1], #1
    0x1b050c83, // madd w3, w4, w5, w3
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff81, // b.ne <+0x8>
    0x2a0303e0, // mov w0, w3
    0xd65f03c0, // ret
];

pub(super) const U8_SIMD: &[u32] = &[
    0x52800003, // mov w3, #0x0
    0xf100405f, // cmp x2, #0x10
    0x54000143, // b.cc <+0x30>
    0x4f000400, // movi v0.4s, #0x0
    0x3cc10401, // ldr q1, [x0], #16
    0x3cc10422, // ldr q2, [x1], #16
    0x6e829420, // udot v0.4s, v1.16b, v2.16b
    0xd1004042, // sub x2, x2, #0x10
    0xf100405f, // cmp x2, #0x10
    0x54ffff62, // b.cs <+0x10>
    0x4eb1b800, // addv s0, v0.4s
    0x1e260003, // fmov w3, s0
    0xb40000c2, // cbz x2, <+0x48>
    0x38401404, // ldrb w4, [x0], #1
    0x38401425, // ldrb w5, [x1], #1
    0x1b050c83, // madd w3, w4, w5, w3
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff81, // b.ne <+0x34>
    0x2a0303e0, // mov w0, w3
    0xd65f03c0, // ret
];

pub(super) const F32_SCALAR: &[u32] = &[
    0x1e2703e0, // fmov s0, wzr
    0xb40000c2, // cbz x2, <+0x1c>
    0xbc404401, // ldr s1, [x0], #4
    0xbc404422, // ldr s2, [x1], #4
    0x1f020020, // fmadd s0, s1, s2, s0
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff81, // b.ne <+0x8>
    0xd65f03c0, // ret
];

pub(super) const F32_SIMD: &[u32] = &[
    0x1e2703e0, // fmov s0, wzr
    0xf100205f, // cmp x2, #0x8
    0x54000523, // b.cc <+0xac>
    0xd53b4403, // mrs x3, fpcr
    0xb50004e3, // cbnz x3, <+0xac>
    0xd2a02003, // mov x3, #0x1000000
    0xeb03005f, // cmp x2, x3
    0x54000488, // b.hi <+0xac>
    0xaa0003e3, // mov x3, x0
    0xaa0103e4, // mov x4, x1
    0xaa0203e5, // mov x5, x2
    0x4f03f610, // fmov v16.4s, #1.000000000000000000e+00
    0x4f07e7f1, // movi v17.16b, #0xff
    0x3cc10461, // ldr q1, [x3], #16
    0x3cc10482, // ldr q2, [x4], #16
    0x4ea0f821, // fabs v1.4s, v1.4s
    0x4ea0f842, // fabs v2.4s, v2.4s
    0x4ea09823, // cmeq v3.4s, v1.4s, #0
    0x4ea09844, // cmeq v4.4s, v2.4s, #0
    0x6eb08c21, // cmeq v1.4s, v1.4s, v16.4s
    0x6eb08c42, // cmeq v2.4s, v2.4s, v16.4s
    0x4ea31c21, // orr v1.16b, v1.16b, v3.16b
    0x4ea41c42, // orr v2.16b, v2.16b, v4.16b
    0x4e211e31, // and v17.16b, v17.16b, v1.16b
    0x4e221e31, // and v17.16b, v17.16b, v2.16b
    0xd10010a5, // sub x5, x5, #0x4
    0xf10010bf, // cmp x5, #0x4
    0x54fffe42, // b.cs <+0x34>
    0x6e31aa21, // uminv b1, v17.16b
    0x0e013c23, // umov w3, v1.b[0]
    0x340001a3, // cbz w3, <+0xac>
    0x4f00e405, // movi v5.16b, #0x0
    0xacc10c01, // ldp q1, q3, [x0], #32
    0xacc11022, // ldp q2, q4, [x1], #32
    0x4e22cc20, // fmla v0.4s, v1.4s, v2.4s
    0x4e24cc65, // fmla v5.4s, v3.4s, v4.4s
    0xd1002042, // sub x2, x2, #0x8
    0xf100205f, // cmp x2, #0x8
    0x54ffff42, // b.cs <+0x80>
    0x4e25d400, // fadd v0.4s, v0.4s, v5.4s
    0x6e20d400, // faddp v0.4s, v0.4s, v0.4s
    0x6e20d400, // faddp v0.4s, v0.4s, v0.4s
    0x1e204000, // fmov s0, s0
    0xb40000c2, // cbz x2, <+0xc4>
    0xbc404401, // ldr s1, [x0], #4
    0xbc404422, // ldr s2, [x1], #4
    0x1f020020, // fmadd s0, s1, s2, s0
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff81, // b.ne <+0xb0>
    0xd65f03c0, // ret
];

pub(super) const AXPYF32_SCALAR: &[u32] = &[
    0xb40000e2, // cbz x2, <+0x1c>
    0xbc404401, // ldr s1, [x0], #4
    0xbd400022, // ldr s2, [x1]
    0x1f000822, // fmadd s2, s1, s0, s2
    0xbc004422, // str s2, [x1], #4
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff61, // b.ne <+0x4>
    0xd65f03c0, // ret
];

pub(super) const AXPYF32_SIMD: &[u32] = &[
    0xf100205f, // cmp x2, #0x8
    0x54000323, // b.cc <+0x68>
    0xd53b4403, // mrs x3, fpcr
    0xb50002e3, // cbnz x3, <+0x68>
    0xd37efc43, // lsr x3, x2, #62
    0xb50002a3, // cbnz x3, <+0x68>
    0xab020803, // adds x3, x0, x2, lsl #2
    0x54000262, // b.cs <+0x68>
    0xab020824, // adds x4, x1, x2, lsl #2
    0x54000222, // b.cs <+0x68>
    0xaa040065, // orr x5, x3, x4
    0xd378fca5, // lsr x5, x5, #56
    0xb50001c5, // cbnz x5, <+0x68>
    0xeb01007f, // cmp x3, x1
    0x54000069, // b.ls <+0x44>
    0xeb00009f, // cmp x4, x0
    0x54000148, // b.hi <+0x68>
    0x4e040405, // dup v5.4s, v0.s[0]
    0xacc10c01, // ldp q1, q3, [x0], #32
    0xad401022, // ldp q2, q4, [x1]
    0x4e25cc22, // fmla v2.4s, v1.4s, v5.4s
    0x4e25cc64, // fmla v4.4s, v3.4s, v5.4s
    0xac811022, // stp q2, q4, [x1], #32
    0xd1002042, // sub x2, x2, #0x8
    0xf100205f, // cmp x2, #0x8
    0x54ffff22, // b.cs <+0x48>
    0xb40000e2, // cbz x2, <+0x84>
    0xbc404401, // ldr s1, [x0], #4
    0xbd400022, // ldr s2, [x1]
    0x1f000822, // fmadd s2, s1, s0, s2
    0xbc004422, // str s2, [x1], #4
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff61, // b.ne <+0x6c>
    0xd65f03c0, // ret
];

pub(super) const F16_SCALAR: &[u32] = &[
    0x1ee703e0, // fmov h0, wzr
    0xb40000c2, // cbz x2, <+0x1c>
    0x7c402401, // ldr h1, [x0], #2
    0x7c402422, // ldr h2, [x1], #2
    0x1fc20020, // fmadd h0, h1, h2, h0
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff81, // b.ne <+0x8>
    0xd65f03c0, // ret
];

pub(super) const F16_SIMD: &[u32] = &[
    0x1ee703e0, // fmov h0, wzr
    0xf100405f, // cmp x2, #0x10
    0x54000543, // b.cc <+0xb0>
    0xd53b4403, // mrs x3, fpcr
    0xb5000503, // cbnz x3, <+0xb0>
    0xd2810003, // mov x3, #0x800
    0xeb03005f, // cmp x2, x3
    0x540004a8, // b.hi <+0xb0>
    0xaa0003e3, // mov x3, x0
    0xaa0103e4, // mov x4, x1
    0xaa0203e5, // mov x5, x2
    0x4f03fe10, // fmov v16.8h, #1.000000000000000000e+00
    0x4f07e7f1, // movi v17.16b, #0xff
    0x3cc10461, // ldr q1, [x3], #16
    0x3cc10482, // ldr q2, [x4], #16
    0x4ef8f821, // fabs v1.8h, v1.8h
    0x4ef8f842, // fabs v2.8h, v2.8h
    0x4e609823, // cmeq v3.8h, v1.8h, #0
    0x4e609844, // cmeq v4.8h, v2.8h, #0
    0x6e708c21, // cmeq v1.8h, v1.8h, v16.8h
    0x6e708c42, // cmeq v2.8h, v2.8h, v16.8h
    0x4ea31c21, // orr v1.16b, v1.16b, v3.16b
    0x4ea41c42, // orr v2.16b, v2.16b, v4.16b
    0x4e211e31, // and v17.16b, v17.16b, v1.16b
    0x4e221e31, // and v17.16b, v17.16b, v2.16b
    0xd10020a5, // sub x5, x5, #0x8
    0xf10020bf, // cmp x5, #0x8
    0x54fffe42, // b.cs <+0x34>
    0x6e31aa21, // uminv b1, v17.16b
    0x0e013c23, // umov w3, v1.b[0]
    0x340001c3, // cbz w3, <+0xb0>
    0x4f00e405, // movi v5.16b, #0x0
    0xacc10c01, // ldp q1, q3, [x0], #32
    0xacc11022, // ldp q2, q4, [x1], #32
    0x4e420c20, // fmla v0.8h, v1.8h, v2.8h
    0x4e440c65, // fmla v5.8h, v3.8h, v4.8h
    0xd1004042, // sub x2, x2, #0x10
    0xf100405f, // cmp x2, #0x10
    0x54ffff42, // b.cs <+0x80>
    0x4e451400, // fadd v0.8h, v0.8h, v5.8h
    0x6e401400, // faddp v0.8h, v0.8h, v0.8h
    0x6e401400, // faddp v0.8h, v0.8h, v0.8h
    0x6e401400, // faddp v0.8h, v0.8h, v0.8h
    0x1ee04000, // fmov h0, h0
    0xb40000c2, // cbz x2, <+0xc8>
    0x7c402401, // ldr h1, [x0], #2
    0x7c402422, // ldr h2, [x1], #2
    0x1fc20020, // fmadd h0, h1, h2, h0
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff81, // b.ne <+0xb4>
    0xd65f03c0, // ret
];

pub(super) const AXPYF16_SCALAR: &[u32] = &[
    0xb40000e2, // cbz x2, <+0x1c>
    0x7c402401, // ldr h1, [x0], #2
    0x7d400022, // ldr h2, [x1]
    0x1fc00822, // fmadd h2, h1, h0, h2
    0x7c002422, // str h2, [x1], #2
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff61, // b.ne <+0x4>
    0xd65f03c0, // ret
];

pub(super) const AXPYF16_SIMD: &[u32] = &[
    0xf100405f, // cmp x2, #0x10
    0x54000323, // b.cc <+0x68>
    0xd53b4403, // mrs x3, fpcr
    0xb50002e3, // cbnz x3, <+0x68>
    0xd37ffc43, // lsr x3, x2, #63
    0xb50002a3, // cbnz x3, <+0x68>
    0xab020403, // adds x3, x0, x2, lsl #1
    0x54000262, // b.cs <+0x68>
    0xab020424, // adds x4, x1, x2, lsl #1
    0x54000222, // b.cs <+0x68>
    0xaa040065, // orr x5, x3, x4
    0xd378fca5, // lsr x5, x5, #56
    0xb50001c5, // cbnz x5, <+0x68>
    0xeb01007f, // cmp x3, x1
    0x54000069, // b.ls <+0x44>
    0xeb00009f, // cmp x4, x0
    0x54000148, // b.hi <+0x68>
    0x4e020405, // dup v5.8h, v0.h[0]
    0xacc10c01, // ldp q1, q3, [x0], #32
    0xad401022, // ldp q2, q4, [x1]
    0x4e450c22, // fmla v2.8h, v1.8h, v5.8h
    0x4e450c64, // fmla v4.8h, v3.8h, v5.8h
    0xac811022, // stp q2, q4, [x1], #32
    0xd1004042, // sub x2, x2, #0x10
    0xf100405f, // cmp x2, #0x10
    0x54ffff22, // b.cs <+0x48>
    0xb40000e2, // cbz x2, <+0x84>
    0x7c402401, // ldr h1, [x0], #2
    0x7d400022, // ldr h2, [x1]
    0x1fc00822, // fmadd h2, h1, h0, h2
    0x7c002422, // str h2, [x1], #2
    0xf1000442, // subs x2, x2, #0x1
    0x54ffff61, // b.ne <+0x6c>
    0xd65f03c0, // ret
];
