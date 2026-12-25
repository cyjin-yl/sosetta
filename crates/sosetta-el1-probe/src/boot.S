// SPDX-License-Identifier: BSD-2-Clause-Patent
// Bare-metal AArch64 EL1 -> EL0t -> EL1 exception roundtrip harness for qemu-tb371fc.

.arch armv8.2-a+fp

.section .text.boot, "ax"
.global _start
_start:
    // Set EL1h stack
    ldr x0, =__el1_stack_top
    mov sp, x0

    // Zero .bss
    ldr x1, =__bss_start
    ldr x2, =__bss_end
1:
    cmp x1, x2
    b.hs 2f
    str xzr, [x1], #8
    b 1b
2:
    // Enable FP/SIMD for EL1 and EL0 during boot/restore (CPACR_EL1.FPEN = 0b11)
    mov x0, #(3 << 20)
    msr cpacr_el1, x0
    isb

    // Match XNU ARM64 CNTKCTL_EL1 policy: EL0VCTEN=1 (bit 1), EL0PCTEN=0 (bit 0)
    // so EL0 virtual counter is readable directly while EL0 physical counter
    // (CNTPCT_EL0 / CNTPCTSS_EL0) traps into EL1 with ESR_EC_MSR_TRAP (0x18).
    mov x0, #2
    msr cntkctl_el1, x0
    isb

    // Install VBAR_EL1 exception vector table
    ldr x0, =_vectors
    msr vbar_el1, x0
    isb

    bl el1_main
    b psci_system_off

.global psci_system_off
psci_system_off:
    ldr x0, =0x84000008
    hvc #0
    wfi
    b psci_system_off

// enter_el0(entry: u64, sp_el0: u64, arg0_arena: u64) -> !
.global enter_el0
enter_el0:
    msr sp_el0, x1
    msr elr_el1, x0
    mov x0, x2
    msr spsr_el1, xzr       // EL0t, AArch64, DAIF=0, NZCV=0
    isb
    eret

// AArch64 VBAR_EL1 exception vector table (2 KiB aligned, 16 x 128-byte slots)
.balign 0x800
.global _vectors
_vectors:
    // Current EL with SP0
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected

    // Current EL with SPx
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected

    // Lower EL using AArch64 (offset 0x400: Synchronous)
    .balign 0x80
    b el0_sync_entry
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected

    // Lower EL using AArch32
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected
    .balign 0x80
    b el1_unexpected

el1_unexpected:
    mrs x0, esr_el1
    mrs x1, elr_el1
    mrs x2, far_el1
    bl el1_unexpected_sync
    b psci_system_off

// Save full EL0t architectural frame directly into #[repr(C)] SosettaRtState (800 B)
el0_sync_entry:
    sub sp, sp, #832
    stp x0,  x1,  [sp, #0]
    stp x2,  x3,  [sp, #16]
    stp x4,  x5,  [sp, #32]
    stp x6,  x7,  [sp, #48]
    stp x8,  x9,  [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x19, [sp, #144]
    stp x20, x21, [sp, #160]
    stp x22, x23, [sp, #176]
    stp x24, x25, [sp, #192]
    stp x26, x27, [sp, #208]
    stp x28, x29, [sp, #224]
    str x30,      [sp, #240]

    mrs x9,  sp_el0
    mrs x10, elr_el1
    stp x9,  x10, [sp, #248]

    mrs x11, spsr_el1
    str x11, [sp, #800]
    and w12, w11, #0xF0000000
    str w12, [sp, #264]

    mrs x12, fpcr
    str w12, [sp, #268]
    mrs x12, fpsr
    str w12, [sp, #272]
    str wzr, [sp, #276]

    stp q0,  q1,  [sp, #288]
    stp q2,  q3,  [sp, #320]
    stp q4,  q5,  [sp, #352]
    stp q6,  q7,  [sp, #384]
    stp q8,  q9,  [sp, #416]
    stp q10, q11, [sp, #448]
    stp q12, q13, [sp, #480]
    stp q14, q15, [sp, #512]
    stp q16, q17, [sp, #544]
    stp q18, q19, [sp, #576]
    stp q20, q21, [sp, #608]
    stp q22, q23, [sp, #640]
    stp q24, q25, [sp, #672]
    stp q26, q27, [sp, #704]
    stp q28, q29, [sp, #736]
    stp q30, q31, [sp, #768]

    // Hardware-disable EL1 & EL0 FP/SIMD (CPACR_EL1.FPEN = 0b00) during Rust EL1 handler
    // so any accidental SIMD/FP instruction in EL1 immediately traps to el1_unexpected!
    msr cpacr_el1, xzr
    isb

    // Call Rust EL1 handler: el1_handle_el0_sync(st, esr, far, spsr) -> new_spsr
    mov x0, sp
    mrs x1, esr_el1
    mrs x2, far_el1
    ldr x3, [sp, #800]
    bl el1_handle_el0_sync

    // Re-enable FP/SIMD (CPACR_EL1.FPEN = 0b11) solely to restore EL0t Q0..Q31 & FPCR/FPSR
    mov x9, #(3 << 20)
    msr cpacr_el1, x9
    isb

    msr spsr_el1, x0

    ldp q0,  q1,  [sp, #288]
    ldp q2,  q3,  [sp, #320]
    ldp q4,  q5,  [sp, #352]
    ldp q6,  q7,  [sp, #384]
    ldp q8,  q9,  [sp, #416]
    ldp q10, q11, [sp, #448]
    ldp q12, q13, [sp, #480]
    ldp q14, q15, [sp, #512]
    ldp q16, q17, [sp, #544]
    ldp q18, q19, [sp, #576]
    ldp q20, q21, [sp, #608]
    ldp q22, q23, [sp, #640]
    ldp q24, q25, [sp, #672]
    ldp q26, q27, [sp, #704]
    ldp q28, q29, [sp, #736]
    ldp q30, q31, [sp, #768]

    ldr w12, [sp, #268]
    msr fpcr, x12
    ldr w12, [sp, #272]
    msr fpsr, x12

    ldp x9,  x10, [sp, #248]
    msr sp_el0,  x9
    msr elr_el1, x10

    ldp x0,  x1,  [sp, #0]
    ldp x2,  x3,  [sp, #16]
    ldp x4,  x5,  [sp, #32]
    ldp x6,  x7,  [sp, #48]
    ldp x8,  x9,  [sp, #64]
    ldp x10, x11, [sp, #80]
    ldp x12, x13, [sp, #96]
    ldp x14, x15, [sp, #112]
    ldp x16, x17, [sp, #128]
    ldp x18, x19, [sp, #144]
    ldp x20, x21, [sp, #160]
    ldp x22, x23, [sp, #176]
    ldp x24, x25, [sp, #192]
    ldp x26, x27, [sp, #208]
    ldp x28, x29, [sp, #224]
    ldr x30,      [sp, #240]

    add sp, sp, #832
    eret
