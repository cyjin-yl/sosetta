// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
mod support;
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn main() {
    support::run(true)
}
#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
fn main() {
    panic!("requires Linux AArch64")
}
