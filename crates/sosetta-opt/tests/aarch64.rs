// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
#![cfg(all(target_arch = "aarch64", target_os = "linux"))]
#[path = "../examples/support/mod.rs"]
mod support;
#[test]
fn execute_original_and_optimized() {
    support::run(false)
}
