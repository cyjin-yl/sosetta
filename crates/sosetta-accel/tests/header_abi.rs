// SPDX-License-Identifier: BSD-2-Clause-Patent
// SPDX-FileCopyrightText: 2026 Chenye Jin and UniXNU / Sosetta contributors
use std::{fs, process::Command};
fn run(c: &mut Command) {
    assert!(c.status().unwrap().success(), "{c:?}")
}
#[test]
fn link_and_call_c11() {
    let tmp = std::env::temp_dir().join(format!("sosetta-abi-{}", std::process::id()));
    fs::create_dir(&tmp).unwrap();
    let obj = tmp.join("header.o");
    let lib = tmp.join("libsosetta_accel.rlib");
    let exe = tmp.join("abi");
    run(Command::new("cc")
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Iinclude",
            "-c",
            "tests/header_abi.c",
            "-o",
        ])
        .arg(&obj));
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    run(Command::new(&rustc)
        .args([
            "--edition=2021",
            "--crate-name=sosetta_accel",
            "--crate-type=rlib",
            "src/lib.rs",
            "-o",
        ])
        .arg(&lib));
    let main = tmp.join("main.rs");
    fs::write(
        &main,
        r#"extern crate sosetta_accel; extern "C" {fn smoke();} fn main(){unsafe{smoke()}}"#,
    )
    .unwrap();
    run(Command::new(rustc)
        .arg(main)
        .arg("--extern")
        .arg(format!("sosetta_accel={}", lib.display()))
        .arg(format!("-Clink-arg={}", obj.display()))
        .arg("-o")
        .arg(&exe));
    run(&mut Command::new(exe));
    fs::remove_dir_all(tmp).unwrap();
}
