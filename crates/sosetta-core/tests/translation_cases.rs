// SPDX-License-Identifier: BSD-2-Clause-Patent
//! The Python Sosetta's translations of every fixture its own tests used,
//! frozen by scripts/sosetta_checks/freeze_translation_cases.py before the
//! Python was retired. Output bytes, full reports (less the decoder identity,
//! which names the engine) and refusal texts must stay identical.
//! Inputs are authored fixtures, never Apple files; no guest is executed.
#![cfg(feature = "std")]

use sosetta_core::json::Json;
use sosetta_core::macho::thin_arm64e;
use sosetta_core::pacga::Policy;
use sosetta_core::sha256::sha256_hex;
use sosetta_core::stage1::Options;
use sosetta_core::stage2::{translate, RetainedPolicy};

fn field<'a>(value: &'a Json, name: &str) -> &'a Json {
    value.get(name).unwrap_or_else(|| panic!("fixture lacks {name}"))
}

fn text(value: &Json) -> &str {
    match value {
        Json::Str(value) => value,
        _ => panic!("expected a fixture string"),
    }
}

fn flag(value: Option<&Json>) -> bool {
    match value {
        None => false,
        Some(Json::Bool(value)) => *value,
        _ => panic!("expected a fixture boolean"),
    }
}

fn bytes(value: &Json) -> Vec<u8> {
    let value = text(value);
    assert!(value.is_ascii() && value.len() % 2 == 0);
    (0..value.len()).step_by(2)
        .map(|at| u8::from_str_radix(&value[at..at + 2], 16).expect("invalid fixture hex"))
        .collect()
}

/// The first differing path, so a failure names the field rather than dumping two reports.
fn difference(actual: &Json, expected: &Json, path: &str) -> Option<String> {
    if actual == expected {
        return None;
    }
    match (actual, expected) {
        (Json::Object(a), Json::Object(b)) => a.keys().chain(b.keys()).find_map(|key| match (a.get(key), b.get(key)) {
            (Some(x), Some(y)) => difference(x, y, &format!("{path}.{key}")),
            (x, y) => Some(format!("{path}.{key}: actual {x:?}, expected {y:?}")),
        }),
        (Json::List(a), Json::List(b)) if a.len() == b.len() =>
            a.iter().zip(b).enumerate().find_map(|(index, (x, y))| difference(x, y, &format!("{path}[{index}]"))),
        _ => Some(format!("{path}: actual {actual:?}, expected {expected:?}")),
    }
}

#[test]
fn translations_match_the_frozen_python_fixtures() {
    let fixture = Json::parse(include_str!("corpus/sosetta_python_translation_cases.json"))
        .expect("invalid frozen fixture JSON");
    assert_eq!(text(field(&fixture, "schema")), "sosetta-python-translation-cases-v1");
    let Json::List(cases) = field(&fixture, "cases") else { panic!("fixture cases are not a list") };
    let (mut translated, mut rejected) = (0, 0);
    for case in cases {
        let name = text(field(case, "name"));
        let raw = bytes(field(case, "input_hex"));
        assert_eq!(sha256_hex(&raw), text(field(case, "input_sha256")), "{name}: input identity");
        let options = field(case, "options");
        let input = if flag(options.get("universal_slice")) {
            thin_arm64e(&raw).unwrap_or_else(|error| panic!("{name}: {error}")).0.to_vec()
        } else {
            raw
        };
        let retained = match options.get("retained").map(text) {
            None | Some("report") => RetainedPolicy::Report,
            Some("reject") => RetainedPolicy::Reject,
            Some(other) => panic!("{name}: invalid retained policy {other}"),
        };
        let stage1 = Options {
            policy: options.get("pacga_policy").map(|policy| Policy::parse(text(policy)).unwrap()),
            pacga_kernel: case.get("pacga_kernel_hex").map(bytes),
            platform_identifier: options.get("platform_identifier").map(|value| match value {
                Json::Int(value) => u8::try_from(*value).unwrap(),
                _ => panic!("{name}: platform identifier is not an integer"),
            }),
            hardened_runtime: options.get("hardened_runtime").map(|value| flag(Some(value))),
        };
        let actual = translate(&input, retained, flag(options.get("share_helpers")),
                               flag(options.get("strip_cms_to_adhoc")), &stage1);
        match text(field(case, "result")) {
            "rejected" => {
                let error = actual.err().unwrap_or_else(|| panic!("{name}: Rust accepted a Python-rejected input"));
                assert_eq!(error.to_string(), text(field(case, "python_error")), "{name}: refusal");
                rejected += 1;
            }
            "translated" => {
                let (output, mut report) = actual.unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(sha256_hex(&output), text(field(case, "output_sha256")), "{name}: output identity");
                assert_eq!(output, bytes(field(case, "output_hex")), "{name}: full output bytes");
                let Some(Json::Object(sosetta)) = (match &mut report { Json::Object(root) => root.get_mut("sosetta"), _ => None })
                else { panic!("{name}: report has no Sosetta section") };
                assert!(sosetta.remove("decoder").is_some(), "{name}: report names no decoder");
                let found = difference(&report, field(case, "report"), "$");
                assert!(found.is_none(), "{name}: report differs: {found:?}");
                translated += 1;
            }
            other => panic!("{name}: invalid fixture result {other}"),
        }
    }
    assert_eq!((translated, rejected), (26, 7));
}
