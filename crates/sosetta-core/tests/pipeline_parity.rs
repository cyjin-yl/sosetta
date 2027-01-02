// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Frozen Python-oracle parity for actual stage-2 emission and CFG rejection.
//! Inputs are authored fixtures, never Apple files; no guest is executed.
#![cfg(feature = "std")]

use sosetta_core::json::Json;
use sosetta_core::sha256::sha256_hex;
use sosetta_core::stage2::{translate, RetainedPolicy};


// The two engines truthfully report different decoder provenance. Pin both
// exact identities; replace only this metadata field in the expected report.
// Output bytes and every other report field still have to match Python.
const PYTHON_DECODER: &str = r#"{"invocation":"/usr/bin/llvm-mc","sha256":"d934d7015ec1fdb2e1cab279814a21cb35e588387ed21d777de02d40ce1caf5a","version":"Debian LLVM version 19.1.7"}"#;
const RUST_TABLE_DECODER: &str = r#"{"kind":"decision tables derived from the pinned decoders by scripts/sosetta_tables","decoders":["capstone 5.0 (built against 5.0.6)","llvm 18.1.3"],"scanner_sha256":"cfa32113a7b7646deb173c50967432f45d7f661f1cddbbec65f2c7b657272f5b","walk_table_sha256":"c6141bac7a21bc4a12ce4c93f138ccd5c7e628cbb2257aa84380981b56dda984","target_table_sha256":"946c0162dda09a9e393a384eca546b85c30ea52f29fd3b5f8c08f233d9ca3592"}"#;

fn field<'a>(value: &'a Json, name: &str) -> &'a Json {
    value.get(name).unwrap_or_else(|| panic!("fixture lacks {name}"))
}

fn text(value: &Json) -> &str {
    match value {
        Json::Str(value) => value,
        _ => panic!("expected a fixture string"),
    }
}

fn flag(value: &Json) -> bool {
    match value {
        Json::Bool(value) => *value,
        _ => panic!("expected a fixture boolean"),
    }
}

fn bytes(value: &Json) -> Vec<u8> {
    let value = text(value);
    assert!(value.is_ascii() && value.len() % 2 == 0);
    (0..value.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&value[at..at + 2], 16).expect("invalid fixture hex"))
        .collect()
}


fn report_difference(actual: &Json, expected: &Json, path: &str) -> Option<String> {
    if actual == expected {
        return None;
    }
    match (actual, expected) {
        (Json::Object(actual), Json::Object(expected)) => {
            for key in actual.keys().chain(expected.keys()) {
                let next = format!("{path}.{key}");
                match (actual.get(key), expected.get(key)) {
                    (Some(a), Some(b)) => {
                        if let Some(difference) = report_difference(a, b, &next) {
                            return Some(difference);
                        }
                    }
                    (a, b) => return Some(format!("{next}: actual {a:?}, expected {b:?}")),
                }
            }
        }
        (Json::List(actual), Json::List(expected)) if actual.len() == expected.len() => {
            for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
                if let Some(difference) = report_difference(a, b, &format!("{path}[{index}]")) {
                    return Some(difference);
                }
            }
        }
        _ => return Some(format!("{path}: actual {actual:?}, expected {expected:?}")),
    }
    None
}

#[test]
fn stage2_bytes_reports_and_rejections_match_frozen_python() {
    let fixture = Json::parse(include_str!(
        "corpus/sosetta_riir_stage2_parity.json"
    ))
    .expect("invalid frozen fixture JSON");
    assert_eq!(text(field(&fixture, "schema")), "sosetta-python-stage2-parity-v1");
    let Json::List(cases) = field(&fixture, "cases") else {
        panic!("fixture cases are not a list");
    };
    assert_eq!(cases.len(), 6);
    let mut translated = 0;
    let mut rejected = 0;
    for case in cases {
        let name = text(field(case, "name"));
        let input = bytes(field(case, "input_hex"));
        assert_eq!(sha256_hex(&input), text(field(case, "input_sha256")), "{name}: input identity");
        let retained = match text(field(case, "retained")) {
            "report" => RetainedPolicy::Report,
            "reject" => RetainedPolicy::Reject,
            _ => panic!("{name}: invalid retained policy"),
        };
        let share = flag(field(case, "share_helpers"));
        let strip_cms = flag(field(case, "strip_cms_to_adhoc"));
        let actual = translate(&input, retained, share, strip_cms, &Default::default());
        match text(field(case, "result")) {
            "rejected" => {
                assert!(actual.is_err(), "{name}: Rust accepted a Python-rejected input");
                rejected += 1;
            }
            "translated" => {
                let (output, report) = actual.unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(output, bytes(field(case, "output_hex")), "{name}: full output bytes");
                let mut expected_report = field(case, "report").clone();
                let Json::Object(root) = &mut expected_report else {
                    panic!("{name}: expected report is not an object");
                };
                let Some(Json::Object(sosetta)) = root.get_mut("sosetta") else {
                    panic!("{name}: expected report has no Sosetta section");
                };
                assert_eq!(
                    sosetta.get("decoder"),
                    Some(&Json::parse(PYTHON_DECODER).unwrap()),
                    "{name}: frozen Python decoder identity changed"
                );
                sosetta.insert("decoder".into(), Json::parse(RUST_TABLE_DECODER).unwrap());
                let difference = report_difference(&report, &expected_report, "$");
                assert!(difference.is_none(), "{name}: full report differs: {difference:?}");
                if retained == RetainedPolicy::Report {
                    assert!(
                        translate(&input, RetainedPolicy::Reject, share, strip_cms, &Default::default()).is_err(),
                        "{name}: reject policy accepted retained instructions"
                    );
                }
                translated += 1;
            }
            _ => panic!("{name}: invalid fixture result"),
        }
    }
    assert_eq!((translated, rejected), (4, 2));
}

#[test]
fn page_edit_list_reproduces_translated_code_pages() {
    use sosetta_core::stage2::{translate_with_page_edits, PlanMode};

    let fixture = Json::parse(include_str!(
        "corpus/sosetta_riir_stage2_parity.json"
    ))
    .expect("invalid frozen fixture JSON");
    let Json::List(cases) = field(&fixture, "cases") else {
        panic!("fixture cases are not a list");
    };
    let mut checked = 0;
    for case in cases {
        if text(field(case, "result")) != "translated" {
            continue;
        }
        let name = text(field(case, "name"));
        let input = bytes(field(case, "input_hex"));
        let retained = match text(field(case, "retained")) {
            "report" => RetainedPolicy::Report,
            "reject" => RetainedPolicy::Reject,
            _ => panic!("{name}: invalid retained policy"),
        };
        let share = flag(field(case, "share_helpers"));
        let strip_cms = flag(field(case, "strip_cms_to_adhoc"));
        let (output, _report, edit_list) = translate_with_page_edits(
            &input, retained, share, strip_cms, &Default::default(), PlanMode::ReferenceV1,
        ).unwrap_or_else(|error| panic!("{name}: {error}"));

        let limit = edit_list.code_limit as usize;
        let mut patched = edit_list
            .apply_to_code_pages(&input)
            .unwrap_or_else(|error| panic!("{name}: apply_to_code_pages failed: {error}"));
        // Header cpusubtype (bytes 8..12) is intentionally outside code-page edits.
        patched[8..12].copy_from_slice(&output[8..12]);
        assert_eq!(patched, output[..limit], "{name}: original + edit list != rewritten code pages");

        let json = edit_list.to_json();
        assert_eq!(text(field(&json, "schema")), "sosetta-page-edit-list-v1");
        assert_eq!(json.get("edit_count"), Some(&Json::from(edit_list.edits.len())));
        assert_eq!(json.get("unique_pages"), Some(&Json::from(edit_list.unique_pages())));

        if let Some(first) = edit_list.edits.first() {
            let mut tampered = input.clone();
            let at = first.fileoff as usize;
            tampered[at] ^= 0xff;
            assert!(
                edit_list.apply_to_code_pages(&tampered).is_err(),
                "{name}: stale edit guard accepted tampered original word"
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 4);
}
