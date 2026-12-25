// SPDX-License-Identifier: BSD-2-Clause-Patent
//! The shared-cache audit against the Python reference.
//!
//! `tests/corpus/cache-*.json` hold synthetic split caches built with the
//! repository's fixture builders (tests/test_route_a_*.py) and a richer
//! authored builder, plus seeded byte mutants of them, with what
//! `python3 scripts/sosetta.py cache-audit` reported for each: the whole
//! report for every base case, its SHA-256 for every mutant, and null where
//! the reference refused the input. Reports are compared without `decoder`,
//! which names the Rust decision tables instead of llvm-mc. Four frozen
//! mutants have explicit, byte-bound stricter-admission exceptions below:
//! malformed DICE and malformed unselected-image metadata needed to establish
//! shared tail-pool ownership. Protecting whole owned segments also changes
//! 151 accepted reports: 124 geometry-only and 27 capacity/retention changes.
//! A separate byte-bound fixture records exact reversible leaf/shape deltas;
//! every current value is checked before restoring the entire historical hash.
//! The historical corpus is unchanged. No Apple bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use sosetta_core::cache_audit::audit_cache;
use sosetta_core::dyld_cache::{Cache, CacheError};
use sosetta_core::json::Json;
use sosetta_core::sha256::sha256_hex;

const NAME: &str = "dyld_shared_cache_arm64e";

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect()
}

fn int(value: &Json) -> usize {
    match value {
        Json::Int(number) => usize::try_from(*number).unwrap(),
        other => panic!("not an integer: {other:?}"),
    }
}

fn list(value: Option<&Json>) -> &[Json] {
    match value {
        Some(Json::List(items)) => items,
        other => panic!("not a list: {other:?}"),
    }
}

fn text(value: Option<&Json>) -> &str {
    match value {
        Some(Json::Str(text)) => text,
        other => panic!("not a string: {other:?}"),
    }
}

/// A file set: suffix -> {size, chunks: [[offset, hex], ...]} (zero elsewhere).
fn file_set(spec: &Json) -> BTreeMap<String, Vec<u8>> {
    let Json::Object(files) = spec else { panic!("file set is not an object") };
    files.iter().map(|(suffix, file)| {
        let mut data = vec![0u8; int(file.get("size").unwrap())];
        for chunk in list(file.get("chunks")) {
            let [offset, bytes] = list(Some(chunk)) else { panic!("bad chunk") };
            let bytes = unhex(text(Some(bytes)));
            let offset = int(offset);
            data[offset..offset + bytes.len()].copy_from_slice(&bytes);
        }
        (suffix.clone(), data)
    }).collect()
}

fn audit(files: &BTreeMap<String, Vec<u8>>, images: Option<&[String]>, share_helpers: bool) -> Result<Json, CacheError> {
    let cache = Cache::load(NAME, |suffix| files.get(suffix).cloned()
        .ok_or_else(|| CacheError(format!("{NAME}{suffix}: no such file"))))?;
    let mut report = audit_cache(&cache, images, share_helpers)?;
    if let Json::Object(map) = &mut report {
        assert!(map.remove("decoder").is_some(), "the report names its decoder");
    }
    Ok(report)
}

/// The same audit with the files written to disk and opened (memory-mapped) by `Cache::open`.
fn audit_from_disk(files: &BTreeMap<String, Vec<u8>>, images: Option<&[String]>, share_helpers: bool,
                   directory: &Path) -> Result<Json, CacheError> {
    let _ = fs::remove_dir_all(directory);
    fs::create_dir_all(directory).unwrap();
    for (suffix, data) in files {
        fs::write(directory.join(format!("{NAME}{suffix}")), data).unwrap();
    }
    let mut report = audit_cache(&Cache::open(&directory.join(NAME))?, images, share_helpers)?;
    if let Json::Object(map) = &mut report {
        map.remove("decoder");
    }
    Ok(report)
}

fn child_pointer(parent: &str, key: &str) -> String {
    format!("{parent}/{}", key.replace('~', "~0").replace('/', "~1"))
}

/// Scalar values and container shapes are separate nodes. A newly added object
/// cannot conceal unchecked children: its exact keys and every leaf are checked.
/// A missing node differs from a present JSON null scalar.
fn flatten_report(value: &Json, path: &str, nodes: &mut BTreeMap<String, Json>) {
    let (kind, key, detail) = match value {
        Json::Object(map) => ("object", "keys", Json::List(map.keys().cloned().map(Json::Str).collect())),
        Json::List(items) => ("list", "length", Json::Int(items.len() as i128)),
        scalar => ("value", "value", scalar.clone()),
    };
    let shape = Json::Object(BTreeMap::from([
        ("kind".to_owned(), Json::Str(kind.to_owned())), (key.to_owned(), detail),
    ]));
    assert!(nodes.insert(path.to_owned(), shape).is_none(), "duplicate report path {path}");
    match value {
        Json::Object(map) => for (key, value) in map {
            flatten_report(value, &child_pointer(path, key), nodes);
        },
        Json::List(items) => for (index, value) in items.iter().enumerate() {
            flatten_report(value, &child_pointer(path, &index.to_string()), nodes);
        },
        _ => {},
    }
}

fn rebuild_report(nodes: &mut BTreeMap<String, Json>, path: &str) -> Json {
    let shape = nodes.remove(path).unwrap_or_else(|| panic!("missing restored node {path}"));
    let Json::Object(fields) = &shape else { panic!("invalid restored shape {path}") };
    assert_eq!(fields.len(), 2, "unexpected restored shape fields at {path}");
    match text(shape.get("kind")) {
        "object" => {
            let mut result = BTreeMap::new();
            for key in list(shape.get("keys")) {
                let key = text(Some(key));
                let value = rebuild_report(nodes, &child_pointer(path, key));
                assert!(result.insert(key.to_owned(), value).is_none(), "duplicate restored key {path}/{key}");
            }
            Json::Object(result)
        },
        "list" => Json::List((0..int(shape.get("length").unwrap()))
            .map(|index| rebuild_report(nodes, &child_pointer(path, &index.to_string()))).collect()),
        "value" => {
            let value = shape.get("value").unwrap();
            assert!(!matches!(value, Json::Object(_) | Json::List(_)), "subtree replacement at {path}");
            value.clone()
        },
        other => panic!("invalid restored node kind {other} at {path}"),
    }
}

fn reverse_pool_delta(report: &Json, delta: &Json, name: &str) -> Json {
    let mut nodes = BTreeMap::new();
    flatten_report(report, "", &mut nodes);
    let changes = list(delta.get("changes"));
    assert!(!changes.is_empty(), "{name}: empty pool delta");
    let mut paths = BTreeSet::new();
    // Check ALL current values and exact presence before altering any node.
    for change in changes {
        let path = text(change.get("path"));
        assert!(paths.insert(path), "{name}: duplicate delta path {path}");
        let before = change.get("before").expect("delta before state");
        let after = change.get("after").expect("delta after state");
        assert_ne!(before, after, "{name}: unchanged delta path {path}");
        let expected = if after == &Json::Null { None } else { Some(after) };
        assert_eq!(nodes.get(path), expected, "{name}: current pool delta does not match at {path}");
    }
    for change in changes {
        let path = text(change.get("path"));
        let before = change.get("before").unwrap();
        if before == &Json::Null {
            nodes.remove(path);
        } else {
            nodes.insert(path.to_owned(), before.clone());
        }
    }
    let restored = rebuild_report(&mut nodes, "");
    assert!(nodes.is_empty(), "{name}: orphan restored report nodes: {:?}", nodes.keys());
    restored
}

#[test]
fn cache_audit_matches_the_python_reference() {
    let disk = std::env::temp_dir().join(format!("sosetta-cache-corpus-{}", std::process::id()));
    let mut from_disk = 0;
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus");
    let pool_policy = Json::parse(&fs::read_to_string(directory.join("pool-ownership-tightening-v1.json")).unwrap()).unwrap();
    assert_eq!(text(pool_policy.get("schema")), "sosetta-pool-ownership-tightening-v1");
    let Some(Json::Object(deltas)) = pool_policy.get("deltas") else { panic!("missing pool deltas") };
    let mut pool_cases = BTreeMap::new();
    for case in list(pool_policy.get("cases")) {
        let name = text(case.get("name"));
        assert!(pool_cases.insert(name, case).is_none(), "duplicate pool case {name}");
    }
    assert_eq!(pool_cases.len(), 151);
    assert_eq!(deltas.len(), 27);
    let mut used_deltas = BTreeSet::new();
    let (mut geometry_changes, mut capacity_changes) = (0, 0);
    let mut corpora: Vec<_> = fs::read_dir(&directory).unwrap().map(|entry| entry.unwrap().path())
        .filter(|path| path.file_name().unwrap().to_string_lossy().starts_with("cache-")
            && path.extension().is_some_and(|extension| extension == "json"))
        .collect();
    corpora.sort();
    let (mut sets, mut cases) = (BTreeMap::new(), Vec::new());
    for path in &corpora {
        let raw = fs::read_to_string(path).unwrap();
        let filename = path.file_name().unwrap().to_str().unwrap();
        assert_eq!(sha256_hex(raw.as_bytes()), text(pool_policy.get("frozen_corpus_sha256").unwrap().get(filename)),
                   "the frozen corpus changed: {filename}");
        let corpus = Json::parse(&raw).unwrap();
        if let Some(Json::Object(found)) = corpus.get("sets") {
            for (name, spec) in found {
                sets.insert(name.clone(), file_set(spec));
            }
        }
        cases.extend(list(corpus.get("cases")).iter().cloned());
    }
    let (mut accepted, mut refused, mut tightened, mut failures) = (0, 0, 0, Vec::new());
    for case in &cases {
        let name = text(case.get("name"));
        let mut files = sets[text(case.get("set"))].clone();
        for patch in list(case.get("patches")) {
            let [suffix, offset, bytes] = list(Some(patch)) else { panic!("bad patch in {name}") };
            let (data, offset, bytes) = (files.get_mut(text(Some(suffix))).unwrap(), int(offset), unhex(text(Some(bytes))));
            data[offset..offset + bytes.len()].copy_from_slice(&bytes);
        }
        let images: Option<Vec<String>> = match case.get("images") {
            Some(Json::List(paths)) => Some(paths.iter().map(|path| text(Some(path)).to_owned()).collect()),
            _ => None,
        };
        let share_helpers = case.get("share_helpers") == Some(&Json::Bool(true));
        let result = audit(&files, images.as_deref(), share_helpers);
        if list(case.get("patches")).is_empty() {
            // Base cases also go through the file-backed reader the CLI uses.
            let mapped = audit_from_disk(&files, images.as_deref(), share_helpers, &disk);
            assert_eq!(mapped.as_ref().ok(), result.as_ref().ok(), "{name}: mapped and in-memory audits differ");
            assert_eq!(mapped.is_err(), result.is_err(), "{name}: mapped and in-memory audits differ");
            from_disk += 1;
        }
        // Explicit security tightenings, never regenerated reference answers.
        // Pool ownership now examines unselected images too: their malformed
        // metadata cannot establish the absence of declared data in zero tails.
        let stricter = match name {
            "rich-selected~2" => Some(("rich", true,
                r#"["/usr/lib/libtable.dylib", "/usr/lib/liblower.dylib", "/usr/lib/liblower.dylib"]"#,
                r#"[["", 8533, "d5"], ["", 15648, "00100000"]]"#,
                "8d0c43b8014ab841fc7773521f8d9e57bd836b1011cdbb731de79994b1d2105e",
                "/usr/lib/libexclusive.dylib: bad command size")),
            "split-unshared~2" => Some(("split", false,
                r#"["/usr/lib/libescape.dylib", "/usr/lib/liblower.dylib"]"#,
                r#"[[".01", 4424, "00100000"], [".01", 12744, "2b757372"], ["", 9209, "67"]]"#,
                "dfffdd3676612018bb772bcadf377d1cc9fbdf0f786ec2c585e04a9fd077ed4a",
                "/usr/lib/libexclusive.dylib: bad section table")),
            "split-unshared~3" => Some(("split", false,
                r#"["/usr/lib/libescape.dylib", "/usr/lib/liblower.dylib"]"#,
                r#"[[".01", 4320, "ffffffff"], ["", 5124, "08000000"], [".01", 8556, "f403cabd"]]"#,
                "e6df0ac290d896d4b224e4af41d337afd5f05d992b9e6588d793cb8cdee560c9",
                "/usr/lib/libexclusive.dylib: section leaves its segment")),
            "no-pool~9" => Some(("no-pool", true, "null",
                r#"[["", 12320, "29000000"], ["", 15664, "5c"], ["", 4151, "20"]]"#,
                "413e38e70e9da12cb8180bc71022be5efbbd1b69f60c59a011c9047424482f69",
                "/usr/lib/libescape.dylib: invalid or duplicate data-in-code command")),
            _ => None,
        };
        let agrees = if let Some((set, share, image_spec, patches, old_digest, reason)) = stricter {
            assert!(!pool_cases.contains_key(name), "{name}: rejection also has a pool delta");
            assert_eq!(text(case.get("set")), set);
            assert_eq!(share_helpers, share);
            assert_eq!(case.get("images"), Some(&Json::parse(image_spec).unwrap()));
            assert_eq!(case.get("patches"), Some(&Json::parse(patches).unwrap()));
            assert_eq!(text(case.get("report_sha256")), old_digest);
            assert!(case.get("expected").is_none());
            if name == "no-pool~9" {
                // LC_SEGMENT_64 became LC_DATA_IN_CODE but kept size 232.
                assert_eq!(&files[""][0x3020..0x3028], &[0x29, 0, 0, 0, 0xE8, 0, 0, 0]);
            }
            let correct_rejection = matches!(&result, Err(error) if error.0 == reason);
            refused += usize::from(correct_rejection);
            tightened += usize::from(correct_rejection);
            correct_rejection
        } else if let Some(change) = pool_cases.remove(name) {
            for key in ["name", "set", "images", "share_helpers", "patches"] {
                assert_eq!(change.get(key), case.get(key), "{name}: pool exception changed input {key}");
            }
            let Some(Json::Object(input_hashes)) = change.get("input_sha256") else { panic!("{name}: input hashes") };
            assert_eq!(input_hashes.len(), files.len(), "{name}: pool exception file count");
            for (suffix, data) in &files {
                assert_eq!(sha256_hex(data), text(input_hashes.get(suffix)), "{name}: pool exception bytes {suffix}");
            }
            let old_digest = match (case.get("expected"), case.get("report_sha256")) {
                (Some(expected @ Json::Object(_)), None) => sha256_hex(expected.pretty().as_bytes()),
                (None, Some(Json::Str(digest))) => digest.clone(),
                _ => panic!("{name}: a pool delta may only bind a historically accepted report"),
            };
            assert_eq!(text(change.get("old_report_sha256")), old_digest, "{name}: historical report binding");
            let delta_name = text(change.get("delta"));
            let delta = deltas.get(delta_name).unwrap_or_else(|| panic!("{name}: unknown delta {delta_name}"));
            used_deltas.insert(delta_name);
            match text(delta.get("category")) {
                "geometry_only" => geometry_changes += 1,
                "capacity_and_retention" => capacity_changes += 1,
                other => panic!("{name}: unknown pool delta category {other}"),
            }
            if let Ok(report) = &result {
                let restored = reverse_pool_delta(report, delta, name);
                accepted += 1;
                sha256_hex(restored.pretty().as_bytes()) == old_digest
            } else { false }
        } else { match (case.get("expected"), case.get("report_sha256"), &result) {
            (Some(Json::Null), None, Err(_)) => {
                refused += 1;
                true
            }
            (Some(expected @ Json::Object(_)), None, Ok(report)) => {
                accepted += 1;
                report == expected
            }
            (None, Some(Json::Str(digest)), Ok(report)) => {
                accepted += 1;
                &sha256_hex(report.pretty().as_bytes()) == digest
            }
            _ => false,
        }};
        if !agrees {
            failures.push(format!("{name}: {}", match &result {
                Ok(report) => report.compact().chars().take(400).collect::<String>(),
                Err(error) => format!("refused: {error}"),
            }));
        }
    }
    let _ = fs::remove_dir_all(&disk);
    assert!(from_disk >= 20, "only {from_disk} base cases were audited from disk");
    assert!(failures.is_empty(), "{} of {} cases differ from the reference:\n{}", failures.len(), cases.len(),
            failures.join("\n"));
    assert_eq!(tightened, 4, "the byte-bound stricter-admission cases lost coverage");
    assert!(pool_cases.is_empty(), "unused pool exceptions: {:?}", pool_cases.keys());
    assert_eq!(used_deltas.len(), deltas.len(), "unused pool delta profiles");
    assert_eq!((geometry_changes, capacity_changes), (124, 27));
    assert_eq!((cases.len(), accepted, refused), (462, 211, 251), "the corpus lost its coverage");
}

fn corpus_files(set: &str) -> BTreeMap<String, Vec<u8>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus/cache-fixtures.json");
    let corpus = Json::parse(&fs::read_to_string(&path).unwrap()).unwrap();
    let Some(Json::Object(sets)) = corpus.get("sets") else { panic!("missing sets") };
    file_set(&sets[set])
}

fn cache_of(files: &BTreeMap<String, Vec<u8>>) -> Cache {
    Cache::load(NAME, |suffix| files.get(suffix).cloned()
        .ok_or_else(|| CacheError(format!("{NAME}{suffix}: no such file")))).unwrap()
}

fn corpus_cache(set: &str) -> Cache {
    cache_of(&corpus_files(set))
}

fn member<'a>(value: &'a Json, path: &[&str]) -> &'a Json {
    path.iter().fold(value, |value, key| value.get(key).unwrap_or_else(|| panic!("no {key}")))
}

#[test]
fn post_riir_cache_audit_pools_no_byte_a_section_owns() {
    use sosetta_core::cache_audit::audit_cache_with_mode;
    use sosetta_core::dyld_cache::Image;
    use sosetta_core::stage2::PlanMode;

    let cache = corpus_cache("rich");
    let v1 = audit_cache(&cache, None, true).unwrap();
    let post = audit_cache_with_mode(&cache, None, true, PlanMode::PostRiir, sosetta_core::pacga::Policy::Reject).unwrap();
    assert!(int(member(&post, &["total_subcache_pool_bytes"])) > int(member(&v1, &["total_subcache_pool_bytes"])));

    // Every extra span lies in one image's segment and touches none of any image's sections:
    // in this set the image segments follow each other without padding.
    let images: Vec<Image> = cache.images.iter().map(|(address, path)| Image::parse(&cache, *address, path).unwrap()).collect();
    let (mut spans, mut extra) = (0, 0);
    let Json::Object(subcaches) = member(&post, &["subcaches"]) else { panic!("no subcaches") };
    for subcache in subcaches.values() {
        for span in list(subcache.get("spans")) {
            spans += 1;
            if span.get("section") == Some(&Json::Null) {
                continue; // the reference mapping-tail pool
            }
            extra += 1;
            let low = u64::from_str_radix(text(span.get("va")).trim_start_matches("0x"), 16).unwrap();
            let high = low + int(span.get("bytes").unwrap()) as u64;
            assert!(images.iter().any(|image| image.segments.iter()
                        .any(|(_, segment)| segment.vmaddr <= low && high <= segment.vmaddr + segment.vmsize)),
                    "span {low:#x}..{high:#x} is outside every image segment");
            for image in &images {
                for section in image.sections.iter().chain(&image.selector_sections) {
                    assert!(high <= section.addr || section.addr + section.size <= low,
                            "span {low:#x}..{high:#x} overlaps {}", section.name);
                }
            }
        }
    }
    assert!(extra >= 4 && spans > extra, "{extra} extra spans of {spans}");

    // libescape lets a reservation escape; no audited image has an open
    // store-exclusive, so the cache admits islands and libescape keeps its own.
    let domain = member(&post, &["exclusive_domain"]);
    assert_eq!(domain.compact(), r#"{"images_with_escapes": 1, "images_with_open_store_exclusives": 0, "islands_admitted": true, "islands_planned": true, "scope": "audited-images", "unaudited_images_qualified": false}"#);
    let escape = |report: &Json| list(report.get("images")).iter()
        .find(|image| text(image.get("path")) == "/usr/lib/libescape.dylib").unwrap().clone();
    assert_eq!(member(&escape(&v1), &["lowered", "by_rule"]).compact(), "{}");
    assert_eq!(member(&escape(&post), &["lowered", "by_rule"]).compact(), r#"{"ctz": 1, "fjcvtzs": 1}"#);
    // The default mode names the words it lowers, per image and for the cache;
    // the reference report keeps the layout of the Python record.
    assert!(member(&escape(&v1), &["lowered"]).get("unique_words").is_none() && v1.get("lowered_unique_words").is_none());
    let escape_post = escape(&post);
    let words = member(&escape_post, &["lowered", "unique_words"]);
    assert_eq!(list(words.get("FEAT_JSCVT")).len(), 1, "{}", words.compact());
    let cache_words = member(&post, &["lowered_unique_words"]);
    for (feature, image_words) in match words { Json::Object(map) => map, _ => panic!() } {
        for word in list(Some(image_words)) {
            assert!(list(cache_words.get(feature)).contains(word), "{feature} {}", word.compact());
        }
    }

    // liblower: red-zone stlur (tier 1), MTE irg, PACGA, an SVE word and hvc (unlowerable);
    // libexclusive: two sites inside its window; libescape: one.
    let tiers = member(&post, &["retained_runtime_tiers"]);
    assert_eq!(tiers.compact(), r#"{"architectural_unlowerable": 4, "exclusive_blocked": 3, "tier1_emulate_only": 1, "tier2_jit_eligible": 0}"#);
}

#[test]
fn post_riir_cache_audit_plans_no_island_when_an_escape_meets_an_open_store_exclusive() {
    use sosetta_core::cache_audit::audit_cache_with_mode;
    use sosetta_core::stage2::PlanMode;

    // In this set a declared root names libexclusive's store-exclusive, so it
    // may be entered with a reservation that libescape let go.
    let post = audit_cache_with_mode(&corpus_cache("exhausted"), None, true, PlanMode::PostRiir, sosetta_core::pacga::Policy::Reject).unwrap();
    let domain = member(&post, &["exclusive_domain"]);
    assert_eq!((domain.get("images_with_escapes"), domain.get("images_with_open_store_exclusives")),
               (Some(&Json::Int(1)), Some(&Json::Int(1))));
    assert_eq!((domain.get("islands_admitted"), domain.get("islands_planned")), (Some(&Json::Bool(false)), Some(&Json::Bool(false))));
    let Json::Object(subcaches) = member(&post, &["subcaches"]) else { panic!("no subcaches") };
    assert!(subcaches.values().all(|subcache| subcache.get("islands") == Some(&Json::Int(0))));
    let open = list(post.get("images")).iter()
        .find(|image| text(image.get("path")) == "/usr/lib/libexclusive.dylib").unwrap();
    assert_eq!(member(open, &["exclusive_state", "open_store_exclusive_records"]).compact(),
               r#"[{"at": "0x18000140c", "reason": "reachable from an entry without a load-exclusive", "va": "0x18000140c"}]"#);
}

#[test]
fn post_riir_cache_audit_accounts_for_every_edge_out_of_an_image() {
    use sosetta_core::cache_audit::audit_cache_with_mode;
    use sosetta_core::stage2::PlanMode;
    let post = |set: &str| audit_cache_with_mode(&corpus_cache(set), None, true, PlanMode::PostRiir, sosetta_core::pacga::Policy::Reject).unwrap();
    let proven = |report: &Json| list(report.get("images")).iter().map(|image| int(member(image, &["proven_instructions"]))).collect::<Vec<_>>();

    // test1 calls a function of test0 that test0's own proof holds: the edge closes.
    let closed = post("objc-cross-owner");
    assert_eq!(member(&closed, &["code_closure"]).get("edges_by_target").unwrap().compact(), r#"{"proven_code": 1}"#);
    assert_eq!(member(&closed, &["code_closure", "closed"]), &Json::Bool(true));

    // test0's only root branches into test1, which has no root there. The
    // reference audit, which knows no code outside the image, rejects the
    // root; with the cache's code ranges it is accepted, and the report says
    // that the address it relies on is proven by nobody.
    let reference = audit_cache(&corpus_cache("driver-chain"), None, true).unwrap();
    assert!(reference.get("code_closure").is_none());
    assert_eq!(proven(&reference), [0, 0, 0]);
    let open = post("driver-chain");
    assert_eq!(proven(&open), [1, 0, 0]);
    let closure = member(&open, &["code_closure"]);
    assert_eq!((closure.get("open_edges"), closure.get("closed")), (Some(&Json::Int(1)), Some(&Json::Bool(false))));
    assert_eq!(member(closure, &["open_edge_records"]).compact(),
               r#"[{"from": "/usr/lib/test0.dylib", "kind": "not_proven_by_its_image", "owner": "/usr/lib/test1.dylib", "target": "0x180001100"}]"#);
}


#[test]
fn post_riir_cache_code_ranges_exclude_declared_data_in_code() {
    use sosetta_core::cache_audit::{audit_cache_with_mode, cache_code_ranges};
    use sosetta_core::stage2::PlanMode;

    let mut files = corpus_files("rich");
    let main = files.get_mut("").unwrap();
    let command = 0x1020 + u32::from_le_bytes(main[0x1014..0x1018].try_into().unwrap()) as usize;
    assert_eq!(command, 0x1230);
    main[0x1010..0x1014].copy_from_slice(&5u32.to_le_bytes());
    main[0x1014..0x1018].copy_from_slice(&((command + 16 - 0x1020) as u32).to_le_bytes());
    main[command..command + 4].copy_from_slice(&0x29u32.to_le_bytes()); // LC_DATA_IN_CODE
    main[command + 4..command + 8].copy_from_slice(&16u32.to_le_bytes());
    main[command + 8..command + 12].copy_from_slice(&0xF00u32.to_le_bytes());
    main[command + 12..command + 16].copy_from_slice(&8u32.to_le_bytes());
    // Entry offset 0x404 relative to Mach-O header at 0x1000 -> VA 0x180000404.
    main[0x8F00..0x8F04].copy_from_slice(&0x404u32.to_le_bytes());
    main[0x8F04..0x8F06].copy_from_slice(&4u16.to_le_bytes());
    main[0x8F06..0x8F08].copy_from_slice(&1u16.to_le_bytes());

    let cache = cache_of(&files);
    let ranges = cache_code_ranges(&cache).unwrap();
    assert!(!ranges.iter().any(|&(low, high)| low <= 0x1_8000_0404 && 0x1_8000_0404 < high),
            "DICE word remained inside cache_code_ranges: {ranges:?}");
    let v1 = audit_cache(&cache, Some(&["/usr/lib/liblower.dylib".into()]), true).unwrap();
    let post = audit_cache_with_mode(&cache, Some(&["/usr/lib/liblower.dylib".into()]), true,
                                     PlanMode::PostRiir, sosetta_core::pacga::Policy::Reject).unwrap();
    assert_eq!(member(&list(post.get("images"))[0], &["proven_instructions"]),
               member(&list(v1.get("images"))[0], &["proven_instructions"]),
               "PostRiir coverage admitted a tentative root falling into DICE data");
}

/// All spans of a cache's files, as `subcache_pools` returns them.
fn spans(cache: &Cache) -> Vec<(String, u64, u64)> {
    sosetta_core::cache_audit::subcache_pools(cache).unwrap().into_iter().flatten()
        .filter_map(|(pool, label)| label.map(|label| (label, pool.vmaddr, pool.size))).collect()
}

#[test]
fn a_zero_filled_image_segment_tail_is_not_a_primary_pool() {
    for (address, size) in [(0x1_8000_4000u64, 0x3000u64), (0x1_7FFF_F000, 0x9000)] {
        let mut files = corpus_files("rich");
        assert!(sosetta_core::cache_audit::subcache_pool(&cache_of(&files), 0).unwrap().is_some());
        // No DICE or non-zero bytes mark this extent. The unselected last
        // image's segment still owns it, even if it starts before this RX
        // mapping or ends beyond it. Its existing sections remain contained.
        let main = files.get_mut("").unwrap();
        main[0x5020 + 24..0x5020 + 32].copy_from_slice(&address.to_le_bytes());
        for field in [32, 48] {
            main[0x5020 + field..0x5020 + field + 8].copy_from_slice(&size.to_le_bytes());
        }
        assert!(main[0x6000..0x8000].iter().all(|&byte| byte == 0));
        let cache = cache_of(&files);
        assert!(sosetta_core::cache_audit::subcache_pool(&cache, 0).unwrap().is_none(),
                "a zero-filled segment was mistaken for writable tail padding");
    }
}

#[test]
fn a_code_gap_cannot_borrow_bytes_of_another_images_segment() {
    let mut files = corpus_files("rich");
    // liblower has zero padding after __text. Make the already-declared
    // libtable segment also own that padding, without adding any nonzero
    // bytes there. Its existing sections remain inside its enlarged segment.
    let main = files.get_mut("").unwrap();
    main[0x5020 + 24..0x5020 + 32].copy_from_slice(&0x1_8000_0500u64.to_le_bytes());
    main[0x5020 + 32..0x5020 + 40].copy_from_slice(&0x4B00u64.to_le_bytes());
    let pools = spans(&cache_of(&files));
    assert!(!pools.iter().any(|(_, start, size)| *start < 0x1_8000_0C00 && 0x1_8000_0500 < start + size),
            "an after-code pool overlaps another image's zero-valued ownership: {pools:?}");
}

#[test]
fn a_code_gap_cannot_borrow_its_own_images_other_segment() {
    let mut files = corpus_files("rich");
    let main = files.get_mut("").unwrap();
    // A section-free metadata segment of liblower owns part of its __TEXT
    // gap. Only that exact __TEXT segment may lend its padding to the pool;
    // sharing an image identity does not make another segment disposable.
    main[0x1010..0x1014].copy_from_slice(&5u32.to_le_bytes());
    main[0x1014..0x1018].copy_from_slice(&0x258u32.to_le_bytes());
    let command = 0x1230;
    main[command..command + 72].fill(0);
    main[command..command + 4].copy_from_slice(&0x19u32.to_le_bytes());
    main[command + 4..command + 8].copy_from_slice(&72u32.to_le_bytes());
    main[command + 8..command + 19].copy_from_slice(b"__ZERO_META");
    for (field, value) in [(24, 0x1_8000_0600u64), (32, 0x100), (40, 0x1600), (48, 0x100)] {
        main[command + field..command + field + 8].copy_from_slice(&value.to_le_bytes());
    }
    let pools = spans(&cache_of(&files));
    assert!(!pools.iter().any(|(_, start, size)| *start < 0x1_8000_0700 && 0x1_8000_0600 < start + size),
            "an after-code pool overlaps another segment of its own image: {pools:?}");
}

#[test]
fn zero_valued_slide_metadata_is_neither_tail_nor_after_code_padding() {
    let original = corpus_files("rich");
    let targets = cache_of(&original).slide_targets().unwrap();
    for (offset, size) in [(0x1300usize, 0x900u64), (0x7F00, 0x100)] {
        let mut files = original.clone();
        let main = files.get_mut("").unwrap();
        // Keep the valid v5 header/page starts and reserve its declared full
        // extent. In the first case its zero tail enters an after-code gap;
        // in the second it reaches the RX mapping's last byte.
        main.copy_within(0xA100..0xA200, offset);
        main[0x618..0x620].copy_from_slice(&(offset as u64).to_le_bytes());
        main[0x620..0x628].copy_from_slice(&size.to_le_bytes());
        let cache = cache_of(&files);
        assert_eq!(cache.slide_targets().unwrap(), targets, "the metadata must remain valid");
        if offset == 0x1300 {
            assert!(!spans(&cache).iter().any(|(_, start, size)| *start < 0x1_8000_0C00 && 0x1_8000_0470 < start + size),
                    "an after-code pool borrowed declared slide-info bytes");
        }
        if offset == 0x7F00 {
            assert!(sosetta_core::cache_audit::subcache_pool(&cache, 0).unwrap().is_none(),
                    "the slide-info range's zero tail was mistaken for padding");
        }
    }
}

#[test]
fn a_potentially_writable_rx_mapping_is_not_an_island_pool() {
    let mut files = corpus_files("rich");
    files.get_mut("").unwrap()[0x218..0x21C].copy_from_slice(&7u32.to_le_bytes());
    let cache = cache_of(&files);
    assert!(sosetta_core::cache_audit::subcache_pool(&cache, 0).unwrap().is_none());
    assert!(sosetta_core::cache_audit::subcache_pools(&cache).unwrap().iter().all(Vec::is_empty));
}

#[test]
fn zero_bytes_between_image_segments_do_not_establish_padding_ownership() {
    // liblower's __TEXT is 0x180000000+0x1000 and its last section ends at 0xd64.
    // A real cache ends a segment with its last section and pads to the next
    // image; shrink the segment to 0xe00 to leave such padding before libexclusive.
    let mut files = corpus_files("rich");
    let before = spans(&cache_of(&files));
    let command: Vec<u8> = [b"__TEXT\0\0\0\0\0\0\0\0\0\0".as_slice(), &0x1_8000_0000u64.to_le_bytes(), &0x1000u64.to_le_bytes()].concat();
    let main = files.get_mut("").unwrap();
    let at = main.windows(command.len()).position(|window| window == command).expect("liblower's segment command");
    assert_eq!(main.windows(command.len()).filter(|window| *window == command).count(), 1);
    main[at + 24..at + 32].copy_from_slice(&0xE00u64.to_le_bytes());
    let padded = spans(&cache_of(&files));
    // Two images bound these all-zero bytes but do not own them. Unparsed
    // cache tables can have zero entries too, so no extra pool is admitted.
    assert_eq!(padded, before);

    // One non-zero byte in the padding: it may be something of the cache's own, so none of it is taken.
    let (file, offset, _) = cache_of(&files).locate(0x1_8000_0F00).unwrap();
    assert_eq!(file, 0);
    files.get_mut("").unwrap()[offset as usize] = 1;
    assert_eq!(spans(&cache_of(&files)), before);
}

#[test]
fn cache_audit_counts_pacga_as_lowered_under_the_qarma5_policy() {
    use sosetta_core::cache_audit::audit_cache_with_mode;
    use sosetta_core::pacga::Policy;
    use sosetta_core::stage2::PlanMode;

    let cache = corpus_cache("rich");
    let image = |report: &Json| list(report.get("images")).iter()
        .find(|image| text(image.get("path")) == "/usr/lib/liblower.dylib").unwrap().clone();
    let reject = audit_cache_with_mode(&cache, None, true, PlanMode::ReferenceV1, Policy::Reject).unwrap();
    let qarma = audit_cache_with_mode(&cache, None, true, PlanMode::ReferenceV1, Policy::Qarma5Svc).unwrap();
    assert_eq!(reject, audit_cache(&cache, None, true).unwrap());
    assert_eq!((text(reject.get("pacga_policy")), text(qarma.get("pacga_policy"))), ("reject", "qarma5-svc-v1"));
    // liblower's one PACGA is retained under reject and becomes its SVC, an equal-width edit, under the ABI.
    let (before, after) = (image(&reject), image(&qarma));
    assert_eq!(int(member(&after, &["equal_width_edits"])), int(member(&before, &["equal_width_edits"])) + 1);
    let pauth = |image: &Json| list(image.get("retained")).iter().any(|group| text(group.get("feature")) == "FEAT_PAuth");
    assert!(pauth(&before) && !pauth(&after));
}
