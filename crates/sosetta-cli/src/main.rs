// SPDX-License-Identifier: AGPL-3.0-only
//! Single native Rust binary for Sosetta (Snapdragon Rosetta) static Mach-O /
//! dyld_shared_cache translation, verification, and AArch64 real-time runtime
//! benchmarking.

mod json;
mod cache_output;
mod cache_trim;
mod macho_rt;
mod publication;
mod rt_bench;

use sosetta_core::cache;
use sosetta_core::{cache_audit, dyld_cache};
use sosetta_core::macho;
use sosetta_core::sha256::sha256_hex;
use sosetta_core::json::Json;
use sosetta_core::stage2::{self, PlanMode, RetainedPolicy};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "sosetta {} — Snapdragon 870 sparse static translator\n\
         \n\
         USAGE:\n\
           sosetta targets\n\
           sosetta audit --target sm8250-kryo585 --input <path> [--report <json>] [--strict] [--share-helpers]\n\
                         [--legacy-v1]\n\
           sosetta translate --target sm8250-kryo585 --plain-pointer-abi --input <path> --output <path>\n\
                             --report <json> [--retained report|reject] [--universal-slice]\n\
                             [--strip-cms-to-adhoc] [--share-helpers] [--apple-trust-cache <im4p>]...\n\
                             [--pacga-policy reject|qarma5-svc-v1 [--pacga-kernel <kernel>]]\n\
                             [--platform-identifier N] [--hardened-runtime|--no-hardened-runtime]\n\
                             [--legacy-v1]\n\
           sosetta verify --target sm8250-kryo585 --plain-pointer-abi --original <path> --translated <path>\n\
                          --report <json> [--retained report|reject] [--universal-slice]\n\
                          [--strip-cms-to-adhoc] [--share-helpers] [--legacy-v1]\n\
           sosetta cache-audit --target sm8250-kryo585 --cache <main-cache>\n\
                               [--image <install-name>]... [--share-helpers|--no-share-helpers]\n\
                               [--pacga-policy reject|qarma5-svc-v1] [--legacy-v1] [--report <json>]\n\
           sosetta cache-translate --cache <main-cache> [--output-dir <dir>]\n\
                                   [--image <install-name>]... [--share-helpers]\n\
                                   [--apply-pauth] [--report <json>] [--complete-cache]\n\
                                   [--leave-unproven-pac] [--preserve-unsealed-fips]\n\
                                   [--threads <N>]\n\
                                   [--pacga-policy reject|qarma5-svc-v1 [--pacga-kernel <kernel>]]\n\
           sosetta cache-cut --cache <dir> --plan <json> [--program <path>]... [--image <name>]... [--without-lazy <name>]...\n\
                             [--report-sizes] [--report-sizes-json <json>]\n\
           sosetta cache-seal --cache <dir> [--translated <dir>] --plan <json> --output <dir> --report <json> [--threads <N>]\n\
           sosetta cache-soft-links --cache <dir> --plan <json> [--program <path>]... [--image <name>]... [--without-lazy <name>]... [--json]\n\
           sosetta build-macho-rt --output <dir> [--jobs N] [--sosetta-root <dir>]\n\
           sosetta build-macho-rt --inspect-object <obj> [--name <member>]\n\
           sosetta build-macho-rt --pack-archive <out.a> (--member <name>=<obj> | --raw-member <name>=<file>:<syms>)...\n\
           sosetta targets-path [--sosetta-root <dir>]\n\
           sosetta include-dir [--sosetta-root <dir>]\n\
           sosetta paths [--sosetta-root <dir>]\n\
           sosetta aot-cache-key --target sm8250-kryo585 (--cdhash <hex> | --input <macho>)\n\
                                 [--abi-rev <rev>] [--policy <policy>] [--universal-slice]\n\
                                 [--db-root <dir>] [--raw-path]\n\
           sosetta lower --target sm8250-kryo585 [--site-va VA --pool-va VA --pool-bytes N] < words\n\
           sosetta classify --target sm8250-kryo585 < words\n\
           sosetta rt-bench [--tier1-iters N] [--tier2-iters N]\n\
         \n\
         --legacy-v1 plans as the retired Python reference did: any escape of a live\n\
         reservation blocks every island of the image, and the one pool is the segment tail.\n\
         \n\
        ",
        env!("CARGO_PKG_VERSION")
    );
    process::exit(2);
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> String {
    *i += 1;
    if *i >= args.len() {
        eprintln!("missing value for {}", flag);
        process::exit(2);
    }
    args[*i].clone()
}

/// Options shared by audit, translate and verify, parsed as the Python CLI parses them.
#[derive(Default)]
struct Options {
    target: Option<String>,
    input: Option<String>,
    output: Option<String>,
    page_edits: Option<String>,
    page_patch_bundle: Option<String>,
    page_patch_key_file: Option<String>,
    page_patch_target_cpu: Option<u32>,
    page_patch_abi_rev: Option<u32>,
    report: Option<String>,
    original: Option<String>,
    translated: Option<String>,
    caches: Vec<String>,
    strict: bool,
    plain_pointer_abi: bool,
    universal_slice: bool,
    strip_cms_to_adhoc: bool,
    share_helpers: bool,
    retained: Option<RetainedPolicy>,
    pacga_policy: Option<sosetta_core::pacga::Policy>,
    pacga_kernel: Option<String>,
    platform_identifier: Option<u8>,
    hardened_runtime: Option<bool>,
    legacy_v1: bool,
}

fn parse_options(command: &str, args: &[String]) -> Result<Options, String> {
    let mut options = Options::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => options.target = Some(next_arg(args, &mut i, "--target")),
            "--input" => options.input = Some(next_arg(args, &mut i, "--input")),
            "--output" if command == "translate" => options.output = Some(next_arg(args, &mut i, "--output")),
            "--page-edits" if command == "translate" => options.page_edits = Some(next_arg(args, &mut i, "--page-edits")),
            "--page-patch-bundle" if command == "translate" => options.page_patch_bundle = Some(next_arg(args, &mut i, "--page-patch-bundle")),
            "--page-patch-key-file" if command == "translate" => options.page_patch_key_file = Some(next_arg(args, &mut i, "--page-patch-key-file")),
            "--page-patch-target-cpu" if command == "translate" => options.page_patch_target_cpu = Some(parse_u32_arg(&next_arg(args, &mut i, "--page-patch-target-cpu"), "--page-patch-target-cpu")?),
            "--page-patch-abi-rev" if command == "translate" => options.page_patch_abi_rev = Some(parse_u32_arg(&next_arg(args, &mut i, "--page-patch-abi-rev"), "--page-patch-abi-rev")?),
            "--report" => options.report = Some(next_arg(args, &mut i, "--report")),
            "--original" if command == "verify" => options.original = Some(next_arg(args, &mut i, "--original")),
            "--translated" if command == "verify" => options.translated = Some(next_arg(args, &mut i, "--translated")),
            "--apple-trust-cache" if command == "translate" => options.caches.push(next_arg(args, &mut i, "--apple-trust-cache")),
            "--strict" if command == "audit" => options.strict = true,
            "--plain-pointer-abi" if command != "audit" => options.plain_pointer_abi = true,
            "--universal-slice" if command != "audit" => options.universal_slice = true,
            "--strip-cms-to-adhoc" if command != "audit" => options.strip_cms_to_adhoc = true,
            "--share-helpers" => options.share_helpers = true,
            "--legacy-v1" => options.legacy_v1 = true,
            "--pacga-policy" => {
                options.pacga_policy = Some(sosetta_core::pacga::Policy::parse(&next_arg(args, &mut i, "--pacga-policy"))?);
            }
            "--pacga-kernel" if command != "audit" => options.pacga_kernel = Some(next_arg(args, &mut i, "--pacga-kernel")),
            "--platform-identifier" if command != "audit" => {
                let value = next_arg(args, &mut i, "--platform-identifier");
                options.platform_identifier = Some(value.parse().map_err(|_| "platform identifier must fit one byte".to_owned())?);
            }
            "--hardened-runtime" if command != "audit" => options.hardened_runtime = Some(true),
            "--no-hardened-runtime" if command != "audit" => options.hardened_runtime = Some(false),
            "--retained" if command != "audit" => {
                let value = next_arg(args, &mut i, "--retained");
                options.retained = Some(match value.as_str() {
                    "report" => RetainedPolicy::Report,
                    "reject" => RetainedPolicy::Reject,
                    _ => return Err(format!("invalid --retained value: {value}")),
                });
            }
            other => return Err(format!("unknown {command} argument: {other}")),
        }
        i += 1;
    }
    match options.target.as_deref() {
        Some(name) => {
            sosetta_core::target::load(name)?;
        }
        None => return Err(format!("{command} requires --target")),
    }
    if command != "audit" && !options.plain_pointer_abi {
        return Err(format!("{command} requires --plain-pointer-abi"));
    }
    Ok(options)
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|error| format!("{path}: {error}"))
}

/// Write a new file; an existing one is never replaced.
fn write_new(path: &str, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(path)
        .map_err(|error| format!("{path}: {error}"))?;
    file.write_all(bytes).map_err(|error| format!("{path}: {error}"))
}

fn file_name(path: &str) -> String {
    Path::new(path).file_name().map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

/// The arm64e slice of a universal file, or the input when it is already thin.
fn thin(data: &[u8]) -> Result<(Vec<u8>, Json), String> {
    let (slice, fat) = macho::thin_arm64e(data).map_err(|error| error.to_string())?;
    let fat = fat.map_or(Json::Null, |fat| Json::object()
        .with("offset", fat.offset).with("bytes", fat.bytes).with("cpu_subtype", sosetta_core::json::hex(fat.cpu_subtype))
        .with("container_sha256", sha256_hex(data)));
    Ok((slice.to_vec(), fat))
}

fn summary(section: &Json) -> Json {
    let retained = match section.get("retained") {
        Some(Json::List(groups)) => Json::Object(groups.iter().filter_map(|group| match (group.get("feature"), group.get("sites")) {
            (Some(Json::Str(feature)), Some(sites)) => Some((feature.clone(), sites.clone())),
            _ => None,
        }).collect()),
        _ => Json::object(),
    };
    let field = |path: &[&str]| path.iter().try_fold(section, |value, key| value.get(key)).cloned().unwrap_or(Json::Null);
    Json::object()
        .with("target", field(&["target", "name"]))
        .with("proven", field(&["proof", "proven_instructions"]))
        .with("lowered", field(&["lowered", "by_rule"]))
        .with("retained", retained)
        .with("native_on_target", field(&["native_on_target"]))
}

fn cmd_targets() -> Result<i32, String> {
    let catalog = sosetta_core::target::catalog_from(sosetta_core::target::CATALOG)?;
    let section = Json::Object(catalog.iter().map(|(name, target)| (name.clone(), target.summary())).collect());
    println!("{}", section.pretty());
    Ok(0)
}

fn cmd_audit(args: &[String]) -> Result<i32, String> {
    let options = parse_options("audit", args)?;
    let input = options.input.ok_or("audit requires --input")?;
    let (data, fat) = thin(&read(&input)?)?;
    let policy = options.pacga_policy.unwrap_or(sosetta_core::pacga::Policy::Reject);
    let mode = if options.legacy_v1 { PlanMode::ReferenceV1 } else { PlanMode::PostRiir };
    let mut report = stage2::audit_with_mode(&data, options.share_helpers, policy, mode).map_err(|error| error.to_string())?;
    report.set("input_name", file_name(&input));
    report.set("universal_slice", fat.clone());
    let section = report.get("sosetta").cloned().unwrap_or(Json::Null);
    match &options.report {
        Some(path) => {
            write_new(path, (report.pretty() + "\n").as_bytes())?;
            println!("{}", summary(&section).compact());
        }
        None => println!("{}", report.pretty()),
    }
    let native = section.get("native_on_target") == Some(&Json::Bool(true));
    Ok(if options.strict && !native { 2 } else { 0 })
}

fn translated(options: &Options, input: &str) -> Result<(Vec<u8>, Json, Json, sosetta_core::stage2::PageEditList), String> {
    let raw = read(input)?;
    let (data, fat) = if options.universal_slice { thin(&raw)? } else { (raw, Json::Null) };
    let stage1 = sosetta_core::stage1::Options {
        policy: options.pacga_policy,
        pacga_kernel: options.pacga_kernel.as_deref().map(read).transpose()?,
        platform_identifier: options.platform_identifier,
        hardened_runtime: options.hardened_runtime,
    };
    let mode = if options.legacy_v1 { PlanMode::ReferenceV1 } else { PlanMode::PostRiir };
    let (output, report, page_edits) = stage2::translate_with_page_edits(&data, options.retained.unwrap_or(RetainedPolicy::Report),
                                                                            options.share_helpers, options.strip_cms_to_adhoc, &stage1, mode)
        .map_err(|error| error.to_string())?;
    Ok((output, report, fat, page_edits))
}

fn parse_u32_arg(raw: &str, flag: &str) -> Result<u32, String> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).map_err(|_| format!("invalid hex value for {flag}: {raw}"))
    } else {
        raw.parse::<u32>().map_err(|_| format!("invalid integer value for {flag}: {raw}"))
    }
}

fn decode_cdhash20(hex: &str) -> Result<[u8; 20], String> {
    let bytes = hex.as_bytes();
    if bytes.len() != 40 {
        return Err(format!("expected 40-char hex CDHash, got {} chars", bytes.len()));
    }
    let nibble = |b: u8| -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(format!("invalid hex digit in CDHash: {hex}")),
        }
    };
    let mut out = [0u8; 20];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (nibble(bytes[i * 2])? << 4) | nibble(bytes[i * 2 + 1])?;
    }
    Ok(out)
}

fn pack_sosp_bundle(
    page_edits: &sosetta_core::stage2::PageEditList,
    fat: &Json,
    options: &Options,
) -> Result<Vec<u8>, String> {
    use sosetta_core::page_patch::{encode_bundle, PagePatchEntry, PagePatchHeader, ENTRY_LEN, FORMAT_VERSION, HEADER_LEN};

    let key_path = options.page_patch_key_file.clone()
        .or_else(|| std::env::var("SOSETTA_PAGE_PATCH_KEY_FILE").ok())
        .ok_or("translate --page-patch-bundle requires --page-patch-key-file or SOSETTA_PAGE_PATCH_KEY_FILE")?;
    let key = read(&key_path)?;
    if key.is_empty() {
        return Err(format!("page-patch HMAC key file is empty: {key_path}"));
    }
    let cdhash = decode_cdhash20(&page_edits.original_cdhash)?;
    let slice_offset = match fat.get("offset") {
        Some(Json::Int(v)) if *v >= 0 => *v as u64,
        _ => 0,
    };
    let target_cpu_id = options.page_patch_target_cpu.unwrap_or(0x0100_000c);
    let translator_abi_rev = options.page_patch_abi_rev.unwrap_or(1);

    let mut entries: Vec<PagePatchEntry> = page_edits.edits.iter().map(|e| PagePatchEntry {
        page_index: e.page_index,
        offset: e.offset,
        original_word: e.original_word,
        new_word: e.new_word,
    }).collect();
    entries.sort_by_key(|e| (e.page_index, e.offset));

    let hdr = PagePatchHeader {
        version: FORMAT_VERSION,
        page_size: page_edits.page_size,
        code_limit: page_edits.code_limit,
        target_cpu_id,
        translator_abi_rev,
        original_cdhash: cdhash,
        slice_offset,
        edit_count: entries.len() as u32,
        tag: [0u8; 32],
    };
    let mut out = vec![0u8; HEADER_LEN + entries.len() * ENTRY_LEN];
    let written = encode_bundle(&hdr, &entries, &key, &mut out)
        .map_err(|e| format!("SOSP bundle encode failed: {e:?}"))?;
    out.truncate(written);
    Ok(out)
}

fn cmd_translate(args: &[String]) -> Result<i32, String> {
    let options = parse_options("translate", args)?;
    let input = options.input.clone().ok_or("translate requires --input")?;
    let output = options.output.clone().ok_or("translate requires --output")?;
    let report_path = options.report.clone().ok_or("translate requires --report")?;
    let publication = publication::OutputPair::prepare(
        Path::new(&input), Path::new(&output), Path::new(&report_path),
    )?;
    let (image, mut report, fat, page_edits) = translated(&options, &input)?;
    let caches: Vec<(String, Vec<u8>)> = options.caches.iter()
        .map(|path| read(path).map(|bytes| (file_name(path), bytes))).collect::<Result<_, _>>()?;
    sosetta_core::trust::add_trust_entry(&mut report, &caches)?;
    report.set("input_name", file_name(&input));
    report.set("output_name", file_name(&output));
    report.set("universal_slice", fat.clone());
    publication.finish(&image, (report.pretty() + "\n").as_bytes())?;
    if let Some(path) = options.page_edits.as_deref() {
        write_new(path, (page_edits.to_json().pretty() + "\n").as_bytes())?;
    }
    if let Some(path) = options.page_patch_bundle.as_deref() {
        let bundle = pack_sosp_bundle(&page_edits, &fat, &options)?;
        write_new(path, &bundle)?;
    }
    let section = report.get("sosetta").cloned().unwrap_or(Json::Null);
    let mut line = summary(&section);
    for key in ["instruction_edits", "output_sha256", "cdhash", "os_boot_verified"] {
        line.set(key, report.get(key).cloned().unwrap_or(Json::Null));
    }
    println!("{}", line.compact());
    Ok(0)
}

/// Translation is a pure function of the input, the options and the sources,
/// so recomputing it is the complete check of a stored result.
fn cmd_verify(args: &[String]) -> Result<i32, String> {
    let options = parse_options("verify", args)?;
    let original = options.original.clone().ok_or("verify requires --original")?;
    let stored = read(options.translated.as_deref().ok_or("verify requires --translated")?)?;
    let recorded = String::from_utf8(read(options.report.as_deref().ok_or("verify requires --report")?)?)
        .map_err(|_| "the report is not UTF-8".to_owned())?;
    let recorded = Json::parse(&recorded).map_err(|error| format!("the report is not JSON: {error}"))?;
    let (output, report, _, _) = translated(&options, &original)?;
    let same = |key: &str| recorded.get(key) == report.get(key);
    let checks = Json::object()
        .with("image_identical", output == stored)
        .with("output_sha256", same("output_sha256"))
        .with("cdhash", same("cdhash"))
        .with("sosetta", same("sosetta"));
    let verified = matches!(&checks, Json::Object(map) if map.values().all(|value| *value == Json::Bool(true)));
    println!("{}", Json::object().with("verified", verified).with("checks", checks)
        .with("output_sha256", report.get("output_sha256").cloned().unwrap_or(Json::Null)).compact());
    Ok(if verified { 0 } else { 2 })
}

/// `sosetta lower`: the lowering of each word read from standard input (one
/// hexadecimal or decimal word per line), with its island placed for a site at
/// `--site-va` in a pool at `--pool-va` of `--pool-bytes`, as JSON lines. The
/// probe harnesses execute these sequences against the original instructions.
/// The whole-ISA verdict of each word read from stdin, one JSON line per word:
/// status, name, and the missing feature or the runtime requirement.
fn cmd_classify(args: &[String]) -> Result<i32, String> {
    if args != ["--target", "sm8250-kryo585"] {
        return Err("classify requires --target sm8250-kryo585".into());
    }
    sosetta_core::target::load("sm8250-kryo585")?;
    let mut input = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).map_err(|error| error.to_string())?;
    for line in input.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parsed = match line.strip_prefix("0x") {
            Some(digits) => u32::from_str_radix(digits, 16),
            None => line.parse(),
        };
        let word = parsed.map_err(|_| format!("not a 32-bit word: {line}"))?;
        let verdict = sosetta_core::verdict::classify(word);
        let optional = |value: Option<&str>| value.map_or(Json::Null, Json::from);
        println!("{}", Json::object()
            .with("word", format!("{word:#010x}"))
            .with("status", verdict.status.name())
            .with("name", verdict.name.as_str())
            .with("feature", optional(verdict.feature))
            .with("requires", optional(verdict.requires))
            .compact());
    }
    Ok(0)
}

fn cmd_lower(args: &[String]) -> Result<i32, String> {
    use sosetta_core::islands::{Allocator, Pool};
    use sosetta_core::json::hex;
    use sosetta_core::rules::{lower_sm8250, shared_helper_slice, LoweringKind, FRAME};
    let (mut target, mut site, mut pool_va, mut pool_bytes) = (None, 0u64, 0u64, 0u64);
    let number = |text: &str| -> Result<u64, String> {
        let parsed = match text.strip_prefix("0x") {
            Some(digits) => u64::from_str_radix(digits, 16),
            None => text.parse(),
        };
        parsed.map_err(|_| format!("not a number: {text}"))
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => target = Some(next_arg(args, &mut i, "--target")),
            "--site-va" => site = number(&next_arg(args, &mut i, "--site-va"))?,
            "--pool-va" => pool_va = number(&next_arg(args, &mut i, "--pool-va"))?,
            "--pool-bytes" => pool_bytes = number(&next_arg(args, &mut i, "--pool-bytes"))?,
            other => return Err(format!("unknown lower argument: {other}")),
        }
        i += 1;
    }
    if target.as_deref() != Some("sm8250-kryo585") {
        return Err("lower requires --target sm8250-kryo585".into());
    }
    let pool = || Pool { segment: "probe".into(), vmaddr: pool_va, fileoff: 0, size: pool_bytes };
    let words = |list: &[u32]| Json::List(list.iter().map(|&word| Json::from(format!("{word:#010x}"))).collect());
    let mut input = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).map_err(|error| error.to_string())?;
    for line in input.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let word = u32::try_from(number(line)?).map_err(|_| format!("not a 32-bit word: {line}"))?;
        let mut entry = Json::object().with("word", format!("{word:#010x}"));
        match lower_sm8250(word) {
            Err(reason) => {
                entry.set("reject", reason.as_str());
            }
            Ok(None) => {
                entry.set("lowering", Json::Null);
            }
            Ok(Some(lowering)) => {
                let kind = if lowering.kind == LoweringKind::Inline { "inline" } else { "island" };
                let body = lowering.words().map_err(|error| error.as_str().to_owned())?;
                entry.set("lowering", Json::object().with("rule", lowering.rule).with("feature", lowering.feature)
                    .with("kind", kind).with("strategy", lowering.strategy)
                    .with("stack_bytes", lowering.stack_bytes).with("words", words(body)));
                if lowering.kind == LoweringKind::Island && pool_bytes != 0 {
                    let placed = Allocator::new(Some(pool())).place(site, body).map_err(|e| e.as_str().to_owned())?;
                    entry.set("island", Json::object().with("island_va", hex(placed.island_va))
                        .with("site_word", format!("{:#010x}", placed.site_word)).with("words", words(&placed.words)));
                }
                if let Some(body) = shared_helper_slice(word, &lowering).map_err(|error| error.as_str().to_owned())?.filter(|_| pool_bytes != 0) {
                    let mut allocator = Allocator::new(Some(pool()));
                    let placed = allocator.place_shared(site, word, body, FRAME).map_err(|e| e.as_str().to_owned())?;
                    let helper = &allocator.helpers[&word];
                    entry.set("shared", Json::object().with("helper_va", hex(helper.helper_va))
                        .with("helper_words", words(&helper.words)).with("trampoline_va", hex(placed.island_va))
                        .with("site_word", format!("{:#010x}", placed.site_word)).with("trampoline_words", words(&placed.words)));
                }
            }
        }
        println!("{}", entry.compact());
    }
    Ok(0)
}

/// `cache-audit`: the `sosetta-cache-audit-v1` report the retired Python `scripts/sosetta.py cache-audit` produced.
///
/// `--jobs` is accepted and ignored: each subcache already has its own island
/// pool, so the reference's parallel and serial runs report the same.
fn cmd_cache_audit(args: &[String]) -> Result<i32, String> {
    let (mut target, mut cache_path, mut report): (Option<String>, Option<String>, Option<String>) = (None, None, None);
    let mut images: Option<Vec<String>> = None;
    let mut share_helpers = true;
    let mut legacy_v1 = false;
    let mut policy = sosetta_core::pacga::Policy::Reject;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => target = Some(next_arg(args, &mut i, "--target")),
            "--cache" => cache_path = Some(next_arg(args, &mut i, "--cache")),
            "--image" => images.get_or_insert_with(Vec::new).push(next_arg(args, &mut i, "--image")),
            "--share-helpers" => share_helpers = true,
            "--no-share-helpers" => share_helpers = false,
            "--legacy-v1" => legacy_v1 = true,
            "--report" => report = Some(next_arg(args, &mut i, "--report")),
            "--jobs" => {
                let value = next_arg(args, &mut i, "--jobs");
                value.parse::<i64>().map_err(|_| format!("invalid --jobs value: {value}"))?;
            }
            "--pacga-policy" => policy = sosetta_core::pacga::Policy::parse(&next_arg(args, &mut i, "--pacga-policy"))?,
            other => return Err(format!("unknown cache-audit argument: {other}")),
        }
        i += 1;
    }
    match target.as_deref() {
        Some("sm8250-kryo585") => {}
        Some(other) => return Err(format!("unknown Sosetta target '{other}'; known: sm8250-kryo585")),
        None => return Err("cache-audit requires --target".into()),
    }
    let cache_path = cache_path.ok_or("cache-audit requires --cache")?;
    let cache = dyld_cache::Cache::open(Path::new(&cache_path)).map_err(|error| error.to_string())?;
    let mode = if legacy_v1 { PlanMode::ReferenceV1 } else { PlanMode::PostRiir };
    let audit = cache_audit::audit_cache_with_mode(&cache, images.as_deref(), share_helpers, mode, policy).map_err(|error| error.to_string())?;
    match &report {
        Some(path) => {
            write_new(path, (audit.pretty() + "\n").as_bytes())?;
            let field = |key: &str| audit.get(key).cloned().unwrap_or(Json::Null);
            let subcaches = match audit.get("subcaches") {
                Some(Json::Object(map)) => map.len(),
                _ => 0,
            };
            // The reference prints these keys in this order, unsorted.
            println!("{{\"target\": \"sm8250-kryo585\", \"audited_images\": {}, \"subcaches\": {subcaches}, \
                      \"total_subcache_pool_bytes\": {}}}",
                     field("audited_images").compact(), field("total_subcache_pool_bytes").compact());
        }
        None => println!("{}", audit.pretty()),
    }
    Ok(0)
}

fn cmd_cache_translate(args: &[String]) -> Result<(), String> {
    let mut cache_path: Option<String> = None;
    let mut output_dir: Option<String> = None;
    let mut report: Option<String> = None;
    let mut images: Vec<String> = Vec::new();
    let mut share_helpers = true;
    let mut apply_pauth = false;
    let mut complete_cache = false;
    let mut unproven_pac = cache::UnprovenPac::Refuse;
    let mut unsealed_fips = cache::UnsealedFips::Refuse;
    let mut pacga = sosetta_core::pacga::Policy::Reject;
    let mut pacga_kernel: Option<String> = None;
    let mut threads: usize = 1;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--leave-unproven-pac" => unproven_pac = cache::UnprovenPac::Leave,
            "--preserve-unsealed-fips" => unsealed_fips = cache::UnsealedFips::PreserveKnownVariants,
            "--cache" => cache_path = Some(next_arg(args, &mut i, "--cache")),
            "--output-dir" => output_dir = Some(next_arg(args, &mut i, "--output-dir")),
            "--report" => report = Some(next_arg(args, &mut i, "--report")),
            "--image" => images.push(next_arg(args, &mut i, "--image")),
            "--share-helpers" => share_helpers = true,
            "--no-share-helpers" => share_helpers = false,
            "--apply-pauth" => apply_pauth = true,
            "--complete-cache" => complete_cache = true,
            "--pacga-policy" => pacga = sosetta_core::pacga::Policy::parse(&next_arg(args, &mut i, "--pacga-policy"))?,
            "--pacga-kernel" => pacga_kernel = Some(next_arg(args, &mut i, "--pacga-kernel")),
            "--threads" => {
                let raw = next_arg(args, &mut i, "--threads");
                threads = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("invalid --threads value (must be >= 1): {raw}"))?;
            }
            other => return Err(format!("unknown cache-translate argument: {}", other)),
        }
        i += 1;
    }
    let cache_path = cache_path.ok_or("cache-translate requires --cache <path>")?;
    // As for a standalone file: the calls only mean something to a kernel that carries this service.
    let pacga_runtime = match (pacga, &pacga_kernel) {
        (sosetta_core::pacga::Policy::Reject, None) => Json::Null,
        (sosetta_core::pacga::Policy::Qarma5Svc, Some(kernel)) if apply_pauth =>
            sosetta_core::pacga::runtime_kernel(&fs::read(kernel).map_err(|error| format!("read {kernel}: {error}"))?)?,
        _ => return Err("--pacga-policy qarma5-svc-v1 needs --apply-pauth and --pacga-kernel".into()),
    };
    if complete_cache && (output_dir.is_none() || !images.is_empty()) {
        return Err("--complete-cache requires --output-dir and processes every image (no --image filters)".into());
    }
    if let Some(path) = &report {
        match fs::symlink_metadata(path) {
            Ok(_) => return Err(format!("refusing to replace report {path}")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {},
            Err(error) => return Err(format!("report {path}: {error}")),
        }
        let parent = Path::new(path).parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
        if !parent.is_dir() { return Err(format!("report parent does not exist: {}", parent.display())); }
    }
    let stage = if complete_cache {
        Some(cache_output::CompleteOutput::prepare(Path::new(output_dir.as_ref().unwrap()))?)
    } else { None };
    let t0 = Instant::now();
    let snapshot = dyld_cache::Cache::open(Path::new(&cache_path)).map_err(|error| error.to_string())?;
    let r = cache::translate_cache_with_pacga_threads(
        &snapshot,
        stage.as_ref().map(|stage| stage.path()).or_else(|| output_dir.as_deref().map(Path::new)),
        &images,
        share_helpers,
        apply_pauth,
        unproven_pac,
        unsealed_fips,
        pacga,
        threads,
    )
    .map_err(|e| e.to_string())?;
    let complete = if let Some(stage) = &stage {
        let manifest = cache_output::complete_files(&snapshot, &r, stage.path())?;
        stage.write("sosetta-cache-manifest.json", (manifest.pretty() + "\n").as_bytes())?;
        manifest
    } else { Json::Null };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut by_rule: BTreeMap<String, usize> = BTreeMap::new();
    let mut retained_by_feature: BTreeMap<String, usize> = BTreeMap::new();
    for img in &r.image_summaries {
        for (k, &v) in &img.by_rule {
            *by_rule.entry(k.clone()).or_insert(0) += v;
        }
        for (k, &v) in &img.retained_by_feature {
            *retained_by_feature.entry(k.clone()).or_insert(0) += v;
        }
    }

    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"engine\": \"sosetta-rust\",");
    let _ = writeln!(out, "  \"proof_engine\": \"shared-cache-audit-v1\",");
    let _ = writeln!(out, "  \"complete_cache\": {},", complete_cache);
    let _ = writeln!(out, "  \"complete_cache_manifest\": {},", complete.compact());
    let _ = writeln!(out, "  \"elapsed_ms\": {:.3},", ms);
    let _ = writeln!(out, "  \"subcache_count_total\": {},", r.subcache_count);
    let _ = writeln!(out, "  \"image_count_total\": {},", r.total_images);
    let _ = writeln!(out, "  \"images_processed\": {},", r.selected_images);
    let _ = writeln!(out, "  \"subcaches_modified\": {},", r.modified_subcaches.len());
    let _ = writeln!(out, "  \"share_helpers\": {},", r.share_helpers);
    let _ = writeln!(out, "  \"apply_pauth\": {},", r.apply_pauth);
    let _ = writeln!(out, "  \"pacga_policy\": {},", json::escape(r.pacga_policy));
    let _ = writeln!(out, "  \"pacga_runtime\": {},", pacga_runtime.compact());
    let _ = writeln!(out, "  \"total_pauth_edits\": {},", r.total_pauth_edits);
    let _ = writeln!(out, "  \"total_stub_island_edits\": {},", r.total_stub_island_edits);
    let _ = writeln!(out, "  \"total_sosetta_inline\": {},", r.total_sosetta_inline);
    let _ = writeln!(out, "  \"total_sosetta_islands\": {},", r.total_sosetta_islands);
    let _ = writeln!(out, "  \"total_pool_used_bytes\": {},", r.total_pool_used_bytes);
    let _ = writeln!(out, "  \"total_fips_seals\": {},", r.total_fips_seals);
    let _ = writeln!(out, "  \"preserved_unsealed_fips\": {},", r.preserved_unsealed_fips);
    let _ = writeln!(out, "  \"unsealed_fips_policy\": {},", json::escape(r.unsealed_fips_policy.as_str()));
    let _ = writeln!(out, "  \"unsealed_fips_source\": {},", Json::object()
        .with("url", cache::UNSEALED_FIPS_SOURCE).with("sha256", cache::UNSEALED_FIPS_SOURCE_SHA256).compact());
    let _ = writeln!(out, "  \"os_boot_verified\": {},", r.os_boot_verified);
    let _ = writeln!(out, "  \"by_rule\": {},", json::fmt_u64_map(&by_rule));
    let _ = writeln!(out, "  \"retained_by_feature\": {},", json::fmt_u64_map(&retained_by_feature));
    let _ = writeln!(out, "  \"retained_runtime_tiers\": {},", json::fmt_u64_map(&r.retained_runtime_tiers));
    let _ = writeln!(out, "  \"exclusive_domain\": {{\"scope\": \"selected-images\", \"images_with_escapes\": {}, \"images_with_open_store_exclusives\": {}, \"islands_admitted\": {}, \"unaudited_images_qualified\": {}}},",
        r.exclusive_domain.images_with_escapes, r.exclusive_domain.images_with_open_store_exclusives,
        r.exclusive_domain.islands_admitted, r.exclusive_domain.unaudited_images_qualified);
    let _ = writeln!(out, "  \"code_closure\": {},", r.code_closure.compact());
    let _ = writeln!(out, "  \"unproven_pac_candidates\": {},", Json::object()
        .with("count", r.unproven_pac.count)
        .with("jump_table_entries", r.unproven_pac.jump_table_entries)
        .with("left_unchanged", r.unproven_pac.left_unchanged && r.unproven_pac.count != 0)
        .with("records", Json::List(r.unproven_pac.records.iter().map(|(path, va, word, form)| Json::object()
            .with("image", path.clone()).with("va", format!("{va:#x}")).with("word", format!("{word:#010x}")).with("form", *form)).collect()))
        .compact());
    let _ = writeln!(out, "  \"images\": [");
    for (idx, img) in r.image_summaries.iter().enumerate() {
        let comma = if idx + 1 < r.image_summaries.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"path\": {}, \"subcache_index\": {}, \"proven_instructions\": {}, \"pauth_edits\": {}, \"inline_lowered\": {}, \"islands_lowered\": {}, \"fips_hmac_resealed\": {}, \"fips_treatment\": {}, \"fips_integrity\": {}, \"by_rule\": {}, \"retained_by_feature\": {}, \"retained_by_reason\": {}, \"retained_runtime_tiers\": {}}}{}",
            json::escape(&img.path),
            img.subcache_index,
            img.proven_instructions,
            img.pauth_edits,
            img.inline_lowered,
            img.islands_lowered,
            img.fips_hmac_resealed,
            json::escape(img.fips_treatment.as_str()),
            json::escape(img.fips_treatment.integrity_status()),
            json::fmt_u64_map(&img.by_rule),
            json::fmt_u64_map(&img.retained_by_feature),
            json::fmt_u64_map(&img.retained_by_reason),
            json::fmt_u64_map(&img.retained_runtime_tiers),
            comma
        );
    }
    let _ = writeln!(out, "  ],");
    let _ = writeln!(out, "  \"subcaches\": [");
    for (idx, sc) in r.modified_subcaches.iter().enumerate() {
        let comma = if idx + 1 < r.modified_subcaches.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"index\": {}, \"filename\": {}, \"pool_bytes\": {}, \"pool_used_bytes\": {}, \"pool_span_count\": {}, \"pauth_edits\": {}, \"sosetta_inline\": {}, \"sosetta_islands\": {}, \"lent_islands\": {}, \"lent_bytes\": {}, \"borrowed_islands\": {}, \"shared_helpers\": {}, \"fips_seals_updated\": {}, \"stub_island_edits\": {}, \"pages_verified\": {}, \"page_size\": {}, \"original_cdhash\": {}, \"new_cdhash\": {}, \"output_sha256\": {}, \"verified\": {}}}{}",
            sc.index,
            json::escape(&sc.filename),
            sc.pool_bytes,
            sc.pool_used_bytes,
            sc.pool_span_count,
            sc.pauth_edits,
            sc.sosetta_inline,
            sc.sosetta_islands,
            sc.lent_islands,
            sc.lent_bytes,
            sc.borrowed_islands,
            sc.shared_helpers,
            sc.fips_seals_updated,
            sc.stub_island_edits,
            sc.pages_verified,
            1usize << sc.page_shift,
            json::escape(&sc.original_cdhash),
            json::escape(&sc.new_cdhash),
            json::escape(&sc.output_sha256),
            sc.verified,
            comma
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = write!(out, "}}");

    if let Some(stage) = stage {
        stage.write("sosetta-translation-report.json", (out.clone() + "\n").as_bytes())?;
        stage.publish()?;
    }
    if let Some(rp) = report {
        write_new(&rp, out.as_bytes()).map_err(|error| {
            if complete_cache { format!("complete cache published; external report failed: {error}") } else { error }
        })?;
    }
    println!("{}", out);
    Ok(())
}

fn cmd_aot_cache_key(args: &[String]) -> Result<i32, String> {
    use sosetta_core::aot_cache::{
        aot_cache_key, binary_id_from_macho, DEFAULT_DB_ROOT, DEFAULT_LOWERING_POLICY,
        DEFAULT_TRANSLATOR_ABI_REV,
    };
    use sosetta_core::input::FileData;

    let mut target: Option<String> = None;
    let mut cdhash: Option<String> = None;
    let mut input: Option<String> = None;
    let mut abi_rev = DEFAULT_TRANSLATOR_ABI_REV.to_owned();
    let mut policy = DEFAULT_LOWERING_POLICY.to_owned();
    let mut db_root = DEFAULT_DB_ROOT.to_owned();
    let mut universal_slice = false;
    let mut raw_path = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => target = Some(next_arg(args, &mut i, "--target")),
            "--cdhash" => cdhash = Some(next_arg(args, &mut i, "--cdhash")),
            "--input" => input = Some(next_arg(args, &mut i, "--input")),
            "--abi-rev" => abi_rev = next_arg(args, &mut i, "--abi-rev"),
            "--policy" => policy = next_arg(args, &mut i, "--policy"),
            "--db-root" => db_root = next_arg(args, &mut i, "--db-root"),
            "--universal-slice" => universal_slice = true,
            "--raw-path" => raw_path = true,
            other => return Err(format!("unknown aot-cache-key argument: {other}")),
        }
        i += 1;
    }

    let target_name = target.ok_or_else(|| "aot-cache-key requires --target <name>".to_owned())?;
    let validated_target = sosetta_core::target::load(&target_name)?;

    let binary_id_hex = match (cdhash, input) {
        (Some(hex), None) => hex,
        (None, Some(path)) => {
            let data = FileData::open(Path::new(&path))
                .map_err(|e| format!("failed to read {path}: {e}"))?;
            let (id, _) = binary_id_from_macho(&data, universal_slice)?;
            id
        }
        (Some(_), Some(_)) => {
            return Err("aot-cache-key accepts either --cdhash or --input, not both".to_owned());
        }
        (None, None) => {
            return Err("aot-cache-key requires either --cdhash <hex> or --input <macho>".to_owned());
        }
    };

    let key = aot_cache_key(&validated_target.name, &abi_rev, &policy, &binary_id_hex)?;
    let full_db_path = key.db_path(&db_root);
    if raw_path {
        println!("{}", key.relative_path);
    } else {
        let out = Json::object()
            .with("schema", "sosetta-aot-cache-key-v1")
            .with("target_id", key.target_id.as_str())
            .with("translator_abi_rev", key.translator_abi_rev.as_str())
            .with("lowering_policy", key.lowering_policy.as_str())
            .with("binary_id", key.binary_id.as_str())
            .with("binary_id_kind", key.binary_id_kind)
            .with("key_sha256", key.key_sha256.as_str())
            .with("relative_path", key.relative_path.as_str())
            .with("db_path", full_db_path.as_str());
        println!("{}", out.pretty());
    }
    Ok(0)
}

fn cmd_rt_bench(args: &[String]) -> Result<(), String> {
    let mut t1 = 2000u64;
    let mut t2 = 200_000u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tier1-iters" => {
                t1 = next_arg(args, &mut i, "--tier1-iters")
                    .parse()
                    .map_err(|_| "invalid --tier1-iters")?;
            }
            "--tier2-iters" => {
                t2 = next_arg(args, &mut i, "--tier2-iters")
                    .parse()
                    .map_err(|_| "invalid --tier2-iters")?;
            }
            other => return Err(format!("unknown rt-bench argument: {}", other)),
        }
        i += 1;
    }
    let out = rt_bench::run(t1, t2)?;
    println!("{}", out);
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let res = match args[1].as_str() {
        "targets" => cmd_targets(),
        "audit" => cmd_audit(&args[2..]),
        "translate" => cmd_translate(&args[2..]),
        "verify" => cmd_verify(&args[2..]),
        "cache-audit" => cmd_cache_audit(&args[2..]),
        "cache-translate" => cmd_cache_translate(&args[2..]).map(|()| 0),
        "cache-cut" => cache_trim::cmd_cache_cut(&args[2..]),
        "cache-seal" => cache_trim::cmd_cache_seal(&args[2..]),
        "cache-soft-links" => cache_trim::cmd_cache_soft_links(&args[2..]),
        "build-macho-rt" => macho_rt::cmd_build_macho_rt(&args[2..]),
        "targets-path" => macho_rt::cmd_targets_path(&args[2..]),
        "include-dir" => macho_rt::cmd_include_dir(&args[2..]),
        "paths" => macho_rt::cmd_paths(&args[2..]),
        "aot-cache-key" => cmd_aot_cache_key(&args[2..]),
        "lower" => cmd_lower(&args[2..]),
        "classify" => cmd_classify(&args[2..]),
        "rt-bench" => cmd_rt_bench(&args[2..]).map(|()| 0),
        "-h" | "--help" => usage(),
        other => Err(format!("unknown subcommand: {}", other)),
    };
    match res {
        Ok(code) => process::exit(code),
        Err(err) => {
            eprintln!("sosetta: {}", err);
            process::exit(2);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod publication_cli_tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn fixture() -> (PathBuf, PathBuf) {
        let base = env::var_os("SOSETTA_TEST_OUTPUT_DIR").map(PathBuf::from).unwrap_or_else(env::temp_dir);
        let root = base.join(format!("sosetta-cli-preflight-{}-{}", process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&root).unwrap();
        let input = root.join("input");
        fs::write(&input, b"not a Mach-O; destination checks must precede translation").unwrap();
        (root, input)
    }

    fn args(input: &Path, output: &Path, report: &Path) -> Vec<String> {
        ["--target".into(), "sm8250-kryo585".into(),
         "--input".into(), input.to_string_lossy().into_owned(),
         "--output".into(), output.to_string_lossy().into_owned(),
         "--report".into(), report.to_string_lossy().into_owned(),
         "--plain-pointer-abi".into()].into()
    }

    #[test]
    fn same_new_output_and_report_fail_before_parsing_the_input() {
        let (root, input) = fixture();
        let output = root.join("new");
        let error = cmd_translate(&args(&input, &output, &output)).unwrap_err();
        assert!(error.contains("prepare output/report") && error.contains("separate"), "{error}");
        assert!(!output.exists());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    }

    #[test]
    fn bad_report_parent_fails_before_parsing_the_input() {
        let (root, input) = fixture();
        let output = root.join("new");
        let error = cmd_translate(&args(&input, &output, &root.join("missing/report"))).unwrap_err();
        assert!(error.contains("prepare output/report"), "{error}");
        assert!(!output.exists());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    }
}
