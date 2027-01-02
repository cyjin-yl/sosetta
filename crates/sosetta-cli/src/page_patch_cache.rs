// SPDX-License-Identifier: AGPL-3.0-only
//! Prepare a raw SOSP v1 bundle at UniXNU's canonical AOT path.

use crate::{decode_cdhash20, parse_options, read, Options};
use sosetta_core::aot_cache::{aot_cache_key, DEFAULT_LOWERING_POLICY};
use sosetta_core::image;
use sosetta_core::json::Json;
use sosetta_core::macho::{self, CodeSigRange, VerifiedSignature};
use sosetta_core::page_patch::{
    encode_bundle, PagePatchEntry, PagePatchError, PagePatchHeader, VerifiedBundle, ENTRY_LEN,
    FORMAT_VERSION, HEADER_LEN,
};
use sosetta_core::stage2::{self, PageEditList, PlanMode, RetainedPolicy};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::ops::Range;
use std::path::Path;

// UniXNU's TB371FC registration key. The standalone translate packer uses
// the Mach-O CPU type as its historic default.
const KRYO_585: u32 = 0x585;

pub(super) struct Binding {
    key: Vec<u8>,
    target_cpu_id: u32,
    translator_abi_rev: u32,
    slice_offset: u64,
}

impl Binding {
    pub(super) fn new(options: &Options, slice_offset: u64, default_cpu: u32) -> Result<Self, String> {
        let key_path = options
            .page_patch_key_file
            .clone()
            .or_else(|| std::env::var("SOSETTA_PAGE_PATCH_KEY_FILE").ok())
            .ok_or("SOSP requires --page-patch-key-file or SOSETTA_PAGE_PATCH_KEY_FILE")?;
        let key = read(&key_path)?;
        if key.is_empty() {
            return Err(format!("page-patch HMAC key file is empty: {key_path}"));
        }
        Ok(Self {
            key,
            target_cpu_id: options.page_patch_target_cpu.unwrap_or(default_cpu),
            translator_abi_rev: options.page_patch_abi_rev.unwrap_or(1),
            slice_offset,
        })
    }

    pub(super) fn pack(&self, edits: &PageEditList) -> Result<Vec<u8>, String> {
        // PageEditList is sorted by file offset, equivalent to (page_index, offset).
        let entries: Vec<_> = edits.edits.iter().map(|edit| PagePatchEntry {
            page_index: edit.page_index,
            offset: edit.offset,
            original_word: edit.original_word,
            new_word: edit.new_word,
        }).collect();
        let header = PagePatchHeader {
            version: FORMAT_VERSION,
            page_size: edits.page_size,
            code_limit: edits.code_limit,
            target_cpu_id: self.target_cpu_id,
            translator_abi_rev: self.translator_abi_rev,
            original_cdhash: decode_cdhash20(&edits.original_cdhash)?,
            slice_offset: self.slice_offset,
            edit_count: u32::try_from(entries.len()).map_err(|_| "too many SOSP edits")?,
            tag: [0; 32],
        };
        let size = entries.len().checked_mul(ENTRY_LEN)
            .and_then(|n| n.checked_add(HEADER_LEN)).ok_or("SOSP bundle too large")?;
        let mut bytes = vec![0; size];
        encode_bundle(&header, &entries, &self.key, &mut bytes)
            .map_err(|e| format!("SOSP bundle encode failed: {e:?}"))?;
        Ok(bytes)
    }

    fn verify(&self, bytes: &[u8], source: &Source<'_>)
        -> Result<PagePatchHeader, String>
    {
        let verified = VerifiedBundle::verify(
            bytes,
            &self.key,
            &decode_cdhash20(&source.signature.cdhash)?,
            self.target_cpu_id,
            self.translator_abi_rev,
            self.slice_offset,
        ).map_err(|e| format!("SOSP verification failed: {e:?}"))?;
        verified.check_original_in(source.code, 1 << source.signature.code_page_shift, source.edit_range.clone())
            .map_err(|e| match e {
                PagePatchError::EditOutsideCodeLimit => "SOSP edit overlaps the Mach-O header or falls outside complete eligible pages".into(),
                _ => format!("SOSP source mismatch: {e:?}"),
            })?;
        Ok(verified.header())
    }
}

struct Source<'a> {
    signature: VerifiedSignature,
    code: &'a [u8],
    edit_range: Range<usize>,
}

fn validate_source(data: &[u8], xnu_page_size: Option<u32>) -> Result<Source<'_>, String> {
    let image = image::parse(data).map_err(|e| e.to_string())?;
    if !image.blockers.is_empty() {
        return Err(format!("blocked input: {}", image.blockers.join("; ")));
    }
    if !image.is_arm64e() || image.cpu_type != image::CPU_TYPE_ARM64 {
        return Err("prepare-page-patch requires an arm64e userland image".into());
    }
    let region = image.code_signature.ok_or("input lacks an embedded code signature")?;
    let range = CodeSigRange { offset: region.offset, size: region.size };
    let cd = macho::validated_code_directory(data, range, true).map_err(|e| e.to_string())?;
    let signature = macho::verify_code_pages(data, range).map_err(|e| e.to_string())?;
    let page_size = 1u32 << signature.code_page_shift;
    let mut end = signature.effective_code_limit;
    if let Some(native) = xnu_page_size {
        if native != page_size {
            return Err(format!("XNU page size {native} differs from signing page size {page_size}"));
        }
        // Match UniXNU's zero-based executable segment on its signed-vnode path.
        // The validated v0x20400+ directory includes execSegBase and execSegLimit.
        if cd.version < 0x20400 || macho::read_u64_be(data, cd.at + 64).map_err(|e| e.to_string())? != 0 {
            return Err("XNU requires a zero-based CodeDirectory executable segment".into());
        }
        end = macho::read_u64_be(data, cd.at + 72).map_err(|e| e.to_string())?;
        if end > cd.code_limit || end < u64::from(page_size) {
            return Err("XNU requires a complete signed page within execSegLimit".into());
        }
    }
    let header_end = 32 + image.sizeofcmds as usize;
    let complete_end = end as usize / page_size as usize * page_size as usize;
    Ok(Source {
        signature,
        code: &data[..cd.code_limit as usize],
        edit_range: header_end..complete_end,
    })
}

fn read_entry(path: &Path, code_limit: u64) -> io::Result<Option<Vec<u8>>> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    // At most one entry per aligned word of the signed region.
    let max_size = HEADER_LEN as u64 + (code_limit / 4) * ENTRY_LEN as u64;
    if !metadata.is_file() || metadata.len() > max_size {
        return Err(io::Error::other("expected a regular, bounded SOSP cache file"));
    }
    let mut bytes = Vec::new();
    File::open(path)?.take(max_size + 1).read_to_end(&mut bytes)?;
    Ok(Some(bytes))
}

/// A missing file is the only event that may start translation. Recheck under
/// the shard lock so simultaneous producers can share the first successful plan.
fn cached_bundle(
    path: &Path,
    code_limit: u64,
    lookup_only: bool,
    build: impl FnOnce() -> Result<Vec<u8>, String>,
    verify: impl Fn(&[u8]) -> Result<PagePatchHeader, String>,
) -> Result<(PagePatchHeader, bool), String> {
    let lookup = || {
        read_entry(path, code_limit)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .as_deref().map(&verify).transpose()
    };
    if let Some(header) = lookup()? {
        return Ok((header, true));
    }
    if lookup_only {
        return Err(format!("SOSP cache miss: {}", path.display()));
    }
    let parent = path.parent().ok_or("missing cache parent")?;
    let shard = File::open(parent).map_err(|e| format!("open cache shard: {e}"))?;
    #[cfg(target_os = "macos")]
    let _lock = crate::publication::lock_shard(&shard).map_err(|e| format!("lock cache shard: {e}"))?;
    #[cfg(not(target_os = "macos"))]
    shard.lock().map_err(|e| format!("lock cache shard: {e}"))?;
    if let Some(header) = lookup()? {
        return Ok((header, true));
    }
    let bytes = build()?;
    let header = verify(&bytes)?;
    crate::publication::publish_bundle(&shard, path, &bytes)
        .map_err(|e| format!("publish {}: {e}", path.display()))?;
    Ok((header, false))
}

fn ensure_directory(path: &Path, lookup_only: bool) -> io::Result<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if lookup_only {
                return Ok(());
            }
            let mut directory = fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut directory, 0o700);
            directory.recursive(true).create(path)?;
            fs::symlink_metadata(path)?
        }
        Err(e) => return Err(e),
    };
    if !metadata.is_dir() {
        return Err(io::Error::other("expected a real cache directory"));
    }
    Ok(())
}

pub(super) fn prepare(args: &[String]) -> Result<i32, String> {
    let options = parse_options("prepare-page-patch", args)?;
    let inputs = match (&options.input, options.batch_inputs.as_slice()) {
        (Some(input), []) => std::slice::from_ref(input),
        (None, []) => return Err("prepare-page-patch requires --input or --batch-input".into()),
        (None, inputs) => inputs,
        (Some(_), _) => return Err("use either --input or repeated --batch-input".into()),
    };
    let root = options.db_root.as_deref().filter(|s| !s.is_empty())
        .ok_or("prepare-page-patch requires --db-root")?;
    let mut stdout = io::stdout().lock();
    for (index, input) in inputs.iter().enumerate() {
        let report = prepare_one(&options, input, root).map_err(|err| {
            if options.input.is_some() {
                err
            } else {
                format!("batch item {} ({input:?}): {err}", index + 1)
            }
        })?;
        writeln!(stdout, "{}", report.compact()).map_err(|e| format!("write cache report: {e}"))?;
    }
    Ok(0)
}

// Share target validation and the process's immutable decision tables. Each
// input gets a fresh snapshot, key, signature check and publication transaction.
fn prepare_one(options: &Options, input: &str, root: &str) -> Result<Json, String> {
    let raw = read(input)?;
    let (source, slice) = if options.universal_slice {
        macho::thin_arm64e(&raw).map_err(|e| e.to_string())?
    } else {
        (raw.as_slice(), None)
    };
    let binding = Binding::new(options, slice.map_or(0, |s| s.offset), KRYO_585)?;
    if options.xnu_page_size.is_some() &&
        (binding.target_cpu_id != KRYO_585 || binding.translator_abi_rev != 1)
    {
        return Err("TB371FC XNU requires target CPU 0x585 and translator ABI 1".into());
    }
    let validated = validate_source(source, options.xnu_page_size)?;
    let signature = &validated.signature;
    if binding.slice_offset % (1 << signature.code_page_shift) != 0 {
        return Err("slice offset must align to a signed code page".into());
    }
    let key = aot_cache_key(
        stage2::TARGET,
        &format!("v{}", binding.translator_abi_rev),
        DEFAULT_LOWERING_POLICY,
        &signature.cdhash,
    )?;
    let path = Path::new(root).join(&key.relative_path);
    let shard = path.parent().ok_or("missing cache shard")?;
    for dir in [Path::new(root), shard.parent().ok_or("missing cache prefix")?, shard] {
        ensure_directory(dir, options.lookup_only).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let (header, hit) = cached_bundle(
        &path,
        signature.effective_code_limit,
        options.lookup_only,
        || {
            let (_, _, edits) = stage2::translate_with_page_edits(
                source, RetainedPolicy::Reject, false, false, &Default::default(), PlanMode::PostRiir,
            ).map_err(|e| e.to_string())?;
            binding.pack(&edits)
        },
        |bytes| binding.verify(bytes, &validated),
    )?;
    let report = Json::object()
        .with("schema", "sosetta-prepared-page-patch-v1")
        .with("cache_hit", hit)
        .with("translated", !hit)
        .with("target_id", key.target_id)
        .with("lowering_policy", key.lowering_policy)
        .with("key_sha256", key.key_sha256)
        .with("relative_path", key.relative_path)
        .with("db_path", path.display().to_string())
        .with("original_cdhash", signature.cdhash.as_str())
        .with("slice_offset", header.slice_offset)
        .with("target_cpu_id", header.target_cpu_id)
        .with("translator_abi_rev", header.translator_abi_rev)
        .with("page_size", header.page_size)
        .with("code_limit", header.code_limit)
        .with("edit_count", header.edit_count)
        .with("bundle_len", HEADER_LEN + header.edit_count as usize * ENTRY_LEN);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hits_and_invalid_entries_never_call_the_builder() {
        let dir = std::env::temp_dir().join(format!("sosetta-pp-hit-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("entry.aot");
        let header = PagePatchHeader {
            version: FORMAT_VERSION,
            page_size: 4096,
            code_limit: 4096,
            target_cpu_id: KRYO_585,
            translator_abi_rev: 1,
            original_cdhash: [1; 20],
            slice_offset: 0,
            edit_count: 0,
            tag: [0; 32],
        };
        let mut bytes = [0; HEADER_LEN];
        encode_bundle(&header, &[], b"test", &mut bytes).unwrap();
        let lookup = |only| cached_bundle(
            &path, 4096, only,
            || panic!("unexpected translation"),
            |bytes| {
                VerifiedBundle::verify(bytes, b"test", &[1; 20], KRYO_585, 1, 0)
                    .map(|view| view.header())
                    .map_err(|error| format!("{error:?}"))
            },
        );
        assert!(lookup(true).unwrap_err().contains("cache miss"));
        fs::write(&path, bytes).unwrap();
        assert!(lookup(false).unwrap().1);
        bytes[68] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert_eq!(lookup(false).unwrap_err(), "AuthenticationFailed");
        fs::remove_dir_all(dir).unwrap();
    }
}
