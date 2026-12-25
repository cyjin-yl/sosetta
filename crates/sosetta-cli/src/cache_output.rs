// SPDX-License-Identifier: AGPL-3.0-only
//! Publish a complete split-cache directory only after every file is verified.
//!
//! Linux directory descriptors anchor private staging and no-replace publication.
//! Failed stages are retained for diagnosis, never mistaken for a completed cache.
//! As with image publication, hostile changes inside a private 0700 stage by
//! another process running as the same user are outside the contract.

use sosetta_core::cache::CacheTranslateReport;
use sosetta_core::dyld_cache::Cache;
use sosetta_core::json::Json;
use sosetta_core::macho::{verify_code_pages, CodeSigRange};
use sosetta_core::sha256::{hex_encode_32, sha256_hex, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

/// Fill files the translator did not modify from its exact input snapshots.
/// Modified files are streamed back and matched to the already page-verified
/// output digest. Unmodified files have every CodeDirectory page verified here.
pub fn complete_files(cache: &Cache, translated: &CacheTranslateReport, directory: &Path) -> Result<Json, String> {
    if translated.selected_images != cache.images.len() || translated.total_images != cache.images.len() {
        return Err("complete-cache publication requires every declared image".into());
    }
    let mut files = Vec::new();
    let mut pages = 0usize;
    let mut bytes = 0u64;
    let mut preserved = 0usize;
    let mut buffer = [0u8; 64 * 1024];
    for (index, original) in cache.files.iter().enumerate() {
        let path = directory.join(&original.name);
        let input_sha = sha256_hex(&original.data);
        let changed = translated.modified_subcaches.iter().find(|file| file.index == index);
        let (expected_sha, cdhash, verified_pages) = if let Some(changed) = changed {
            if !changed.verified || changed.filename != original.name {
                return Err(format!("{}: inconsistent translated file identity", original.name));
            }
            (changed.output_sha256.clone(), changed.new_cdhash.clone(), changed.pages_verified)
        } else {
            let verified = verify_code_pages(&original.data, CodeSigRange {
                offset: original.signature.0, size: original.signature.1,
            }).map_err(|error| format!("{}: {error}", original.name))?;
            let mut output = OpenOptions::new().write(true).create_new(true).open(&path)
                .map_err(|error| format!("create {}: {error}", path.display()))?;
            for chunk in original.data.chunks(buffer.len()) {
                output.write_all(chunk).map_err(|error| format!("write {}: {error}", path.display()))?;
            }
            output.sync_all().map_err(|error| format!("sync {}: {error}", path.display()))?;
            preserved += 1;
            (input_sha.clone(), verified.cdhash, verified.code_pages_verified)
        };
        let mut output = File::open(&path).map_err(|error| format!("open {}: {error}", path.display()))?;
        let metadata = output.metadata().map_err(|error| error.to_string())?;
        if !metadata.is_file() || metadata.len() != original.data.len() as u64 {
            return Err(format!("{}: output length differs from input snapshot", original.name));
        }
        let mut digest = Sha256::new();
        loop {
            let count = output.read(&mut buffer).map_err(|error| format!("read {}: {error}", path.display()))?;
            if count == 0 { break; }
            digest.update(&buffer[..count]);
        }
        let output_sha = String::from_utf8(hex_encode_32(&digest.finalize()).to_vec()).unwrap();
        if output_sha != expected_sha {
            return Err(format!("{}: written bytes differ from verified output", original.name));
        }
        output.sync_all().map_err(|error| format!("sync {}: {error}", path.display()))?;
        pages += verified_pages;
        bytes += metadata.len();
        files.push(Json::object()
            .with("index", index).with("name", original.name.clone()).with("bytes", metadata.len())
            .with("input_sha256", input_sha).with("output_sha256", output_sha)
            .with("cdhash", cdhash).with("code_pages_verified", verified_pages)
            .with("translated", changed.is_some()));
    }
    Ok(Json::object().with("schema", "sosetta-complete-cache-v1")
        .with("cache_files", files.len()).with("images_considered", translated.selected_images)
        .with("files_preserved", preserved).with("code_pages_verified", pages)
        .with("output_bytes", bytes).with("apply_pauth", translated.apply_pauth)
        .with("unsealed_fips_policy", translated.unsealed_fips_policy.as_str())
        .with("preserved_unsealed_fips", translated.preserved_unsealed_fips)
        .with("fips_seals_updated", translated.total_fips_seals)
        .with("os_boot_verified", false).with("files", Json::List(files)))
}

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{CString, OsString};
    use std::fs::{self, DirBuilder, File, OpenOptions};
    use std::io::{self, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);
    const RENAME_NOREPLACE: core::ffi::c_uint = 1;
    #[cfg(target_arch = "x86_64")]
    const SYS_RENAMEAT2: core::ffi::c_long = 316;
    #[cfg(target_arch = "aarch64")]
    const SYS_RENAMEAT2: core::ffi::c_long = 276;
    unsafe extern "C" {
        fn syscall(number: core::ffi::c_long, ...) -> core::ffi::c_long;
    }

    fn identity(metadata: &fs::Metadata) -> (u64, u64) { (metadata.dev(), metadata.ino()) }

    pub struct CompleteOutput {
        parent: File,
        named_parent: PathBuf,
        destination: OsString,
        stage: File,
        stage_name: OsString,
        working: PathBuf,
        published: bool,
    }

    impl CompleteOutput {
        pub fn prepare(destination: &Path) -> Result<Self, String> {
            let name = destination.file_name().ok_or("output directory needs a file name")?.to_owned();
            if name == "." || name == ".." { return Err("invalid output directory name".into()); }
            let parent = destination.parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or(Path::new("."));
            let named_parent = fs::canonicalize(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
            let parent = File::open(named_parent.join(".")).map_err(|error| error.to_string())?;
            let anchor = PathBuf::from(format!("/proc/self/fd/{}", parent.as_raw_fd()));
            let metadata = parent.metadata().map_err(|error| error.to_string())?;
            if !metadata.is_dir() || identity(&metadata) != identity(&fs::metadata(&named_parent).map_err(|error| error.to_string())?) {
                return Err("output parent changed while opening".into());
            }
            match fs::symlink_metadata(anchor.join(&name)) {
                Ok(_) => return Err(format!("refusing to replace {}", destination.display())),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {},
                Err(error) => return Err(error.to_string()),
            }
            let stage_name = loop {
                let candidate = OsString::from(format!(".sosetta-cache-stage-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
                match DirBuilder::new().mode(0o700).create(anchor.join(&candidate)) {
                    Ok(()) => break candidate,
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => return Err(error.to_string()),
                }
            };
            let stage = File::open(anchor.join(&stage_name).join(".")).map_err(|error| error.to_string())?;
            let working = PathBuf::from(format!("/proc/self/fd/{}", stage.as_raw_fd()));
            if !working.is_dir() { return Err("complete-cache publication requires mounted procfs".into()); }
            Ok(Self { parent, named_parent, destination: name, stage, stage_name, working, published: false })
        }

        pub fn path(&self) -> &Path { &self.working }

        pub fn write(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
            let mut file = OpenOptions::new().write(true).create_new(true).open(self.working.join(name))
                .map_err(|error| error.to_string())?;
            file.write_all(bytes).and_then(|()| file.sync_all()).map_err(|error| error.to_string())
        }

        pub fn publish(mut self) -> Result<(), String> {
            let expected = self.parent.metadata().map_err(|error| error.to_string())?;
            let current = fs::metadata(&self.named_parent).map_err(|error| error.to_string())?;
            if identity(&expected) != identity(&current) { return Err("output parent changed before publication".into()); }
            let parent_path = PathBuf::from(format!("/proc/self/fd/{}", self.parent.as_raw_fd()));
            let stage_entry = fs::symlink_metadata(parent_path.join(&self.stage_name)).map_err(|error| error.to_string())?;
            if !stage_entry.is_dir() || identity(&stage_entry) != identity(&self.stage.metadata().map_err(|error| error.to_string())?) {
                return Err("private cache stage changed before publication".into());
            }
            self.stage.sync_all().map_err(|error| error.to_string())?;
            let old = CString::new(self.stage_name.as_bytes()).map_err(|error| error.to_string())?;
            let new = CString::new(self.destination.as_bytes()).map_err(|error| error.to_string())?;
            // SAFETY: both C strings and the held parent descriptor live across
            // the raw syscall; musl does not export a libc renameat2 wrapper.
            let result = unsafe {
                syscall(
                    SYS_RENAMEAT2,
                    self.parent.as_raw_fd(),
                    old.as_ptr(),
                    self.parent.as_raw_fd(),
                    new.as_ptr(),
                    RENAME_NOREPLACE,
                )
            };
            if result != 0 { return Err(format!("publish cache directory: {}", io::Error::last_os_error())); }
            self.published = true;
            self.stage.set_permissions(fs::Permissions::from_mode(0o755))
                .and_then(|()| self.stage.sync_all())
                .map_err(|error| format!("cache directory published but directory permissions/sync failed: {error}"))?;
            self.parent.sync_all().map_err(|error| format!("cache directory published but parent sync failed: {error}"))
        }
    }

    impl Drop for CompleteOutput {
        fn drop(&mut self) {
            if !self.published {
                let actual = fs::read_link(&self.working).unwrap_or_else(|_| self.named_parent.join(&self.stage_name));
                eprintln!("sosetta: incomplete cache retained at {}", actual.display());
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn root() -> PathBuf {
            let root = std::env::temp_dir().join(format!("sosetta-cache-output-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            fs::create_dir(&root).unwrap();
            root
        }

        #[test]
        fn final_directory_appears_only_after_complete_publication() {
            let root = root();
            let dest = root.join("cache");
            let stage = CompleteOutput::prepare(&dest).unwrap();
            stage.write("one", b"verified").unwrap();
            assert!(!dest.exists());
            stage.publish().unwrap();
            assert_eq!(fs::read(dest.join("one")).unwrap(), b"verified");
            assert!(CompleteOutput::prepare(&dest).is_err());
            fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn concurrent_target_is_never_replaced() {
            let root = root();
            let dest = root.join("cache");
            let stage = CompleteOutput::prepare(&dest).unwrap();
            let retained = fs::read_link(stage.path()).unwrap();
            stage.write("one", b"ours").unwrap();
            fs::create_dir(&dest).unwrap();
            fs::write(dest.join("owner"), b"someone else").unwrap();
            assert!(stage.publish().is_err());
            assert_eq!(fs::metadata(retained).unwrap().permissions().mode() & 0o777, 0o700);
            assert_eq!(fs::read(dest.join("owner")).unwrap(), b"someone else");
            assert!(!dest.join("one").exists());
            fs::remove_dir_all(root).unwrap();
        }

        #[test]
        fn replaced_parent_does_not_redirect_publication() {
            let root = root();
            let parent = root.join("parent");
            fs::create_dir(&parent).unwrap();
            let stage = CompleteOutput::prepare(&parent.join("cache")).unwrap();
            fs::rename(&parent, root.join("held")).unwrap();
            fs::create_dir(&parent).unwrap();
            assert!(stage.publish().is_err());
            assert!(!parent.join("cache").exists());
            assert!(!root.join("held/cache").exists());
            fs::remove_dir_all(root).unwrap();
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux::CompleteOutput;

#[cfg(not(target_os = "linux"))]
pub struct CompleteOutput;

#[cfg(not(target_os = "linux"))]
impl CompleteOutput {
    pub fn prepare(_: &Path) -> Result<Self, String> { Err("--complete-cache requires Linux with mounted procfs".into()) }
    pub fn path(&self) -> &Path { unreachable!() }
    pub fn write(&self, _: &str, _: &[u8]) -> Result<(), String> { unreachable!() }
    pub fn publish(self) -> Result<(), String> { unreachable!() }
}
