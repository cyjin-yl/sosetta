// SPDX-License-Identifier: AGPL-3.0-only
//! No-replace publication of a translated image and its report or a single SOSP bundle.
//!
//! Both destinations are prepared before translation. Complete, synchronized
//! files are linked into place, report first. Ordinary failures retract only
//! this transaction's files. Two independently named paths cannot form an
//! atomic pair across a crash or external changes after the final checks.
//!
//! macOS stages single SOSP bundles relative to the locked private shard.
//! The Linux publisher below requires mounted procfs.
//! Held directory descriptors anchor source, destination and rollback operations;
//! mutable external stage names are never used to remove content or directories.
//! Successful and ordinary failed transactions retain empty 0700 stage directories.
//! These directories remain private: protecting against a hostile same-UID writer
//! changing their internal entries is outside this publication contract.

#[cfg(target_os = "linux")]
mod linux {
    use std::fs::{self, File, Metadata, OpenOptions};
    use std::io::{self, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_STAGE: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Identity {
        dev: u64,
        ino: u64,
    }

    impl Identity {
        fn of(metadata: &Metadata) -> Self {
            Self { dev: metadata.dev(), ino: metadata.ino() }
        }
    }

    fn fail(message: impl Into<String>) -> io::Error {
        io::Error::other(message.into())
    }

    /// Resolve the existing parent even when the destination itself is new.
    /// lstat also refuses dangling symlinks, which Path::exists would miss.
    fn new_destination(path: &Path) -> io::Result<PathBuf> {
        let name = path.file_name().ok_or_else(|| fail("destination needs a file name"))?;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let resolved = fs::canonicalize(parent)?.join(name);
        match fs::symlink_metadata(&resolved) {
            Ok(_) => Err(io::Error::new(io::ErrorKind::AlreadyExists,
                                       format!("refusing to replace {}", resolved.display()))),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(resolved),
            Err(error) => Err(error),
        }
    }

    trait FileOps {
        fn write(&self, file: &mut File, bytes: &[u8]) -> io::Result<()> { file.write_all(bytes) }
        fn flush(&self, file: &mut File) -> io::Result<()> { file.flush() }
        fn permissions(&self, file: &File, mode: u32) -> io::Result<()> {
            file.set_permissions(fs::Permissions::from_mode(mode))
        }
        fn sync(&self, file: &File) -> io::Result<()> { file.sync_all() }
        fn publish(&self, source: &Path, target: &Path) -> io::Result<()> {
            fs::hard_link(source, target)
        }
    }

    struct HostFs;
    impl FileOps for HostFs {}

    /// A held directory remains the same object after any parent-entry rename.
    /// The procfs path is only used while this File is alive. Publication is a
    /// Linux/procfs backend; no path-based fallback is allowed.
    struct DirectoryAnchor {
        file: File,
        named: PathBuf,
        identity: Identity,
    }

    impl DirectoryAnchor {
        fn open(named: &Path) -> io::Result<Self> {
            let expected = fs::symlink_metadata(named)?;
            if !expected.is_dir() {
                return Err(fail(format!("not a real directory: {}", named.display())));
            }
            // The trailing component requires a directory during lookup, so a
            // replacement FIFO cannot turn this open into a blocking file open.
            let file = File::open(named.join("."))?;
            let metadata = file.metadata()?;
            if !metadata.is_dir() || Identity::of(&metadata) != Identity::of(&expected) {
                return Err(fail(format!("directory changed while opening: {}", named.display())));
            }
            let anchor = Self { file, named: named.to_path_buf(), identity: Identity::of(&metadata) };
            anchor.check_held()?;
            anchor.check_named()?;
            Ok(anchor)
        }

        fn path(&self) -> PathBuf {
            PathBuf::from(format!("/proc/self/fd/{}", self.file.as_raw_fd()))
        }

        fn child(&self, name: &std::ffi::OsStr) -> PathBuf {
            self.path().join(name)
        }

        fn check_held(&self) -> io::Result<()> {
            let held = self.file.metadata()?;
            let proc = fs::metadata(self.path())?;
            if !held.is_dir() || !proc.is_dir()
                || Identity::of(&held) != self.identity || Identity::of(&proc) != self.identity
            {
                return Err(fail("held directory and /proc/self/fd identity do not match"));
            }
            Ok(())
        }

        fn check_named(&self) -> io::Result<()> {
            let named = fs::symlink_metadata(&self.named)?;
            if !named.is_dir() || Identity::of(&named) != self.identity {
                return Err(fail(format!("prepared directory name changed: {}", self.named.display())));
            }
            Ok(())
        }

        fn describe_child(&self, name: &std::ffi::OsStr) -> String {
            let location = match fs::read_link(self.path()) {
                Ok(current) => current.join(name).display().to_string(),
                Err(error) => format!(
                    "current location unavailable ({error}); original directory name {}",
                    self.named.display()
                ),
            };
            format!("{location} (directory dev={}, ino={})", self.identity.dev, self.identity.ino)
        }
    }

    struct Staged {
        target: PathBuf,
        parent: DirectoryAnchor,
        target_path: PathBuf,
        // This initial name is diagnostic only. It is never used for cleanup,
        // link sources or rollback claims after the directory has been opened.
        directory: PathBuf,
        stage: DirectoryAnchor,
        path: PathBuf,
        file: File,
        identity: Identity,
        published: bool,
    }

    impl Staged {
        fn create(target: PathBuf) -> io::Result<Self> {
            let parent_name = target.parent().ok_or_else(|| fail("destination lacks parent"))?;
            let name = target.file_name().ok_or_else(|| fail("destination lacks file name"))?;
            let parent = DirectoryAnchor::open(parent_name)?;
            let target_path = parent.child(name);
            let mut directory = None;
            for _ in 0..128 {
                let number = NEXT_STAGE.fetch_add(1, Ordering::Relaxed);
                let name = format!(".sosetta-stage-{}-{number}", std::process::id());
                let candidate = parent.child(std::ffi::OsStr::new(&name));
                match fs::DirBuilder::new().mode(0o700).create(&candidate) {
                    Ok(()) => {
                        directory = Some((candidate, parent_name.join(&name)));
                        break;
                    }
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => return Err(error),
                }
            }
            let (candidate, directory) = directory
                .ok_or_else(|| fail("cannot allocate a new staging directory"))?;
            let stage = DirectoryAnchor::open(&candidate).map_err(|error| {
                fail(format!("open staging directory; initial name retained at {}: {error}",
                             directory.display()))
            })?;
            let path = stage.child(std::ffi::OsStr::new("content"));
            let file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path)
                .map_err(|error| fail(format!(
                    "create staged content; directory retained at {}: {error}",
                    stage.describe_child(std::ffi::OsStr::new(""))
                )))?;
            let metadata = file.metadata()?;
            let directory_metadata = stage.file.metadata()?;
            if directory_metadata.mode() & 0o777 != 0o700
                || directory_metadata.uid() != metadata.uid()
            {
                return Err(fail(format!(
                    "staging directory is not private to its file owner; retained at {}",
                    stage.describe_child(std::ffi::OsStr::new(""))
                )));
            }
            let identity = Identity::of(&metadata);
            Ok(Self {
                target, parent, target_path, directory, stage, path, file, identity, published: false,
            })
        }

        fn owns(&self, path: &Path) -> io::Result<bool> {
            match fs::symlink_metadata(path) {
                Ok(metadata) => Ok(metadata.is_file() && Identity::of(&metadata) == self.identity),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
                Err(error) => Err(error),
            }
        }

        fn fill(&mut self, bytes: &[u8], mode: u32, ops: &impl FileOps) -> io::Result<()> {
            ops.write(&mut self.file, bytes)?;
            ops.flush(&mut self.file)?;
            // Set permissions through the descriptor, before publishing any name.
            ops.permissions(&self.file, mode)?;
            ops.sync(&self.file)?;
            if !self.owns(&self.path)? {
                return Err(fail("staged file identity changed"));
            }
            Ok(())
        }

        fn publish(&mut self, ops: &impl FileOps) -> io::Result<()> {
            self.parent.check_named()?;
            if !self.owns(&self.path)? {
                return Err(fail("staged file identity changed before publication"));
            }
            ops.publish(&self.path, &self.target_path)?;
            self.published = true;
            Ok(())
        }

        fn check_published(&self) -> io::Result<()> {
            self.parent.check_named()?;
            if self.owns(&self.target_path)? {
                Ok(())
            } else {
                Err(fail(format!("published destination changed: {}", self.target.display())))
            }
        }

        fn retract(&mut self) -> io::Result<()> {
            self.retract_with(|source, destination| fs::rename(source, destination))
        }

        /// Claim before unlinking: a replacement between lstat and rename is
        /// preserved, then restored without overwrite or named in the error.
        /// Both the target's parent and our private claim directory are held,
        /// so replacing either directory name cannot redirect the operation.
        fn retract_with(&mut self, rename: impl FnOnce(&Path, &Path) -> io::Result<()>) -> io::Result<()> {
            if !self.published {
                return Ok(());
            }
            if !self.owns(&self.target_path)? {
                self.published = false;
                return Ok(());
            }
            let claimed = self.stage.child(std::ffi::OsStr::new("rollback"));
            match fs::symlink_metadata(&claimed) {
                Ok(_) => return Err(fail(format!(
                    "rollback destination already exists: {}",
                    self.stage.describe_child(std::ffi::OsStr::new("rollback"))
                ))),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            match rename(&self.target_path, &claimed) {
                Ok(()) => self.published = false,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    self.published = false;
                    return Ok(());
                }
                Err(error) => return Err(error),
            }
            if self.owns(&claimed)? {
                fs::remove_file(&claimed)?;
                return Ok(());
            }
            let restored = fs::hard_link(&claimed, &self.target_path).is_ok();
            Err(fail(format!(
                "destination changed during rollback; foreign file preserved at {}{}",
                self.stage.describe_child(std::ffi::OsStr::new("rollback")),
                if restored { " and restored without overwrite" } else { "" }
            )))
        }

        fn clean_stage(&self) -> io::Result<()> {
            self.clean_stage_with(|path| fs::remove_file(path))
        }

        fn clean_stage_with(&self, unlink: impl FnOnce(&Path) -> io::Result<()>) -> io::Result<()> {
            match fs::symlink_metadata(&self.path) {
                Ok(metadata) if metadata.is_file() && Identity::of(&metadata) == self.identity => {
                    // self.path is beneath the held directory descriptor. A
                    // rename of the stage's parent entry cannot replace it.
                    unlink(&self.path)?;
                }
                Ok(_) => return Err(fail(format!(
                    "foreign staging file retained: {}",
                    self.stage.describe_child(std::ffi::OsStr::new("content"))
                ))),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            // Never rmdir the mutable external stage name. Successful and
            // ordinary failed operations leave their empty 0700 directories;
            // recovery evidence remains in the same held directory as well.
            if let Some(entry) = fs::read_dir(self.stage.path())?.next() {
                entry?;
                return Err(fail(format!(
                    "staging recovery evidence retained: {}",
                    self.stage.describe_child(std::ffi::OsStr::new(""))
                )));
            }
            Ok(())
        }
    }

    impl Drop for Staged {
        fn drop(&mut self) {
            if let Err(error) = self.clean_stage() {
                eprintln!(
                    "sosetta: retaining staging evidence at {} (prepared name {}): {error}",
                    self.stage.describe_child(std::ffi::OsStr::new("")),
                    self.directory.display()
                );
            }
        }
    }

    pub fn publish_bundle(_shard: &File, path: &Path, bytes: &[u8]) -> io::Result<()> {
        let mut staged = Staged::create(new_destination(path)?)?;
        staged.fill(bytes, 0o600, &HostFs)?;
        staged.publish(&HostFs)?;
        staged.check_published()?;
        staged.parent.file.sync_all()
    }

    pub struct OutputPair {
        output: Staged,
        report: Staged,
        settled: bool,
    }

    impl OutputPair {
        pub fn prepare(input: &Path, output: &Path, report: &Path) -> Result<Self, String> {
            let prepare = || -> io::Result<Self> {
                let input = fs::canonicalize(input)?;
                let output = new_destination(output)?;
                let report = new_destination(report)?;
                if output == report || output == input || report == input {
                    return Err(fail("translate needs separate input, output and report paths"));
                }
                let report = Staged::create(report)?;
                let output = Staged::create(output)?;
                Ok(Self { output, report, settled: false })
            };
            prepare().map_err(|error| format!("prepare output/report: {error}"))
        }

        pub fn finish(self, output: &[u8], report: &[u8]) -> Result<(), String> {
            self.finish_with(output, report, &HostFs)
        }

        fn finish_with(mut self, output: &[u8], report: &[u8], ops: &impl FileOps) -> Result<(), String> {
            let operation = (|| -> io::Result<()> {
                self.report.fill(report, 0o600, ops)?;
                self.output.fill(output, 0o755, ops)?;
                self.report.publish(ops)?;
                self.output.publish(ops)?;
                self.report.check_published()?;
                self.output.check_published()?;
                Ok(())
            })();
            match operation {
                Ok(()) => {
                    self.settled = true;
                    Ok(())
                }
                Err(error) => {
                    let rollback = self.rollback();
                    self.settled = true;
                    Err(format!("publish output/report: {error}{rollback}"))
                }
            }
        }

        fn rollback(&mut self) -> String {
            let mut errors = String::new();
            for staged in [&mut self.output, &mut self.report] {
                if let Err(error) = staged.retract() {
                    errors.push_str(&format!("; rollback: {error}"));
                }
            }
            errors
        }
    }

    impl Drop for OutputPair {
        fn drop(&mut self) {
            if !self.settled {
                let errors = self.rollback();
                if !errors.is_empty() {
                    eprintln!("sosetta{errors}");
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::cell::Cell;
        use std::os::unix::fs::symlink;

        fn fixture() -> (PathBuf, PathBuf, PathBuf, PathBuf) {
            // Preserve host fixtures for diagnosis; each test gets a new directory.
            let base = std::env::var_os("SOSETTA_TEST_OUTPUT_DIR").map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let number = NEXT_STAGE.fetch_add(1, Ordering::Relaxed);
            let root = base.join(format!("sosetta-publication-test-{}-{number}", std::process::id()));
            fs::create_dir(&root).unwrap();
            let input = root.join("input");
            fs::write(&input, b"synthetic input; never executed").unwrap();
            let output = root.join("output");
            let report = root.join("report");
            (root, input, output, report)
        }

        fn stages(pair: &OutputPair) -> [(PathBuf, Identity); 2] {
            [
                (pair.output.directory.clone(), pair.output.stage.identity),
                (pair.report.directory.clone(), pair.report.stage.identity),
            ]
        }

        fn assert_empty_private_stages(root: &Path, expected: &[(PathBuf, Identity)]) {
            let found: Vec<_> = fs::read_dir(root).unwrap().map(Result::unwrap)
                .filter(|entry| entry.file_name().to_string_lossy().starts_with(".sosetta-stage-"))
                .map(|entry| entry.path()).collect();
            assert_eq!(found.len(), expected.len(), "unexpected staging directory set");
            for (path, identity) in expected {
                assert!(found.contains(path), "missing original stage {}", path.display());
                let metadata = fs::symlink_metadata(path).unwrap();
                assert!(metadata.is_dir());
                assert_eq!(Identity::of(&metadata), *identity);
                assert_eq!(metadata.mode() & 0o777, 0o700);
                assert_eq!(metadata.uid(), fs::metadata(root).unwrap().uid());
                assert!(fs::read_dir(path).unwrap().next().is_none());
            }
        }

        #[test]
        fn publishes_complete_pair_and_retains_only_original_empty_private_stages() {
            let (root, input, output, report) = fixture();
            let pair = OutputPair::prepare(&input, &output, &report).unwrap();
            let retained = stages(&pair);
            pair.finish(b"synthetic output", b"{\"synthetic\":true}\n").unwrap();
            assert_eq!(fs::read(&output).unwrap(), b"synthetic output");
            assert_eq!(fs::read(&report).unwrap(), b"{\"synthetic\":true}\n");
            let metadata = fs::metadata(&output).unwrap();
            assert_eq!(metadata.mode() & 0o777, 0o755);
            assert_eq!(metadata.nlink(), 1);
            assert_eq!(fs::metadata(&report).unwrap().mode() & 0o777, 0o600);
            assert_eq!(fs::metadata(&report).unwrap().nlink(), 1);
            assert_empty_private_stages(&root, &retained);
        }

        #[test]
        fn bad_report_parent_creates_neither_output_nor_stages() {
            let (root, input, output, _) = fixture();
            assert!(OutputPair::prepare(&input, &output, &root.join("missing/report")).is_err());
            assert!(!output.exists());
            assert_empty_private_stages(&root, &[]);
        }

        #[test]
        fn preexisting_report_is_preserved_without_output() {
            let (root, input, output, report) = fixture();
            fs::write(&report, b"existing report").unwrap();
            assert!(OutputPair::prepare(&input, &output, &report).is_err());
            assert_eq!(fs::read(&report).unwrap(), b"existing report");
            assert!(!output.exists());
            assert_empty_private_stages(&root, &[]);
        }

        #[test]
        fn equal_new_paths_and_symlink_parent_aliases_are_rejected() {
            let (root, input, output, _) = fixture();
            assert!(OutputPair::prepare(&input, &output, &root.join("./output")).is_err());
            let child = root.join("child");
            fs::create_dir(&child).unwrap();
            assert!(OutputPair::prepare(&input, &output, &child.join("../output")).is_err());
            let alias = root.join("alias");
            symlink(&root, &alias).unwrap();
            assert!(OutputPair::prepare(&input, &output, &alias.join("output")).is_err());
            assert!(!output.exists());
            assert_empty_private_stages(&root, &[]);
        }

        #[test]
        fn dangling_destination_symlink_is_not_replaced() {
            let (root, input, output, report) = fixture();
            symlink("absent", &output).unwrap();
            assert!(OutputPair::prepare(&input, &output, &report).is_err());
            assert_eq!(fs::read_link(&output).unwrap(), Path::new("absent"));
            assert!(!report.exists());
            assert_empty_private_stages(&root, &[]);
        }

        struct Race<'a> {
            output: &'a Path,
            report: &'a Path,
            replaced_report: bool,
            output_collision: bool,
            calls: Cell<usize>,
        }

        impl FileOps for Race<'_> {
            fn publish(&self, source: &Path, target: &Path) -> io::Result<()> {
                let call = self.calls.get();
                self.calls.set(call + 1);
                if call == 1 {
                    if self.replaced_report {
                        fs::rename(self.report, self.report.with_extension("original-published"))?;
                        fs::write(self.report, b"other publisher's report")?;
                    }
                    if self.output_collision {
                        fs::write(self.output, b"other publisher's output")?;
                    }
                }
                fs::hard_link(source, target)
            }
        }

        #[test]
        fn publication_collision_preserves_other_output_and_retracts_own_report() {
            let (root, input, output, report) = fixture();
            let ops = Race { output: &output, report: &report, replaced_report: false,
                             output_collision: true, calls: Cell::new(0) };
            let pair = OutputPair::prepare(&input, &output, &report).unwrap();
            let retained = stages(&pair);
            let error = pair.finish_with(b"ours", b"our report", &ops).unwrap_err();
            assert!(error.contains("publish output/report"));
            assert_eq!(fs::read(&output).unwrap(), b"other publisher's output");
            assert!(!report.exists());
            assert_empty_private_stages(&root, &retained);
        }

        #[test]
        fn rollback_does_not_remove_another_publishers_report() {
            let (root, input, output, report) = fixture();
            let ops = Race { output: &output, report: &report, replaced_report: true,
                             output_collision: true, calls: Cell::new(0) };
            let pair = OutputPair::prepare(&input, &output, &report).unwrap();
            let retained = stages(&pair);
            assert!(pair.finish_with(b"ours", b"our report", &ops).is_err());
            assert_eq!(fs::read(&output).unwrap(), b"other publisher's output");
            assert_eq!(fs::read(&report).unwrap(), b"other publisher's report");
            assert_eq!(fs::read(report.with_extension("original-published")).unwrap(), b"our report");
            assert_empty_private_stages(&root, &retained);
        }

        #[test]
        fn changed_report_after_second_link_retracts_our_output() {
            let (root, input, output, report) = fixture();
            let ops = Race { output: &output, report: &report, replaced_report: true,
                             output_collision: false, calls: Cell::new(0) };
            let pair = OutputPair::prepare(&input, &output, &report).unwrap();
            let retained = stages(&pair);
            assert!(pair.finish_with(b"ours", b"our report", &ops).is_err());
            assert!(!output.exists());
            assert_eq!(fs::read(&report).unwrap(), b"other publisher's report");
            assert_empty_private_stages(&root, &retained);
        }

        #[derive(Clone, Copy, Debug)]
        enum Failure { Write, Flush, Permissions, Sync }

        struct FailAt(Failure);
        impl FileOps for FailAt {
            fn write(&self, file: &mut File, bytes: &[u8]) -> io::Result<()> {
                if matches!(self.0, Failure::Write) {
                    file.write_all(&bytes[..bytes.len().min(3)])?;
                    Err(fail("injected failure after a real partial write"))
                } else {
                    file.write_all(bytes)
                }
            }
            fn flush(&self, file: &mut File) -> io::Result<()> {
                if matches!(self.0, Failure::Flush) { Err(fail("injected flush failure")) }
                else { file.flush() }
            }
            fn permissions(&self, file: &File, mode: u32) -> io::Result<()> {
                if matches!(self.0, Failure::Permissions) && mode == 0o755 {
                    Err(io::Error::new(io::ErrorKind::PermissionDenied, "injected permission failure"))
                } else {
                    file.set_permissions(fs::Permissions::from_mode(mode))
                }
            }
            fn sync(&self, file: &File) -> io::Result<()> {
                if matches!(self.0, Failure::Sync) { Err(fail("injected sync failure")) }
                else { file.sync_all() }
            }
        }

        #[test]
        fn write_flush_permission_and_sync_failures_publish_neither_file() {
            for failure in [Failure::Write, Failure::Flush, Failure::Permissions, Failure::Sync] {
                let (root, input, output, report) = fixture();
                let pair = OutputPair::prepare(&input, &output, &report).unwrap();
                let retained = stages(&pair);
                let error = pair
                    .finish_with(b"synthetic output", b"synthetic report", &FailAt(failure)).unwrap_err();
                assert!(error.contains("injected"), "{failure:?}: {error}");
                assert!(!output.exists(), "{failure:?}");
                assert!(!report.exists(), "{failure:?}");
                assert_empty_private_stages(&root, &retained);
            }
        }

        #[test]
        fn a_replacement_during_rollback_claim_is_restored_and_retained() {
            let (root, input, output, report) = fixture();
            let mut pair = OutputPair::prepare(&input, &output, &report).unwrap();
            pair.report.fill(b"our report", 0o600, &HostFs).unwrap();
            pair.report.publish(&HostFs).unwrap();
            let preserved = report.with_extension("before-race");
            let error = pair.report.retract_with(|source, claimed| {
                fs::rename(source, &preserved)?;
                fs::write(source, b"replacement during claim")?;
                fs::rename(source, claimed)
            }).unwrap_err();
            assert!(error.to_string().contains("foreign file preserved"));
            assert_eq!(fs::read(&report).unwrap(), b"replacement during claim");
            let recovery = pair.report.directory.join("rollback");
            assert_eq!(fs::read(&recovery).unwrap(), b"replacement during claim");
            assert_eq!(fs::read(&preserved).unwrap(), b"our report");
            drop(pair);
            assert!(!output.exists());
            assert_eq!(fs::read(&recovery).unwrap(), b"replacement during claim");
            assert!(root.exists());
        }
        fn assert_empty_held_stage(path: &Path, identity: Identity, owner: u32) {
            let metadata = fs::symlink_metadata(path).unwrap();
            assert!(metadata.is_dir());
            assert_eq!(Identity::of(&metadata), identity);
            assert_eq!(metadata.mode() & 0o777, 0o700);
            assert_eq!(metadata.uid(), owner);
            assert!(fs::read_dir(path).unwrap().next().is_none());
        }

        #[test]
        fn cleanup_uses_held_directory_after_metadata_then_parent_entry_replacement() {
            let (root, input, output, report) = fixture();
            let mut pair = OutputPair::prepare(&input, &output, &report).unwrap();
            pair.report.fill(b"our staged report", 0o600, &HostFs).unwrap();
            let original = pair.report.directory.clone();
            let held = root.join("held-report-stage");
            let original_id = pair.report.stage.identity;
            let output_stage = (pair.output.directory.clone(), pair.output.stage.identity);
            let replacement_id = Cell::new(None);
            let hook_ran = Cell::new(false);
            pair.report.clean_stage_with(|anchored_content| {
                // This callback is after the real owned-content lstat and
                // immediately before the real unlink: no timing or sleep.
                hook_ran.set(true);
                fs::rename(&original, &held)?;
                fs::create_dir(&original)?;
                fs::write(original.join("content"), b"foreign content survives cleanup")?;
                replacement_id.set(Some(Identity::of(&fs::symlink_metadata(&original)?)));
                fs::remove_file(anchored_content)
            }).unwrap();
            assert!(hook_ran.get());
            assert_eq!(fs::read(original.join("content")).unwrap(), b"foreign content survives cleanup");
            assert_eq!(Identity::of(&fs::symlink_metadata(&original).unwrap()), replacement_id.get().unwrap());
            assert!(!held.join("content").exists());
            drop(pair);
            assert_eq!(fs::read(original.join("content")).unwrap(), b"foreign content survives cleanup");
            let owner = fs::metadata(&root).unwrap().uid();
            assert_empty_held_stage(&held, original_id, owner);
            assert_empty_held_stage(&output_stage.0, output_stage.1, owner);
            assert!(!output.exists() && !report.exists());
            assert_eq!(fs::read_dir(&root).unwrap().count(), 4);
        }

        struct FailWriteAfterStageReplacement<'a> {
            stage: &'a Path,
            held: &'a Path,
        }

        impl FileOps for FailWriteAfterStageReplacement<'_> {
            fn write(&self, file: &mut File, bytes: &[u8]) -> io::Result<()> {
                file.write_all(&bytes[..bytes.len().min(3)])?;
                fs::rename(self.stage, self.held)?;
                fs::create_dir(self.stage)?;
                fs::write(self.stage.join("content"), b"foreign content survives failed-fill Drop")?;
                Err(fail("injected write failure after stage entry replacement"))
            }
        }

        #[test]
        fn failed_fill_drop_cleans_only_the_held_stage() {
            let (root, input, output, report) = fixture();
            let pair = OutputPair::prepare(&input, &output, &report).unwrap();
            let original = pair.report.directory.clone();
            let held = root.join("held-report-stage");
            let original_id = pair.report.stage.identity;
            let output_stage = (pair.output.directory.clone(), pair.output.stage.identity);
            let ops = FailWriteAfterStageReplacement { stage: &original, held: &held };
            let error = pair.finish_with(b"our output", b"our report", &ops).unwrap_err();
            assert!(error.contains("injected write failure"));
            assert_eq!(fs::read(original.join("content")).unwrap(),
                       b"foreign content survives failed-fill Drop");
            let owner = fs::metadata(&root).unwrap().uid();
            assert_empty_held_stage(&held, original_id, owner);
            assert_empty_held_stage(&output_stage.0, output_stage.1, owner);
            assert!(!output.exists() && !report.exists());
            assert_eq!(fs::read_dir(&root).unwrap().count(), 4);
        }

        struct ReplaceStageBeforeLink<'a> {
            stage: &'a Path,
            held: &'a Path,
            calls: Cell<usize>,
        }

        impl FileOps for ReplaceStageBeforeLink<'_> {
            fn publish(&self, source: &Path, target: &Path) -> io::Result<()> {
                if self.calls.get() == 0 {
                    fs::rename(self.stage, self.held)?;
                    fs::create_dir(self.stage)?;
                    fs::write(self.stage.join("content"), b"foreign content is never the link source")?;
                }
                self.calls.set(self.calls.get() + 1);
                fs::hard_link(source, target)
            }
        }

        #[test]
        fn publication_source_stays_in_held_stage_after_parent_entry_replacement() {
            let (root, input, output, report) = fixture();
            let pair = OutputPair::prepare(&input, &output, &report).unwrap();
            let original = pair.report.directory.clone();
            let held = root.join("held-report-stage");
            let original_id = pair.report.stage.identity;
            let output_stage = (pair.output.directory.clone(), pair.output.stage.identity);
            let ops = ReplaceStageBeforeLink { stage: &original, held: &held, calls: Cell::new(0) };
            pair.finish_with(b"our output", b"our report", &ops).unwrap();
            assert_eq!(ops.calls.get(), 2);
            assert_eq!(fs::read(&output).unwrap(), b"our output");
            assert_eq!(fs::read(&report).unwrap(), b"our report");
            assert_eq!(fs::read(original.join("content")).unwrap(),
                       b"foreign content is never the link source");
            assert_eq!(fs::metadata(&output).unwrap().nlink(), 1);
            assert_eq!(fs::metadata(&report).unwrap().nlink(), 1);
            let owner = fs::metadata(&root).unwrap().uid();
            assert_empty_held_stage(&held, original_id, owner);
            assert_empty_held_stage(&output_stage.0, output_stage.1, owner);
            assert_eq!(fs::read_dir(&root).unwrap().count(), 6);
        }

        #[test]
        fn rollback_claim_stays_in_held_stage_after_parent_entry_replacement() {
            let (root, input, output, report) = fixture();
            let mut pair = OutputPair::prepare(&input, &output, &report).unwrap();
            pair.report.fill(b"our report", 0o600, &HostFs).unwrap();
            pair.report.publish(&HostFs).unwrap();
            let original = pair.report.directory.clone();
            let held = root.join("held-report-stage");
            let original_id = pair.report.stage.identity;
            let output_stage = (pair.output.directory.clone(), pair.output.stage.identity);
            pair.report.retract_with(|source, claimed| {
                // The destination-absence/owned-target checks have already run.
                fs::rename(&original, &held)?;
                fs::create_dir(&original)?;
                fs::write(original.join("content"), b"foreign content")?;
                fs::write(original.join("rollback"), b"foreign rollback sentinel")?;
                fs::rename(source, claimed)
            }).unwrap();
            assert!(!report.exists());
            assert_eq!(fs::read(original.join("rollback")).unwrap(), b"foreign rollback sentinel");
            assert_eq!(fs::read(original.join("content")).unwrap(), b"foreign content");
            assert!(!held.join("rollback").exists());
            drop(pair);
            let owner = fs::metadata(&root).unwrap().uid();
            assert_empty_held_stage(&held, original_id, owner);
            assert_empty_held_stage(&output_stage.0, output_stage.1, owner);
            assert_eq!(fs::read(original.join("rollback")).unwrap(), b"foreign rollback sentinel");
            assert_eq!(fs::read(original.join("content")).unwrap(), b"foreign content");
            assert!(!output.exists());
            assert_eq!(fs::read_dir(&root).unwrap().count(), 4);
        }

        struct ReplaceTargetParentBeforeLink<'a> {
            parent: &'a Path,
            held: &'a Path,
            calls: Cell<usize>,
        }

        impl FileOps for ReplaceTargetParentBeforeLink<'_> {
            fn publish(&self, source: &Path, target: &Path) -> io::Result<()> {
                assert_eq!(self.calls.get(), 0);
                self.calls.set(1);
                fs::rename(self.parent, self.held)?;
                fs::create_dir(self.parent)?;
                fs::write(self.parent.join("output"), b"foreign output in replacement parent")?;
                fs::write(self.parent.join("report"), b"foreign report in replacement parent")?;
                fs::hard_link(source, target)
            }
        }

        #[test]
        fn replaced_target_parent_is_rejected_and_rollback_uses_prepared_parent() {
            let (root, input, _, _) = fixture();
            let parent = root.join("destination");
            let held = root.join("held-destination");
            fs::create_dir(&parent).unwrap();
            let output = parent.join("output");
            let report = parent.join("report");
            let pair = OutputPair::prepare(&input, &output, &report).unwrap();
            let retained = stages(&pair);
            let ops = ReplaceTargetParentBeforeLink { parent: &parent, held: &held, calls: Cell::new(0) };
            let error = pair.finish_with(b"our output", b"our report", &ops).unwrap_err();
            assert!(error.contains("prepared directory name changed"), "{error}");
            assert_eq!(ops.calls.get(), 1);
            assert_eq!(fs::read(&output).unwrap(), b"foreign output in replacement parent");
            assert_eq!(fs::read(&report).unwrap(), b"foreign report in replacement parent");
            assert!(!held.join("output").exists() && !held.join("report").exists());
            let moved: Vec<_> = retained.into_iter()
                .map(|(path, identity)| (held.join(path.strip_prefix(&parent).unwrap()), identity))
                .collect();
            assert_empty_private_stages(&held, &moved);
            assert_eq!(fs::read_dir(&held).unwrap().count(), 2);
            assert_eq!(fs::read_dir(&parent).unwrap().count(), 2);
            assert_eq!(fs::read_dir(&root).unwrap().count(), 3);
        }

    }
}

#[cfg(target_os = "linux")]
pub use linux::{publish_bundle, OutputPair};

#[cfg(any(
    target_os = "macos",
    all(test, target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))
))]
mod shard;
#[cfg(target_os = "macos")]
pub use shard::{lock_shard, publish_bundle};

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn publish_bundle(_: &std::fs::File, _: &std::path::Path, _: &[u8]) -> std::io::Result<()> {
    Err(std::io::Error::other("SOSP publication requires macOS or Linux with mounted /proc/self/fd"))
}

#[cfg(not(target_os = "linux"))]
pub struct OutputPair;

#[cfg(not(target_os = "linux"))]
impl OutputPair {
    pub fn prepare(_: &std::path::Path, _: &std::path::Path, _: &std::path::Path) -> Result<Self, String> {
        Err("no-replace paired translation publication requires Linux with mounted /proc/self/fd".into())
    }

    pub fn finish(self, _: &[u8], _: &[u8]) -> Result<(), String> {
        Err("no-replace paired translation publication requires Linux with mounted /proc/self/fd".into())
    }
}
