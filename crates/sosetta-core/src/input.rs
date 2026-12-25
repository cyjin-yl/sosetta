// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Stable, bounded-heap input bytes for the cache reader and writer.
//!
//! A read-only `MAP_PRIVATE` view of a caller's file is not a snapshot: another
//! process can overwrite its pages or truncate it underneath a Rust slice.
//! Disk inputs therefore use a separate private backing file. It is unlinked
//! before copying, populated through one writable descriptor, then mapped only
//! after that descriptor is closed. Source identity and modification times are
//! checked around the snapshot. No source inode remains behind the returned
//! slice. On Linux a reflink is attempted first; other filesystems use a fixed
//! 64 KiB copy buffer. Owned bytes remain available for authored fixtures.
//!
//! `SOSETTA_SNAPSHOT_DIR` selects the scratch filesystem (otherwise the system
//! temporary directory). Use a disk-backed directory for caches larger than
//! memory: tmpfs, including a tmpfs `/tmp`, still charges the copied pages to
//! memory. Snapshot files and directories are private and immediately removed;
//! hostile same-UID processes opening their private descriptors during creation
//! are outside this contract, as is arbitrary modification of process memory.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

const COPY_BYTES: usize = 64 * 1024;

/// The bytes of one input, detached from all caller-owned on-disk files.
pub enum FileData {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mapped(FileMap),
}

impl From<Vec<u8>> for FileData {
    fn from(data: Vec<u8>) -> Self { Self::Owned(data) }
}

impl std::ops::Deref for FileData {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(data) => data,
            #[cfg(unix)]
            Self::Mapped(mapping) => mapping.bytes(),
        }
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn checked_length(length: u64) -> io::Result<usize> {
    usize::try_from(length).ok().filter(|&length| length <= isize::MAX as usize)
        .ok_or_else(|| invalid("input is too large for a Rust slice"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SourceIdentity {
    length: u64,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    #[cfg(unix)]
    mtime: (i64, i64),
    #[cfg(unix)]
    ctime: (i64, i64),
    #[cfg(not(unix))]
    modified: std::time::SystemTime,
}

impl SourceIdentity {
    fn of(file: &File) -> io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(invalid("input is not a regular file"));
        }
        checked_length(metadata.len())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Ok(Self {
                length: metadata.len(), device: metadata.dev(), inode: metadata.ino(),
                mtime: (metadata.mtime(), metadata.mtime_nsec()),
                ctime: (metadata.ctime(), metadata.ctime_nsec()),
            })
        }
        #[cfg(not(unix))]
        { Ok(Self { length: metadata.len(), modified: metadata.modified()? }) }
    }

    fn check(&self, file: &File) -> io::Result<()> {
        if *self != Self::of(file)? {
            return Err(invalid("source changed while creating the input snapshot"));
        }
        Ok(())
    }
}

/// Copy exactly the opened file's recorded size, never following later growth.
fn copy_bounded(source: &mut impl Read, destination: &mut impl Write, length: u64) -> io::Result<()> {
    let mut buffer = [0u8; COPY_BYTES];
    let mut remaining = length;
    while remaining != 0 {
        let count = usize::try_from(remaining.min(COPY_BYTES as u64)).unwrap();
        source.read_exact(&mut buffer[..count])?;
        destination.write_all(&buffer[..count])?;
        remaining -= count as u64;
    }
    let mut extra = [0u8; 1];
    if source.read(&mut extra)? != 0 {
        return Err(invalid("source grew while creating the input snapshot"));
    }
    destination.flush()
}

impl FileData {
    /// Capture bytes in the configured scratch filesystem, independently of
    /// later writes, replacement or truncation of `path`.
    pub fn open(path: &Path) -> io::Result<Self> {
        let root = std::env::var_os("SOSETTA_SNAPSHOT_DIR")
            .map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
        Self::open_in(path, &root)
    }

    /// Choose the scratch filesystem explicitly. `scratch` must already exist
    /// and be a trusted directory; snapshots need up to the input's disk size.
    pub fn open_in(path: &Path, scratch: &Path) -> io::Result<Self> {
        let capture = || -> io::Result<Self> {
            let mut options = std::fs::OpenOptions::new();
            options.read(true);
            // A substituted FIFO must not block before the regular-file check.
            #[cfg(any(target_os = "linux", target_os = "android"))]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.custom_flags(0o4000); // O_NONBLOCK, ignored for regular files
            }
            let mut source = options.open(path)?;
            let before = SourceIdentity::of(&source)?;
            if before.length == 0 {
                before.check(&source)?;
                return Ok(Self::Owned(Vec::new()));
            }
            #[cfg(unix)]
            {
                let mapping = snapshot::freeze(&mut source, &before, scratch)?;
                Ok(Self::Mapped(mapping))
            }
            #[cfg(not(unix))]
            {
                let _ = scratch;
                let mut data = Vec::new();
                data.try_reserve_exact(checked_length(before.length)?)
                    .map_err(|error| io::Error::other(error.to_string()))?;
                copy_bounded(&mut source, &mut data, before.length)?;
                before.check(&source)?;
                Ok(Self::Owned(data))
            }
        };
        capture().map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))
    }
}

#[cfg(unix)]
mod snapshot {
    use super::*;
    use std::fs::{self, DirBuilder, Metadata, OpenOptions};
    use std::io::{Seek, SeekFrom};
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn same_file(first: &Metadata, second: &Metadata) -> bool {
        first.dev() == second.dev() && first.ino() == second.ino()
    }

    /// Exists only while opening the two descriptors; neither a pathname nor
    /// a writable descriptor survives into the mapped reader.
    struct Pending {
        directory: PathBuf,
        identity: Metadata,
        child: Option<Metadata>,
    }

    impl Pending {
        fn new(root: &Path) -> io::Result<Self> {
            let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .map_err(|error| io::Error::other(error.to_string()))?.as_nanos();
            for _ in 0..256 {
                let next = NEXT.fetch_add(1, Ordering::Relaxed);
                let directory = root.join(format!(".sosetta-input-{}-{time:x}-{next:x}", std::process::id()));
                match DirBuilder::new().mode(0o700).create(&directory) {
                    Ok(()) => {
                        let identity = fs::symlink_metadata(&directory)?;
                        return Ok(Self { directory, identity, child: None });
                    }
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => return Err(error),
                }
            }
            Err(io::Error::new(io::ErrorKind::AlreadyExists, "cannot create private input snapshot"))
        }

        fn open_unlinked(mut self) -> io::Result<(File, File)> {
            let path = self.directory.join("bytes");
            let writer = OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).open(&path)?;
            self.child = Some(writer.metadata()?);
            let reader = File::open(&path)?;
            if !same_file(self.child.as_ref().unwrap(), &reader.metadata()?) {
                return Err(invalid("private snapshot changed while opening"));
            }
            // Remove the only name before copying any input. A killed copier
            // leaves no named large temporary file behind.
            fs::remove_file(&path)?;
            self.child = None;
            fs::remove_dir(&self.directory)?;
            Ok((writer, reader))
        }
    }

    impl Drop for Pending {
        fn drop(&mut self) {
            // On an ordinary error/unwind only our own entries are removed;
            // never recursively clean an externally replaced directory.
            if fs::symlink_metadata(&self.directory).is_ok_and(|current| same_file(&self.identity, &current)) {
                if let Some(identity) = &self.child {
                    let path = self.directory.join("bytes");
                    if fs::symlink_metadata(&path).is_ok_and(|current| same_file(identity, &current)) {
                        let _ = fs::remove_file(path);
                    }
                }
                let _ = fs::remove_dir(&self.directory);
            }
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn reflink(source: &File, destination: &File) -> bool {
        use core::ffi::{c_int, c_ulong};
        use std::os::fd::AsRawFd;
        unsafe extern "C" { fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int; }
        // linux/fs.h: FICLONE = _IOW(0x94, 9, int). Source and destination
        // descriptors stay open; a successful clone has filesystem COW storage.
        const FICLONE: c_ulong = 0x4004_9409;
        unsafe { ioctl(destination.as_raw_fd(), FICLONE, source.as_raw_fd()) == 0 }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn reflink(_: &File, _: &File) -> bool { false }

    /// Leaves out blocks of zeros, which then read as zeros from a hole. A cache cut
    /// down to a few images is mostly holes, and its snapshot stays as small.
    struct Holes<'a>(&'a mut File);

    impl Write for Holes<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.iter().any(|&byte| byte != 0) {
                return self.0.write(bytes);
            }
            self.0.seek(SeekFrom::Current(bytes.len() as i64))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> { self.0.flush() }
    }

    pub(super) fn freeze(source: &mut File, before: &SourceIdentity, scratch: &Path) -> io::Result<FileMap> {
        let (mut writer, reader) = Pending::new(scratch).and_then(Pending::open_unlinked)
            .map_err(|error| io::Error::new(error.kind(), format!("snapshot directory {}: {error}", scratch.display())))?;
        if !reflink(source, &writer) {
            // A failed platform optimization cannot leave a partial snapshot.
            writer.set_len(0)?;
            writer.seek(SeekFrom::Start(0))?;
            source.seek(SeekFrom::Start(0))?;
            copy_bounded(source, &mut Holes(&mut writer), before.length)?;
            writer.set_len(before.length)?;
        }
        before.check(source)?;
        if writer.metadata()?.len() != before.length {
            return Err(invalid("snapshot length differs from the opened source"));
        }
        writer.set_permissions(fs::Permissions::from_mode(0o400))?;
        // No code ever maps while the library owns a writable descriptor. The
        // reader is read-only, and both names were removed before the copy.
        drop(writer);
        FileMap::new(&reader, checked_length(before.length)?)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn private_stage_is_removed_on_unwind() {
            let root = super::super::tests::Scratch::new();
            let pending = Pending::new(&root.0).unwrap();
            assert!(std::panic::catch_unwind(|| {
                let _pending = pending;
                panic!("authored snapshot setup interruption");
            }).is_err());
            assert_eq!(fs::read_dir(&root.0).unwrap().count(), 0);
        }
    }
}

/// A read-only mapping of private, unlinked snapshot storage, unmapped on drop.
#[cfg(unix)]
pub struct FileMap {
    address: *mut core::ffi::c_void,
    length: usize,
}

#[cfg(unix)]
mod sys {
    use core::ffi::{c_int, c_void};
    #[cfg(any(target_os = "linux", target_os = "android"))]
    type Offset = core::ffi::c_long;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    type Offset = i64;
    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    unsafe extern "C" {
        pub fn mmap(address: *mut c_void, length: usize, prot: c_int, flags: c_int, fd: c_int, offset: Offset) -> *mut c_void;
        pub fn munmap(address: *mut c_void, length: usize) -> c_int;
    }
}

#[cfg(unix)]
impl FileMap {
    /// Only `snapshot::freeze` calls this, after closing the last writer.
    fn new(file: &File, length: usize) -> io::Result<Self> {
        use std::os::fd::AsRawFd;
        if length == 0 || length > isize::MAX as usize {
            return Err(invalid("invalid snapshot mapping length"));
        }
        // SAFETY: the backing is a completed snapshot, not the source file.
        // It has no names or write descriptors, and is at least `length` bytes.
        let address = unsafe {
            sys::mmap(core::ptr::null_mut(), length, sys::PROT_READ, sys::MAP_PRIVATE, file.as_raw_fd(), 0)
        };
        if address == sys::MAP_FAILED { return Err(io::Error::last_os_error()); }
        // A non-null slice pointer is required even for a platform that permits
        // a mapping at address zero. Refuse rather than materialize such a slice.
        if address.is_null() {
            unsafe { sys::munmap(address, length) };
            return Err(invalid("snapshot mapped at a null address"));
        }
        Ok(Self { address, length })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: bounded non-null readable mapping, inaccessible to writers,
        // tied to self's lifetime. Source truncation cannot affect this inode.
        unsafe { core::slice::from_raw_parts(self.address.cast::<u8>(), self.length) }
    }
}

#[cfg(unix)]
impl Drop for FileMap {
    fn drop(&mut self) {
        // SAFETY: unmap exactly the private mapping once, after the final borrow.
        unsafe { sys::munmap(self.address, self.length) };
    }
}

// SAFETY: only immutable slices are exposed, and the independent backing has
// neither names nor retained write descriptors. Shared readers cannot mutate it.
#[cfg(unix)]
unsafe impl Send for FileMap {}
#[cfg(unix)]
unsafe impl Sync for FileMap {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEST: AtomicU64 = AtomicU64::new(0);

    pub(super) struct Scratch(pub PathBuf);
    impl Scratch {
        pub(super) fn new() -> Self {
            let path = std::env::temp_dir().join(format!("sosetta-input-tests-{}-{}",
                std::process::id(), NEXT_TEST.fetch_add(1, Ordering::Relaxed)));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    #[test]
    fn frozen_bytes_survive_source_overwrite_truncation_and_replacement() {
        let root = Scratch::new();
        let source = root.0.join("source");
        let original: Vec<u8> = (0..3 * COPY_BYTES + 17).map(|index| (index % 251) as u8).collect();
        fs::write(&source, &original).unwrap();
        let input = FileData::open_in(&source, &root.0).unwrap();
        #[cfg(unix)]
        assert!(matches!(input, FileData::Mapped(_)));
        let borrowed = &input[..];
        fs::write(&source, vec![0xff; original.len()]).unwrap();
        assert_eq!(borrowed, original);
        File::create(&source).unwrap();
        assert_eq!(borrowed, original);
        fs::remove_file(&source).unwrap();
        fs::write(&source, b"unrelated replacement").unwrap();
        assert_eq!(borrowed, original);
        // The source is the only named entry throughout the snapshot lifetime.
        assert_eq!(fs::read_dir(&root.0).unwrap().count(), 1);
        drop(input);
        assert_eq!(fs::read_dir(&root.0).unwrap().count(), 1);
    }

    #[test]
    fn frozen_bytes_are_shared_without_reopening_the_source() {
        let root = Scratch::new();
        let source = root.0.join("source");
        fs::write(&source, b"independent immutable input").unwrap();
        let input = std::sync::Arc::new(FileData::open_in(&source, &root.0).unwrap());
        fs::remove_file(&source).unwrap();
        let threads: Vec<_> = (0..4).map(|_| {
            let input = input.clone();
            std::thread::spawn(move || assert_eq!(&input[..], b"independent immutable input"))
        }).collect();
        for thread in threads { thread.join().unwrap(); }
        assert_eq!(fs::read_dir(&root.0).unwrap().count(), 0);
    }

    #[test]
    fn bounded_copy_does_not_request_whole_file_buffers() {
        struct Chunked { left: usize, largest: usize }
        impl Read for Chunked {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                self.largest = self.largest.max(buffer.len());
                let count = self.left.min(buffer.len());
                buffer[..count].fill(0x5a);
                self.left -= count;
                Ok(count)
            }
        }
        let length = 11 * COPY_BYTES + 7;
        let mut source = Chunked { left: length, largest: 0 };
        copy_bounded(&mut source, &mut io::sink(), length as u64).unwrap();
        assert_eq!(source.left, 0);
        assert_eq!(source.largest, COPY_BYTES);
        assert!(copy_bounded(&mut &b"short"[..], &mut io::sink(), 6).is_err());
        assert!(copy_bounded(&mut &b"growth"[..], &mut io::sink(), 5).is_err());
    }

    #[test]
    fn empty_inputs_and_oversize_lengths_have_defined_behavior() {
        let root = Scratch::new();
        let source = root.0.join("empty");
        File::create(&source).unwrap();
        assert!(FileData::open_in(&source, &root.0).unwrap().is_empty());
        assert!(checked_length(u64::MAX).is_err());
        assert_eq!(checked_length(1).unwrap(), 1);
        assert!(FileData::open_in(&root.0, &root.0).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn changing_source_identity_during_snapshot_is_rejected_and_cleaned_up() {
        use std::os::unix::fs::FileExt;
        let root = Scratch::new();
        let path = root.0.join("source");
        fs::write(&path, b"original bytes").unwrap();
        let mut source = File::open(&path).unwrap();
        let before = SourceIdentity::of(&source).unwrap();
        let writable = fs::OpenOptions::new().write(true).open(&path).unwrap();
        // Keep size and restore mtime: ctime still records the overwrite.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let mtime = source.metadata().unwrap().modified().unwrap();
        writable.write_at(b"changed!", 0).unwrap();
        writable.set_times(fs::FileTimes::new().set_modified(mtime)).unwrap();
        let after = SourceIdentity::of(&source).unwrap();
        assert_eq!(before.length, after.length);
        assert_eq!(before.mtime, after.mtime);
        assert_ne!(before.ctime, after.ctime);
        let error = snapshot::freeze(&mut source, &before, &root.0).err().unwrap();
        assert!(error.to_string().contains("source changed"));
        assert_eq!(fs::read_dir(&root.0).unwrap().count(), 1);
    }
}
