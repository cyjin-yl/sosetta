// SPDX-License-Identifier: AGPL-3.0-only
//! Single-file publication in a caller-owned, locked cache shard on macOS.
//! All writes use the same directory descriptor, even if its parent moves.

use std::ffi::{c_char, c_int, CStr, CString};
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

// O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC from each platform's fcntl.h.
#[cfg(target_os = "macos")]
const CREATE_NEW: c_int = 0x0001 | 0x0200 | 0x0800 | 0x0100_0000;
#[cfg(target_os = "linux")]
const CREATE_NEW: c_int = 0o1 | 0o100 | 0o200 | 0o2000000;

// O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC.
#[cfg(target_os = "macos")]
const OPEN_LOCK: c_int = 0x0002 | 0x0200 | 0x0100 | 0x0004 | 0x0100_0000;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const OPEN_LOCK: c_int = 0o2 | 0o100 | 0o400000 | 0o4000 | 0o2000000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const OPEN_LOCK: c_int = 0o2 | 0o100 | 0o100000 | 0o4000 | 0o2000000;

unsafe extern "C" {
    fn openat(dir: c_int, name: *const c_char, flags: c_int, ...) -> c_int;
    fn linkat(
        from: c_int,
        src: *const c_char,
        to: c_int,
        dst: *const c_char,
        flags: c_int,
    ) -> c_int;
    fn unlinkat(dir: c_int, name: *const c_char, flags: c_int) -> c_int;
    fn fsync(fd: c_int) -> c_int;
    fn geteuid() -> u32;
}

fn check_name(path: &Path, file: &File) -> io::Result<()> {
    let named = fs::symlink_metadata(path)?;
    let held = file.metadata()?;
    if (named.dev(), named.ino()) != (held.dev(), held.ino()) {
        return Err(io::Error::other(format!(
            "cache path changed: {}",
            path.display()
        )));
    }
    Ok(())
}

fn open_child(shard: &File, name: &CStr, flags: c_int) -> io::Result<File> {
    // SAFETY: the descriptor and terminated name live through openat.
    // Darwin passes the promoted mode as a variadic int.
    let fd = unsafe { openat(shard.as_raw_fd(), name.as_ptr(), flags, 0o600 as c_int) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: openat returned a new owned descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Use a regular file for flock on Darwin. Keep the inode between calls
/// so waiters and later producers always lock the same file.
pub fn lock_shard(shard: &File) -> io::Result<File> {
    let meta = shard.metadata()?;
    // SAFETY: geteuid has no arguments or preconditions.
    if !meta.is_dir() || meta.uid() != unsafe { geteuid() } || meta.mode() & 0o022 != 0 {
        return Err(io::Error::other(
            "SOSP publication requires a private cache shard",
        ));
    }
    let lock = open_child(shard, c".sosetta.lock", OPEN_LOCK)?;
    let info = lock.metadata()?;
    if !info.is_file() || info.uid() != meta.uid() || info.nlink() != 1 || info.mode() & 0o077 != 0
    {
        return Err(io::Error::other("expected a private SOSP lock file"));
    }
    lock.lock()?;
    Ok(lock)
}

fn stage(shard: &File) -> io::Result<(CString, File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    for _ in 0..128 {
        let number = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = CString::new(format!(".sosetta-{}-{number}.tmp", std::process::id()))?;
        match open_child(shard, &name, CREATE_NEW) {
            Ok(file) => return Ok((name, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::other(
        "could not allocate a fresh SOSP staging name",
    ))
}

pub fn publish_bundle(shard: &File, path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::other("missing shard"))?;
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::other("missing bundle name"))?;
    let dest = CString::new(name.as_bytes())?;
    let dir = shard.as_raw_fd();
    check_name(parent, shard)?;
    let (temp, mut file) = stage(shard)?;
    let mut publish = || -> io::Result<()> {
        file.write_all(bytes)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.sync_all()?;
        check_name(parent, shard)?;
        // SAFETY: both names are terminated single components in the held
        // private directory. linkat fails if the destination already exists.
        if unsafe { linkat(dir, temp.as_ptr(), dir, dest.as_ptr(), 0) } != 0 {
            return Err(io::Error::last_os_error());
        }
        check_name(path, &file)
    };
    let result = publish();
    // SAFETY: the shard stays locked and private. Only our exclusively
    // created temporary name is removed, including after a failed write.
    if unsafe { unlinkat(dir, temp.as_ptr(), 0) } != 0 {
        return Err(io::Error::other(format!(
            "remove staged {temp:?}: {} (publication: {result:?})",
            io::Error::last_os_error()
        )));
    }
    result?;
    // SAFETY: use POSIX fsync on the live directory descriptor. Rust's
    // Darwin sync_all requests a device cache flush for regular files.
    if unsafe { fsync(dir) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, DirBuilderExt};

    #[test]
    fn locked_shard_publishes_once_and_cleans_stages_on_errors() {
        let root = std::env::temp_dir().join(format!("sosetta-shard-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        let shard = File::open(&root).unwrap();
        let lock_path = root.join(".sosetta.lock");
        symlink("elsewhere", &lock_path).unwrap();
        assert!(lock_shard(&shard).is_err());
        assert!(!root.join("elsewhere").exists());
        fs::remove_file(&lock_path).unwrap();
        let _lock = lock_shard(&shard).unwrap();
        let entry = root.join("entry.aot");
        publish_bundle(&shard, &entry, b"original").unwrap();
        assert_eq!(entry.metadata().unwrap().mode() & 0o777, 0o600);
        let alias = root.join("alias.aot");
        symlink(&entry, &alias).unwrap();
        for path in [&entry, &alias] {
            let err = publish_bundle(&shard, path, b"other").unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        }
        assert_eq!(fs::read(&entry).unwrap(), b"original");
        assert!(alias.is_symlink());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 3);
        let moved = root.with_extension("held");
        fs::rename(&root, &moved).unwrap();
        fs::create_dir(&root).unwrap();
        assert!(publish_bundle(&shard, &entry, b"misdirected").is_err());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        assert_eq!(fs::read(moved.join("entry.aot")).unwrap(), b"original");
        fs::remove_dir(&root).unwrap();
        fs::remove_dir_all(moved).unwrap();
    }
}
