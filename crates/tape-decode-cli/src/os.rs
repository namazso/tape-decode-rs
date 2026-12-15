use std::fs::File;
use std::io;
use std::io::{stdin, stdout};

#[cfg(unix)]
mod unix {
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::fd::{FromRawFd, RawFd};

    pub(super) fn dup_as_file<T>(file_like: T) -> io::Result<File>
    where
        T: AsRawFd,
    {
        let fd = file_like.as_raw_fd();
        let new_fd: RawFd = unsafe { libc::dup(fd) };
        if new_fd < 0 {
            return Err(io::Error::last_os_error());
        }

        Ok(unsafe { File::from_raw_fd(new_fd) })
    }

    pub(super) fn is_regular_file(file: &File) -> bool {
        file.metadata().is_ok_and(|metadata| metadata.is_file())
    }

    pub(super) fn default_sigpipe() {
        // SAFETY: a signal disposition set before any other thread exists.
        unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
    }
}

#[cfg(unix)]
use unix as imp;

#[cfg(windows)]
mod windows {
    use std::fs::File;
    use std::io;
    use std::os::windows::io::{FromRawHandle, RawHandle};
    use std::os::windows::prelude::AsRawHandle;

    pub(super) fn dup_as_file<T>(file_like: T) -> io::Result<File>
    where
        T: AsRawHandle,
    {
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::Foundation::{DuplicateHandle, DUPLICATE_SAME_ACCESS};

        let handle = file_like.as_raw_handle();
        if handle.is_null() {
            return Err(io::Error::other("standard handle is null"));
        }

        let current_process: HANDLE = -1isize as HANDLE;
        let mut duplicated: HANDLE = std::ptr::null_mut();

        let ok = unsafe {
            DuplicateHandle(
                current_process,
                handle as HANDLE,
                current_process,
                &mut duplicated,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        };

        if ok == 0 {
            return Err(io::Error::last_os_error());
        }

        if duplicated.is_null() {
            return Err(io::Error::other("duplicated standard handle is null"));
        }

        Ok(unsafe { File::from_raw_handle(duplicated as RawHandle) })
    }

    pub(super) fn is_regular_file(file: &File) -> bool {
        use windows_sys::Win32::Storage::FileSystem::{GetFileType, FILE_TYPE_DISK};

        // A pipe's metadata reads as a regular file; its type does not.
        unsafe { GetFileType(file.as_raw_handle()) == FILE_TYPE_DISK }
    }

    pub(super) fn default_sigpipe() {}
}

#[cfg(windows)]
use windows as imp;

pub fn stdin_file() -> io::Result<File> {
    imp::dup_as_file(stdin())
}

/// Whether `file` is a regular file on disk, which seeks, rather than a pipe
/// or a device.
pub fn is_regular_file(file: &File) -> bool {
    imp::is_regular_file(file)
}

pub fn stdout_file() -> io::Result<File> {
    imp::dup_as_file(stdout())
}

/// Lets a write to a closed pipe end the process quietly, as it does other
/// command-line tools, instead of failing the write: the Rust runtime starts
/// with SIGPIPE ignored.
pub fn default_sigpipe() {
    imp::default_sigpipe()
}
