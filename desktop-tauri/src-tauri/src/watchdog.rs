//! Cross-platform child process lifecycle guard.
//!
//! On Windows, attaches the spawned sidecar process to a Win32 Job Object configured with
//! `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. When this guard drops — OR even if the Tauri host
//! process crashes / is terminated by Task Manager — the OS kernel immediately terminates
//! the entire Python API + worker + FFmpeg process tree with zero zombie processes.
//!
//! On Unix, spawns/tracks the child process group and sends `SIGTERM` (escalating to `SIGKILL`
//! after a short grace period) when dropped.

use std::process::Child;

pub struct ProcessGuard {
    child: Option<Child>,
    #[cfg(windows)]
    job_handle: isize,
}

impl ProcessGuard {
    /// Wrap a spawned child process and bind its lifetime to this guard.
    pub fn new(child: Child) -> Self {
        #[cfg(windows)]
        {
            let job_handle = attach_to_kill_on_close_job(&child).unwrap_or(0);
            Self {
                child: Some(child),
                job_handle,
            }
        }
        #[cfg(not(windows))]
        {
            Self { child: Some(child) }
        }
    }

    /// Return the PID of the guarded child process, if still owned.
    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// Check whether the guarded child is still running without blocking.
    pub fn is_running(&mut self) -> bool {
        match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }

    /// Explicitly terminate the child process (and its subtree via Job Object / process group).
    pub fn terminate(&mut self) {
        if let Some(mut child) = self.child.take() {
            #[cfg(windows)]
            {
                let _ = child.kill();
                let _ = child.wait();
                if self.job_handle != 0 {
                    unsafe {
                        windows_sys::Win32::Foundation::CloseHandle(
                            self.job_handle as windows_sys::Win32::Foundation::HANDLE,
                        );
                    }
                    self.job_handle = 0;
                }
            }
            #[cfg(unix)]
            {
                let pid = child.id() as libc::pid_t;
                unsafe {
                    libc::kill(-pid, libc::SIGTERM);
                }
                for _ in 0..20 {
                    if let Ok(Some(_)) = child.try_wait() {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                }
                let _ = child.kill();
                let _ = child.wait();
            }
            #[cfg(not(any(windows, unix)))]
            {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        #[cfg(windows)]
        if self.job_handle != 0 {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(
                    self.job_handle as windows_sys::Win32::Foundation::HANDLE,
                );
            }
            self.job_handle = 0;
        }
    }

    #[cfg(windows)]
    pub fn has_job_object(&self) -> bool {
        self.job_handle != 0
    }
}

impl Drop for ProcessGuard {
    fn drop(&mut self) {
        self.terminate();
    }
}

#[cfg(windows)]
fn attach_to_kill_on_close_job(child: &Child) -> Option<isize> {
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    unsafe {
        let job: HANDLE = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return None;
        }

        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 {
            CloseHandle(job);
            return None;
        }

        let proc_handle = child.as_raw_handle() as HANDLE;
        let assigned = AssignProcessToJobObject(job, proc_handle);
        if assigned == 0 {
            CloseHandle(job);
            return None;
        }

        Some(job as isize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn guard_attaches_and_terminates_child_process() {
        #[cfg(windows)]
        let cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "ping -n 30 127.0.0.1 >nul"]);
            c
        };
        #[cfg(not(windows))]
        let cmd = {
            let mut c = Command::new("sleep");
            c.arg("30");
            c
        };

        let mut cmd = cmd;
        let child = cmd.spawn().expect("spawn test sleeper");
        let pid = child.id();
        let mut guard = ProcessGuard::new(child);

        assert_eq!(guard.pid(), Some(pid));
        assert!(guard.is_running(), "child should still be running after attach");
        #[cfg(windows)]
        assert!(guard.has_job_object(), "Windows Job Object should be attached");

        guard.terminate();
        assert!(!guard.is_running(), "child should be stopped after terminate");
    }
}
