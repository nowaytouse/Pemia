//! A private job for diagnostic subprocesses, attached at creation time.
use std::io;
use std::os::windows::{
    io::{AsRawHandle, FromRawHandle, OwnedHandle},
    process::{CommandExt, ProcThreadAttributeList},
};
use std::process::{Child, Command};
use std::ptr;
use windows_sys::Win32::System::{
    JobObjects::{
        CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject, TerminateJobObject,
    },
    Threading::PROC_THREAD_ATTRIBUTE_JOB_LIST,
};

pub(super) struct DiagnosticJob(OwnedHandle);

impl DiagnosticJob {
    pub(super) fn spawn(command: &mut Command) -> io::Result<(Child, Self)> {
        // SAFETY: An unnamed job with default security and no inherited handle.
        let raw = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: CreateJobObjectW returned a newly owned, non-null handle.
        let job = Self(unsafe { OwnedHandle::from_raw_handle(raw) });
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let len = u32::try_from(size_of_val(&limits)).map_err(io::Error::other)?;
        // SAFETY: This live job receives the documented structure and byte count.
        if unsafe {
            SetInformationJobObject(
                raw,
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                len,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        // Joining after spawn would leave a race for short-lived launchers.
        // SAFETY: The attribute is an array of live job handles. Both the
        // array and the owner outlive the list and synchronous spawn request.
        let jobs = [raw];
        let attributes = unsafe {
            ProcThreadAttributeList::build().raw_attribute(
                PROC_THREAD_ATTRIBUTE_JOB_LIST as usize,
                jobs.as_ptr(),
                size_of_val(&jobs),
            )
        }
        .finish()?;
        let child = command.spawn_with_attributes(&attributes)?;
        Ok((child, job))
    }

    pub(super) fn stop(&self) -> io::Result<()> {
        // SAFETY: This is our private handle, never a PID looked up after exit.
        if unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}
