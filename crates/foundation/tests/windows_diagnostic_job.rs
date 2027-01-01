#![cfg(windows)]

// The worker and its grandchild are copies of this test binary. No installed
// maintenance tool or external process is used.
use foundation::process_runner::ManagedProcess;
use std::fs::File;
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

const MODE: &str = "PEMIA_WINDOWS_JOB_TEST_ROLE";

fn worker(folder: &Path, role: &str) -> io::Result<Command> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args([
        "--exact",
        "diagnostic_job_owns_only_its_own_tree",
        "--nocapture",
    ])
    .current_dir(folder)
    .env(MODE, role);
    Ok(cmd)
}

fn wait_for_ready(folder: &Path) -> io::Result<()> {
    let now = Instant::now();
    while !folder.join("ready").try_exists()? {
        if now.elapsed() > Duration::from_secs(5) {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "worker did not start",
            ));
        }
        thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}

fn hold() -> io::Result<()> {
    let _lease = File::options()
        .create_new(true)
        .write(true)
        .share_mode(0)
        .open("lease")?;
    File::create_new("ready")?;
    // Bound the failure case even if isolation is broken. Retain both pipes.
    thread::sleep(Duration::from_secs(15));
    File::create_new("escaped")?;
    Ok(())
}

fn subprocess(role: &str) -> io::Result<()> {
    let here = std::env::current_dir()?;
    assert!(
        here.canonicalize()?
            .starts_with(std::env::temp_dir().canonicalize()?)
    );
    assert!(here.join("synthetic").is_file());
    if role == "leaf" {
        return hold();
    }
    if role == "failure" {
        std::process::exit(37);
    }
    let mut leaf = worker(&here, "leaf")?.spawn()?;
    wait_for_ready(&here)?;
    assert!(leaf.try_wait()?.is_none());
    println!("child output retained");
    eprintln!("child detail retained");
    if role == "wait" {
        leaf.wait()?;
    }
    Ok(())
}

fn start(role: &str) -> Result<(tempfile::TempDir, ManagedProcess), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    File::create_new(root.path().join("synthetic"))?;
    let proc = ManagedProcess::spawn_captured_isolated(&mut worker(root.path(), role)?)?;
    wait_for_ready(root.path())?;
    Ok((root, proc))
}

fn released(folder: &Path) -> io::Result<()> {
    let start = Instant::now();
    while let Err(e) = File::open(folder.join("lease")) {
        if e.raw_os_error() != Some(32) || start.elapsed() > Duration::from_secs(3) {
            return Err(e);
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(!folder.join("escaped").try_exists()?);
    Ok(())
}

#[test]
fn diagnostic_job_owns_only_its_own_tree() -> Result<(), Box<dyn std::error::Error>> {
    if let Ok(role) = std::env::var(MODE) {
        return Ok(subprocess(&role)?);
    }
    // This second job must survive cleanup of the first.
    let (other, other_job) = start("wait")?;
    let begin = Instant::now();
    let (dir, completed) = start("exit")?;
    let report = completed.wait_timeout(Duration::from_secs(5), "short-lived leader")?;
    assert!(report.status.success() && report.stdout.contains("child output retained"));
    assert!(report.stderr.contains("child detail retained"));
    assert!(begin.elapsed() < Duration::from_secs(10));
    released(dir.path())?;
    assert!(matches!(File::open(other.path().join("lease")),Err(e) if e.raw_os_error()==Some(32)));
    drop(other_job);
    released(other.path())?;
    println!("leader exit, pipe release, other-job survival and drop passed");

    let (dir, waiting) = start("wait")?;
    let err = waiting
        .wait_timeout(Duration::from_millis(100), "timed probe")
        .err()
        .ok_or("deadline passed")?;
    assert!(err.to_string().contains("timed out"), "{err}");
    released(dir.path())?;
    let (dir, cancelled) = start("wait")?;
    let err = cancelled
        .wait_liveness_timeout_cancellable(
            Duration::from_secs(2),
            Duration::from_secs(3),
            "cancelled probe",
            || Ok(true),
        )
        .err()
        .ok_or("cancellation passed")?;
    assert!(err.to_string().contains("cancelled by user"), "{err}");
    released(dir.path())?;
    println!("deadline and cancellation passed");

    let dir = tempfile::tempdir()?;
    File::create_new(dir.path().join("synthetic"))?;
    let failed = ManagedProcess::spawn_captured_isolated(&mut worker(dir.path(), "failure")?)?
        .wait_timeout(Duration::from_secs(5), "failed probe")?;
    assert_eq!(failed.status.code(), Some(37));
    assert!(
        ManagedProcess::spawn_captured_isolated(&mut Command::new(dir.path().join("missing.exe")))
            .is_err()
    );
    println!("non-zero status and spawn error passed");
    Ok(())
}
