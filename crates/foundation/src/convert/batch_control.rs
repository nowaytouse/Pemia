//! GUI-only cooperative control at durable batch boundaries.
//!
//! The GUI atomically replaces `MFB_BATCH_CONTROL_FILE` with `state\ntoken`.
//! A matching `<file>.ack` is written only after every guarded transaction has
//! completed. Ordinary CLI runs have no control file and remain unchanged.

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

const CONTROL_ENV: &str = "MFB_BATCH_CONTROL_FILE";
const POLL_INTERVAL: Duration = Duration::from_millis(100);
static ACTIVE: Mutex<usize> = Mutex::new(0);
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
static FINAL_VERIFICATION_ACTIVE: AtomicBool = AtomicBool::new(false);
static PHOTOS_DECISION: Mutex<()> = Mutex::new(());

#[derive(Debug)]
struct FinalVerificationInterrupted;

impl std::fmt::Display for FinalVerificationInterrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "final verification stopped at a safe boundary")
    }
}
impl std::error::Error for FinalVerificationInterrupted {}

/// Distinguish this request from unrelated interruption or cancellation.
#[must_use]
pub fn is_final_verification_interruption(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::Interrupted
        && error
            .get_ref()
            .is_some_and(<dyn std::error::Error + Send + Sync>::is::<FinalVerificationInterrupted>)
}

/// A request to end final verification without granting cleanup authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalVerificationChoice {
    Quick,
    Skip,
}

/// Read a small regular file in the GUI's private control directory.
/// Missing, malformed or inaccessible requests leave strict verification enabled.
fn final_verification_choice_path() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("MFB_FAST_IMG_VERIFICATION_CHOICE_FILE")?);
    let control = control_path().ok().flatten()?;
    if !path.is_absolute() || path.parent()? != control.parent()? || path == control {
        return None;
    }
    Some(path)
}

#[must_use]
pub fn final_verification_choice() -> Option<FinalVerificationChoice> {
    let path = final_verification_choice_path()?;
    match read_control_text(&path).ok()?.trim() {
        "quick" => Some(FinalVerificationChoice::Quick),
        "skip" => Some(FinalVerificationChoice::Skip),
        _ => None,
    }
}

/// Publish the definitive outcome of a live verification request.
pub fn acknowledge_final_verification(choice: Option<FinalVerificationChoice>) -> io::Result<()> {
    let value = match choice {
        Some(FinalVerificationChoice::Quick) => "accepted:quick",
        Some(FinalVerificationChoice::Skip) => "accepted:skip",
        None => "closed",
    };
    write_final_verification_ack(value)
}

/// Original-format import is running; its cleanup decision remains open.
pub fn acknowledge_original_verification_open() -> io::Result<()> {
    write_final_verification_ack("original_pending")
}

/// The selected task has no encoded-output verification gate to defer.
pub fn acknowledge_final_verification_not_applicable() -> io::Result<()> {
    write_final_verification_ack("not_applicable")
}

fn write_final_verification_ack(value: &str) -> io::Result<()> {
    let Some(path) = final_verification_choice_path() else {
        return Ok(());
    };
    let mut ack_name = path.as_os_str().to_os_string();
    ack_name.push(".ack");
    let ack = PathBuf::from(ack_name);
    let mut temp_name = ack.as_os_str().to_os_string();
    temp_name.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let temp = PathBuf::from(temp_name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| {
        file.write_all(value.as_bytes())?;
        file.sync_all()?;
        fs::rename(&temp, &ack)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

/// Limit cooperative interruption to the final verification phase.
pub struct FinalVerificationScope;

impl FinalVerificationScope {
    pub fn new() -> Self {
        FINAL_VERIFICATION_ACTIVE.store(true, Ordering::SeqCst);
        Self
    }
}

impl Default for FinalVerificationScope {
    fn default() -> Self {
        Self::new()
    }
}

/// Close the choice window once cleanup is about to begin.
pub fn close_final_verification_scope() {
    FINAL_VERIFICATION_ACTIVE.store(false, Ordering::SeqCst);
}

impl Drop for FinalVerificationScope {
    fn drop(&mut self) {
        FINAL_VERIFICATION_ACTIVE.store(false, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Running,
    Paused,
    Cancelled,
}

#[derive(Debug)]
struct Request {
    state: State,
    token: String,
}

pub(crate) fn control_path() -> io::Result<Option<PathBuf>> {
    let Some(path) = std::env::var_os(CONTROL_ENV) else {
        return Ok(None);
    };
    let path = PathBuf::from(path);
    if !path.is_absolute() || path.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "batch control path must be an absolute file path",
        ));
    }
    let parent = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "batch control path has no parent",
        )
    })?;
    let metadata = fs::symlink_metadata(parent)?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "batch control parent must be a private directory, not a symlink",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "batch control parent must have private permissions",
            ));
        }
    }
    Ok(Some(path))
}

fn read_control_text(path: &Path) -> io::Result<String> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.len() > 256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "batch control must be a small regular file, not a symlink",
        ));
    }
    let mut text = String::new();
    crate::io_utils::open_regular_input_leaf(path)?
        .take(257)
        .read_to_string(&mut text)?;
    if text.len() > 256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "batch control record exceeds 256 bytes",
        ));
    }
    Ok(text)
}

fn read_request(path: &Path) -> io::Result<Request> {
    let text = read_control_text(path)?;
    let (state, token) = text.split_once('\n').ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "malformed batch control request",
        )
    })?;
    if token.is_empty()
        || token.len() > 128
        || !token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid batch control token",
        ));
    }
    let state = match state {
        "running" => State::Running,
        "paused" => State::Paused,
        "cancelled" => State::Cancelled,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid batch control state",
            ));
        }
    };
    Ok(Request {
        state,
        token: token.to_owned(),
    })
}

fn write_pause_ack(path: &Path, token: &str) -> io::Result<()> {
    let mut ack_name = path.as_os_str().to_os_string();
    ack_name.push(".ack");
    let ack = PathBuf::from(ack_name);
    let expected = format!("paused\n{token}");
    match read_control_text(&ack) {
        Ok(text) if text == expected => return Ok(()),
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let mut temp_name = ack.as_os_str().to_os_string();
    temp_name.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let temp = PathBuf::from(temp_name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| {
        file.write_all(expected.as_bytes())?;
        file.sync_all()?;
        fs::rename(&temp, &ack)
    })();
    if let Err(error) = &result {
        match fs::remove_file(&temp) {
            Ok(()) => {}
            Err(cleanup) if cleanup.kind() == io::ErrorKind::NotFound => {}
            Err(cleanup) => {
                return Err(io::Error::other(format!(
                    "pause acknowledgment failed: {error}; temporary file cleanup failed: {cleanup}"
                )));
            }
        }
    }
    result
}

fn interrupted() -> io::Error {
    io::Error::new(
        io::ErrorKind::Interrupted,
        "batch cancelled at a safe boundary",
    )
}

fn enter(transaction: bool) -> io::Result<()> {
    let Some(path) = control_path()? else {
        return Ok(());
    };
    loop {
        let mut active = ACTIVE
            .lock()
            .map_err(|_| io::Error::other("batch control lock poisoned"))?;
        let request = read_request(&path)?;
        if request.state != State::Cancelled
            && FINAL_VERIFICATION_ACTIVE.load(Ordering::SeqCst)
            && final_verification_choice().is_some()
        {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                FinalVerificationInterrupted,
            ));
        }
        match request.state {
            State::Running => {
                if transaction {
                    *active += 1;
                }
                return Ok(());
            }
            State::Cancelled => return Err(interrupted()),
            State::Paused => {
                if *active == 0 {
                    write_pause_ack(&path, &request.token)?;
                }
            }
        }
        drop(active);
        thread::sleep(POLL_INTERVAL);
    }
}

/// Wait while the GUI requests pause; reject cancellation at a safe boundary.
pub fn checkpoint() -> io::Result<()> {
    enter(false)?;
    if FINAL_VERIFICATION_ACTIVE.load(Ordering::SeqCst) && final_verification_choice().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            FinalVerificationInterrupted,
        ));
    }
    Ok(())
}

/// Start a file-level transaction. Keep the guard through durable delivery and
/// checkpoint writes; a pause acknowledgment waits for all guards to drop.
pub fn begin_transaction() -> io::Result<TransactionGuard> {
    let controlled = control_path()?.is_some();
    enter(controlled)?;
    Ok(TransactionGuard { controlled })
}

pub struct TransactionGuard {
    controlled: bool,
}

impl Drop for TransactionGuard {
    fn drop(&mut self) {
        if self.controlled {
            let mut active = crate::media_conversion_gate::mutex_guard_or_recover(
                "batch_control_active",
                ACTIVE.lock(),
            );
            *active -= 1;
        }
    }
}

struct PhotosRepairCleanup {
    request: PathBuf,
    response: PathBuf,
    body: String,
    token: String,
}
impl Drop for PhotosRepairCleanup {
    fn drop(&mut self) {
        if read_control_text(&self.request).ok().as_deref() == Some(&self.body) {
            let _ = fs::remove_file(&self.request);
        }
        if read_control_text(&self.response)
            .is_ok_and(|s| s.split_whitespace().next() == Some(&self.token))
        {
            let _ = fs::remove_file(&self.response);
        }
    }
}

/// Explicit decision for the current Photos repair request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotosRepairDecision {
    Repair,
    Keep,
    Recheck,
}

/// Ask the current GUI run for explicit permission to repair missing Photos items.
/// A missing GUI opt-in or host identity never grants permission.
pub fn request_photos_repair(
    requested: usize,
    missing: usize,
    in_trash: bool,
) -> io::Result<Option<PhotosRepairDecision>> {
    if std::env::var("PEMIA_PHOTOS_REPAIR_DIALOG").ok().as_deref() != Some("1") {
        return Ok(None);
    }
    let Some(control) = control_path()? else {
        return Ok(None);
    };
    let Some(host) = std::env::var("PEMIA_PHOTOS_REPAIR_HOST_PID")
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .filter(|pid| *pid > 1)
    else {
        return Ok(None);
    };
    if !photos_host_alive(host)? {
        return Ok(None);
    }
    // One request at a time per process. The request file also prevents collisions
    // with another worker sharing the same GUI control directory.
    let _guard = PHOTOS_DECISION
        .lock()
        .map_err(|_| io::Error::other("Photos decision lock poisoned"))?;
    let Some(token) = photos_repair_token()? else {
        return Ok(None);
    };
    let parent = control.parent().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "batch control has no parent")
    })?;
    match fs::remove_file(parent.join("photos-repair-phase")) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let request = parent.join("photos-repair-request");
    let response = parent.join("photos-repair-response");
    let body = format!(
        "{{\"token\":\"{token}\",\"requested\":{requested},\"missing\":{missing},\"inTrash\":{in_trash}}}"
    );
    if body.len() > 256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Photos repair request is too large",
        ));
    }
    let temp = parent.join(format!(".photos-repair-{token}.tmp"));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp)?;
    let result = (|| {
        file.write_all(body.as_bytes())?;
        file.sync_all()?;
        // hard_link publishes atomically without replacing an existing request.
        fs::hard_link(&temp, &request)
    })();
    let _ = fs::remove_file(&temp);
    result?;
    let _cleanup = PhotosRepairCleanup {
        request,
        response: response.clone(),
        body,
        token: token.clone(),
    };
    loop {
        if !photos_host_alive(host)? {
            return Ok(None);
        }
        let state = read_request(&control)?;
        match state.state {
            State::Cancelled => return Err(interrupted()),
            State::Paused => {
                let active = ACTIVE
                    .lock()
                    .map_err(|_| io::Error::other("batch control lock poisoned"))?;
                if *active == 0 {
                    write_pause_ack(&control, &state.token)?;
                }
            }
            State::Running => match read_control_text(&response) {
                Ok(text) => {
                    let mut parts = text.split_whitespace();
                    let response_token = parts.next().unwrap_or("");
                    if response_token == token {
                        let choice = parts.next();
                        if parts.next().is_some() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "malformed Photos repair response",
                            ));
                        }
                        return match choice {
                            Some("repair") if !in_trash => Ok(Some(PhotosRepairDecision::Repair)),
                            Some("stop") => Ok(Some(PhotosRepairDecision::Keep)),
                            Some("recheck") => Ok(Some(PhotosRepairDecision::Recheck)),
                            _ => Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "malformed Photos repair response",
                            )),
                        };
                    }
                    if response_token.len() != 32
                        || !response_token
                            .bytes()
                            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "malformed Photos repair response token",
                        ));
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            },
        }
        thread::sleep(POLL_INTERVAL);
    }
}

/// Publish a best-effort progress phase after repair, before strict verification.
pub fn notify_photos_repair_verifying() -> io::Result<()> {
    if std::env::var("PEMIA_PHOTOS_REPAIR_DIALOG").ok().as_deref() != Some("1") {
        return Ok(());
    }
    let Some(control) = control_path()? else {
        return Ok(());
    };
    let parent = control.parent().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "batch control has no parent")
    })?;
    let phase = parent.join("photos-repair-phase");
    let temp = parent.join(format!(
        ".photos-phase-{}-{}.tmp",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp)?;
    let result = (|| {
        file.write_all(b"verifying")?;
        file.sync_all()?;
        fs::rename(&temp, phase)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(unix)]
fn photos_repair_token() -> io::Result<Option<String>> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut random = [0u8; 16];
    fs::File::open("/dev/urandom")?.read_exact(&mut random)?;
    let mut token = String::with_capacity(32);
    for byte in random {
        token.push(char::from(HEX[usize::from(byte >> 4)]));
        token.push(char::from(HEX[usize::from(byte & 15)]));
    }
    Ok(Some(token))
}

#[cfg(not(unix))]
fn photos_repair_token() -> io::Result<Option<String>> {
    Ok(None)
}

#[cfg(unix)]
fn photos_host_alive(pid: i32) -> io::Result<bool> {
    // Signal 0 checks existence without sending a signal.
    if unsafe { libc::kill(pid, 0) } == 0 {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::ESRCH) => Ok(false),
        Some(libc::EPERM) => Ok(true),
        _ => Err(error),
    }
}

#[cfg(not(unix))]
fn photos_host_alive(_pid: i32) -> io::Result<bool> {
    Ok(false)
}

/// Distinguish a GUI cancellation from an ordinary per-file failure.
pub fn is_cancelled() -> io::Result<bool> {
    control_path()?.map_or(Ok(false), |path| {
        read_request(&path).map(|request| request.state == State::Cancelled)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::time::Instant;

    fn control_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        }
        dir
    }

    fn replace_request(path: &Path, state: &str, token: &str) {
        let temp = path.with_extension("next");
        fs::write(&temp, format!("{state}\n{token}")).unwrap();
        fs::rename(temp, path).unwrap();
    }

    fn wait_until(mut condition: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if condition() {
                return true;
            }
            thread::sleep(Duration::from_millis(20));
        }
        false
    }

    #[test]
    fn photos_decision_subprocess() {
        let Ok(case) = std::env::var("PEMIA_REPAIR_TEST_CASE") else {
            return;
        };
        let result = request_photos_repair(12, 3, case == "trash");
        match case.as_str() {
            "repair" => assert_eq!(result.unwrap(), Some(PhotosRepairDecision::Repair)),
            "stop" => assert_eq!(result.unwrap(), Some(PhotosRepairDecision::Keep)),
            "recheck" => assert_eq!(result.unwrap(), Some(PhotosRepairDecision::Recheck)),
            "cancel" => assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted),
            "malformed" | "trash" => {
                assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidData);
            }
            "unavailable" => assert_eq!(result.unwrap(), None),
            _ => panic!("unknown case"),
        }
    }

    #[test]
    #[cfg(unix)]
    fn photos_decision_requires_current_token_and_handles_pause_cancel() {
        for case in [
            "repair",
            "stop",
            "recheck",
            "cancel",
            "malformed",
            "trash",
            "unavailable",
        ] {
            let dir = control_dir();
            let control = dir.path().join("control");
            replace_request(&control, "running", "initial");
            let request = dir.path().join("photos-repair-request");
            let response = dir.path().join("photos-repair-response");
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "convert::batch_control::tests::photos_decision_subprocess",
                ])
                .env(CONTROL_ENV, &control)
                .env("PEMIA_PHOTOS_REPAIR_DIALOG", "1")
                .env(
                    "PEMIA_PHOTOS_REPAIR_HOST_PID",
                    if case == "unavailable" {
                        "2147483647".to_owned()
                    } else {
                        std::process::id().to_string()
                    },
                )
                .env("PEMIA_REPAIR_TEST_CASE", case)
                .spawn()
                .unwrap();
            if case != "unavailable" {
                assert!(wait_until(|| request.exists()));
                let body: serde_json::Value =
                    serde_json::from_slice(&fs::read(&request).unwrap()).unwrap();
                assert_eq!(body["requested"], 12);
                assert_eq!(body["missing"], 3);
                assert_eq!(body["inTrash"], case == "trash");
                let token = body["token"].as_str().unwrap();
                assert_eq!(token.len(), 32);
                assert!(
                    token
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                );
                replace_request(&control, "paused", "pause");
                assert!(wait_until(|| fs::read_to_string(
                    control.with_extension("ack")
                )
                .ok()
                .as_deref()
                    == Some("paused\npause")));
                fs::write(&response, format!("{} repair", "0".repeat(32))).unwrap();
                thread::sleep(Duration::from_millis(150));
                assert!(child.try_wait().unwrap().is_none());
                if case == "cancel" {
                    replace_request(&control, "cancelled", "cancel");
                } else {
                    fs::write(
                        &response,
                        format!(
                            "{token} {}",
                            match case {
                                "malformed" => "invalid",
                                "trash" => "repair",
                                _ => case,
                            }
                        ),
                    )
                    .unwrap();
                    replace_request(&control, "running", "resume");
                }
            }
            assert!(wait_until(|| child.try_wait().unwrap().is_some()));
            assert!(child.wait().unwrap().success());
            assert!(!request.exists());
        }
    }

    #[test]
    #[cfg(unix)]
    fn photos_decision_exits_when_host_disappears() {
        let dir = control_dir();
        let control = dir.path().join("control");
        replace_request(&control, "running", "initial");
        let mut host = Command::new("/bin/sleep").arg("30").spawn().unwrap();
        let mut worker = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "convert::batch_control::tests::photos_decision_subprocess",
            ])
            .env(CONTROL_ENV, &control)
            .env("PEMIA_PHOTOS_REPAIR_DIALOG", "1")
            .env("PEMIA_PHOTOS_REPAIR_HOST_PID", host.id().to_string())
            .env("PEMIA_REPAIR_TEST_CASE", "unavailable")
            .spawn()
            .unwrap();
        assert!(wait_until(|| dir
            .path()
            .join("photos-repair-request")
            .exists()));
        host.kill().unwrap();
        host.wait().unwrap();
        assert!(wait_until(|| worker.try_wait().unwrap().is_some()));
        assert!(worker.wait().unwrap().success());
        assert!(!dir.path().join("photos-repair-request").exists());
    }

    #[test]
    fn final_choice_subprocess() {
        if std::env::var_os("MFB_FINAL_CHOICE_TEST_CHILD").is_none() {
            return;
        }
        let choice =
            PathBuf::from(std::env::var_os("MFB_FAST_IMG_VERIFICATION_CHOICE_FILE").unwrap());
        assert_eq!(final_verification_choice(), None);
        fs::write(&choice, "invalid").unwrap();
        assert_eq!(final_verification_choice(), None);
        fs::write(&choice, "quick").unwrap();
        assert_eq!(
            final_verification_choice(),
            Some(FinalVerificationChoice::Quick)
        );
        assert!(checkpoint().is_ok());
        {
            let _scope = FinalVerificationScope::new();
            assert_eq!(checkpoint().unwrap_err().kind(), io::ErrorKind::Interrupted);
            fs::write(&choice, "skip").unwrap();
            assert_eq!(
                final_verification_choice(),
                Some(FinalVerificationChoice::Skip)
            );
            assert_eq!(checkpoint().unwrap_err().kind(), io::ErrorKind::Interrupted);
        }
        assert!(checkpoint().is_ok());
        acknowledge_final_verification(Some(FinalVerificationChoice::Quick)).unwrap();
        assert_eq!(
            fs::read_to_string(choice.with_file_name("choice.ack")).unwrap(),
            "accepted:quick"
        );
        acknowledge_final_verification(None).unwrap();
        assert_eq!(
            fs::read_to_string(choice.with_file_name("choice.ack")).unwrap(),
            "closed"
        );
        acknowledge_final_verification_not_applicable().unwrap();
        assert_eq!(
            fs::read_to_string(choice.with_file_name("choice.ack")).unwrap(),
            "not_applicable"
        );
    }

    #[test]
    fn final_choice_only_interrupts_final_verification() {
        let dir = control_dir();
        let control = dir.path().join("control");
        fs::write(&control, "running\ntest").unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "convert::batch_control::tests::final_choice_subprocess",
            ])
            .env("MFB_FINAL_CHOICE_TEST_CHILD", "1")
            .env("MFB_BATCH_CONTROL_FILE", &control)
            .env(
                "MFB_FAST_IMG_VERIFICATION_CHOICE_FILE",
                dir.path().join("choice"),
            )
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    fn subprocess_worker() {
        let Some(dir) = std::env::var_os("MFB_BATCH_CONTROL_TEST_CHILD") else {
            return;
        };
        let dir = PathBuf::from(dir);
        let first = begin_transaction().unwrap();
        fs::write(dir.join("first-started"), "ready").unwrap();
        assert!(wait_until(|| dir.join("queue").exists()));
        let second_dir = dir.clone();
        let second = thread::spawn(move || match begin_transaction() {
            Ok(_second) => fs::write(second_dir.join("second-started"), "ready").unwrap(),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                fs::write(second_dir.join("cancelled"), "ready").unwrap();
            }
            Err(error) => panic!("unexpected batch control error: {error}"),
        });
        assert!(wait_until(|| dir.join("continue").exists()));
        drop(first);
        second.join().unwrap();
    }

    #[test]
    fn subprocess_pause_resume_and_cancel_only_at_transaction_boundary() {
        for cancel in [false, true] {
            let dir = control_dir();
            let control = dir.path().join("control");
            replace_request(&control, "running", "token-1");
            let mut child = Command::new(std::env::current_exe().unwrap())
                .arg("--exact")
                .arg("convert::batch_control::tests::subprocess_worker")
                .arg("--nocapture")
                .env(CONTROL_ENV, &control)
                .env("MFB_BATCH_CONTROL_TEST_CHILD", dir.path())
                .spawn()
                .unwrap();
            if !wait_until(|| dir.path().join("first-started").exists()) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("subprocess did not enter first transaction");
            }
            replace_request(&control, "paused", "token-2");
            fs::write(dir.path().join("queue"), "go").unwrap();
            thread::sleep(Duration::from_millis(150));
            if dir.path().join("control.ack").exists() {
                let _ = child.kill();
                let _ = child.wait();
                panic!("pause was acknowledged before the active transaction finished");
            }
            fs::write(dir.path().join("continue"), "go").unwrap();
            if !wait_until(
                || match fs::read_to_string(dir.path().join("control.ack")) {
                    Ok(text) => text == "paused\ntoken-2",
                    Err(error) if error.kind() == io::ErrorKind::NotFound => false,
                    Err(error) => panic!("pause acknowledgment unreadable: {error}"),
                },
            ) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("subprocess did not acknowledge quiescent pause");
            }
            assert!(!dir.path().join("second-started").exists());
            replace_request(
                &control,
                if cancel { "cancelled" } else { "running" },
                "token-3",
            );
            if !wait_until(|| {
                dir.path()
                    .join(if cancel {
                        "cancelled"
                    } else {
                        "second-started"
                    })
                    .exists()
            }) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("subprocess did not observe resume/cancellation");
            }
            assert!(child.wait().unwrap().success());
        }
    }

    #[test]
    fn pause_ack_does_not_remove_a_preexisting_temporary_file() {
        let dir = tempfile::tempdir().unwrap();
        let control = dir.path().join("control");
        let temp = dir.path().join(format!(
            "control.ack.{}.{}.tmp",
            std::process::id(),
            NEXT_TEMP.load(Ordering::Relaxed)
        ));
        fs::write(&temp, "existing file").unwrap();
        assert_eq!(
            write_pause_ack(&control, "token").unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read_to_string(&temp).unwrap(), "existing file");
    }

    #[test]
    fn malformed_missing_or_symlink_control_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let control = dir.path().join("control");
        assert_eq!(
            read_request(&control).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        fs::write(&control, "unexpected\ntoken").unwrap();
        assert_eq!(
            read_request(&control).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let ack = dir.path().join("control.ack");
        fs::write(&ack, [b'x'; 257]).unwrap();
        assert_eq!(
            write_pause_ack(&control, "token").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(fs::read(&ack).unwrap().len(), 257);
        #[cfg(unix)]
        {
            let link = dir.path().join("link");
            std::os::unix::fs::symlink(&control, &link).unwrap();
            assert_eq!(
                read_request(&link).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }
}
