//! # polypus-subprocess-backend
//!
//! A [`QuantumBackend`] that runs a provider's **Python SDK in its own
//! subprocess**, talking to it over the versioned length-prefixed JSON protocol in
//! [`protocol`]. This is the productionised form of the Fase-2 subprocess-bridge
//! spike, and the mechanism by which a `pip install polypus` user reaches a
//! third-party Python backend **without embedding the interpreter** — this crate is
//! pyo3-free (enforced in CI by `cargo deny`, `deny.toml` `bans`); the interpreter
//! lives entirely in the child process.
//!
//! It registers itself under the name `"subprocess"` (see [`register`]), so the
//! Polypus factory can build it by name from configuration alone. A Python user
//! points it at a worker command; the worker speaks [`protocol`] and drives the
//! real SDK. A reference worker lives in `python/worker_template.py`.
//!
//! ## The four Fase-2 risks, closed
//!
//! - **Liveness (worker hung).** Reads are bounded by a configurable timeout
//!   ([`SubprocessConfig::recv_timeout`]). A worker that is alive but wedged (a
//!   deadlocked SDK, a mute QPU) trips the timeout and surfaces as
//!   [`BackendError::Unresponsive`] — the same variant a *dead* worker (EOF) maps
//!   to — instead of blocking forever. See `docs/backends.md` for how to size it.
//! - **Polluted stdout.** The worker's length prefix is bounded
//!   ([`SubprocessConfig::max_frame_bytes`]) and a header that reads as text is
//!   recognised, so a worker (or an SDK it imports) that prints a banner to stdout
//!   fails the call at once with a protocol error naming the cause, rather than
//!   reserving gigabytes and surfacing only as a timeout.
//! - **Orphan guard.** On Linux the child is armed with `PR_SET_PDEATHSIG` so it
//!   dies with us; this is Linux-only (documented, with the portable fallback: an
//!   explicit `close()`/`Drop` that kills the child). The kernel delivers that
//!   signal when the *thread* that forked the child exits, not when the process
//!   does (`prctl(2)`), so the worker is forked from a dedicated long-lived spawner
//!   thread that lives as long as that worker — a short-lived caller thread (a pool
//!   worker, a Python `threading.Thread`) can then build the backend without
//!   killing a healthy worker when it ends. After arming the signal the child also
//!   checks `getppid()`, closing the race where the parent died before `prctl` ran.
//! - **SLURM resource sharing.** The worker shares the job's `--mem`/cores with the
//!   Rust process — the usage guide requires explicit `--cpus-per-task`/`--mem`.
//! - **IPC overhead.** Measured for large payloads by `src/bin/payload_overhead.rs`.
//!
//! ## A dead worker is replaced
//!
//! A worker found dead — it crashed or exited, or the bridge killed it after a
//! timeout or a protocol error — is replaced at the start of the next call by a
//! fresh worker, spawned and handshaken from the same configuration, so one fault
//! fails the call it hit rather than every later call on the backend. A call that
//! fails as `Unresponsive` gives back the seed indices it took ([`CallSeeds`]), so
//! the next call gets them. A closed backend starts no worker.
//!
//! A planner makes such a call again only on a backend built
//! [`with_retry_safe`](SubprocessBackend::with_retry_safe)`(true)` (option
//! `retry_safe`), since a retry sends the request to the worker again; the retry
//! then sends the seeds the failed call sent (contract C-7).
//!
//! ## Cancellation
//!
//! [`SubprocessBackend::cancel`] sends `SIGINT` to the worker so a call blocked in
//! the bridge's `recv` unblocks and the worker replies `aborted`. It is invoked
//! out-of-band by the planner's watcher thread (see
//! [`QuantumBackend::wants_cancel_watcher`], which this backend enables) when the
//! run's `CancelToken` flips mid-wave.

#![warn(missing_docs)]

pub mod protocol;

use std::error::Error;
use std::fmt;
use std::io::{self, Read, Write};
// `ExitStatusExt::signal` works on every Unix; `CommandExt::pre_exec` is only
// called to arm the Linux-only `PR_SET_PDEATHSIG`, so its import is Linux-gated
// to avoid an unused-import warning on other Unix (e.g. macOS).
#[cfg(target_os = "linux")]
use std::os::unix::process::CommandExt;
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use polypus_backend::{
    register_backend, run_shot_groups, BackendBuildContext, BackendError, BoundCircuit, CallSeeds,
    Counts, OptionValue, QuantumBackend, RunParams,
};

use protocol::{Circuit, Request, Response, PROTOCOL_VERSION};

/// The name this backend registers itself under.
pub const BACKEND_NAME: &str = "subprocess";

/// Default read timeout: how long the bridge waits for a worker reply before
/// declaring it [`Unresponsive`](BackendError::Unresponsive). Matches QMIO's
/// default (`QMIO_RECV_TIMEOUT_MS`): generous enough for a slow real QPU, and the
/// sole knob that also bounds how fast a genuine hang is detected — size it to your
/// workload (see `docs/backends.md`).
pub const DEFAULT_RECV_TIMEOUT_MS: u64 = 300_000;

/// Default cap on the length a worker may announce for one frame (64 MiB). The
/// length is read off the worker's stdout before anything is allocated, so without a
/// cap a stray 4 bytes of text would be taken as a multi-gigabyte frame. A counts
/// payload is far smaller; raise it (option `max_frame_bytes`) only for a worker that
/// really returns more.
pub const DEFAULT_MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Failure modes of the bridge itself, before mapping to [`BackendError`].
///
/// The mapping ([`From<BridgeError>`](BackendError)) is what ties the Fase-2
/// findings to the contract: both a *dead* worker ([`WorkerDied`](Self::WorkerDied),
/// EOF) and a *hung* worker ([`Timeout`](Self::Timeout)) become
/// [`BackendError::Unresponsive`], the variant reserved for "the backend stopped
/// responding".
#[derive(Debug)]
pub enum BridgeError {
    /// Low-level I/O error writing to / reading from the worker's pipes.
    Io(String),
    /// A frame arrived but was not valid protocol JSON, or an unexpected message
    /// shape (e.g. a second `ready`). An internal/worker bug, not a hang.
    Protocol(String),
    /// The handshake failed: the worker did not answer `ready`, or answered a
    /// protocol version this bridge does not speak.
    Handshake(String),
    /// The worker closed its stdout (EOF) before replying: it crashed, was killed,
    /// or exited. Always *detected*, never a hang or a panic.
    WorkerDied {
        /// How the child exited, if known.
        detail: String,
    },
    /// No reply arrived within the read timeout: the worker is alive but wedged (a
    /// deadlocked SDK, a mute QPU). The Fase-2 open risk, now handled.
    Timeout {
        /// The elapsed deadline, in milliseconds.
        millis: u128,
    },
    /// The worker aborted an in-flight call in response to a cancellation signal and
    /// stayed alive. Not a failure — it is how a cooperative cancel completes.
    Aborted,
    /// The worker reported a clean, in-band failure (bad input, provider error).
    Worker(String),
    /// A circuit representation the bridge cannot serialise to send to the worker
    /// (a provider-native `Foreign` object cannot cross a process boundary).
    UnsupportedCircuit(String),
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BridgeError::Io(m) => write!(f, "subprocess bridge I/O error: {m}"),
            BridgeError::Protocol(m) => write!(f, "subprocess bridge protocol error: {m}"),
            BridgeError::Handshake(m) => write!(f, "subprocess worker handshake failed: {m}"),
            BridgeError::WorkerDied { detail } => {
                write!(f, "subprocess worker died mid-call: {detail}")
            }
            BridgeError::Timeout { millis } => {
                write!(f, "no response within {millis} ms (worker hung)")
            }
            BridgeError::Aborted => write!(f, "the run was aborted by a cancellation signal"),
            BridgeError::Worker(m) => write!(f, "subprocess worker error: {m}"),
            BridgeError::UnsupportedCircuit(m) => write!(f, "{m}"),
        }
    }
}

impl Error for BridgeError {}

impl From<BridgeError> for BackendError {
    fn from(err: BridgeError) -> Self {
        match err {
            // Both a dead worker and a hung worker are "stopped responding".
            BridgeError::WorkerDied { detail } => {
                BackendError::Unresponsive(format!("worker process ended: {detail}"))
            }
            BridgeError::Timeout { millis } => BackendError::Unresponsive(format!(
                "no response within {millis} ms; the worker is alive but unresponsive \
                 (a hung SDK or a mute QPU)"
            )),
            BridgeError::UnsupportedCircuit(m) => BackendError::UnsupportedCircuit(m),
            // The worker aborted an in-flight call in response to a signal (a terminal
            // Ctrl+C reaches it directly through the process group). That is a
            // cancellation, whatever its source, so it maps to the contract's
            // `Aborted` variant — which the FFI edge raises as `KeyboardInterrupt` —
            // rather than to a generic `External` error.
            BridgeError::Aborted => BackendError::Aborted(
                "subprocess worker received a cancellation signal".to_string(),
            ),
            // Worker / Io / Protocol / Handshake carry their own Display and cross the
            // contract type-erased; the FFI edge surfaces them.
            other => BackendError::External(Box::new(other)),
        }
    }
}

/// One item the reader thread hands to the bridge: either a decoded frame or the
/// terminal reason the reader stopped (EOF, I/O error, or a protocol decode error).
enum FromWorker {
    Frame(Response),
    Ended(String),
    /// The worker is alive but its stdout is not valid protocol (see [`FrameError`]),
    /// or a frame's payload is not a message of the protocol.
    Corrupt(String),
}

/// A live worker subprocess: its stdin, a background reader thread draining stdout
/// into a channel, and the bookkeeping to detect death, time out a hang, and reap.
struct Worker {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<FromWorker>,
    reader: Option<JoinHandle<()>>,
    /// Set once the worker is known unusable (died, or a timeout desynced the
    /// stream) so we fail fast instead of sending into a broken pipe.
    dead: bool,
    /// Set once the child has been `wait()`ed (reaped), so teardown does not try to
    /// kill/wait an already-reaped child and mistake the benign failure for a fault.
    reaped: bool,
    /// The thread the child was forked from. It only ends after [`Drop for Worker`](Worker)
    /// has killed and reaped the child (Rust runs the `Drop` body before dropping any
    /// field): `PR_SET_PDEATHSIG` fires when this thread exits, and by then there is
    /// nothing left to kill.
    spawner: Option<Spawner>,
}

/// The long-lived thread a [`Worker`]'s child is forked from.
///
/// `PR_SET_PDEATHSIG` is tied to the *thread* that created the child: when that thread
/// exits the kernel sends the signal, even though the process is alive. Forking from
/// the caller's thread would therefore kill a healthy worker as soon as a short-lived
/// caller (a thread pool, a Python `threading.Thread`) ended. This thread forks the
/// child and then parks until the owning [`Worker`] is dropped (with the backend, or
/// when the worker is replaced), so it lives exactly as long as its worker does.
struct Spawner {
    /// Dropping this wakes the parked thread so it can exit.
    release: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Spawner {
    fn drop(&mut self) {
        drop(self.release.take());
        if let Some(thread) = self.thread.take() {
            if thread.join().is_err() {
                log::error!("subprocess worker teardown: spawner thread panicked");
            }
        }
    }
}

/// Why [`read_frame`] failed.
#[derive(Debug)]
enum FrameError {
    /// Reading the stream failed.
    Io(io::Error),
    /// The header is not a plausible frame length: the stream is not carrying the
    /// protocol. The message says why; no payload was allocated or read.
    Invalid(String),
}

/// True when all four header bytes are printable ASCII (or tab/CR/LF): the shape of
/// text such as `"Hell"` from a `print("Hello ...")`. A real length below 150 MB has a
/// zero top byte, so this never fires on an honest frame.
fn looks_like_text(header: [u8; 4]) -> bool {
    header
        .iter()
        .all(|b| matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7e))
}

/// Read one length-prefixed frame from `stream`. `Ok(None)` is a clean EOF at a
/// frame boundary (the worker closed stdout); `Ok(Some(bytes))` is a full payload.
///
/// The announced length is checked before the payload buffer is allocated: a header
/// that reads as text, or a length above `max_len`, is [`FrameError::Invalid`].
fn read_frame(stream: &mut impl Read, max_len: usize) -> Result<Option<Vec<u8>>, FrameError> {
    let mut header = [0u8; 4];
    match stream.read_exact(&mut header) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(FrameError::Io(e)),
    }
    let len = u32::from_le_bytes(header) as usize;
    if looks_like_text(header) {
        return Err(FrameError::Invalid(format!(
            "the worker's stdout does not carry a protocol frame: its first 4 bytes read \
             as the text {:?}. The worker, or a library it imports, is writing \
             non-protocol output (a banner, a print()) to stdout; stdout is reserved for \
             protocol frames, so log to stderr",
            String::from_utf8_lossy(&header)
        )));
    }
    if len > max_len {
        return Err(FrameError::Invalid(format!(
            "the worker announced a frame of {len} bytes, above the {max_len}-byte limit \
             (option 'max_frame_bytes'): either its stdout stream is corrupted or the \
             limit is too low for its replies"
        )));
    }
    let mut body = vec![0u8; len];
    match stream.read_exact(&mut body) {
        Ok(()) => Ok(Some(body)),
        // A partial frame after the header is a truncated stream — treat as EOF.
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(FrameError::Io(e)),
    }
}

impl Worker {
    /// Fork the worker from a dedicated long-lived [`Spawner`] thread (see there for
    /// why `PR_SET_PDEATHSIG` needs it) and hand the [`Worker`] back. The spawner
    /// thread stays parked inside the returned worker until it is dropped; if the
    /// spawn fails the thread ends and the error is returned.
    ///
    /// `expected_parent` is the pid the child must find as its parent once the guard
    /// is armed; production passes this process's own pid.
    fn spawn_detached(
        argv: Vec<String>,
        cwd: Option<String>,
        env: Vec<(String, String)>,
        arm_pdeathsig: bool,
        max_frame_bytes: usize,
        expected_parent: nix::unistd::Pid,
    ) -> Result<Worker, BridgeError> {
        // Logged here, on the caller's thread, not on the spawner thread: the caller
        // waits for the spawner below, possibly holding the GIL (the bindings build
        // every backend an `infrastructure` selects detached since #657, but a Rust
        // embedder may build one attached), and a log sink may block on the GIL (the
        // Python bridge), so a record from the spawner could deadlock the two
        // (docs/ENGINEERING.md §9).
        #[cfg(not(target_os = "linux"))]
        if arm_pdeathsig {
            log::warn!(
                "arm_pdeathsig was requested but PR_SET_PDEATHSIG is Linux-only; \
                 the orphan guard is not armed on this platform, so the worker will \
                 not be auto-killed if this process dies unexpectedly"
            );
        }
        let (result_tx, result_rx) = mpsc::channel::<Result<Worker, BridgeError>>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("polypus-subprocess-spawner".to_string())
            .spawn(move || {
                let spawned = Worker::spawn(
                    &argv,
                    cwd.as_deref(),
                    &env,
                    arm_pdeathsig,
                    max_frame_bytes,
                    expected_parent,
                );
                let parked = spawned.is_ok();
                if result_tx.send(spawned).is_err() {
                    return; // the caller gave up; the worker (if any) is dropped here
                }
                if parked {
                    // Park until the owning `Worker` drops its `release` sender; only
                    // then may this thread (the child's PDEATHSIG anchor) exit.
                    let _ = release_rx.recv();
                }
            })
            .map_err(|e| BridgeError::Io(format!("starting the worker spawner thread: {e}")))?;
        let spawner = Spawner {
            release: Some(release_tx),
            thread: Some(thread),
        };
        match result_rx.recv() {
            Ok(Ok(mut worker)) => {
                worker.spawner = Some(spawner);
                Ok(worker)
            }
            // The spawn failed; the thread is already on its way out, `Drop` joins it.
            Ok(Err(e)) => Err(e),
            Err(_) => Err(BridgeError::Io(
                "the worker spawner thread ended before reporting a result".to_string(),
            )),
        }
    }

    /// Spawn `argv` (argv[0] is the program), wiring stdin/stdout as pipes and
    /// leaving stderr inherited so worker logs reach our stderr. `arm_pdeathsig`
    /// requests a kernel SIGKILL to the child when the **spawning thread** exits
    /// (Linux only) — callers go through [`spawn_detached`](Self::spawn_detached) so
    /// that thread lives as long as the worker. With the guard armed the child also
    /// verifies that `getppid()` is `expected_parent` (it may have died before the
    /// `prctl` took effect) and fails the spawn otherwise.
    fn spawn(
        argv: &[String],
        cwd: Option<&str>,
        env: &[(String, String)],
        arm_pdeathsig: bool,
        max_frame_bytes: usize,
        expected_parent: nix::unistd::Pid,
    ) -> Result<Worker, BridgeError> {
        let (program, args) = argv
            .split_first()
            .ok_or_else(|| BridgeError::Io("empty worker command".to_string()))?;
        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        if arm_pdeathsig {
            // `PR_SET_PDEATHSIG` is a Linux-only kernel feature (`nix::sys::prctl`
            // does not exist on other Unix such as macOS), so the orphan guard is
            // armed only on Linux. Elsewhere the request is honoured as a no-op and
            // logged — the worker will not be auto-killed if this process dies. This
            // is the portable-fallback caveat documented in docs/backends.md.
            #[cfg(not(target_os = "linux"))]
            let _ = expected_parent;
            #[cfg(target_os = "linux")]
            {
                // POLICY EXCEPTION (docs/ENGINEERING.md §5, recorded there as the one
                // signed-off `unsafe` outside polypus-sim/kernels.rs): this is the
                // crate's **only** `unsafe`, and it is unavoidable — `Command::pre_exec`
                // is an `unsafe fn` in std, with no safe equivalent, and
                // `PR_SET_PDEATHSIG` resets across `fork` so it can only be armed here,
                // in the child between fork and exec. It is not a performance
                // optimisation. The body itself is safe: it calls `nix`'s audited
                // `set_pdeathsig` and `getppid` wrappers, not hand-written FFI.
                //
                // The `;` after the block makes it a statement, so this `allow` can apply.
                #[allow(unsafe_code)] // signed-off exception: docs/ENGINEERING.md §5
                // SAFETY: `pre_exec` runs in the forked child before `exec`. We call
                // only the async-signal-safe `prctl(2)` and `getppid(2)` via `nix`
                // (the closure captures just a `Copy` pid); no alloc, no locks, no
                // logging, no formatting — errors are bare `from_raw_os_error` values.
                unsafe {
                    cmd.pre_exec(move || {
                        nix::sys::prctl::set_pdeathsig(nix::sys::signal::Signal::SIGKILL)
                            .map_err(|errno| io::Error::from_raw_os_error(errno as i32))?;
                        // Race guard (`prctl(2)`): if the parent died before the signal
                        // was armed, we were reparented and nothing will ever fire it.
                        // Exit before `exec` rather than run as an unguarded orphan. With
                        // the spawner thread this only happens if the whole process died
                        // mid-spawn, so no parent is left to read the error; ESRCH (which
                        // no other step here yields) is the sentinel a live parent maps
                        // to an explicit `BridgeError`.
                        if nix::unistd::getppid() != expected_parent {
                            return Err(io::Error::from_raw_os_error(
                                nix::errno::Errno::ESRCH as i32,
                            ));
                        }
                        Ok(())
                    });
                };
            }
            // Off Linux the request is a no-op here; `spawn_detached` has already
            // logged that, on the caller's thread.
        }
        let mut child = cmd.spawn().map_err(|e| {
            if arm_pdeathsig && e.raw_os_error() == Some(nix::errno::Errno::ESRCH as i32) {
                BridgeError::Io(
                    "the parent process changed before PR_SET_PDEATHSIG was armed; \
                     worker not launched (it would have been an unguarded orphan)"
                        .to_string(),
                )
            } else {
                BridgeError::Io(format!("spawning worker: {e}"))
            }
        })?;
        let stdin = child.stdin.take().expect("stdin piped");
        let mut stdout = child.stdout.take().expect("stdout piped");
        let (tx, rx) = mpsc::channel::<FromWorker>();
        let reader = std::thread::spawn(move || loop {
            match read_frame(&mut stdout, max_frame_bytes) {
                Ok(Some(bytes)) => match serde_json::from_slice::<Response>(&bytes) {
                    Ok(resp) => {
                        if tx.send(FromWorker::Frame(resp)).is_err() {
                            break; // bridge dropped the receiver
                        }
                    }
                    // The worker wrote a whole frame, so it is alive and waits for
                    // the next request: the bridge must kill it, not wait for it.
                    Err(e) => {
                        let _ = tx.send(FromWorker::Corrupt(format!("undecodable frame: {e}")));
                        break;
                    }
                },
                Ok(None) => {
                    let _ = tx.send(FromWorker::Ended("worker closed stdout (EOF)".to_string()));
                    break;
                }
                Err(FrameError::Io(e)) => {
                    let _ = tx.send(FromWorker::Ended(format!("stdout read error: {e}")));
                    break;
                }
                Err(FrameError::Invalid(detail)) => {
                    let _ = tx.send(FromWorker::Corrupt(detail));
                    break;
                }
            }
        });
        Ok(Worker {
            child,
            stdin,
            rx,
            reader: Some(reader),
            dead: false,
            reaped: false,
            spawner: None,
        })
    }

    fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Spawn the worker `config` describes and complete the protocol handshake,
    /// bounded by the read timeout so a worker that never answers at startup does
    /// not hang the caller.
    fn start(
        config: &SubprocessConfig,
        expected_parent: nix::unistd::Pid,
    ) -> Result<Worker, BridgeError> {
        let mut worker = Worker::spawn_detached(
            config.command.clone(),
            config.cwd.clone(),
            config.env.clone(),
            config.arm_pdeathsig,
            config.max_frame_bytes,
            expected_parent,
        )?;
        worker.send(&Request::Hello {
            protocol: PROTOCOL_VERSION,
        })?;
        match worker.recv_timeout(config.recv_timeout)? {
            Response::Ready { protocol } if protocol == PROTOCOL_VERSION => Ok(worker),
            Response::Ready { protocol } => Err(BridgeError::Handshake(format!(
                "worker speaks protocol v{protocol}, this bridge speaks v{PROTOCOL_VERSION}"
            ))),
            other => Err(BridgeError::Handshake(format!(
                "expected a 'ready' frame, got {other:?}"
            ))),
        }
    }

    /// Send one request frame. A broken pipe means the worker already died.
    fn send(&mut self, req: &Request) -> Result<(), BridgeError> {
        if self.dead {
            return Err(BridgeError::WorkerDied {
                detail: "worker already marked dead".to_string(),
            });
        }
        let payload = serde_json::to_vec(req).map_err(|e| BridgeError::Protocol(e.to_string()))?;
        let len = payload.len() as u32;
        let write = self
            .stdin
            .write_all(&len.to_le_bytes())
            .and_then(|()| self.stdin.write_all(&payload))
            .and_then(|()| self.stdin.flush());
        if let Err(e) = write {
            if e.kind() == io::ErrorKind::BrokenPipe {
                self.dead = true;
                return Err(BridgeError::WorkerDied {
                    detail: self.reap(),
                });
            }
            return Err(BridgeError::Io(e.to_string()));
        }
        Ok(())
    }

    /// Wait up to `timeout` for the next frame. A timeout leaves the worker alive
    /// but the stream desynced, so the caller must treat the worker as unusable.
    fn recv_timeout(&mut self, timeout: Duration) -> Result<Response, BridgeError> {
        match self.rx.recv_timeout(timeout) {
            Ok(FromWorker::Frame(resp)) => Ok(resp),
            Ok(FromWorker::Ended(detail)) => {
                self.dead = true;
                Err(BridgeError::WorkerDied {
                    detail: format!("{detail} ({})", self.reap()),
                })
            }
            Ok(FromWorker::Corrupt(detail)) => {
                // Unlike EOF the worker is still alive (typically blocked on stdin),
                // so it is killed before being reaped; reaping alone would wait on it.
                self.kill_and_mark_dead();
                self.reap();
                Err(BridgeError::Protocol(detail))
            }
            Err(RecvTimeoutError::Timeout) => Err(BridgeError::Timeout {
                millis: timeout.as_millis(),
            }),
            Err(RecvTimeoutError::Disconnected) => {
                self.dead = true;
                Err(BridgeError::WorkerDied {
                    detail: format!("reader thread ended ({})", self.reap()),
                })
            }
        }
    }

    /// Wait for the child and describe how it exited. Marks the child reaped so
    /// teardown does not wait on it again.
    fn reap(&mut self) -> String {
        let result = match self.child.wait() {
            Ok(status) => {
                if let Some(code) = status.code() {
                    format!("exited with code {code}")
                } else if let Some(sig) = status.signal() {
                    format!("killed by signal {sig}")
                } else {
                    format!("terminated ({status})")
                }
            }
            Err(e) => format!("wait() failed: {e}"),
        };
        self.reaped = true;
        result
    }

    /// Whether the child has exited although no call saw it end (killed while
    /// idle, say by the OOM killer); it is then reaped and marked dead.
    fn exited_while_idle(&mut self) -> bool {
        if self.dead {
            return false;
        }
        match self.child.try_wait() {
            Ok(Some(_)) => {
                self.dead = true;
                self.reaped = true;
                true
            }
            Ok(None) | Err(_) => false,
        }
    }

    /// Mark the worker unusable and force-kill it (after a timeout).
    fn kill_and_mark_dead(&mut self) {
        self.dead = true;
        let _ = self.child.kill();
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Best-effort teardown, but not *silent*: a cleanup failure is logged. Only
        // touch the child if it was not already reaped (a crash/timeout path already
        // waited it), so we do not mistake an already-reaped child's benign
        // kill/wait failure for a real fault.
        if !self.reaped {
            // Killing closes the child's stdout, unblocking the reader thread (EOF).
            if let Err(e) = self.child.kill() {
                log::error!("subprocess worker teardown: kill() failed: {e}");
            }
            if let Err(e) = self.child.wait() {
                log::error!("subprocess worker teardown: wait() failed: {e}");
            }
        }
        if let Some(reader) = self.reader.take() {
            if reader.join().is_err() {
                log::error!("subprocess worker teardown: reader thread panicked");
            }
        }
    }
}

/// Configuration for spawning a [`SubprocessBackend`].
#[derive(Debug, Clone)]
pub struct SubprocessConfig {
    /// The worker command as an argv (`argv[0]` is the program). Must be non-empty.
    pub command: Vec<String>,
    /// Working directory for the worker, or `None` to inherit ours.
    pub cwd: Option<String>,
    /// Extra environment variables set **on the child only** (the worker otherwise
    /// inherits our environment). A provider passes its own config here — e.g. an
    /// endpoint or credentials the SDK reads — without touching the parent's
    /// process-global environment.
    pub env: Vec<(String, String)>,
    /// Read timeout: how long to wait for a reply before declaring the worker
    /// unresponsive.
    pub recv_timeout: Duration,
    /// Largest frame length a worker may announce, in bytes. A longer one, or a
    /// header that reads as text (a banner printed to stdout), fails the call at once
    /// with a protocol error and the worker is killed.
    pub max_frame_bytes: usize,
    /// Arm the `PR_SET_PDEATHSIG` orphan guard (Linux only; ignored, with a logged
    /// warning, elsewhere). The kernel fires it when the *thread* that forked the
    /// worker exits, so the worker is forked from a dedicated thread that lives as
    /// long as the worker — building the backend from a short-lived thread is safe.
    pub arm_pdeathsig: bool,
}

impl Default for SubprocessConfig {
    fn default() -> Self {
        SubprocessConfig {
            command: Vec::new(),
            cwd: None,
            env: Vec::new(),
            recv_timeout: Duration::from_millis(DEFAULT_RECV_TIMEOUT_MS),
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            arm_pdeathsig: true,
        }
    }
}

/// The worker a [`SubprocessBackend`] talks to, and whether the backend was closed.
struct Slot {
    worker: Worker,
    /// Set by [`close`](QuantumBackend::close): a closed backend starts no worker.
    closed: bool,
}

/// A [`QuantumBackend`] bridging to a Python worker subprocess.
///
/// A worker the bridge finds dead (it crashed or exited, or was killed after a
/// timeout or a protocol error) is replaced by a fresh one, spawned and handshaken,
/// at the start of the next call, so one fault fails the call it hit, not every
/// later call on the backend (#436). A closed backend starts no worker.
pub struct SubprocessBackend {
    /// The worker behind a mutex: `run_circuits` serialises access to the pipe. A
    /// single worker services one call at a time.
    slot: Mutex<Slot>,
    /// The current worker's PID, copied out so [`cancel`](Self::cancel) can signal
    /// it **without taking the pipe lock** (which an in-flight call holds). `0`
    /// from the moment the bridge finds the worker dead until a replacement takes
    /// its place: a dead worker may already be reaped, and the kernel is then free
    /// to give its pid to another process. Only written under the slot lock.
    pid: AtomicU32,
    /// Whether a cancellation signal was already sent (so a repeated `cancel` is a
    /// no-op rather than a second SIGINT).
    cancel_sent: AtomicBool,
    /// How to start a replacement worker.
    config: SubprocessConfig,
    /// The pid a replacement worker must find as its parent (see
    /// [`spawn_expecting_parent`](Self::spawn_expecting_parent)).
    expected_parent: nix::unistd::Pid,
    /// The seed sent with each call: the run's on the first, then one derived
    /// from it and the call's index (contract C-7). A replacement worker does not
    /// restart it, and a call that fails as `Unresponsive` gives back the indices
    /// it took.
    seeds: CallSeeds,
    /// Whether a planner may make a call again after it failed as `Unresponsive`
    /// (see [`with_retry_safe`](Self::with_retry_safe)).
    retry_safe: bool,
}

impl SubprocessBackend {
    /// Spawn the worker and complete the protocol handshake.
    ///
    /// The worker is forked from a dedicated spawner thread owned by the backend, not
    /// from the calling thread, so the caller may be a short-lived thread (see
    /// [`SubprocessConfig::arm_pdeathsig`]).
    pub fn spawn(config: SubprocessConfig) -> Result<SubprocessBackend, BridgeError> {
        SubprocessBackend::spawn_expecting_parent(config, nix::unistd::getpid())
    }

    /// [`spawn`](Self::spawn) with the parent pid the worker must observe injected, so
    /// the `getppid()` race guard is testable without a real race. Production passes
    /// this process's own pid.
    fn spawn_expecting_parent(
        config: SubprocessConfig,
        expected_parent: nix::unistd::Pid,
    ) -> Result<SubprocessBackend, BridgeError> {
        let worker = Worker::start(&config, expected_parent)?;
        Ok(SubprocessBackend {
            pid: AtomicU32::new(worker.pid()),
            slot: Mutex::new(Slot {
                worker,
                closed: false,
            }),
            cancel_sent: AtomicBool::new(false),
            config,
            expected_parent,
            seeds: CallSeeds::new(),
            retry_safe: false,
        })
    }

    /// The pid of the current worker process: another one once a dead worker has
    /// been replaced, and `0` while there is none (the bridge has found the worker
    /// dead and not yet replaced it).
    pub fn worker_pid(&self) -> u32 {
        self.pid.load(Ordering::SeqCst)
    }

    /// Say whether a planner may make a call again after its worker died or hung
    /// ([`QuantumBackend::retry_safe`]): `true` only for a worker whose calls have
    /// no effect beyond their result, such as a simulator, since a retry sends the
    /// request again. The default is `false`.
    pub fn with_retry_safe(mut self, retry_safe: bool) -> Self {
        self.retry_safe = retry_safe;
        self
    }

    /// Run `call`, and if it fails as `Unresponsive`, give back the seed indices
    /// it took, so that a retry of it sends the same seeds (contract C-7).
    fn giving_back_seeds(
        &self,
        call: impl FnOnce() -> Result<Vec<Counts>, BackendError>,
    ) -> Result<Vec<Counts>, BackendError> {
        let count = self.seeds.count();
        let result = call();
        if let Err(BackendError::Unresponsive(_)) = &result {
            self.seeds.rewind_to(count);
        }
        result
    }

    fn lock_slot(&self) -> MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The slot, locked, with a live worker in it: a dead worker is replaced by a
    /// fresh one first. Fails when the backend is closed or the replacement does
    /// not start; the dead worker then stays, so the next call tries again.
    ///
    /// The replacement is started, and the worker it replaces torn down and
    /// logged, with the lock released: teardown and logging may block
    /// (docs/ENGINEERING.md §9).
    fn live_worker(&self) -> Result<MutexGuard<'_, Slot>, BridgeError> {
        loop {
            {
                let mut slot = self.lock_slot();
                if slot.closed {
                    // Not `WorkerDied`, which is `Unresponsive`: closing is not a
                    // fault a caller should retry.
                    return Err(BridgeError::Io("the backend is closed".to_string()));
                }
                if !slot.worker.dead && !slot.worker.exited_while_idle() {
                    return Ok(slot);
                }
                // Under the lock, so it cannot overwrite the pid of a replacement
                // another call has just stored.
                self.pid.store(0, Ordering::SeqCst);
            }
            let fresh =
                Worker::start(&self.config, self.expected_parent).map_err(replacement_failed)?;
            let started = fresh.pid();
            // Unless another call replaced the dead worker meanwhile (or closed the
            // backend), ours takes its place; either way the spare is dropped below.
            let (spare, replaced) = {
                let mut slot = self.lock_slot();
                if slot.closed || !slot.worker.dead {
                    (fresh, false)
                } else {
                    self.pid.store(started, Ordering::SeqCst);
                    (std::mem::replace(&mut slot.worker, fresh), true)
                }
            };
            let dead = spare.pid();
            drop(spare);
            if replaced {
                log::warn!("subprocess worker {dead} had ended; replaced by worker {started}");
            }
        }
    }

    /// Build a [`SubprocessBackend`] from a registry [`BackendBuildContext`].
    ///
    /// Options read: `command` (required; a list of strings is the exact argv, e.g.
    /// `["python3", "/path with spaces/worker.py"]`, while a string is split on
    /// whitespace — no quotes or escapes, so use the list form for any argument
    /// containing a space), `recv_timeout_ms` (default
    /// [`DEFAULT_RECV_TIMEOUT_MS`]; a present-but-malformed value is an error, not a
    /// fallback), `max_frame_bytes` (default [`DEFAULT_MAX_FRAME_BYTES`]; a positive
    /// integer, same strictness), `arm_pdeathsig` (default true; false spellings, case-insensitive:
    /// `false`/`0`/`no`/`off`), `cwd` (optional), `retry_safe` (default false; see
    /// [`with_retry_safe`](Self::with_retry_safe); `true`/`1`/`yes`/`on` or
    /// `false`/`0`/`no`/`off`, case-insensitive, anything else an error). Every
    /// option but `command` is a string; a list there is an error, not a fallback
    /// to the default.
    pub fn from_context(
        ctx: &BackendBuildContext,
    ) -> Result<Arc<dyn QuantumBackend>, BackendError> {
        let config = config_from_context(ctx)?;
        let retry_safe = retry_safe_from_context(ctx)?;
        let backend = SubprocessBackend::spawn(config)?.with_retry_safe(retry_safe);
        Ok(Arc::new(backend))
    }
}

/// `err`, from starting a replacement worker, saying so.
fn replacement_failed(err: BridgeError) -> BridgeError {
    const WHAT: &str = "starting a replacement worker";
    match err {
        BridgeError::WorkerDied { detail } => BridgeError::WorkerDied {
            detail: format!("{WHAT}: {detail}"),
        },
        BridgeError::Io(m) => BridgeError::Io(format!("{WHAT}: {m}")),
        BridgeError::Handshake(m) => BridgeError::Handshake(format!("{WHAT}: {m}")),
        BridgeError::Protocol(m) => BridgeError::Protocol(format!("{WHAT}: {m}")),
        other => other,
    }
}

/// Read the `command` option into an argv.
///
/// A list of strings is taken as the exact argv — the form for any argument containing
/// whitespace. A string is split on whitespace, without quotes or escapes (a string
/// starting with `[` is no exception). Either way the argv must be non-empty with a
/// non-empty program (`argv[0]`).
fn command_from_context(ctx: &BackendBuildContext) -> Result<Vec<String>, BackendError> {
    let command: Vec<String> = match ctx.options.get("command") {
        None => {
            return Err(BackendError::Conversion(
                "the 'subprocess' backend requires a 'command' option (the worker argv)"
                    .to_string(),
            ))
        }
        Some(OptionValue::List(argv)) => argv.clone(),
        Some(OptionValue::Str(raw)) => raw.split_whitespace().map(str::to_string).collect(),
        // `OptionValue` is non-exhaustive: a value shape added later is not an argv.
        Some(other) => {
            return Err(BackendError::Conversion(format!(
                "the 'subprocess' backend's 'command' option must be a string or a list of \
                 strings, got {other:?}"
            )))
        }
    };
    match command.first() {
        None => Err(BackendError::Conversion(
            "the 'subprocess' backend's 'command' option is empty".to_string(),
        )),
        Some(program) if program.is_empty() => Err(BackendError::Conversion(
            "the 'subprocess' backend's 'command' option has an empty program (argv[0])"
                .to_string(),
        )),
        Some(_) => Ok(command),
    }
}

/// Parse a [`SubprocessConfig`] from a registry [`BackendBuildContext`]'s options.
///
/// Split out from [`SubprocessBackend::from_context`] so the option parsing (which
/// validates rather than silently defaulting a malformed value) is unit-testable
/// without spawning a process.
fn config_from_context(ctx: &BackendBuildContext) -> Result<SubprocessConfig, BackendError> {
    let command = command_from_context(ctx)?;
    // A malformed value is a configuration mistake — surface it, don't silently
    // fall back to the default (which only an *absent* key uses).
    let recv_timeout_ms = match ctx.option_str("recv_timeout_ms")? {
        None => DEFAULT_RECV_TIMEOUT_MS,
        Some(v) => v.parse::<u64>().map_err(|_| {
            BackendError::Conversion(format!(
                "the 'subprocess' backend's 'recv_timeout_ms' option must be a non-negative \
                 integer (milliseconds), got {v:?}"
            ))
        })?,
    };
    let max_frame_bytes = match ctx.option_str("max_frame_bytes")? {
        None => DEFAULT_MAX_FRAME_BYTES,
        Some(v) => v.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| {
            BackendError::Conversion(format!(
                "the 'subprocess' backend's 'max_frame_bytes' option must be a positive \
                     integer (bytes), got {v:?}"
            ))
        })?,
    };
    // Boolean option: absent → default true. Present → true unless it is a
    // recognised false spelling. Case- and whitespace-insensitive; the false
    // values are "false", "0", "no", "off".
    let arm_pdeathsig = match ctx.option_str("arm_pdeathsig")? {
        None => true,
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "false" | "0" | "no" | "off"
        ),
    };
    Ok(SubprocessConfig {
        command,
        cwd: ctx.option_str("cwd")?.map(str::to_string),
        env: Vec::new(),
        recv_timeout: Duration::from_millis(recv_timeout_ms),
        max_frame_bytes,
        arm_pdeathsig,
    })
}

/// Read the `retry_safe` option: absent is `false`; present, it must be
/// `true`/`1`/`yes`/`on` or `false`/`0`/`no`/`off` (case- and
/// whitespace-insensitive). Anything else is an error rather than a default,
/// since a typo must not make the bridge send a request twice.
fn retry_safe_from_context(ctx: &BackendBuildContext) -> Result<bool, BackendError> {
    let Some(value) = ctx.option_str("retry_safe")? else {
        return Ok(false);
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(BackendError::Conversion(format!(
            "the 'subprocess' backend's 'retry_safe' option must be true or false, got {value:?}"
        ))),
    }
}

/// Register this backend under [`BACKEND_NAME`] in the process-wide registry, so the
/// Polypus factory (or any name-driven path) can build it. Idempotent — safe to call
/// more than once (last registration wins).
pub fn register() {
    register_backend(BACKEND_NAME, SubprocessBackend::from_context);
}

/// Serialise a [`BoundCircuit`] to the wire form. A `Foreign` provider object cannot
/// cross a process boundary, so it is rejected up front.
fn to_wire_circuit(bc: &BoundCircuit) -> Result<Circuit, BackendError> {
    match bc {
        BoundCircuit::Native(cc) => Ok(Circuit {
            qasm: cc.try_to_qasm2().map_err(|e| {
                BackendError::UnsupportedCircuit(format!(
                    "the subprocess bridge sends circuits as OpenQASM 2.0, and this one cannot be written in it: {e}"
                ))
            })?,
            n_qubits: cc.num_qubits() as u32,
        }),
        BoundCircuit::Qasm2(qasm) => Ok(Circuit {
            qasm: qasm.clone(),
            n_qubits: bc.native_qubit_width().unwrap_or(0) as u32,
        }),
        BoundCircuit::Foreign(_) => Err(BackendError::UnsupportedCircuit(
            "the subprocess bridge cannot serialise a provider-native (Foreign) circuit across a \
             process boundary; submit Native or Qasm2"
                .to_string(),
        )),
    }
}

impl SubprocessBackend {
    /// Send one run request to the worker and wait for its reply.
    fn run_request(
        &self,
        qcs: &[BoundCircuit],
        params: &RunParams,
    ) -> Result<Vec<Counts>, BackendError> {
        let circuits: Vec<Circuit> = qcs.iter().map(to_wire_circuit).collect::<Result<_, _>>()?;
        // A fresh call clears any prior cancel latch, so a new cancel is delivered.
        self.cancel_sent.store(false, Ordering::SeqCst);
        let mut slot = self.live_worker()?;
        // A cancel that came while this call waited for its worker (a replacement
        // takes as long as the worker's start-up) had no request to interrupt:
        // honour it here, before one is sent.
        if self.cancel_sent.load(Ordering::SeqCst) {
            return Err(BridgeError::Aborted.into());
        }
        let worker = &mut slot.worker;
        // Under the lock, so the seeds follow the order of the requests.
        let seed = self.seeds.next(params.seed);
        let outcome = worker
            .send(&Request::Run {
                id: params.id.clone(),
                circuits,
                shots: params.shots,
                seed,
            })
            .and_then(|()| match worker.recv_timeout(self.config.recv_timeout) {
                Ok(Response::Result { counts, .. }) => Ok(counts),
                Ok(Response::Aborted { .. }) => Err(BridgeError::Aborted),
                Ok(Response::Error { message, .. }) => Err(BridgeError::Worker(message)),
                Ok(Response::Ready { .. }) => Err(BridgeError::Protocol(
                    "unexpected 'ready' during a run".to_string(),
                )),
                Err(e @ BridgeError::Timeout { .. }) => {
                    // A hung worker leaves the stream desynced: kill it so a later
                    // call starts a replacement rather than reading a stale late reply.
                    worker.kill_and_mark_dead();
                    Err(e)
                }
                Err(e) => Err(e),
            });
        if slot.worker.dead {
            // This call found the worker dead (and, after a crash, reaped it): its
            // pid is no longer ours to signal, so a cancel that arrives before the
            // call returns must not reach whatever process reuses it.
            self.pid.store(0, Ordering::SeqCst);
        }
        outcome.map_err(BackendError::from)
    }
}

impl QuantumBackend for SubprocessBackend {
    fn run_circuits(
        &self,
        qcs: &[BoundCircuit],
        params: &RunParams,
    ) -> Result<Vec<Counts>, BackendError> {
        self.giving_back_seeds(|| self.run_request(qcs, params))
    }

    /// One request per group of equal shot counts, as the trait's default sends
    /// them; if one fails as `Unresponsive`, the whole call gives back its seed
    /// indices, so a retry sends every request with the seed it had.
    fn run_shots_distributed(
        &self,
        qc: &BoundCircuit,
        shot_batches: &[u32],
        params: &RunParams,
    ) -> Result<Vec<Counts>, BackendError> {
        self.giving_back_seeds(|| run_shot_groups(self, qc, shot_batches, params))
    }

    fn retry_safe(&self) -> bool {
        self.retry_safe
    }

    fn cancel(&self) {
        // Out-of-band: signal the worker WITHOUT taking the pipe lock (an in-flight
        // call holds it). SIGINT unblocks a worker parked in the bridge's recv; the
        // worker's handler aborts and replies `aborted`. Sent at most once per call.
        if self
            .cancel_sent
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            // Deliver SIGINT to the worker by pid, without the pipe lock (an
            // in-flight call holds it), via `nix`'s safe `kill` wrapper — no `unsafe`.
            // std can only `Child::kill()` (SIGKILL, and via `&mut`), which does not
            // fit here.
            let pid = self.worker_pid();
            if pid == 0 {
                // No live worker to signal (it is dead, or its replacement is
                // starting): the call checks `cancel_sent` before it sends a
                // request. Required, not an optimisation: `kill(0, SIGINT)` would
                // signal this process's whole process group.
                return;
            }
            if let Err(errno) = nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(pid as i32),
                nix::sys::signal::Signal::SIGINT,
            ) {
                log::debug!("subprocess backend: kill(SIGINT) on worker {pid} failed: {errno}");
            }
        }
    }

    fn wants_cancel_watcher(&self) -> bool {
        true
    }

    fn close(&self) {
        let mut slot = self.lock_slot();
        slot.closed = true;
        if !slot.worker.dead {
            let _ = slot.worker.send(&Request::Shutdown);
        }
        // The Drop on the inner Worker kills + reaps + joins regardless.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_error_maps_dead_and_hung_to_unresponsive() {
        let dead: BackendError = BridgeError::WorkerDied {
            detail: "killed by signal 9".to_string(),
        }
        .into();
        assert!(matches!(dead, BackendError::Unresponsive(_)));

        let hung: BackendError = BridgeError::Timeout { millis: 300 }.into();
        assert!(matches!(hung, BackendError::Unresponsive(_)));
    }

    #[test]
    fn bridge_error_maps_worker_error_to_external() {
        let worker: BackendError = BridgeError::Worker("bad input".to_string()).into();
        assert!(matches!(worker, BackendError::External(_)));
    }

    #[test]
    fn bridge_error_maps_aborted_to_the_contract_aborted_variant() {
        // A worker abort is a cancellation, not a generic provider error: it must map
        // to `BackendError::Aborted` (→ KeyboardInterrupt at the edge), not `External`.
        let aborted: BackendError = BridgeError::Aborted.into();
        assert!(
            matches!(aborted, BackendError::Aborted(_)),
            "BridgeError::Aborted must map to BackendError::Aborted, got {aborted:?}"
        );
    }

    #[test]
    fn bridge_error_maps_an_unsendable_circuit_to_unsupported_circuit() {
        let unsupported: BackendError =
            BridgeError::UnsupportedCircuit("cannot cross".to_string()).into();
        assert!(
            matches!(&unsupported, BackendError::UnsupportedCircuit(m) if m == "cannot cross"),
            "{unsupported:?}"
        );
    }

    /// The message of every bridge error names what failed.
    #[test]
    fn every_bridge_error_message_names_what_failed() {
        let cases = [
            (
                BridgeError::Io("broken pipe".to_string()),
                "subprocess bridge I/O error: broken pipe",
            ),
            (
                BridgeError::Protocol("bad frame".to_string()),
                "subprocess bridge protocol error: bad frame",
            ),
            (
                BridgeError::Handshake("no ready".to_string()),
                "subprocess worker handshake failed: no ready",
            ),
            (
                BridgeError::WorkerDied {
                    detail: "exited with code 1".to_string(),
                },
                "subprocess worker died mid-call: exited with code 1",
            ),
            (
                BridgeError::Timeout { millis: 250 },
                "no response within 250 ms (worker hung)",
            ),
            (
                BridgeError::Aborted,
                "the run was aborted by a cancellation signal",
            ),
            (
                BridgeError::Worker("bad input".to_string()),
                "subprocess worker error: bad input",
            ),
            (
                BridgeError::UnsupportedCircuit("cannot cross".to_string()),
                "cannot cross",
            ),
        ];
        for (error, message) in cases {
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn an_openqasm2_circuit_is_sent_as_written_with_its_width() {
        let qasm =
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\nmeasure q -> c;\n";
        let wire = to_wire_circuit(&BoundCircuit::Qasm2(qasm.to_string())).unwrap();
        assert_eq!(wire.qasm, qasm);
        assert_eq!(wire.n_qubits, 3);
    }

    #[test]
    fn foreign_circuit_is_rejected_without_a_worker() {
        #[derive(Debug)]
        struct F;
        impl polypus_backend::ForeignCircuit for F {
            fn clone_boxed(&self) -> Box<dyn polypus_backend::ForeignCircuit> {
                Box::new(F)
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let err = to_wire_circuit(&BoundCircuit::Foreign(Box::new(F))).unwrap_err();
        assert!(matches!(err, BackendError::UnsupportedCircuit(_)));
    }

    #[test]
    fn a_circuit_openqasm2_cannot_express_is_rejected_without_a_worker() {
        let circuit = polypus_circuit::ParameterizedCircuit::from_qasm3(
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ngate g(t) a { rx(arcsin(t)) a; }\nqubit[1] q;\ng(0.5) q[0];\n",
        )
        .unwrap()
        .assign_parameters(&[])
        .unwrap();
        match to_wire_circuit(&BoundCircuit::Native(circuit)) {
            Err(BackendError::UnsupportedCircuit(message)) => {
                assert!(message.contains("arcsin"), "{message}")
            }
            other => panic!("expected UnsupportedCircuit, got {other:?}"),
        }
    }

    fn ctx(options: &[(&str, &str)]) -> BackendBuildContext {
        BackendBuildContext {
            id: "cfg-test".to_string(),
            shots: 1,
            n_qpus: 1,
            seed: None,
            opt_level: Default::default(),
            options: options
                .iter()
                .map(|(k, v)| (k.to_string(), OptionValue::from(*v)))
                .collect(),
        }
    }

    /// A context whose `command` is the list `argv`, plus the given string options.
    fn ctx_with_argv(argv: &[&str], options: &[(&str, &str)]) -> BackendBuildContext {
        let mut ctx = ctx(options);
        ctx.options.insert(
            "command".to_string(),
            OptionValue::from(argv.iter().map(|a| a.to_string()).collect::<Vec<_>>()),
        );
        ctx
    }

    #[test]
    fn missing_command_is_rejected() {
        match config_from_context(&ctx(&[])) {
            Err(BackendError::Conversion(m)) => assert!(m.contains("command")),
            other => panic!("expected a Conversion error naming 'command', got {other:?}"),
        }
    }

    fn command_of(value: &str) -> Result<Vec<String>, BackendError> {
        config_from_context(&ctx(&[("command", value)])).map(|cfg| cfg.command)
    }

    fn argv_of(argv: &[&str]) -> Result<Vec<String>, BackendError> {
        config_from_context(&ctx_with_argv(argv, &[])).map(|cfg| cfg.command)
    }

    fn assert_conversion_error(result: Result<Vec<String>, BackendError>) {
        match result {
            Err(BackendError::Conversion(m)) => {
                assert!(m.contains("command"), "message should name 'command': {m}")
            }
            other => panic!("expected a Conversion error, got {other:?}"),
        }
    }

    #[test]
    fn list_command_is_the_exact_argv() {
        let cmd = argv_of(&["python3", "/path with spaces/worker.py", "--flag value"])
            .expect("a non-empty list with a program is accepted");
        assert_eq!(
            cmd,
            ["python3", "/path with spaces/worker.py", "--flag value"]
        );
        // Nothing is trimmed or re-split inside a list element.
        assert_eq!(argv_of(&[" py thon "]).unwrap(), [" py thon "]);
    }

    #[test]
    fn empty_list_command_or_empty_program_is_rejected() {
        assert_conversion_error(argv_of(&[]));
        assert_conversion_error(argv_of(&[""]));
        assert_conversion_error(argv_of(&["", "w.py"]));
    }

    #[test]
    fn plain_command_is_still_split_on_whitespace() {
        assert_eq!(
            command_of("  python3   /path/worker.py --flag ").unwrap(),
            ["python3", "/path/worker.py", "--flag"]
        );
        // No quote handling: the quotes stay in the tokens, which is why the list
        // form exists.
        assert_eq!(
            command_of(r#"python3 "a b.py""#).unwrap(),
            ["python3", "\"a", "b.py\""]
        );
        // A string starting with '[' is no exception: it is split like any other
        // (the JSON-in-a-string form was withdrawn in favour of the list form).
        assert_eq!(
            command_of(r#"["python3", "w.py"]"#).unwrap(),
            [r#"["python3","#, r#""w.py"]"#]
        );
        assert_conversion_error(command_of("   "));
    }

    #[test]
    fn a_list_in_a_string_option_is_an_error_not_a_default() {
        for key in ["recv_timeout_ms", "arm_pdeathsig", "cwd"] {
            let mut ctx = ctx(&[("command", "python3 w.py")]);
            ctx.options
                .insert(key.to_string(), OptionValue::from(vec!["1500".to_string()]));
            match config_from_context(&ctx) {
                Err(BackendError::Conversion(m)) => {
                    assert!(m.contains(key), "message should name '{key}': {m}")
                }
                other => panic!("a list in '{key}' must be a Conversion error, got {other:?}"),
            }
        }
    }

    #[test]
    fn malformed_recv_timeout_ms_is_an_error_not_a_default() {
        // A present-but-unparseable value must error, not silently use the default.
        match config_from_context(&ctx(&[
            ("command", "python3 w.py"),
            ("recv_timeout_ms", "soon"),
        ])) {
            Err(BackendError::Conversion(m)) => assert!(m.contains("recv_timeout_ms")),
            other => panic!("expected a Conversion error, got {other:?}"),
        }
        // An absent value uses the default.
        let cfg = config_from_context(&ctx(&[("command", "python3 w.py")])).unwrap();
        assert_eq!(cfg.recv_timeout.as_millis() as u64, DEFAULT_RECV_TIMEOUT_MS);
        // A well-formed value is honoured.
        let cfg = config_from_context(&ctx(&[
            ("command", "python3 w.py"),
            ("recv_timeout_ms", "1500"),
        ]))
        .unwrap();
        assert_eq!(cfg.recv_timeout.as_millis(), 1500);
    }

    #[test]
    fn retry_safe_defaults_to_false_and_rejects_anything_but_a_boolean() {
        let of = |v: &str| retry_safe_from_context(&ctx(&[("command", "w"), ("retry_safe", v)]));
        assert!(!retry_safe_from_context(&ctx(&[("command", "w")])).unwrap());
        for yes in ["true", "1", "yes", "on", " TRUE "] {
            assert!(of(yes).unwrap(), "{yes:?} is true");
        }
        for no in ["false", "0", "no", "off", "Off"] {
            assert!(!of(no).unwrap(), "{no:?} is false");
        }
        for bad in ["", "ture", "2"] {
            match of(bad) {
                Err(BackendError::Conversion(m)) => assert!(m.contains("retry_safe"), "{m}"),
                other => panic!("{bad:?} must be a Conversion error, got {other:?}"),
            }
        }
        let mut list = ctx(&[("command", "w")]);
        list.options.insert(
            "retry_safe".to_string(),
            OptionValue::from(vec!["true".to_string()]),
        );
        assert!(matches!(
            retry_safe_from_context(&list),
            Err(BackendError::Conversion(_))
        ));
    }

    #[test]
    fn max_frame_bytes_defaults_and_rejects_malformed_values() {
        let cfg = config_from_context(&ctx(&[("command", "python3 w.py")])).unwrap();
        assert_eq!(cfg.max_frame_bytes, DEFAULT_MAX_FRAME_BYTES);
        assert_eq!(DEFAULT_MAX_FRAME_BYTES, 64 * 1024 * 1024);
        let cfg = config_from_context(&ctx(&[
            ("command", "python3 w.py"),
            ("max_frame_bytes", "4096"),
        ]))
        .unwrap();
        assert_eq!(cfg.max_frame_bytes, 4096);
        // Present but unusable (not a number, negative, zero — which would refuse
        // every frame) is an error, not a fallback to the default.
        for bad in ["big", "-1", "0", "1.5", ""] {
            match config_from_context(&ctx(&[
                ("command", "python3 w.py"),
                ("max_frame_bytes", bad),
            ])) {
                Err(BackendError::Conversion(m)) => {
                    assert!(m.contains("max_frame_bytes"), "{m}")
                }
                other => panic!("{bad:?} must be a Conversion error, got {other:?}"),
            }
        }
    }

    /// `len` as the 4-byte header followed by `payload`.
    fn frame(len: u32, payload: &[u8]) -> Vec<u8> {
        let mut bytes = len.to_le_bytes().to_vec();
        bytes.extend_from_slice(payload);
        bytes
    }

    fn invalid_message(result: Result<Option<Vec<u8>>, FrameError>) -> String {
        match result {
            Err(FrameError::Invalid(m)) => m,
            other => panic!("expected FrameError::Invalid, got {other:?}"),
        }
    }

    #[test]
    fn read_frame_returns_a_frame_and_eof_as_before() {
        let mut ok = io::Cursor::new(frame(5, b"hello"));
        assert_eq!(read_frame(&mut ok, 64).unwrap(), Some(b"hello".to_vec()));
        let mut empty = io::Cursor::new(Vec::new());
        assert!(read_frame(&mut empty, 64).unwrap().is_none());
        let mut truncated = io::Cursor::new(frame(5, b"he"));
        assert!(read_frame(&mut truncated, 64).unwrap().is_none());
    }

    /// A stream that yields its bytes, then fails with an error other than EOF.
    struct FailingAfter(io::Cursor<Vec<u8>>);

    impl io::Read for FailingAfter {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match io::Read::read(&mut self.0, buf)? {
                0 => Err(io::Error::other("stream reset")),
                n => Ok(n),
            }
        }
    }

    #[test]
    fn read_frame_reports_a_read_error_that_is_not_eof() {
        // In the header and in the payload.
        for bytes in [Vec::new(), frame(5, b"he")] {
            match read_frame(&mut FailingAfter(io::Cursor::new(bytes)), 64) {
                Err(FrameError::Io(e)) => assert_eq!(e.to_string(), "stream reset"),
                other => panic!("expected FrameError::Io, got {other:?}"),
            }
        }
    }

    #[test]
    fn read_frame_accepts_a_frame_exactly_at_the_limit_and_rejects_one_byte_more() {
        let payload = vec![b'x'; 1024];
        let mut at_limit = io::Cursor::new(frame(1024, &payload));
        assert_eq!(read_frame(&mut at_limit, 1024).unwrap(), Some(payload));

        // The header alone is enough to refuse: the payload is never read. Had it
        // been, the missing bytes would surface as a truncated stream (`Ok(None)`).
        let mut over = io::Cursor::new(frame(1025, &[]));
        let m = invalid_message(read_frame(&mut over, 1024));
        assert!(m.contains("1025") && m.contains("1024"), "{m}");
        assert!(m.contains("max_frame_bytes"), "{m}");
    }

    #[test]
    fn read_frame_refuses_a_huge_length_without_allocating_it() {
        // `u32::MAX` bytes would be a 4 GiB buffer; the header check must fire first.
        let mut stream = io::Cursor::new(frame(u32::MAX, &[]));
        let m = invalid_message(read_frame(&mut stream, DEFAULT_MAX_FRAME_BYTES));
        assert!(m.contains(&u32::MAX.to_string()), "{m}");
    }

    #[test]
    fn read_frame_recognises_a_text_header_as_polluted_stdout() {
        // "Hell" of `print("Hello from vendor SDK")` is 1_819_043_144 as a length.
        let mut stream = io::Cursor::new(b"Hello from vendor SDK v1.2\n".to_vec());
        let m = invalid_message(read_frame(&mut stream, DEFAULT_MAX_FRAME_BYTES));
        assert!(m.contains("\"Hell\""), "{m}");
        assert!(m.contains("stdout") && m.contains("stderr"), "{m}");
        // The text check holds whatever the cap: a raised limit does not readmit it.
        let mut stream = io::Cursor::new(b"Hello from vendor SDK v1.2\n".to_vec());
        let m = invalid_message(read_frame(&mut stream, u32::MAX as usize));
        assert!(m.contains("non-protocol"), "{m}");
        // Line-ending banners count as text too.
        let mut stream = io::Cursor::new(b"ok\r\n...".to_vec());
        invalid_message(read_frame(&mut stream, DEFAULT_MAX_FRAME_BYTES));
    }

    #[test]
    fn looks_like_text_never_fires_on_a_realistic_length() {
        assert!(looks_like_text(*b"Hell"));
        assert!(!looks_like_text(64u32.to_le_bytes()));
        assert!(!looks_like_text(
            DEFAULT_MAX_FRAME_BYTES.to_le_bytes()[..4]
                .try_into()
                .unwrap()
        ));
        // A single non-printable byte (here NUL, a binary length's usual top byte) clears it.
        assert!(!looks_like_text(*b"Hel\0"));
        assert!(!looks_like_text([0x7f, b'a', b'b', b'c']));
        // Every length under 16 MiB has a zero top byte.
        for len in [0u32, 1, 0x20, 0x2020, 0x20_2020, 0x00ff_ffff] {
            assert!(!looks_like_text(len.to_le_bytes()), "{len:#x}");
        }
    }

    #[test]
    fn arm_pdeathsig_parsing_is_case_and_whitespace_insensitive() {
        let armed = |v: &str| {
            config_from_context(&ctx(&[("command", "python3 w.py"), ("arm_pdeathsig", v)]))
                .unwrap()
                .arm_pdeathsig
        };
        // Recognised false spellings (any case, trimmed) → disarmed.
        for v in ["false", "FALSE", "False", " off ", "No", "0"] {
            assert!(!armed(v), "{v:?} should disable the orphan guard");
        }
        // Anything else, and absence, → armed (default true).
        for v in ["true", "TRUE", "yes", "1", "anything"] {
            assert!(armed(v), "{v:?} should leave the orphan guard armed");
        }
        assert!(
            config_from_context(&ctx(&[("command", "python3 w.py")]))
                .unwrap()
                .arm_pdeathsig,
            "an absent arm_pdeathsig defaults to armed"
        );
    }

    /// A config whose child never needs to run (the spawn is refused or fails first).
    fn trivial_config(command: &[&str], arm_pdeathsig: bool) -> SubprocessConfig {
        SubprocessConfig {
            command: command.iter().map(|s| s.to_string()).collect(),
            recv_timeout: Duration::from_secs(5),
            arm_pdeathsig,
            ..SubprocessConfig::default()
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_fails_explicitly_when_the_parent_is_not_the_expected_pid() {
        // The child's `getppid()` is this process; claiming a different expected
        // parent simulates "the parent died and we were reparented before PDEATHSIG
        // was armed". The program never runs (`pre_exec` refuses first), so any
        // command will do. Repeated to flush out any ordering flakiness.
        let real = nix::unistd::getpid();
        let wrong = nix::unistd::Pid::from_raw(real.as_raw() + 1);
        for _ in 0..5 {
            match SubprocessBackend::spawn_expecting_parent(trivial_config(&["true"], true), wrong)
            {
                Err(BridgeError::Io(m)) => assert!(
                    m.contains("parent process changed") && m.contains("PR_SET_PDEATHSIG"),
                    "expected the explicit parent-changed message, got: {m}"
                ),
                Err(other) => panic!("expected BridgeError::Io(parent changed), got {other:?}"),
                Ok(_) => panic!("a worker must not be launched under a mismatched parent"),
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parent_check_is_part_of_arming_the_guard_only() {
        // With the guard disarmed there is no `pre_exec` and so no parent check: the
        // same wrong pid must not produce the parent-changed error. (`true` exits
        // without a handshake, so the spawn still fails — for a different reason.)
        let wrong = nix::unistd::Pid::from_raw(nix::unistd::getpid().as_raw() + 1);
        match SubprocessBackend::spawn_expecting_parent(trivial_config(&["true"], false), wrong) {
            Err(BridgeError::Io(m)) => {
                assert!(!m.contains("parent process changed"), "unexpected: {m}")
            }
            Err(_) => {}
            Ok(_) => panic!("`true` cannot complete a handshake"),
        }
    }

    #[test]
    fn spawn_failure_in_the_spawner_thread_surfaces_as_an_error() {
        // A missing program fails inside the spawner thread; the error must come back
        // through the channel (no hang, no panic) and the thread must end.
        match SubprocessBackend::spawn(trivial_config(&["/nonexistent/polypus-worker"], true)) {
            Err(BridgeError::Io(m)) => assert!(m.contains("spawning worker"), "got: {m}"),
            Err(other) => panic!("expected BridgeError::Io, got {other:?}"),
            Ok(_) => panic!("a nonexistent program cannot spawn"),
        }
    }
}
