//! A worker the bridge found dead (killed after a timeout, crashed, killed for a
//! protocol error, or gone while idle) is replaced by a fresh one, with a new
//! handshake, before the next call, so one fault fails one call instead of every
//! later call on the backend (#436). A closed backend is never given a new worker.

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use polypus_backend::{stream_seed, BackendError, OptLevel, QuantumBackend, RunParams};
use polypus_subprocess_backend::SubprocessBackend;

fn params() -> RunParams {
    RunParams {
        id: "bridge-respawn".to_string(),
        shots: 64,
        seed: None,
        opt_level: OptLevel::default(),
    }
}

/// A temp path unique to this process and `tag`, absent at first and removed when
/// dropped, even when the test fails.
struct Marker(PathBuf);

impl Marker {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "polypus-respawn-{}-{tag}.marker",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        Marker(path)
    }

    fn path(&self) -> &str {
        self.0.to_str().expect("a UTF-8 temp path")
    }

    fn create(&self) {
        std::fs::write(&self.0, b"").expect("the marker is created");
    }

    fn remove(&self) {
        std::fs::remove_file(&self.0).expect("the marker is removed");
    }
}

impl Drop for Marker {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `true` once `/proc/<pid>` is gone or the process is a zombie.
#[cfg(target_os = "linux")]
fn is_dead(pid: u32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(_) => true,
        Ok(stat) => stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .is_some_and(|state| state == "Z" || state == "X"),
    }
}

/// The pids the workers wrote to `log` (`WORKER_PID_LOG`), once there are `n` of
/// them; fails after 20 s. A line still being written is not read.
#[cfg(target_os = "linux")]
fn wait_for_pids(log: &Marker, n: usize) -> Vec<u32> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let text = std::fs::read_to_string(&log.0).unwrap_or_default();
        let complete = &text[..text.rfind('\n').map_or(0, |end| end + 1)];
        let pids: Vec<u32> = complete
            .lines()
            .map(|line| line.parse().expect("a pid per line"))
            .collect();
        if pids.len() >= n {
            return pids;
        }
        assert!(
            Instant::now() < deadline,
            "{} of {n} workers started: {pids:?}",
            pids.len()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Spawn the reference worker with `env`, run once expecting `Unresponsive`, then
/// run again and expect counts from a worker with another pid.
fn fails_once_then_runs_on_a_new_worker(env_key: &str, tag: &str, timeout_ms: u64) {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let once = Marker::new(tag);
    let backend = SubprocessBackend::spawn(common::config(
        &python,
        timeout_ms,
        &[(env_key, once.path())],
    ))
    .expect("worker spawns and handshakes");
    let first_pid = backend.worker_pid();

    let err = backend
        .run_circuits(&[common::native(2)], &params())
        .expect_err("the first call fails");
    assert!(
        matches!(err, BackendError::Unresponsive(_)),
        "expected Unresponsive, got {err:?}"
    );
    // The dead worker may already be reaped and its pid reused: none is held.
    assert_eq!(
        backend.worker_pid(),
        0,
        "the dead worker's pid is still held"
    );

    let counts = backend
        .run_circuits(&[common::native(2)], &params())
        .expect("the next call runs on a replacement worker");
    assert_eq!(counts.len(), 1);
    assert_eq!(counts[0].values().sum::<u64>(), 64);
    let second_pid = backend.worker_pid();
    assert_ne!(second_pid, first_pid, "the worker was not replaced");
    #[cfg(target_os = "linux")]
    assert!(
        is_dead(first_pid),
        "the old worker {first_pid} is still running"
    );

    // The replacement stays in use: no third worker for a healthy call.
    backend
        .run_circuits(&[common::native(1)], &params())
        .expect("the replacement keeps running calls");
    assert_eq!(backend.worker_pid(), second_pid);
    backend.close();
}

#[test]
fn a_timed_out_worker_is_replaced_on_the_next_call() {
    // The first run hangs 10 s, far past the 2 s read timeout, which also bounds
    // the replacement's handshake, so it leaves room for a slow interpreter start.
    fails_once_then_runs_on_a_new_worker("WORKER_HANG_ONCE_FILE", "hang", 2_000);
}

#[test]
fn a_crashed_worker_is_replaced_on_the_next_call() {
    fails_once_then_runs_on_a_new_worker("WORKER_CRASH_ONCE_FILE", "crash", 30_000);
}

#[cfg(target_os = "linux")]
#[test]
fn a_worker_that_died_between_calls_is_replaced_before_the_next_call() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let backend = SubprocessBackend::spawn(common::config(&python, 30_000, &[]))
        .expect("worker spawns and handshakes");
    let first_pid = backend.worker_pid();
    // Killed while idle, as the OOM killer would: no call saw it die.
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(first_pid as i32),
        nix::sys::signal::Signal::SIGKILL,
    )
    .expect("the worker is signalled");
    while !is_dead(first_pid) {
        std::thread::sleep(Duration::from_millis(10));
    }
    backend
        .run_circuits(&[common::native(2)], &params())
        .expect("the call runs on a replacement, not on the dead worker");
    assert_ne!(backend.worker_pid(), first_pid);
    backend.close();
}

#[test]
fn a_worker_that_cannot_be_replaced_fails_the_call_and_is_tried_again() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let once = Marker::new("crash-refuse");
    let refuse = Marker::new("refuse");
    let backend = SubprocessBackend::spawn(common::config(
        &python,
        30_000,
        &[
            ("WORKER_CRASH_ONCE_FILE", once.path()),
            ("WORKER_REFUSE_START_FILE", refuse.path()),
        ],
    ))
    .expect("worker spawns and handshakes");
    let first_pid = backend.worker_pid();
    backend
        .run_circuits(&[common::native(2)], &params())
        .expect_err("the first call crashes the worker");

    // While the replacement refuses to start, the call fails with that cause.
    refuse.create();
    let err = backend
        .run_circuits(&[common::native(2)], &params())
        .expect_err("a replacement that does not start fails the call");
    assert!(
        matches!(&err, BackendError::Unresponsive(m) if m.contains("starting a replacement worker")),
        "expected Unresponsive naming the replacement, got {err:?}"
    );

    // Once it can start, the next call gets it.
    refuse.remove();
    backend
        .run_circuits(&[common::native(2)], &params())
        .expect("the next call starts a replacement");
    assert_ne!(backend.worker_pid(), first_pid);
    backend.close();
}

/// Contract C-7: a call that fails as `Unresponsive` (its worker crashed, or no
/// worker could be started for it) takes no index, so the next call, on the
/// replacement, gets the index the failed call had.
#[test]
fn a_call_that_stopped_responding_takes_no_seed_index() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let once = Marker::new("seed-crash");
    let refuse = Marker::new("seed-refuse");
    let log = Marker::new("seed-log");
    let backend = SubprocessBackend::spawn(common::config(
        &python,
        30_000,
        &[
            ("WORKER_CRASH_ONCE_FILE", once.path()),
            ("WORKER_REFUSE_START_FILE", refuse.path()),
            ("WORKER_SEED_LOG", log.path()),
        ],
    ))
    .expect("worker spawns and handshakes");
    let seeded = RunParams {
        seed: Some(7),
        ..params()
    };
    backend
        .run_circuits(&[common::native(1)], &seeded)
        .expect_err("the worker crashes after logging the call's seed");
    refuse.create();
    backend
        .run_circuits(&[common::native(1)], &seeded)
        .expect_err("no worker is reached");
    refuse.remove();
    for _ in 0..2 {
        backend
            .run_circuits(&[common::native(1)], &seeded)
            .expect("the replacement runs the call");
    }
    backend.close();
    let seeds: Vec<String> = std::fs::read_to_string(&log.0)
        .expect("the workers wrote the seed log")
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        seeds,
        [
            "7".to_string(),
            "7".to_string(),
            stream_seed(7, 1).to_string()
        ]
    );
}

#[test]
fn a_cancel_while_a_replacement_starts_aborts_the_call() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let once = Marker::new("cancel-crash");
    let slow = Marker::new("cancel-slow");
    let backend = Arc::new(
        SubprocessBackend::spawn(common::config(
            &python,
            30_000,
            &[
                ("WORKER_CRASH_ONCE_FILE", once.path()),
                ("WORKER_SLOW_START_FILE", slow.path()),
            ],
        ))
        .expect("worker spawns and handshakes"),
    );
    backend
        .run_circuits(&[common::native(2)], &params())
        .expect_err("the first call crashes the worker");

    // The replacement takes 2 s to start; the cancel arrives meanwhile.
    slow.create();
    let runner = Arc::clone(&backend);
    let call = std::thread::spawn(move || runner.run_circuits(&[common::native(2)], &params()));
    std::thread::sleep(Duration::from_millis(500));
    // No live worker meanwhile, so the cancel signals no process.
    assert_eq!(
        backend.worker_pid(),
        0,
        "a pid is held while the replacement starts"
    );
    backend.cancel();
    let err = call
        .join()
        .expect("the call does not panic")
        .expect_err("a cancelled call returns no counts");
    assert!(
        matches!(err, BackendError::Aborted(_)),
        "expected Aborted, got {err:?}"
    );
    backend.close();
}

#[test]
fn a_cancel_with_no_live_worker_signals_nothing() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let once = Marker::new("idle-cancel-crash");
    let backend = SubprocessBackend::spawn(common::config(
        &python,
        30_000,
        &[("WORKER_CRASH_ONCE_FILE", once.path())],
    ))
    .expect("worker spawns and handshakes");
    let first_pid = backend.worker_pid();
    backend
        .run_circuits(&[common::native(2)], &params())
        .expect_err("the first call crashes the worker");
    assert_eq!(backend.worker_pid(), 0);
    // A late cancel of the crashed call. Signalling pid 0 would be `kill(0, SIGINT)`,
    // which interrupts this whole process group, the test included.
    backend.cancel();
    backend
        .run_circuits(&[common::native(2)], &params())
        .expect("the next call clears the cancel and runs on a replacement");
    assert_ne!(backend.worker_pid(), first_pid);
    backend.close();
}

/// Two calls that find the worker dead each start a replacement: one takes its
/// place, and the other, the spare, is torn down before its call goes on to run
/// on the one kept.
#[cfg(target_os = "linux")]
#[test]
fn two_calls_replacing_a_dead_worker_at_once_keep_one_replacement() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let once = Marker::new("race-crash");
    let gate = Marker::new("race-gate");
    let log = Marker::new("race-pids");
    let backend = Arc::new(
        SubprocessBackend::spawn(common::config(
            &python,
            30_000,
            &[
                ("WORKER_CRASH_ONCE_FILE", once.path()),
                ("WORKER_START_GATE_FILE", gate.path()),
                ("WORKER_PID_LOG", log.path()),
            ],
        ))
        .expect("worker spawns and handshakes"),
    );
    let first_pid = backend.worker_pid();
    backend
        .run_circuits(&[common::native(2)], &params())
        .expect_err("the first call crashes the worker");

    // The replacements wait at the gate until both have started, so neither call
    // can take the slot before the other has found the worker dead.
    gate.create();
    let calls: Vec<_> = (0..2)
        .map(|_| {
            let runner = Arc::clone(&backend);
            std::thread::spawn(move || runner.run_circuits(&[common::native(2)], &params()))
        })
        .collect();
    let started = wait_for_pids(&log, 3);
    gate.remove();
    for call in calls {
        call.join()
            .expect("the call does not panic")
            .expect("both calls run");
    }

    assert_eq!(started[0], first_pid);
    let kept = backend.worker_pid();
    assert!(
        started[1..].contains(&kept),
        "the worker in use, {kept}, is neither replacement: {started:?}"
    );
    let spare = if started[1] == kept {
        started[2]
    } else {
        started[1]
    };
    assert!(is_dead(spare), "the spare worker {spare} outlived its call");
    // One replacement only: a further call runs on it and starts no other worker.
    backend
        .run_circuits(&[common::native(1)], &params())
        .expect("the replacement keeps running calls");
    assert_eq!(backend.worker_pid(), kept);
    assert_eq!(wait_for_pids(&log, 3).len(), 3, "a further worker started");
    backend.close();
}

#[test]
fn a_closed_backend_does_not_start_a_worker() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let backend = SubprocessBackend::spawn(common::config(&python, 30_000, &[]))
        .expect("worker spawns and handshakes");
    let pid = backend.worker_pid();
    backend.close();
    for _ in 0..2 {
        let err = backend
            .run_circuits(&[common::native(2)], &params())
            .expect_err("a closed backend runs nothing");
        // Not `Unresponsive`: a closed backend is not a fault worth retrying.
        assert!(
            matches!(&err, BackendError::External(_))
                && err.to_string().contains("the backend is closed"),
            "{err:?}"
        );
    }
    assert_eq!(
        backend.worker_pid(),
        pid,
        "a closed backend started a worker"
    );
}
