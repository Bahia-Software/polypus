//! The orphan guard's actual purpose: when the host *process* dies hard, the worker
//! dies with it. The host is this very test binary re-executed in a helper role; the
//! test SIGKILLs it and checks whether the worker it had spawned survives. This guards
//! against the spawner-thread design silently breaking `PR_SET_PDEATHSIG` for real
//! process death.
//!
//! The worker here is deliberately *not* the reference one: that one exits by itself on
//! stdin EOF (which a dead host also causes), so it would die with or without the kernel
//! guard and prove nothing. This worker handshakes and then ignores EOF, so only
//! `PR_SET_PDEATHSIG` can end it. The disarmed run is the control that shows it.

#![cfg(target_os = "linux")]

mod common;

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use polypus_subprocess_backend::protocol::PROTOCOL_VERSION;
use polypus_subprocess_backend::SubprocessBackend;

const HOST_ROLE_ENV: &str = "POLYPUS_PROCESS_DEATH_HOST_ARM";
/// Hands the host the tag its worker carries (see [`worker_tag`]).
const WORKER_TAG_ENV: &str = "POLYPUS_PROCESS_DEATH_WORKER_TAG";

/// The tag the worker of test `test_name` carries as its last argument. It is unique
/// per test and per run (it holds this process's pid), so the failure path can find
/// that worker in `/proc` without knowing its pid, whoever its parent is by then, and
/// never touches the worker of the other test or of another run on the machine.
fn worker_tag(test_name: &str) -> String {
    format!("polypus-process-death-{}-{test_name}", std::process::id())
}

/// Handshake, write an unrelated line to stderr, log `[worker <pid>] started` to
/// stderr, then sleep ignoring stdin EOF. The unrelated line stands in for a Python
/// warning or a log line ahead of the started line: the parent's reader must skip it
/// and keep waiting for the pid (#586).
fn stubborn_worker_script() -> String {
    format!(
        r#"
import json, os, struct, sys, time
header = sys.stdin.buffer.read(4)
sys.stdin.buffer.read(struct.unpack('<I', header)[0])
out = json.dumps({{"op": "ready", "protocol": {PROTOCOL_VERSION}}}).encode()
sys.stdout.buffer.write(struct.pack('<I', len(out)) + out)
sys.stdout.buffer.flush()
print("stderr noise before the started line (#586)", file=sys.stderr, flush=True)
print(f"[worker {{os.getpid()}}] started", file=sys.stderr, flush=True)
time.sleep(600)
"#
    )
}

/// Helper role: build a backend over the stubborn worker, then stay alive until the
/// parent test kills us. The worker gets the parent's tag as an extra argument, which
/// the script ignores.
fn run_as_host(arm_pdeathsig: bool) {
    let python = common::resolve_python().expect("the parent test resolved a Python already");
    let tag = std::env::var(WORKER_TAG_ENV).expect("the parent test passed the worker tag");
    let mut config = common::config(&python, 30_000, &[]);
    config.command = vec![python, "-c".to_string(), stubborn_worker_script(), tag];
    config.arm_pdeathsig = arm_pdeathsig;
    let _backend = SubprocessBackend::spawn(config).expect("worker spawns and handshakes");
    thread::sleep(Duration::from_secs(120));
}

/// `true` once `/proc/<pid>` is gone or the process is a zombie (dead, not yet reaped).
fn is_dead(pid: u32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(_) => true,
        // `pid (comm) S ...`: the state is the first field after the last ')'.
        Ok(stat) => stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().next())
            .is_some_and(|state| state == "Z" || state == "X"),
    }
}

/// `true` if one of the NUL-ended arguments in `cmdline` (the bytes of
/// `/proc/<pid>/cmdline`) is exactly `arg`; an argument that only contains it
/// does not count.
fn has_arg(cmdline: &[u8], arg: &str) -> bool {
    cmdline.split(|&b| b == 0).any(|a| a == arg.as_bytes())
}

/// SIGKILL every process with an argument exactly equal to `tag` (a process whose
/// argument only contains `tag` is spared). Best-effort, for the failure path: entries
/// of `/proc` that vanish or cannot be read are skipped, a zombie (empty `cmdline`)
/// never matches, and a match that is already gone (`ESRCH`) is ignored. Any other
/// failure is reported on stderr, never as a panic.
fn kill_tagged_processes(tag: &str) {
    let entries = match std::fs::read_dir("/proc") {
        Ok(entries) => entries,
        Err(e) => {
            eprintln!("could not list /proc to find the stray worker tagged {tag}: {e}");
            return;
        }
    };
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<i32>().ok())
        else {
            continue;
        };
        let Ok(cmdline) = std::fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        if !has_arg(&cmdline, tag) {
            continue;
        }
        match nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(pid),
            nix::sys::signal::Signal::SIGKILL,
        ) {
            Ok(()) | Err(nix::errno::Errno::ESRCH) => {}
            Err(e) => eprintln!("could not SIGKILL the stray worker {pid} tagged {tag}: {e}"),
        }
    }
}

/// Run the scenario from the parent test: spawn the host (re-executing this binary as
/// test `test_name`), SIGKILL it once its worker is up, and report whether the worker
/// died within the grace period. A surviving worker is killed before returning; if the
/// host never reports the worker's pid, the worker is killed by its tag before the
/// panic. It also checks that the worker carries its tag, which the failure path
/// relies on. `None` means the test was skipped (no Python).
fn worker_dies_with_killed_host(
    test_name: &str,
    arm_pdeathsig: bool,
    grace: Duration,
) -> Option<bool> {
    common::resolve_python()?;

    let tag = worker_tag(test_name);
    let mut host = Command::new(std::env::current_exe().expect("path of the test binary"))
        .args(["--exact", test_name, "--nocapture", "--test-threads=1"])
        .env(HOST_ROLE_ENV, if arm_pdeathsig { "1" } else { "0" })
        .env(WORKER_TAG_ENV, &tag)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("re-execute the test binary as the host");

    // Learn the worker's pid from its startup line on the host's stderr. The reader
    // keeps draining afterwards so the host can never block on a full pipe. Any other
    // line (a warning, the host's own panic) is forwarded to this test's stderr, so a
    // failure here shows what the host printed; under libtest's default capture it
    // only appears if the test fails. Without the started line the sender is dropped
    // only when the loop ends (on EOF, or on the first line that is not valid UTF-8),
    // after every line read so far has been forwarded, so a `Disconnected` failure
    // comes with what the host printed up to that point.
    let stderr = host.stderr.take().expect("stderr piped");
    let (tx, rx) = mpsc::channel::<u32>();
    thread::spawn(move || {
        let mut tx = Some(tx);
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let pid = line
                .strip_prefix("[worker ")
                .and_then(|rest| rest.split_once("] started"))
                .and_then(|(pid, _)| pid.parse::<u32>().ok());
            match pid {
                // Only the started line may consume the sender (#586).
                Some(pid) => {
                    if let Some(tx) = tx.take() {
                        // Fails only once the receiver is gone: the test already gave up
                        // waiting and is failing on its own, so the pid has no reader.
                        let _ = tx.send(pid);
                    }
                }
                None => eprintln!("[host stderr] {line}"),
            }
        }
    });
    let worker_pid = match rx.recv_timeout(Duration::from_secs(30)) {
        Ok(pid) => pid,
        Err(e) => {
            // Best-effort cleanup before the panic below, which is the error that
            // matters; the host may already be dead (the `Disconnected` case).
            let _ = host.kill();
            let _ = host.wait();
            // Without its pid the worker is found by its tag. Once the host is reaped
            // it can spawn no new worker (short of one it had forked but not yet
            // exec'd, a window of microseconds); the one there may have a new parent
            // by now (always so in the disarmed control), which the tag does not mind.
            kill_tagged_processes(&tag);
            panic!("the host never reported its worker's pid: {e}");
        }
    };
    assert!(
        !is_dead(worker_pid),
        "the worker should be alive before the kill"
    );
    // The failure path finds a worker whose pid it never learned by this tag
    // alone, so check that the worker carries it. Asserted only at the end, once
    // the host and the worker are gone, so a failure here leaves nothing behind.
    let carries_tag = std::fs::read(format!("/proc/{worker_pid}/cmdline"))
        .is_ok_and(|cmdline| has_arg(&cmdline, &tag));

    // Hard-kill the host: no `Drop`, no `close()` — only the kernel guard can act.
    host.kill().expect("SIGKILL the host");
    host.wait().expect("reap the host");

    let deadline = Instant::now() + grace;
    while !is_dead(worker_pid) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(25));
    }
    let dead = is_dead(worker_pid);
    if !dead {
        // Do not leave a stray worker behind.
        if let Err(e) = nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(worker_pid as i32),
            nix::sys::signal::Signal::SIGKILL,
        ) {
            eprintln!("could not SIGKILL the stray worker {worker_pid}: {e}");
        }
    }
    assert!(
        carries_tag,
        "the worker does not carry its tag {tag} as an argument, so the failure path \
         could not find it without its pid"
    );
    Some(dead)
}

fn host_arm_from_env() -> Option<bool> {
    std::env::var(HOST_ROLE_ENV).ok().map(|v| v == "1")
}

#[test]
fn worker_dies_when_the_host_process_is_killed() {
    if let Some(arm) = host_arm_from_env() {
        run_as_host(arm);
        return;
    }
    match worker_dies_with_killed_host(
        "worker_dies_when_the_host_process_is_killed",
        true,
        Duration::from_secs(10),
    ) {
        None => eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)"),
        Some(dead) => assert!(
            dead,
            "the worker outlived its SIGKILLed host: the orphan guard did not fire"
        ),
    }
}

/// Control for the test above: with the guard disarmed the same scenario leaves the
/// worker alive, so the armed test passing is down to `PR_SET_PDEATHSIG`, not to the
/// worker exiting on its own.
#[test]
fn control_worker_survives_a_killed_host_when_the_guard_is_disarmed() {
    if let Some(arm) = host_arm_from_env() {
        run_as_host(arm);
        return;
    }
    match worker_dies_with_killed_host(
        "control_worker_survives_a_killed_host_when_the_guard_is_disarmed",
        false,
        Duration::from_secs(1),
    ) {
        None => eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)"),
        Some(dead) => assert!(
            !dead,
            "the stubborn worker died without the guard: this test no longer proves anything"
        ),
    }
}

/// Starts one sleeper per tag given as an argument, each with its tag as last argument
/// and no pipe of ours, prints their pids and exits, so the sleepers end up with
/// another parent, as the control's worker does once its host is reaped.
const ORPHAN_SPAWNER: &str = r#"
import subprocess, sys
for tag in sys.argv[1:]:
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)", tag],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(sleeper.pid, flush=True)
"#;

/// SIGKILLs, by pid, the processes a test started once it ends, whether it passes or
/// panics, so a failing test never relies on the cleanup it tests to leave nothing
/// behind.
struct KillOnDrop(Vec<u32>);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        for &pid in &self.0 {
            if is_dead(pid) {
                continue;
            }
            if let Err(e) = nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(pid as i32),
                nix::sys::signal::Signal::SIGKILL,
            ) {
                eprintln!("could not SIGKILL the test's sleeper {pid}: {e}");
            }
        }
    }
}

/// The failure path's cleanup finds the worker by its tag alone, so it also works once
/// the worker has another parent, as the control's worker always does once its host
/// is reaped (whether the wait for its pid timed out or the host's stderr closed
/// first), and it spares a process whose tag only contains the one it is given.
#[test]
fn stray_cleanup_kills_a_reparented_tagged_process() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let tag = worker_tag("stray_cleanup_kills_a_reparented_tagged_process");
    let decoy_tag = format!("{tag}-decoy");

    // `output` returns once the spawner exits: the sleepers hold none of its pipes.
    let spawner = Command::new(&python)
        .args(["-c", ORPHAN_SPAWNER, &tag, &decoy_tag])
        .stdin(Stdio::null())
        .stderr(Stdio::inherit())
        .output()
        .expect("run the orphan spawner");
    let pids: Vec<u32> = String::from_utf8_lossy(&spawner.stdout)
        .lines()
        .filter_map(|line| line.trim().parse().ok())
        .collect();
    let _sleepers = KillOnDrop(pids.clone());
    assert!(
        spawner.status.success() && pids.len() == 2,
        "the spawner should exit cleanly after printing two pids: {:?}, {pids:?}",
        spawner.status
    );
    let (tagged, decoy) = (pids[0], pids[1]);
    assert!(
        !is_dead(tagged) && !is_dead(decoy),
        "both sleepers should be alive before the cleanup"
    );

    kill_tagged_processes(&tag);

    let deadline = Instant::now() + Duration::from_secs(10);
    while !is_dead(tagged) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(25));
    }
    assert!(
        is_dead(tagged),
        "the cleanup left the reparented sleeper tagged {tag} alive"
    );
    // A wrongly sent SIGKILL may take a moment to show: give the decoy the control
    // test's grace before calling it spared.
    let deadline = Instant::now() + Duration::from_secs(1);
    while !is_dead(decoy) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(25));
    }
    assert!(
        !is_dead(decoy),
        "the cleanup killed the sleeper tagged {decoy_tag}, which only contains {tag}"
    );
}
