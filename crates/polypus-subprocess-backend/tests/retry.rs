//! A planner calls a retry-safe bridge again when its worker stops responding,
//! and the retry sends the seeds the failed call sent, so a seeded run gives the
//! same requests with and without the fault (C-7, #436).

mod common;

use std::path::PathBuf;

use polypus_backend::{
    stream_seed, BackendError, BoundCircuit, CancelToken, CircuitTask, InfrastructureError,
    OptLevel, Planner, QuantumBackend, RunParams, SequentialPlanner, ShotDistributingPlanner,
};
use polypus_subprocess_backend::SubprocessBackend;

/// A temp path unique to this process and `tag`, absent at first and removed when
/// dropped, even when the test fails.
struct TempPath(PathBuf);

impl TempPath {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("polypus-retry-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        TempPath(path)
    }

    fn path(&self) -> &str {
        self.0.to_str().expect("a UTF-8 temp path")
    }

    /// The lines the workers wrote to this seed log.
    fn seeds(&self) -> Vec<String> {
        std::fs::read_to_string(&self.0)
            .expect("the workers wrote the seed log")
            .lines()
            .map(str::to_string)
            .collect()
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn seeded(shots: u32) -> RunParams {
    RunParams {
        id: "bridge-retry".to_string(),
        shots,
        seed: Some(7),
        opt_level: OptLevel::default(),
    }
}

/// A retry-safe bridge to the reference worker, logging each request's seed to
/// `log`, with the worker env `env` and a read timeout of `timeout_ms`.
fn bridge(
    python: &str,
    log: &TempPath,
    env: &[(&str, &str)],
    timeout_ms: u64,
) -> SubprocessBackend {
    let mut env = env.to_vec();
    env.push(("WORKER_SEED_LOG", log.path()));
    SubprocessBackend::spawn(common::config(python, timeout_ms, &env))
        .expect("worker spawns and handshakes")
        .with_retry_safe(true)
}

/// Run three one-circuit batches through the sequential planner, as three
/// generations of a training run do, returning their counts.
fn three_batches(
    backend: &SubprocessBackend,
) -> Result<Vec<Vec<polypus_backend::Counts>>, InfrastructureError> {
    let circuit = common::native(1);
    let tasks = [CircuitTask {
        circuit: &circuit,
        shots: 64,
    }];
    (0..3)
        .map(|_| SequentialPlanner.execute(backend, &tasks, &seeded(64), &CancelToken::default()))
        .collect()
}

/// The seeds of three fault-free batches: call `k` gets `stream_seed(7, k)`, call 0
/// the base seed itself.
fn fault_free() -> Vec<String> {
    vec![
        "7".to_string(),
        stream_seed(7, 1).to_string(),
        stream_seed(7, 2).to_string(),
    ]
}

/// A worker that fails the first request it gets (crash or hang, per `env_key`)
/// makes the planner call again, on a replacement worker, with the same seed; the
/// later calls keep their numbering, and the counts are those of a fault-free run.
fn a_fault_is_retried_with_the_same_seed(env_key: &str, tag: &str, timeout_ms: u64) {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let clean_log = TempPath::new(&format!("{tag}-clean-log"));
    let clean = bridge(&python, &clean_log, &[], timeout_ms);
    let expected = three_batches(&clean).expect("a fault-free run succeeds");
    clean.close();
    assert_eq!(clean_log.seeds(), fault_free());

    let once = TempPath::new(&format!("{tag}-once"));
    let log = TempPath::new(&format!("{tag}-log"));
    let faulty = bridge(&python, &log, &[(env_key, once.path())], timeout_ms);
    let first_pid = faulty.worker_pid();
    let counts = three_batches(&faulty).expect("the planner retries the failed call");
    assert_ne!(
        faulty.worker_pid(),
        first_pid,
        "the retry ran on a new worker"
    );
    faulty.close();
    assert_eq!(counts, expected);
    // The failed call and its retry both logged the base seed.
    let mut retried = vec!["7".to_string()];
    retried.extend(fault_free());
    assert_eq!(log.seeds(), retried);
}

#[test]
fn a_crash_is_retried_with_the_same_seed() {
    a_fault_is_retried_with_the_same_seed("WORKER_CRASH_ONCE_FILE", "crash", 30_000);
}

#[test]
fn a_timeout_is_retried_with_the_same_seed() {
    a_fault_is_retried_with_the_same_seed("WORKER_HANG_ONCE_FILE", "hang", 2_000);
}

/// A shot-distributed call the bridge sends as two requests (one per group of
/// equal shot counts) and that fails on its second request is retried whole, and
/// the retry sends both requests with the seeds of the failed attempt.
#[test]
fn a_shot_distributed_call_is_retried_with_the_same_seeds() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let once = TempPath::new("shots-once");
    let log = TempPath::new("shots-log");
    let backend = bridge(
        &python,
        &log,
        &[
            ("WORKER_CRASH_ONCE_FILE", once.path()),
            ("WORKER_CRASH_ONCE_AFTER_RUNS", "1"),
        ],
        30_000,
    );
    let circuit = common::native(1);
    let tasks = [CircuitTask {
        circuit: &circuit,
        shots: 9,
    }];
    // 9 shots over 2 replicas: 5 and 4, two requests.
    let replicas = ShotDistributingPlanner::new(2)
        .execute_replicas(&backend, &tasks, &seeded(9), &CancelToken::default())
        .expect("the planner retries the failed call");
    backend.close();
    let shots: Vec<u64> = replicas.iter().map(|c| c.values().sum()).collect();
    assert_eq!(shots, [5, 4]);
    let one_attempt = ["7".to_string(), stream_seed(7, 1).to_string()];
    assert_eq!(log.seeds(), [one_attempt.clone(), one_attempt].concat());
}

/// A bridge that is not declared retry-safe is called once: the fault fails the
/// batch.
#[test]
fn a_bridge_that_is_not_retry_safe_is_not_retried() {
    let Some(python) = common::resolve_python() else {
        eprintln!("skipping: no Python interpreter found (set POLYPUS_BRIDGE_PYTHON)");
        return;
    };
    let once = TempPath::new("unsafe-once");
    let log = TempPath::new("unsafe-log");
    let backend = SubprocessBackend::spawn(common::config(
        &python,
        30_000,
        &[
            ("WORKER_CRASH_ONCE_FILE", once.path()),
            ("WORKER_SEED_LOG", log.path()),
        ],
    ))
    .expect("worker spawns and handshakes");
    assert!(!backend.retry_safe());
    let circuit: BoundCircuit = common::native(1);
    let tasks = [CircuitTask {
        circuit: &circuit,
        shots: 64,
    }];
    let err = SequentialPlanner
        .execute(&backend, &tasks, &seeded(64), &CancelToken::default())
        .unwrap_err();
    backend.close();
    assert!(
        matches!(
            err,
            InfrastructureError::Backend(BackendError::Unresponsive(_))
        ),
        "got {err:?}"
    );
    assert_eq!(log.seeds(), ["7"]);
}
