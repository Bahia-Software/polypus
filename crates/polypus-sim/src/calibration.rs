//! Machine-aware calibration of the gate-parallelism threshold.
//!
//! [`DEFAULT_PARALLEL_THRESHOLD`](crate::DEFAULT_PARALLEL_THRESHOLD) is a single
//! hardware-oblivious constant, but the qubit count at which spreading one gate
//! across a rayon pool actually beats running it sequentially depends on the
//! *machine* — core count, memory bandwidth, cache — not just on `n`. Pinning it
//! at a constant makes the native simulator go parallel too late on a big node
//! (measurably slower than Qiskit Aer around n = 12–18) or too eagerly on a
//! small one. This module measures that crossover, caches it on disk keyed by
//! rayon thread count, the number of CPUs the process may run on, a CPU
//! fingerprint *and* a fingerprint of the simulator's own code — one entry per
//! (hardware, CPU allotment, build), since a single SLURM node hands its jobs
//! different CPU allotments, a cluster with a shared `$HOME` hands the same cache
//! file to different nodes, and a threshold measured with other kernels says
//! nothing about these — and reuses it across processes, the same "wisdom"
//! mechanism FFTW uses.
//!
//! ## Concurrent writers
//!
//! Many processes may calibrate against one cache file at once (dozens of SLURM
//! ranks starting their first native run on a shared `$HOME`). Every write is atomic — a
//! temp file in the cache directory renamed over the old one — so a reader sees
//! either the previous or the new complete file, never a torn one, and needs no
//! lock. The read-merge-write that folds one entry into the map additionally
//! runs under an exclusive advisory lock on a sibling `.lock` file, so two
//! writers cannot both read the old map and drop each other's entry. See
//! [`persist_entry`]. On network filesystems that lock is only as good as the
//! mount's lock support (see [`acquire_cache_lock`]); where it is missing, the
//! atomic rename still holds and the worst case is one lost entry, never a
//! corrupt file.
//!
//! Everything here is gated behind the `parallel` feature: without the rayon
//! kernels there is no parallel path to calibrate, so the whole notion is moot
//! (and the `serde`/`serde_json` dependencies it needs stay out of the default
//! build).
//!
//! ## Who calibrates, and when
//!
//! Measurement is an **explicit** act — [`calibrate_and_cache`], driven by
//! `install.sh` or `polypus.calibrate_parallel_threshold()`. The per-process
//! runtime path ([`resolve_threshold`]) never measures: it reads the cache once
//! and, when it holds no entry for this thread count, degrades to the static
//! default rather than stalling a user's first circuit for a second timing kernels.
//! That keeps the fallback exactly as fast as today's behaviour and makes a
//! calibration the caller's deliberate choice (e.g. the first line of a SLURM
//! script, before any circuit runs).
//!
//! ## How the crossover is measured
//!
//! Each *session* sweeps [`CALIBRATION_SIZES`], timing a small fixed sequence
//! that exercises **every** kernel family once — dense and diagonal 1-qubit,
//! diagonal and dense 2-qubit, controlled 1-qubit (see [`apply_probe_sequence`])
//! — rather than one gate repeated. A real circuit dispatches to all five
//! kernels (a QFT, for instance, is dominated by the diagonal 2-qubit `cp`, not
//! by the 1-qubit `H` the probe used to time), so measuring a single gate gave a
//! crossover for the wrong kernel.
//!
//! Robustness comes in two layers, both a median. *Within* a session, every
//! `(size, path)` timing is the median of [`CALIBRATION_SAMPLES`] samples.
//! *Across* sessions, [`calibrate_parallel_threshold`] runs
//! [`CALIBRATION_SESSIONS`] independent sessions and takes the median of the
//! thresholds they chose — the same statistical principle one level up, so a
//! single noisy session cannot swing the result. That extra layer is what let
//! the per-session margin ([`MIN_SPEEDUP`]) shrink from a wide 25% — needed when
//! one session was the whole decision — to a tighter 15%, without a slightly
//! unlucky run latching parallelism on. A session stops at the first size where
//! parallel wins: [`select_threshold`] picks the smallest winning size, so the
//! larger ones cannot change its decision.
//!
//! ## Window sizes
//!
//! The native backend runs a *window* of `k` circuits at once in one `par_iter`,
//! and the gate kernels of each one then share the rayon pool with the other
//! `k − 1` (issue #593). The crossover moves with `k`, so [`calibrate_and_cache`]
//! measures one threshold per window size: `k = 1` and every power of two below
//! the thread count ([`calibrated_window_sizes`]), each with `k` buffers in one
//! `par_iter`. A window of `k ≥` threads runs its gates sequentially and is not
//! measured. The thresholds are stored as a `k → threshold` map under the cache
//! key, made non-decreasing in `k` ([`monotone_thresholds`]), and the session of
//! a `k` starts at the threshold of the previous one, which that rule would
//! raise it to anyway. [`window_parallel_threshold`] reads the map for a window;
//! [`calibrate_parallel_threshold`], [`CalibrationOutcome`] and the per-process
//! default threshold give the threshold of `k = 1`.
//!
//! Time budget: every window size together stays below the ~10s that passes
//! unnoticed inside `install.sh` on the 16-thread node it was measured on
//! (issue #593); a wider pool measures more window sizes.
//!
//! ## Visibility
//!
//! Diagnostics go through the `log` facade (this crate never depends on
//! `polypus-logger`) and stay silent until the application installs a sink —
//! from Python, `polypus.init_logger()` or `polypus.log_to_python()` once per
//! process.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{gates, kernels, C64, DEFAULT_PARALLEL_THRESHOLD};

// The fingerprint function `build.rs` computes `CODE_FINGERPRINT` with. The
// crate itself only reads the result, so the module is compiled for the tests
// that recompute it.
#[cfg(test)]
mod code_fingerprint;

/// Qubit counts probed during calibration, ascending. The smallest is the floor
/// below which the parallel path is never worth it on any machine we have seen;
/// probing stops at 18 because by then a single gate's `2^n` work dwarfs the
/// pool overhead on every machine, so one that has not crossed over by 18 will
/// not at a size anyone simulates densely (the ceiling is [`MAX_QUBITS`](crate::MAX_QUBITS)).
const CALIBRATION_SIZES: [usize; 5] = [10, 12, 14, 16, 18];

/// Samples taken per (size, path) measurement, keeping the **median**. Odd, so
/// the median is a real sample; `>= 9` because on a shared machine 5 samples
/// picked the wrong crossover — the parallel path lost a scheduling race it wins
/// on the median.
const CALIBRATION_SAMPLES: usize = 9;

/// Lower bound on the wall-clock duration of one timing sample. Each sample
/// applies the kernel as many times as needed to fill this window, so clock
/// granularity and one-off scheduler jitter are amortised instead of dominating.
const SAMPLE_WINDOW: Duration = Duration::from_millis(3);

/// Parallel is chosen (within one session) only when it is at least this many
/// times faster than sequential — a margin, not a photo finish: the crossover
/// must pay for the pool overhead *and* leave headroom, or a slightly noisy tie
/// would latch parallelism on and cost time on every later gate. `1.15` ⇒ 15%
/// faster. This is tighter than the earlier 25% because a single session is no
/// longer the whole decision — [`CALIBRATION_SESSIONS`] sessions are combined by
/// median (see [`calibrate_parallel_threshold`]), so one unlucky near-tie can no
/// longer swing the result and the margin need not absorb that risk alone.
const MIN_SPEEDUP: f64 = 1.15;

/// Independent calibration sessions whose chosen thresholds are combined by
/// **median** (see [`median_threshold`]). Odd for the same reason
/// [`CALIBRATION_SAMPLES`] is: the median is then one real session's decision,
/// not an interpolation. `3` is enough for one noisy session to be outvoted
/// while keeping the total time budget well under `install.sh`'s ~10s window.
const CALIBRATION_SESSIONS: usize = 3;

/// Sessions per window size `k ≥ 2` (see "Window sizes" in the module docs),
/// combined by median like [`CALIBRATION_SESSIONS`]. Its own constant so the
/// time budget can be met by measuring fewer sessions for the windows without
/// touching the lone run's.
const WINDOW_CALIBRATION_SESSIONS: usize = 3;

/// Schema version of the on-disk cache. A file written by a different layout is
/// ignored (treated as absent) rather than mis-parsed. Bumped to `2` when the
/// payload changed from a single flat `(threshold, num_threads)` to a
/// thread-count → threshold map: a `schema = 1` file is therefore treated as
/// absent, costing at worst one ~1s recalibration of the current size — no
/// migration path is warranted for a cache that is cheap to rebuild.
///
/// Bumped to `3` when the map key changed from a bare thread count (`"8"`) to a
/// hardware-qualified key (`"8|<cpu fingerprint>"`, see [`cache_key`]). The JSON
/// shape is unchanged, but a `schema = 2` entry does not say which hardware it
/// measured — on a shared `$HOME` it may be another node's — so it cannot be
/// trusted under the new meaning and is dropped rather than carried along as a
/// key nothing will ever match again. Same cost as the 1→2 bump: at worst one
/// recalibration per (hardware, thread count).
///
/// Bumped to `4` when the key gained the number of CPUs the process may run on
/// and a fingerprint of the simulator's sources (`"8|cpus=8|<cpu
/// fingerprint>|code=<hex>"`, see [`cache_key`]; issue #593). A `schema = 3`
/// entry was reused for as long as its key matched, whatever kernels measured
/// it — one machine kept reusing a 12 from an earlier calibration while the
/// current probe picks 16 — so it cannot be trusted either and is dropped.
/// Same cost again: at worst one recalibration per key. Entries of older
/// builds that write `schema = 4` are not pruned: like another node's, they
/// stay in the map without matching any key of this build.
///
/// In the same bump, before any release wrote it, each entry's value changed
/// from one threshold to a window size → threshold map (`{"1": 16, "2": 16,
/// "4": 18}`, see "Window sizes" in the module docs). A file whose values are
/// single thresholds — written only by builds of that unreleased branch — does
/// not parse, so it is treated as absent like any other unknown layout.
const CACHE_SCHEMA: u32 = 4;

/// How long a writer waits for the cache lock **without seeing any progress**
/// before giving up on it (see [`acquire_cache_lock`]). Progress means the
/// cache file changed: every holder rewrites it before releasing, so while
/// writers keep getting through the queue the wait restarts on each write, and
/// a waiter is never pushed onto the unlocked path just because the queue ahead
/// of it is long or its `sync_all`s slow (shared storage). Only a lock whose
/// holder makes no write for this long counts as stale (e.g. an NFS lock server
/// that lost track of a dead client), and a calibration must not hang an
/// a user's first native run on that. There is no cap on the total wait.
///
/// Known limit: a single critical section that takes longer than this without
/// touching the file — a `sync_all` blocked for over 5 s on a loaded Lustre/NFS
/// mount — cannot be told apart from a stale lock, so the waiter writes without
/// it. The worst case is the same as for any unlocked write: one entry lost and
/// recalibrated later, never corruption.
const LOCK_TIMEOUT: Duration = Duration::from_secs(5);

/// Pause between non-blocking lock attempts while waiting for [`LOCK_TIMEOUT`].
const LOCK_POLL: Duration = Duration::from_millis(10);

/// Threshold meaning "never take the gate-parallel path", as calibration
/// reports it and the cache stores it. Chosen when parallel never wins by
/// [`MIN_SPEEDUP`] anywhere in the probed range — a safe outcome (equivalent to
/// disabling gate-level parallelism) we have never seen hurt any thread count.
///
/// An explicit value, not derived from [`MAX_QUBITS`](crate::MAX_QUBITS): it was `MAX_QUBITS + 1`
/// while the ceiling was 30, so existing caches hold `31`, and raising the
/// ceiling (issue #428) must neither misread them nor make older builds
/// misread new ones. A runnable circuit can now be wider than this, so
/// [`resolve_threshold`] turns it into [`usize::MAX`] before it reaches a
/// simulator.
const PARALLELISM_DISABLED: usize = 31;

// The sentinel must lie above every size calibration can pick, so it never
// collides with a real crossover; enforced at compile time.
const _: () = assert!(PARALLELISM_DISABLED > CALIBRATION_SIZES[CALIBRATION_SIZES.len() - 1]);

/// The threshold a simulator uses for a calibrated (or cached) one:
/// [`PARALLELISM_DISABLED`] becomes [`usize::MAX`], which no circuit reaches
/// whatever [`MAX_QUBITS`](crate::MAX_QUBITS) is; any other value is a real crossover and stays.
fn effective_threshold(threshold: usize) -> usize {
    if threshold == PARALLELISM_DISABLED {
        usize::MAX
    } else {
        threshold
    }
}

/// Smallest threshold accepted from the cache: the two-qubit kernels enumerate
/// `2^(n-2)` sub-states, so no register below 2 qubits should be routed to the
/// parallel path. Calibration itself never picks below `CALIBRATION_SIZES[0]`.
const MIN_CACHED_THRESHOLD: usize = 2;

/// Whether a cached threshold is one calibration could have produced:
/// `MIN_CACHED_THRESHOLD..=PARALLELISM_DISABLED`. The cache file may be shared
/// (a cluster `$HOME`) or corrupt, so anything else is not trusted.
fn is_valid_threshold(threshold: usize) -> bool {
    (MIN_CACHED_THRESHOLD..=PARALLELISM_DISABLED).contains(&threshold)
}

/// The measured crossover plus the context needed to report it.
#[derive(Debug, Clone)]
pub struct CalibrationResult {
    /// Qubit count at or above which the gate-parallel path should be used,
    /// or `31` for *never* (parallelism paid at no probed size). `31` was one
    /// past the old 30-qubit ceiling and stays the stored value so caches keep
    /// their meaning (issue #428); circuits of 31 to 40 qubits now exist, so a
    /// caller that sets a simulator's `parallel_threshold` should use
    /// [`parallel_threshold`](Self::parallel_threshold), which reads `31` as
    /// [`usize::MAX`] as the process-wide resolution does.
    pub threshold: usize,
    /// `rayon::current_num_threads()` observed during calibration — one part of
    /// the cache key, alongside the allowed CPU count, the CPU fingerprint and
    /// the simulator's code fingerprint (see `cache_key`).
    pub num_threads: usize,
    /// Wall-clock time the measurement itself took.
    pub duration: Duration,
}

/// Outcome of [`calibrate_and_cache`]: the decided threshold plus what happened
/// to the on-disk cache, so a caller (the Python binding, `install.sh`) can
/// report whether it recomputed or reused, and whether persistence succeeded.
#[derive(Debug, Clone)]
pub struct CalibrationOutcome {
    /// Qubit count at or above which the gate-parallel path should be used,
    /// or `31` for *never*: see [`CalibrationResult::threshold`]. To set a
    /// simulator's `parallel_threshold`, use
    /// [`parallel_threshold`](Self::parallel_threshold).
    pub threshold: usize,
    /// Rayon threads detected — one part of the cache key, alongside the
    /// allowed CPU count, the CPU fingerprint and the simulator's code
    /// fingerprint (see `cache_key`).
    pub num_threads: usize,
    /// Measurement time; [`Duration::ZERO`] when `reused_cache` is true.
    pub duration: Duration,
    /// True when a cache already valid for the current hardware was reused
    /// without re-measuring (only possible with `force = false`).
    pub reused_cache: bool,
    /// Absolute path of the cache file, when one could be resolved.
    pub cache_path: Option<String>,
    /// True when this call persisted a freshly measured result to disk.
    pub cache_written: bool,
}

impl CalibrationResult {
    /// The threshold to give a simulator's `parallel_threshold`:
    /// [`threshold`](Self::threshold), with its *never* value (`31`) as
    /// [`usize::MAX`], which no circuit reaches whatever
    /// [`MAX_QUBITS`](crate::MAX_QUBITS) is (issue #428).
    pub fn parallel_threshold(&self) -> usize {
        effective_threshold(self.threshold)
    }
}

impl CalibrationOutcome {
    /// The threshold to give a simulator's `parallel_threshold`; see
    /// [`CalibrationResult::parallel_threshold`].
    pub fn parallel_threshold(&self) -> usize {
        effective_threshold(self.threshold)
    }
}

/// The thresholds calibrated for one cache key: window size `k` → the
/// gate-parallel threshold of a window of `k` runs (see "Window sizes" in the
/// module docs). Every map read from the cache or calibrated holds `k = 1`.
type WindowThresholds = BTreeMap<usize, usize>;

/// On-disk cache payload. Small and forward-guarded by `schema`.
///
/// [`entries`](Self::entries) maps a key ([`cache_key`]: the rayon thread count,
/// the allowed CPU count, a CPU fingerprint and the simulator's code
/// fingerprint) to the thresholds calibrated for it, one per window size, e.g.
/// `{"16|cpus=16|13th Gen Intel(R) Core(TM) i9-13900|36864 KB|1|code=1422dcf9c2e81a7f": {"1": 16, "2": 16, "4": 18, "8": 18}}`
/// on disk. It is read through [`RawCache`], which lets a malformed window
/// size drop alone.
///
/// The thread count is in the key because a single SLURM node hands its jobs
/// different CPU allotments (`--cpus-per-task`), and `rayon::current_num_threads()`
/// honours the cgroup limit, so the *same* node legitimately calibrates several
/// thread counts. A flat single-entry payload (the `schema = 1` layout) would let
/// each new job size overwrite the last; a map keeps every size's result side by
/// side instead.
///
/// The CPU fingerprint is in the key because a cluster with a shared `$HOME`
/// hands this one file to every node: two heterogeneous nodes running at the
/// same thread count must not share — and clobber — one entry (the `schema = 2`
/// limitation, keyed by thread count alone).
///
/// The allowed CPU count is in the key because the crossover depends on the
/// cores the threads actually get, and the thread count alone does not say
/// that: `RAYON_NUM_THREADS` or an explicit pool can run 16 threads on 4 CPUs.
/// It is the count, not the list, so every rank of a SLURM job with the same
/// `--cpus-per-task` shares one entry even though each is pinned to different
/// cores — only rank 0 auto-calibrates, so a per-list key would leave the other
/// ranks uncalibrated for good.
///
/// The code fingerprint is in the key because a threshold is a measurement of
/// particular kernels: without it an entry measured before an upgrade that
/// changed the kernels (or by a build with other kernels) was reused for
/// ever. With it, a new build simply finds no entry and the first native run
/// of a process recalibrates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct CachedCalibration {
    schema: u32,
    /// [`cache_key`] → calibrated gate-parallel threshold per window size.
    entries: HashMap<String, WindowThresholds>,
}

/// [`CachedCalibration`] as it is parsed, before [`read_cache_quietly`] checks
/// it: the window sizes are still the JSON object's string keys, so one that is
/// not a number drops alone instead of failing the whole file. A value that is
/// not a map (the layout of the unreleased first `schema = 4`) still fails it.
#[derive(Deserialize)]
struct RawCache {
    schema: u32,
    entries: HashMap<String, BTreeMap<String, usize>>,
}

/// The canonical cache key for `num_threads` rayon threads, with `allowed_cpus`
/// CPUs available to the process (see [`allowed_cpus`]), on hardware described
/// by `cpu` (a [`cpu_fingerprint`]), for the simulator build whose sources
/// fingerprint to `code` ([`CODE_FINGERPRINT`]):
///
/// `"{num_threads}|cpus={allowed_cpus}|{cpu}|code={code}"`, e.g.
/// `"16|cpus=16|13th Gen Intel(R) Core(TM) i9-13900|36864 KB|1|code=1422dcf9c2e81a7f"`.
///
/// A segment whose value is unknown is left out: `cpus=` when the CPU count
/// cannot be read, the three CPU fields on non-Linux targets or with an
/// unreadable `/proc/cpuinfo` (the heterogeneous shared-`$HOME` cluster that
/// segment guards against is a Linux one). The thread count and the code
/// fingerprint are always there. The key stays unambiguous: the thread count
/// comes first, `cpus=` and `code=` name themselves, and the CPU fingerprint is
/// always exactly three segments that cannot contain `|` ([`normalize_field`]).
/// Pure, so the key shape is unit-tested directly.
fn cache_key(
    num_threads: usize,
    allowed_cpus: Option<usize>,
    cpu: Option<&str>,
    code: &str,
) -> String {
    let mut key = num_threads.to_string();
    if let Some(n) = allowed_cpus {
        key.push_str(&format!("|cpus={n}"));
    }
    if let Some(cpu) = cpu {
        key.push('|');
        key.push_str(cpu);
    }
    key.push_str(&format!("|code={code}"));
    key
}

/// Extract a stable hardware fingerprint from the text of `/proc/cpuinfo`:
/// `"{model}|{cache size}|{sockets}"`.
///
/// * **model** — the first `model name` (x86, most distributions' ARM kernels);
///   failing that, `CPU implementer`/`CPU part` (other ARM kernels), which
///   identify the core design; `?` when neither is present.
/// * **cache size** — the first `cache size` (x86 reports the last-level cache
///   here); `?` when absent.
/// * **sockets** — the number of distinct `physical id` values; `0` when the
///   kernel does not report them (it is only a key component, so an honest
///   "unknown" is better than a guess).
///
/// Whitespace runs are collapsed and `|` is replaced so a field can never forge
/// the key's separator. Returns `None` when nothing identifying is found at all,
/// so [`cache_key`] leaves the CPU segments out rather than keying every
/// unknown machine as the same `?|?|0` hardware. Pure over its input, so it is
/// unit-tested with canned `cpuinfo` text.
fn parse_cpuinfo(text: &str) -> Option<String> {
    let mut model: Option<String> = None;
    let mut implementer: Option<String> = None;
    let mut part: Option<String> = None;
    let mut cache: Option<String> = None;
    let mut sockets: HashSet<String> = HashSet::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = normalize_field(value);
        if value.is_empty() {
            continue;
        }
        match key.trim() {
            "model name" if model.is_none() => model = Some(value),
            "CPU implementer" if implementer.is_none() => implementer = Some(value),
            "CPU part" if part.is_none() => part = Some(value),
            "cache size" if cache.is_none() => cache = Some(value),
            "physical id" => {
                sockets.insert(value);
            }
            _ => {}
        }
    }
    let model = model.or_else(|| match (implementer, part) {
        (Some(implementer), Some(part)) => Some(format!("arm {implementer}:{part}")),
        _ => None,
    });
    if model.is_none() && cache.is_none() && sockets.is_empty() {
        return None;
    }
    Some(format!(
        "{}|{}|{}",
        model.as_deref().unwrap_or("?"),
        cache.as_deref().unwrap_or("?"),
        sockets.len()
    ))
}

/// Trim, collapse internal whitespace runs to one space, and replace the key
/// separator `|`, so one `cpuinfo` value is a canonical key component.
fn normalize_field(value: &str) -> String {
    value
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "/")
}

/// This machine's CPU fingerprint ([`parse_cpuinfo`] over `/proc/cpuinfo`),
/// read once per process and memoised. `None` on non-Linux targets and whenever
/// the file cannot be read or identifies nothing — [`cache_key`] then leaves
/// the CPU segments out, never an error.
fn cpu_fingerprint() -> Option<&'static str> {
    static FINGERPRINT: OnceLock<Option<String>> = OnceLock::new();
    FINGERPRINT
        .get_or_init(|| {
            if !cfg!(target_os = "linux") {
                return None;
            }
            let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
            parse_cpuinfo(&text)
        })
        .as_deref()
}

/// The number of CPUs this process may run on, read once per process and
/// memoised: [`std::thread::available_parallelism`], which on Linux counts the
/// CPU affinity mask (what `srun --cpus-per-task` pins) bounded by any cgroup
/// CPU quota. `None` when it cannot be determined — [`cache_key`] then leaves
/// the segment out, never an error.
fn allowed_cpus() -> Option<usize> {
    static ALLOWED: OnceLock<Option<usize>> = OnceLock::new();
    *ALLOWED.get_or_init(|| std::thread::available_parallelism().ok().map(usize::from))
}

/// Fingerprint of the simulator sources this crate was built from, and of the
/// optimisation level it was built at: 16 hex digits computed by `build.rs`
/// (see `calibration/code_fingerprint.rs`) over `src/calibration.rs` (the
/// probe), `src/kernels.rs` and `src/statevector.rs` (the kernels it times and
/// their dispatch). Any change to those three files, or to the optimisation
/// level, changes it, and with it every [`cache_key`].
const CODE_FINGERPRINT: &str = env!("POLYPUS_SIM_CODE_FINGERPRINT");

/// The cache key for `num_threads` rayon threads on *this* machine, in this
/// process's CPU allotment, for this build of the simulator.
fn hardware_key(num_threads: usize) -> String {
    cache_key(
        num_threads,
        allowed_cpus(),
        cpu_fingerprint(),
        CODE_FINGERPRINT,
    )
}

/// One size's median timings, nanoseconds per gate application.
struct SizeTiming {
    n: usize,
    seq_ns: f64,
    par_ns: f64,
}

/// Pick the smallest probed size at which parallel beats sequential by at least
/// [`MIN_SPEEDUP`]; fall back to [`PARALLELISM_DISABLED`] if none does. Pure over
/// its input, so the decision is unit-tested without touching the clock.
fn select_threshold(timings: &[SizeTiming]) -> usize {
    for t in timings {
        if t.par_ns > 0.0 && t.seq_ns / t.par_ns >= MIN_SPEEDUP {
            return t.n;
        }
    }
    PARALLELISM_DISABLED
}

/// Median of the thresholds chosen by several independent sessions (sorted in
/// place). Pure over its input, so the cross-session combination is unit-tested
/// without the clock — the outer analogue of [`median`] over samples. Never
/// called with an empty slice ([`CALIBRATION_SESSIONS`] `>= 1`).
fn median_threshold(thresholds: &mut [usize]) -> usize {
    thresholds.sort_unstable();
    thresholds[thresholds.len() / 2]
}

/// Apply one instance of the representative probe sequence — exactly one gate
/// per kernel family — so calibration times the *mix* of kernels a real circuit
/// dispatches to, not a single gate repeated. The dispatch table in
/// [`statevector`](crate::statevector) routes every `GateInstruction` to one of
/// five kernel functions; this sequence hits each once:
///
/// * `apply_1q`            — dense 1-qubit    → `H` on q0
/// * `apply_diagonal_1q`   — diagonal 1-qubit → `Z` on q0
/// * `apply_diagonal_2q`   — diagonal 2-qubit → `Cz` on (q0, q1)
/// * `apply_controlled_1q` — controlled 1-qubit → `Cx` (control q1, target q0)
/// * `apply_2q`            — dense 2-qubit    → `Swap` on (q0, q1)
///
/// The gates are chosen only as representatives of their kernel, not tied to any
/// named algorithm: the point is to characterise the machine for *anything* that
/// runs, not just QFT/Hadamards. Every gate is unitary, so applying the sequence
/// repeatedly across samples keeps the buffer normalised (`|amp| <= 1`) with no
/// drift to renormalise — the same property the old `H`-only probe leaned on
/// (`H·H = I`). Needs `n >= 2` for the two-qubit kernels, which every
/// [`CALIBRATION_SIZES`] entry satisfies. Kernels are called directly with the
/// explicit `parallel` flag so the two paths are measured in isolation, without
/// routing through `Statevector` and the very threshold being calibrated (which
/// would add instruction-decode overhead and contaminate the pure kernel timing).
fn apply_probe_sequence(data: &mut [C64], n: usize, parallel: bool) {
    kernels::apply_1q(data, n, 0, &gates::h(), parallel);
    let (z0, z1) = gates::z();
    kernels::apply_diagonal_1q(data, 0, z0, z1, parallel);
    kernels::apply_diagonal_2q(data, 0, 1, gates::cz_diag(), parallel);
    kernels::apply_controlled_1q(data, n, 1, 0, &gates::x(), parallel);
    kernels::apply_2q(data, n, 0, 1, &gates::swap(), parallel);
}

/// Median nanoseconds to apply the representative probe sequence
/// ([`apply_probe_sequence`]) once to each of `window` buffers of `2^n`
/// amplitudes, on the given path: [`measure_median_ns_with`] on the probe.
fn measure_median_ns(n: usize, window: usize, parallel: bool) -> f64 {
    measure_median_ns_with(n, window, &|data: &mut [C64]| {
        apply_probe_sequence(data, n, parallel)
    })
}

/// Median nanoseconds to run `apply` once on each of `window` buffers of `2^n`
/// amplitudes. A lone buffer is driven from the calling thread, as the probe
/// always did. A window runs its buffers in one `par_iter`, as the native
/// backend runs a window of circuits, so the parallel kernels of each buffer
/// share the pool with the other buffers. The buffers are reused across
/// samples; the probe sequence is unitary, so amplitudes stay bounded with no
/// drift to renormalise between samples. `apply` is a parameter so a test can
/// see which buffers it gets and on which threads.
fn measure_median_ns_with(n: usize, window: usize, apply: &(impl Fn(&mut [C64]) + Sync)) -> f64 {
    let dim = 1usize << n;
    let mut buffers: Vec<Vec<C64>> = (0..window.max(1))
        .map(|_| {
            let mut data = vec![C64::new(0.0, 0.0); dim];
            data[0] = C64::new(1.0, 0.0);
            data
        })
        .collect();
    let mut samples = Vec::with_capacity(CALIBRATION_SAMPLES);
    for _ in 0..CALIBRATION_SAMPLES {
        samples.push(sample_sequence_ns(&mut buffers, apply));
    }
    median(&mut samples)
}

/// One timing sample: run `apply` on every buffer enough times to fill
/// [`SAMPLE_WINDOW`], then return nanoseconds per call — per round of one call
/// on every buffer, for a window. The repeat count is discovered
/// by doubling, so a single window constant fits every size and machine. Both
/// paths use the same unit, so the crossover decision in [`select_threshold`]
/// — a ratio — does not depend on it.
fn sample_sequence_ns(buffers: &mut [Vec<C64>], apply: &(impl Fn(&mut [C64]) + Sync)) -> f64 {
    let mut reps: u32 = 1;
    loop {
        let start = Instant::now();
        if let [data] = &mut *buffers {
            for _ in 0..reps {
                apply(data);
            }
        } else {
            buffers.par_iter_mut().for_each(|data| {
                for _ in 0..reps {
                    apply(data);
                }
            });
        }
        let elapsed = start.elapsed();
        // Keep the optimiser from hoisting the timed loop: the buffers are
        // observed here and carried into the next sample.
        std::hint::black_box(&*buffers);
        if elapsed >= SAMPLE_WINDOW {
            return elapsed.as_secs_f64() * 1e9 / f64::from(reps);
        }
        reps = reps.saturating_mul(2);
    }
}

/// Median of `samples` (sorted in place). Never called with an empty slice
/// ([`CALIBRATION_SAMPLES`] `>= 1`).
fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    samples[samples.len() / 2]
}

/// One calibration session for windows of `window` runs: probe the
/// [`CALIBRATION_SIZES`] from `floor` up on both paths through `measure`
/// (`(n, window, parallel)` → nanoseconds; [`measure_median_ns`] outside the
/// tests) and pick the crossover with [`select_threshold`]. This is the unit
/// the cross-session median is taken over.
///
/// Two prunings save time:
/// * the session stops at the first size where parallel wins. That never
///   changes its decision: `select_threshold` picks the smallest winning size.
/// * sizes below `floor` are not probed. [`calibrate_windows_with`] passes the
///   previous window size's threshold, to which [`monotone_thresholds`] would
///   raise a smaller crossover anyway. That leaves the decision unchanged
///   unless parallel wins at a size below `floor` and loses at `floor` itself,
///   where it can only come out higher. A `floor` above every size (the
///   never-parallel threshold) probes nothing.
fn session_threshold(
    window: usize,
    floor: usize,
    measure: &mut impl FnMut(usize, usize, bool) -> f64,
) -> usize {
    let mut timings = Vec::new();
    for &n in CALIBRATION_SIZES.iter().filter(|&&n| n >= floor) {
        timings.push(SizeTiming {
            n,
            seq_ns: measure(n, window, false),
            par_ns: measure(n, window, true),
        });
        let threshold = select_threshold(&timings);
        if threshold != PARALLELISM_DISABLED {
            return threshold;
        }
    }
    PARALLELISM_DISABLED
}

/// The window sizes calibrated for a pool of `threads` threads: `1`, then every
/// power of two strictly below `threads`. A window of `threads` runs or more
/// runs its gates sequentially and is not measured, so a pool of one or two
/// threads calibrates the lone run only. Derived from the pool, so no hardware
/// constant is involved.
fn calibrated_window_sizes(threads: usize) -> Vec<usize> {
    std::iter::once(1)
        .chain(
            std::iter::successors(Some(2usize), |k| k.checked_mul(2)).take_while(|&k| k < threads),
        )
        .collect()
}

/// `measured` made non-decreasing in the window size: each threshold is raised
/// to the largest one of a smaller window. A window shares the pool with more
/// runs than a smaller one, so its gates are expected to gain less from the
/// parallel kernels; a smaller measured crossover is taken as noise, and the
/// higher one is the safe side. The never-parallel threshold, the largest valid one, therefore
/// carries over to every larger window. Pure, so it is unit-tested directly.
fn monotone_thresholds(measured: &WindowThresholds) -> WindowThresholds {
    let mut floor = 0;
    measured
        .iter()
        .map(|(&window, &threshold)| {
            floor = floor.max(threshold);
            (window, floor)
        })
        .collect()
}

/// The thresholds of every window size a pool of `threads` threads calibrates
/// ([`calibrated_window_sizes`]), in increasing order of size, each the median
/// of its sessions ([`CALIBRATION_SESSIONS`] for the lone run,
/// [`WINDOW_CALIBRATION_SESSIONS`] for a window) and each session starting at
/// the previous size's threshold, then made non-decreasing
/// ([`monotone_thresholds`]). `measure` is [`session_threshold`]'s.
fn calibrate_windows_with(
    threads: usize,
    measure: &mut impl FnMut(usize, usize, bool) -> f64,
) -> WindowThresholds {
    let mut measured = WindowThresholds::new();
    let mut floor = 0;
    for window in calibrated_window_sizes(threads) {
        let sessions = if window == 1 {
            CALIBRATION_SESSIONS
        } else {
            WINDOW_CALIBRATION_SESSIONS
        };
        let mut thresholds: Vec<usize> = (0..sessions)
            .map(|_| session_threshold(window, floor, &mut *measure))
            .collect();
        let threshold = median_threshold(&mut thresholds);
        measured.insert(window, threshold);
        floor = floor.max(threshold);
    }
    monotone_thresholds(&measured)
}

/// The threshold of a lone run in `thresholds`. Every map this module builds or
/// keeps from the cache holds one ([`read_cache_quietly`] drops an entry
/// without it); were one ever missing, the answer is the never-parallel
/// threshold, a slower run rather than a panic.
fn lone_run_threshold(thresholds: &WindowThresholds) -> usize {
    thresholds.get(&1).copied().unwrap_or(PARALLELISM_DISABLED)
}

/// `thresholds` for a log record: `window 1: 16, window 2: 16, …` in qubits.
fn describe_windows(thresholds: &WindowThresholds) -> String {
    thresholds
        .iter()
        .map(|(window, threshold)| format!("window {window}: {threshold}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Measure the gate-parallelism crossover of a lone run on this machine.
///
/// Runs `CALIBRATION_SESSIONS` independent sessions — each probing
/// `CALIBRATION_SIZES` with the representative kernel sequence
/// (`apply_probe_sequence`, median of `CALIBRATION_SAMPLES` samples per
/// point) and choosing the smallest size where parallel is at least
/// `MIN_SPEEDUP`× faster — and returns the **median** of the thresholds they
/// chose, so one noisy session cannot swing the result (a parallelism-disabling
/// threshold is returned when the sessions agree nothing wins). **Pure
/// measurement**: it does not read or write the cache (see [`calibrate_and_cache`],
/// which also measures the thresholds of the windows of runs that share the
/// pool, see "Window sizes" in the module docs).
///
/// Diagnostics go through the `log` facade and need a log sink to be visible
/// (from Python, `polypus.init_logger()` or `polypus.log_to_python()`).
pub fn calibrate_parallel_threshold() -> CalibrationResult {
    let start = Instant::now();
    let mut thresholds: Vec<usize> = (0..CALIBRATION_SESSIONS)
        .map(|_| session_threshold(1, 0, &mut measure_median_ns))
        .collect();
    let threshold = median_threshold(&mut thresholds);
    let num_threads = rayon::current_num_threads();
    let duration = start.elapsed();
    log::info!(
        "calibrated gate-parallel threshold = {threshold} qubit(s) for {num_threads} thread(s) \
         over {CALIBRATION_SESSIONS} session(s) in {duration:?}"
    );
    CalibrationResult {
        threshold,
        num_threads,
        duration,
    }
}

/// Measure the thresholds of every window size this pool calibrates, for
/// [`calibrate_and_cache`]: [`calibrate_windows_with`] on the real probe. Also
/// returns the thread count they were measured with and the time it took.
fn calibrate_windows() -> (WindowThresholds, usize, Duration) {
    let start = Instant::now();
    let num_threads = rayon::current_num_threads();
    let thresholds = calibrate_windows_with(num_threads, &mut measure_median_ns);
    let duration = start.elapsed();
    log::info!(
        "calibrated gate-parallel thresholds ({}, in qubits) for {num_threads} thread(s) \
         in {duration:?}",
        describe_windows(&thresholds)
    );
    (thresholds, num_threads, duration)
}

/// Directory holding Polypus caches, from the first of these variables that is
/// set and non-empty: `$XDG_CACHE_HOME/polypus`; on Windows only,
/// `%LOCALAPPDATA%\polypus`; then `$HOME/.cache/polypus`. See
/// [`cache_dir_from`] for the order. No `dirs`/`directories` crate is added for
/// this single lookup — the workspace has none and this does not justify one.
/// `None` when no variable is usable (an unusual, headless environment); the
/// caller then runs uncached rather than guessing a path.
fn cache_dir() -> Option<PathBuf> {
    cache_dir_from(cfg!(windows), |name: &str| std::env::var_os(name))
}

/// [`cache_dir`] for a given platform and environment lookup. Pure, so the
/// order is unit-tested on every platform without touching the process
/// environment.
///
/// `XDG_CACHE_HOME` wins everywhere: it is the explicit override. On Windows,
/// `LOCALAPPDATA` comes before `HOME` because PowerShell and cmd define no
/// `HOME` while Git Bash and MSYS do, so trying `HOME` first would put the cache
/// in a different place depending on the shell. Outside Windows `LOCALAPPDATA`
/// is ignored.
fn cache_dir_from(windows: bool, var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let non_empty = |name: &str| var(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(xdg) = non_empty("XDG_CACHE_HOME") {
        return Some(xdg.join("polypus"));
    }
    if windows {
        if let Some(local) = non_empty("LOCALAPPDATA") {
            return Some(local.join("polypus"));
        }
    }
    non_empty("HOME").map(|home| home.join(".cache").join("polypus"))
}

/// Absolute path of the cache file, when a cache directory can be resolved.
fn cache_file() -> Option<PathBuf> {
    Some(cache_dir()?.join("parallel_threshold.json"))
}

/// Parse a cache file. Any problem — missing, unreadable, malformed, wrong
/// schema — yields `None` (run uncached), never an error: a broken cache must
/// degrade to the default, never break simulation. Within an entry, a window
/// size that is not a positive integer written as one, or whose threshold is
/// out of range ([`is_valid_threshold`], e.g. a tampered `0`), is dropped
/// alone; an entry left without the lone run's threshold (`"1"`) is dropped
/// whole, so its key is a cache miss. The next write for any key drops them
/// from disk.
fn read_cache_from(path: &Path) -> Option<CachedCalibration> {
    let (cached, dropped) = read_cache_quietly(path);
    warn_dropped_entries(&dropped);
    cached
}

/// Something [`read_cache_quietly`] dropped from a cache file, for its warning.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Dropped {
    /// A window size that is not a positive integer written as one.
    Window { key: String, window: String },
    /// A threshold outside [`is_valid_threshold`]'s range.
    Threshold {
        key: String,
        window: usize,
        threshold: usize,
    },
    /// An entry left without the lone run's threshold.
    Entry { key: String },
}

/// [`read_cache_from`] without its warnings: what it dropped comes back
/// instead, for a caller that must emit them only after leaving a one-time
/// initialiser ([`resolution`]).
fn read_cache_quietly(path: &Path) -> (Option<CachedCalibration>, Vec<Dropped>) {
    let mut dropped = Vec::new();
    let Some(bytes) = std::fs::read(path).ok() else {
        return (None, dropped);
    };
    let Some(raw) = serde_json::from_slice::<RawCache>(&bytes).ok() else {
        return (None, dropped);
    };
    if raw.schema != CACHE_SCHEMA {
        return (None, dropped);
    }
    let mut entries = HashMap::with_capacity(raw.entries.len());
    for (key, windows) in raw.entries {
        let mut thresholds = WindowThresholds::new();
        for (window, threshold) in windows {
            let parsed = window
                .parse::<usize>()
                .ok()
                .filter(|&k| k >= 1 && k.to_string() == window);
            match parsed {
                None => dropped.push(Dropped::Window {
                    key: key.clone(),
                    window,
                }),
                Some(k) if !is_valid_threshold(threshold) => dropped.push(Dropped::Threshold {
                    key: key.clone(),
                    window: k,
                    threshold,
                }),
                Some(k) => {
                    thresholds.insert(k, threshold);
                }
            }
        }
        if thresholds.contains_key(&1) {
            entries.insert(key, thresholds);
        } else {
            dropped.push(Dropped::Entry { key });
        }
    }
    let cached = CachedCalibration {
        schema: raw.schema,
        entries,
    };
    (Some(cached), dropped)
}

/// The warning for each thing [`read_cache_quietly`] dropped.
fn warn_dropped_entries(dropped: &[Dropped]) {
    for item in dropped {
        match item {
            Dropped::Window { key, window } => log::warn!(
                "ignoring cached gate-parallel threshold for invalid window size {window:?} \
                 under cache key {key:?}"
            ),
            Dropped::Threshold {
                key,
                window,
                threshold,
            } => log::warn!(
                "ignoring out-of-range cached gate-parallel threshold {threshold} for windows \
                 of {window} run(s) under cache key {key:?}"
            ),
            Dropped::Entry { key } => log::warn!(
                "ignoring cache key {key:?}: it holds no valid gate-parallel threshold for a \
                 lone run"
            ),
        }
    }
}

/// Serialise `cached` to `path` **atomically**. The parent directory must
/// already exist ([`persist_entry`] creates it, once, before taking the lock), so
/// the critical section does no directory work.
///
/// The JSON goes to a uniquely named temp file in the *same* directory (a rename
/// is only atomic within one filesystem, so not `std::env::temp_dir()`), is
/// flushed to disk, and is then renamed over `path`. A concurrent reader
/// therefore sees the previous complete file or the new one, never a truncated
/// or half-written one — which a plain `std::fs::write` (truncate, then write)
/// allowed. Atomicity alone does not stop two writers from losing each other's
/// entry; that is [`persist_entry`]'s lock. Errors (read-only filesystem,
/// container, CI) propagate so the caller can fall back to the default without
/// persistence — a failed write is never fatal — and the temp file is removed
/// on the way out.
fn write_cache_to(path: &Path, cached: &CachedCalibration) -> std::io::Result<()> {
    let json = serde_json::to_vec_pretty(cached).map_err(std::io::Error::other)?;
    let tmp = temp_path_for(path);
    let written = write_new_file(&tmp, &json).and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        // Best-effort cleanup: the write error is what the caller needs; a temp
        // file that cannot be removed either (e.g. it was never created) is only
        // worth a debug record, not a second error.
        if let Err(e) = std::fs::remove_file(&tmp) {
            log::debug!(
                "could not remove calibration temp file {}: {e}",
                tmp.display()
            );
        }
    }
    written
}

/// Create `path` (failing if it already exists, so a name collision can never
/// clobber another writer's temp file), write `bytes`, and flush them to disk
/// before the caller renames it into place.
fn write_new_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// A temp-file name next to `path`, unique per process *and* per call: pid,
/// wall-clock nanoseconds and a process-wide counter. The pid alone would not
/// do — two threads of one process write concurrently, and two nodes sharing
/// `$HOME` can run processes with the same pid. The leading dot keeps it out of
/// casual `ls` output should a crash ever strand one.
fn temp_path_for(path: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .map_or_else(|| "cache".into(), |n| n.to_string_lossy());
    path.with_file_name(format!(".{name}.{}.{nanos}.{seq}.tmp", std::process::id()))
}

/// The sibling lock file guarding `path`'s read-merge-write: `<name>.lock`. A
/// separate file, not the data file itself, because the data file is replaced
/// by rename on every write — a lock held on the old inode would not exclude a
/// writer that opened the new one. It is never deleted: removing a lock file
/// races with a writer that has just opened it.
fn lock_path_for(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".lock");
    path.with_file_name(name)
}

/// The cache file a lock file guards — the inverse of [`lock_path_for`]: strips
/// the `.lock` suffix. `None` when the name has no such suffix, in which case
/// [`acquire_cache_lock`] has nothing to watch for progress and its timeout
/// counts plain elapsed time.
fn cache_path_for_lock(lock_path: &Path) -> Option<PathBuf> {
    if lock_path.extension()? != std::ffi::OsStr::new("lock") {
        return None;
    }
    Some(lock_path.with_file_name(lock_path.file_stem()?))
}

/// What a lock waiter compares to tell a live holder from a stale lock: the
/// cache file's modification time and length. Every write replaces the file
/// through a rename, so each one shows up as a new stamp. `None` when there is
/// no file to watch, or its metadata cannot be read — then nothing changes and
/// the waiter falls back to a plain timeout. A file that appears counts as a
/// change.
fn progress_stamp(path: Option<&Path>) -> Option<(SystemTime, u64)> {
    let meta = std::fs::metadata(path?).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// The time source of [`acquire_cache_lock`]'s wait: when it is now, and how a
/// poll pauses. Production uses [`SystemClock`]. The lock tests drive a scripted
/// clock instead, so whether a holder's write lands before the waiter's deadline
/// is fixed by the script, not by how the runner happens to schedule threads.
trait LockClock {
    fn now(&self) -> Instant;
    fn sleep(&mut self, pause: Duration);
}

/// Wall-clock time and a real `thread::sleep`.
struct SystemClock;

impl LockClock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep(&mut self, pause: Duration) {
        std::thread::sleep(pause);
    }
}

/// Take an exclusive advisory lock on `lock_path` (flock(2) on Unix, LockFileEx
/// on Windows, via `fs4`), waiting until `timeout` passes **with no progress**,
/// as measured on `clock` ([`SystemClock`] outside tests).
/// The lock is held for as long as the returned `File` lives and released when
/// it is dropped (or when the process dies, so a crashed writer never wedges
/// the cache).
///
/// `None` means "proceed without the lock": the lock file cannot be opened, the
/// filesystem does not support locking (some Lustre/NFS mounts return
/// `ENOLCK`/`ENOSYS`), or the lock looks stale. The caller then still writes —
/// the rename keeps the file whole, so the worst case is the lost update the
/// lock exists to prevent (one entry recalibrated later), never corruption, a
/// hang, or a skipped write that would make every later process recalibrate.
///
/// **What "stale" means.** Polling `try_lock` is not fair: a waiter can lose
/// every race to other writers for as long as they keep arriving, and each of
/// their holds includes a `sync_all` that is slow on shared storage. A plain
/// "waited `timeout`" deadline would push such a waiter onto the unlocked path
/// while the lock is perfectly alive, causing the very lost update it exists
/// to prevent. So the deadline restarts every time the cache file guarded by
/// `lock_path` ([`cache_path_for_lock`]) changes ([`progress_stamp`]), and only
/// `timeout` without a single write gives up. A lock file whose name does not
/// end in `.lock` has no cache to watch and gets the plain deadline. The cache
/// is only looked at once the first attempt has failed: an uncontended take
/// costs nothing extra. The known limit — one critical section that stays
/// silent for longer than `timeout` — is described at [`LOCK_TIMEOUT`]. On NFS
/// the client's attribute cache can show a write late; if it shows it later
/// than `timeout`, the waiter behaves as with the plain deadline.
///
/// **Network filesystems — the shared-`$HOME` case this lock exists for.** On
/// Linux NFS the kernel emulates `flock` with byte-range locks forwarded to the
/// server (in-protocol on NFSv4; through NLM on NFSv3, which needs `rpc.lockd`/
/// `rpc.statd` working on client and server), so on a correctly configured mount
/// it does coordinate across nodes. Without a reachable lock daemon the call
/// usually fails with `ENOLCK` — the `None` path above. But on an NFS mount with
/// `nolock` or `local_lock=flock`/`local_lock=all`, or a Lustre mount with
/// `localflock`, `flock` **succeeds while being local to each client**: ranks on
/// one node still exclude each other, two *nodes* do not. That cannot be
/// detected from here (the call reports success), and the outcome is the same
/// as the `None` path: the rename still keeps the file whole, and the worst
/// cross-node result is one lost entry, recalibrated later by the node that
/// lost it. The implicit calibration's secondary-rank skip (in the `polypus`
/// bindings, `bindings/calibration.rs`) keeps simultaneous cross-node writers rare to begin with.
fn acquire_cache_lock(
    lock_path: &Path,
    timeout: Duration,
    clock: &mut impl LockClock,
) -> Option<File> {
    let file = match OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
    {
        Ok(file) => file,
        Err(e) => {
            log::warn!(
                "could not open calibration cache lock {}: {e}; writing without it",
                lock_path.display()
            );
            return None;
        }
    };
    let mut deadline = clock.now() + timeout;
    // Both set on the first `WouldBlock`, so an uncontended take never touches
    // the cache: the file to watch, and its stamp when last looked at.
    let mut watched: Option<Option<PathBuf>> = None;
    let mut last_seen: Option<Option<(SystemTime, u64)>> = None;
    loop {
        // Fully qualified: std's inherent `File::try_lock` (Rust 1.89, newer
        // than the MSRV) would otherwise shadow the trait method on new toolchains.
        match fs4::FileExt::try_lock(&file) {
            Ok(()) => return Some(file),
            Err(fs4::TryLockError::WouldBlock) => {
                let watched = watched.get_or_insert_with(|| cache_path_for_lock(lock_path));
                let stamp = progress_stamp(watched.as_deref());
                if last_seen
                    .replace(stamp)
                    .is_some_and(|before| before != stamp)
                {
                    // Someone wrote the cache since the last look: the lock is
                    // alive, so the wait for a stale one starts over.
                    deadline = clock.now() + timeout;
                }
                if clock.now() >= deadline {
                    log::warn!(
                        "no progress for {timeout:?} while waiting for calibration cache lock \
                         {}; treating it as stale and writing without it",
                        lock_path.display()
                    );
                    return None;
                }
                clock.sleep(LOCK_POLL);
            }
            Err(fs4::TryLockError::Error(e)) => {
                log::warn!(
                    "could not lock calibration cache {} (filesystem without lock support?): \
                     {e}; writing without it",
                    lock_path.display()
                );
                return None;
            }
        }
    }
}

/// Fold `key → thresholds` into the cache at `path`, under the cache lock.
///
/// The whole read-merge-write runs while holding the exclusive lock on the
/// sibling `.lock` file ([`acquire_cache_lock`], giving up on it only after
/// `lock_timeout` in which the cache saw no write at all),
/// so two processes calibrating at once — two ranks, two nodes on a shared
/// `$HOME` — serialise: the second one reads a map that already holds the
/// first one's entry, instead of both reading the old map and the last rename
/// silently dropping the other's entry. Only this short critical section is
/// locked, never the measurement. Readers ([`read_cache_from`]) take no lock:
/// the atomic rename in [`write_cache_to`] already guarantees them a complete
/// file. The cache directory is created here, before the lock — the lock file
/// lives in it — so nothing inside the critical section touches directories.
/// Errors propagate exactly like [`write_cache_to`]'s.
fn persist_entry(
    path: &Path,
    key: String,
    thresholds: WindowThresholds,
    lock_timeout: Duration,
) -> std::io::Result<()> {
    persist_entry_with(path, key, thresholds, lock_timeout, &mut SystemClock)
}

/// [`persist_entry`] waiting for the lock on an explicit [`LockClock`].
fn persist_entry_with(
    path: &Path,
    key: String,
    thresholds: WindowThresholds,
    lock_timeout: Duration,
    clock: &mut impl LockClock,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Held until the end of this function; dropping it releases the lock.
    // The records emitted while it is held (an out-of-range entry, a temp file
    // left behind) are the exception docs/ENGINEERING.md §9 allows: only
    // `calibrate_and_cache` waits for this lock, the `polypus` bindings call it
    // with the GIL released, and the wait gives up after `lock_timeout`, so a
    // sink that blocks on the GIL cannot close a cycle through it.
    let _lock = acquire_cache_lock(&lock_path_for(path), lock_timeout, clock);
    let cached = merged_cache(read_cache_from(path), key, thresholds);
    write_cache_to(path, &cached)
}

/// Read the cache at its resolved location, or `None` if there is no location.
fn read_cache() -> Option<CachedCalibration> {
    read_cache_from(&cache_file()?)
}

/// Fold a freshly measured `key → thresholds` result ([`cache_key`]) into whatever
/// the cache already holds, inserting or updating **only** that key's entry and
/// preserving every other. `existing = None` — no cache, or one whose schema
/// this build does not understand (e.g. the flat `schema = 1` layout, or the
/// thread-count-only `schema = 2`) — starts a fresh map. Pure over its inputs,
/// so the "calibrating B must not drop A" invariant is unit-tested without
/// touching the clock or disk.
fn merged_cache(
    existing: Option<CachedCalibration>,
    key: String,
    thresholds: WindowThresholds,
) -> CachedCalibration {
    let mut entries = existing.map(|c| c.entries).unwrap_or_default();
    entries.insert(key, thresholds);
    CachedCalibration {
        schema: CACHE_SCHEMA,
        entries,
    }
}

/// Why the runtime resolver fell back to the static
/// `DEFAULT_PARALLEL_THRESHOLD` instead of a calibrated value.
///
/// Public because a caller outside this crate (the `polypus` bindings layer)
/// surfaces it to the user — see [`resolved_fallback_reason`], which returns
/// `Some(reason)` on a fallback and `None` when the threshold came from a cache
/// valid for this hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    /// No usable calibration cache was found for this machine at all — the file
    /// is absent, unreadable, of an unknown schema, or holds no entries. This is
    /// the *serious* case (`warn!` + a Python `UserWarning`): the machine has
    /// never been calibrated. Contrast a cache that simply lacks an entry for the
    /// current thread count while holding others — a routine event on a shared
    /// node whose jobs get different CPU allotments — which is only logged at
    /// `info!` and is **not** reported as a fallback (see `resolution`).
    NotCalibrated,
    /// A cache existed but was made for a different thread count.
    ///
    /// **Currently unreachable** under the on-disk map layout: the cache keys
    /// thresholds by (thread count, CPU fingerprint), so a mismatched thread
    /// count *or* different hardware is simply an absent entry (handled as the
    /// informational size-uncalibrated case), not a fallback — on a shared-`$HOME`
    /// cluster, a node seeing only other nodes' entries is as routine as a new
    /// job size. The variant is retained because it is part of the crate's public
    /// surface.
    HardwareChanged {
        /// Thread count the stale cache was calibrated for.
        cached_threads: usize,
    },
}

/// The runtime resolution, pure over `(cache, current thread count)` so it is
/// unit-tested without disk or timing.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Decision {
    /// The thresholds calibrated for the current key, one per window size.
    Cached(WindowThresholds),
    /// The cache holds thresholds for other keys but none for the current one —
    /// routine on a shared node whose jobs get different CPU allotments, and on
    /// a shared-`$HOME` cluster whose other nodes calibrated first. The static
    /// default is used, but this is informational (`info!`), not a warnable
    /// fallback: see [`resolution`].
    SizeUncalibrated,
    Fallback(FallbackReason),
}

/// Decide the threshold from a (possibly absent) cache and the current
/// [`cache_key`]: use the entry calibrated for this key when the map has one.
///
/// A cache with entries but none for `current_key` is
/// [`SizeUncalibrated`](Decision::SizeUncalibrated) (a new job size or a node not
/// yet calibrated, routine), distinct from a cache that is absent or holds no
/// entries at all ([`NotCalibrated`](FallbackReason::NotCalibrated), the serious
/// case).
fn decide(cache: Option<CachedCalibration>, current_key: &str) -> Decision {
    match cache {
        Some(mut c) => match c.entries.remove(current_key) {
            Some(thresholds) => Decision::Cached(thresholds),
            None if c.entries.is_empty() => Decision::Fallback(FallbackReason::NotCalibrated),
            None => Decision::SizeUncalibrated,
        },
        None => Decision::Fallback(FallbackReason::NotCalibrated),
    }
}

/// The once-per-process resolution: the threshold in force, plus *why* it was
/// chosen (`None` = no warnable fallback — either a cache entry valid for this
/// hardware and thread count, or the routine informational case where other keys
/// are calibrated but this one is not; `Some` = the serious fallback to the
/// static default, with the reason).
///
/// All fields are computed together in one place so a caller reading the reason
/// ([`resolved_fallback_reason`]) or a window's threshold
/// ([`window_parallel_threshold`]) can never observe a threshold that disagrees
/// with them — the answers come from the same cache read and the same decision.
#[derive(Debug, Clone)]
struct Resolution {
    /// The lone run's threshold, as stored (`31` = never).
    threshold: usize,
    /// The thresholds per window size of the cache entry in force, with the
    /// thread count they were calibrated for; `None` without one.
    windows: Option<(usize, WindowThresholds)>,
    fallback: Option<FallbackReason>,
}

/// Process-wide memo of the resolution: filled once, reused for the life of the
/// process.
static RESOLUTION: OnceLock<Resolution> = OnceLock::new();

/// Resolve (once per process) and memoise the threshold together with its
/// fallback reason.
///
/// It reads the on-disk cache and looks up this machine's [`cache_key`] (the
/// current `rayon::current_num_threads()`, the allowed CPU count, the CPU
/// fingerprint and this build's code fingerprint) in it:
/// * entry present → the calibrated threshold of a lone run, no fallback, and
///   the entry's thresholds per window size for [`window_parallel_threshold`];
/// * entries exist but not for this key → [`DEFAULT_PARALLEL_THRESHOLD`] plus an
///   `info!` and **no** fallback reason. A shared SLURM node serves jobs sized by
///   `--cpus-per-task`, and a shared `$HOME` serves every node one file, so a
///   not-yet-seen key is routine, not a problem worth a default-visible warning —
///   the caller runs `polypus.calibrate_parallel_threshold()` per job/node to
///   fill it in;
/// * no cache at all (absent, unreadable, unknown schema, or empty) →
///   [`DEFAULT_PARALLEL_THRESHOLD`] plus a `warn!` and
///   [`FallbackReason::NotCalibrated`] — the serious case, reserved for a machine
///   that has never been calibrated.
///
/// It never calibrates here: measurement is an explicit act
/// ([`calibrate_and_cache`], run by `install.sh` or
/// `polypus.calibrate_parallel_threshold()`), so simulation never pays a
/// surprise stall and a cache miss degrades safely to today's behaviour. The
/// once-per-process guard mirrors the `LOGGER_INSTALLED` guard in the bindings —
/// resolve once, never per circuit or per gate. The `log` records here are only
/// visible once a log sink is installed (`polypus.init_logger()` or
/// `polypus.log_to_python()`); the bindings additionally surface a fallback
/// through Python's `warnings`, which is visible by default.
///
/// The records go out after `get_or_init` has returned, never inside it: a log
/// sink may block (the Python bridge waits for the GIL), and a thread holding
/// the GIL may be waiting on this initialiser (the bindings'
/// `warn_if_using_default_threshold`), so a record emitted inside it could
/// deadlock the two (docs/ENGINEERING.md §9). Only the thread that ran the
/// initialiser emits them, so they still appear once per process.
fn resolution() -> &'static Resolution {
    let mut announcement = None;
    let resolved = RESOLUTION.get_or_init(|| {
        let (resolved, records) = resolve();
        announcement = Some(records);
        resolved
    });
    if let Some(records) = announcement {
        records.emit();
    }
    resolved
}

/// The records of one [`resolve`], emitted by [`resolution`] once it has left
/// the one-time initialiser.
struct ResolutionRecords {
    /// What the cache read dropped.
    dropped: Vec<Dropped>,
    /// Rayon threads in this process.
    current: usize,
    /// This machine's [`cache_key`].
    key: String,
    /// What [`decide`] chose.
    decision: Decision,
}

impl ResolutionRecords {
    fn emit(self) {
        let Self {
            dropped,
            current,
            key,
            decision,
        } = self;
        warn_dropped_entries(&dropped);
        match decision {
            Decision::Cached(thresholds) => log::debug!(
                "using cached gate-parallel threshold {} qubit(s) for {current} thread(s) \
                 ({}; cache key {key:?})",
                lone_run_threshold(&thresholds),
                describe_windows(&thresholds)
            ),
            // Routine on a shared node or shared $HOME: other thread counts,
            // nodes or builds are calibrated, this one is simply new. Informational only —
            // no warnable fallback, so the bindings raise no Python warning for it.
            Decision::SizeUncalibrated => log::info!(
                "no gate-parallel calibration cached for {current} thread(s) on this \
                 hardware, CPU allotment and build (cache key {key:?}; other keys are \
                 calibrated); using the default \
                 threshold {DEFAULT_PARALLEL_THRESHOLD}. Run \
                 polypus.calibrate_parallel_threshold() to tune this one too (visible only \
                 with a log sink: polypus.init_logger() or polypus.log_to_python())."
            ),
            Decision::Fallback(FallbackReason::HardwareChanged { cached_threads }) => log::warn!(
                "gate-parallel calibration was made for {cached_threads} thread(s) but \
                 this machine has {current}; using the default threshold \
                 {DEFAULT_PARALLEL_THRESHOLD}. Recalibrate with \
                 polypus.calibrate_parallel_threshold(force=True)."
            ),
            Decision::Fallback(FallbackReason::NotCalibrated) => log::warn!(
                "no gate-parallel calibration cached; using the default threshold \
                 {DEFAULT_PARALLEL_THRESHOLD}. Run install.sh or \
                 polypus.calibrate_parallel_threshold() to tune it for this machine \
                 (visible only with a log sink: polypus.init_logger() or \
                 polypus.log_to_python())."
            ),
        }
    }
}

/// Read the cache and decide the threshold, without logging: [`resolution`]
/// runs this inside its one-time initialiser and emits the records after.
fn resolve() -> (Resolution, ResolutionRecords) {
    let current = rayon::current_num_threads();
    let key = hardware_key(current);
    let (cache, dropped) = match cache_file() {
        Some(path) => read_cache_quietly(&path),
        None => (None, Vec::new()),
    };
    let decision = decide(cache, &key);
    let resolved = match &decision {
        Decision::Cached(thresholds) => Resolution {
            threshold: lone_run_threshold(thresholds),
            windows: Some((current, thresholds.clone())),
            fallback: None,
        },
        Decision::SizeUncalibrated => Resolution {
            threshold: DEFAULT_PARALLEL_THRESHOLD,
            windows: None,
            fallback: None,
        },
        Decision::Fallback(reason) => Resolution {
            threshold: DEFAULT_PARALLEL_THRESHOLD,
            windows: None,
            fallback: Some(*reason),
        },
    };
    let records = ResolutionRecords {
        dropped,
        current,
        key,
        decision,
    };
    (resolved, records)
}

/// Threshold the default [`StatevectorSimulator`](crate::StatevectorSimulator)
/// uses, resolved **once per process** and memoised (see [`resolution`]).
pub(crate) fn resolve_threshold() -> usize {
    effective_threshold(resolution().threshold)
}

/// The gate-parallel threshold for each simulation in a window of `window_len`
/// runs that share a rayon pool of `threads` threads in one `par_iter`, as the
/// native backend runs them (issue #593), or `None` when this process has no
/// calibrated thresholds for its windows.
///
/// It reads the cache entry of the same once-per-process resolution as the
/// default simulator's threshold ([`StatevectorSimulator::new`](crate::StatevectorSimulator::new)),
/// so the two always come from one read. With that entry:
/// * `window_len ≥ threads` → `Some(usize::MAX)`: the sequential kernels, the
///   window's `par_iter` alone fills the pool. A `window_len` of `0` counts as
///   `1`, so with a one-thread pool a lone run gets `usize::MAX` too;
/// * otherwise → `Some` of the threshold calibrated for the smallest window
///   size at least `window_len`, or of the largest calibrated size when
///   `window_len` is above them all, with *never* as `usize::MAX`
///   (see [`CalibrationResult::parallel_threshold`]).
///
/// `None` when the process resolved to the static default (no cache entry for
/// this machine, see [`resolved_fallback_reason`]), and when `threads` is not
/// the thread count the entry was calibrated for (a call from inside a pool of
/// another size): the caller then applies its own rule.
pub fn window_parallel_threshold(window_len: usize, threads: usize) -> Option<usize> {
    let (calibrated_threads, thresholds) = resolution().windows.as_ref()?;
    window_threshold_in(thresholds, *calibrated_threads, window_len, threads)
}

/// [`window_parallel_threshold`] over an explicit entry, calibrated for
/// `calibrated_threads` threads. Pure, so the rounding is unit-tested directly.
fn window_threshold_in(
    thresholds: &WindowThresholds,
    calibrated_threads: usize,
    window_len: usize,
    threads: usize,
) -> Option<usize> {
    if threads != calibrated_threads {
        return None;
    }
    let window = window_len.max(1);
    if window >= threads {
        return Some(usize::MAX);
    }
    let (_, &threshold) = thresholds
        .range(window..)
        .next()
        .or_else(|| thresholds.iter().next_back())?;
    Some(effective_threshold(threshold))
}

/// Why the process-wide threshold fell back to the static default in a way worth
/// surfacing, or `None` when there is nothing to warn about — either a cache
/// entry valid for this hardware and thread count, or the routine case where
/// other thread counts or nodes are calibrated but not this one (informational
/// only).
///
/// Shares the same once-per-process resolution as `resolve_threshold` (reading
/// it here triggers that resolution if it has not happened yet), so the reason
/// always matches the threshold actually in force. Intended for the `polypus`
/// bindings, which turn a `Some(..)` into a default-visible Python warning.
pub fn resolved_fallback_reason() -> Option<FallbackReason> {
    resolution().fallback
}

/// The thresholds to reuse without measuring, or `None` if a fresh measurement
/// is required. Reuse is per [`cache_key`]: only the entry calibrated for
/// `current_key` counts as a hit, so a new job size on an already-calibrated
/// node — or a node another one calibrated beside on a shared `$HOME` —
/// recalibrates just that key. An entry that lacks any window size a pool of
/// `threads` threads calibrates ([`calibrated_window_sizes`]; e.g. one of them
/// was dropped as out of range) is measured again too. Pure, so the
/// `force`/reuse logic is unit-tested directly.
fn threshold_to_reuse(
    force: bool,
    cache: Option<CachedCalibration>,
    current_key: &str,
    threads: usize,
) -> Option<WindowThresholds> {
    if force {
        return None;
    }
    let thresholds = cache?.entries.remove(current_key)?;
    calibrated_window_sizes(threads)
        .iter()
        .all(|window| thresholds.contains_key(window))
        .then_some(thresholds)
}

/// Calibrate if needed and persist the result — the entry point behind
/// `polypus.calibrate_parallel_threshold(force=...)` and `install.sh`.
///
/// With `force = false` a cache entry already valid for the current hardware and
/// thread count, holding every window size this pool calibrates, is reused
/// as-is: nothing is measured and `duration` is zero. Otherwise the thresholds
/// of every window size are measured (see "Window sizes" in the module docs)
/// and merged into the cache — the freshly
/// measured key's entry is inserted or updated while every other key's entry is
/// preserved (see `merged_cache`), so calibrating one job size or node never
/// drops another's, even when several processes calibrate at once (the merge is
/// lock-protected and the write atomic, see `persist_entry`). The outcome
/// reports the lone run's threshold, and `duration` the time every window size
/// took. This runs on
/// whichever process calls it, including a secondary MPI/SLURM rank: skipping
/// those is the job of the *implicit* auto-calibration the `polypus` bindings
/// run before the first native simulation of a process
/// (`bindings/calibration.rs`), not of this explicit entry point. A cache that
/// cannot be written (read-only filesystem, container,
/// CI) is **not** an error: the measured threshold is still returned, with
/// `cache_written = false`, so this process runs calibrated even though the next
/// one will not benefit.
///
/// Intended to run **before any simulation** — e.g. the first line of a SLURM
/// script — because the per-process resolver (`resolve_threshold`) reads the
/// cache once and memoises it, so a calibration performed after the first
/// simulator is built will only be picked up by later processes.
pub fn calibrate_and_cache(force: bool) -> CalibrationOutcome {
    let current = rayon::current_num_threads();
    let cache_path = cache_file().map(|p| p.display().to_string());

    if let Some(thresholds) =
        threshold_to_reuse(force, read_cache(), &hardware_key(current), current)
    {
        return CalibrationOutcome {
            threshold: lone_run_threshold(&thresholds),
            num_threads: current,
            duration: Duration::ZERO,
            reused_cache: true,
            cache_path,
            cache_written: false,
        };
    }

    let (thresholds, num_threads, duration) = calibrate_windows();
    let threshold = lone_run_threshold(&thresholds);
    // Re-read and merge under the cache lock so this key's entry is updated in
    // place without clobbering the thresholds calibrated for other thread counts
    // or nodes — including ones another process wrote while we were measuring.
    let key = hardware_key(num_threads);
    let cache_written = match cache_file() {
        Some(path) => match persist_entry(&path, key, thresholds, LOCK_TIMEOUT) {
            Ok(()) => true,
            Err(e) => {
                log::warn!(
                    "could not persist gate-parallel calibration to {}: {e}",
                    path.display()
                );
                false
            }
        },
        None => {
            log::warn!(
                "no cache directory (set XDG_CACHE_HOME, LOCALAPPDATA on Windows, or HOME) \
                 to persist gate-parallel calibration; this process is calibrated but the \
                 result was not saved"
            );
            false
        }
    };

    CalibrationOutcome {
        threshold,
        num_threads,
        duration,
        reused_cache: false,
        cache_path,
        cache_written,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The thresholds of an entry calibrated for a lone run only (a pool of one
    /// or two threads): `{1: threshold}`.
    fn lone(threshold: usize) -> WindowThresholds {
        WindowThresholds::from([(1, threshold)])
    }

    /// Build a cache from `(key, threshold)` entries of lone-run thresholds
    /// ([`lone`]) — the on-disk map, spelled out for a test.
    fn cached(entries: &[(&str, usize)]) -> CachedCalibration {
        CachedCalibration {
            schema: CACHE_SCHEMA,
            entries: entries
                .iter()
                .map(|&(k, t)| (k.to_owned(), lone(t)))
                .collect(),
        }
    }

    /// A distinct-ish valid threshold per `i`, for tests that only need the
    /// value as a payload (read-back drops out-of-range ones, see #353).
    fn valid_threshold(i: usize) -> usize {
        MIN_CACHED_THRESHOLD + i % (PARALLELISM_DISABLED - MIN_CACHED_THRESHOLD + 1)
    }

    /// Two fingerprinted keys with the *same* thread count on different CPUs —
    /// the heterogeneous shared-`$HOME` pair the key must keep apart — in the
    /// `schema = 4` shape [`cache_key`] gives them.
    const XEON_8: &str =
        "8|cpus=8|Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz|49152 KB|2|code=0123456789abcdef";
    const EPYC_8: &str = "8|cpus=8|AMD EPYC 7763 64-Core Processor|512 KB|2|code=0123456789abcdef";
    const XEON_32: &str =
        "32|cpus=32|Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz|49152 KB|2|code=0123456789abcdef";

    /// Two code fingerprints, as `build.rs` writes them: two builds of the
    /// simulator whose sources differ.
    const CODE_A: &str = "0123456789abcdef";
    const CODE_B: &str = "fedcba9876543210";

    /// The sources `build.rs` fingerprints, in its order — written out again
    /// here rather than shared, so the test notices when the two lists drift.
    const FINGERPRINTED_SOURCES: [&str; 3] =
        ["src/calibration.rs", "src/kernels.rs", "src/statevector.rs"];

    /// A two-socket x86 `/proc/cpuinfo` excerpt (two logical CPUs shown, one per
    /// socket), with the kernel's padding kept verbatim.
    const CPUINFO_X86_2S: &str = "\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz
cache size\t: 49152 KB
physical id\t: 0
core id\t\t: 0

processor\t: 1
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz
cache size\t: 49152 KB
physical id\t: 1
core id\t\t: 0
";

    /// A unique temp directory per test/process, so the disk tests never collide
    /// with each other or with the real user cache.
    fn temp_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("polypus-cal-{tag}-{}", std::process::id()))
    }

    #[test]
    fn select_threshold_picks_smallest_size_that_wins_by_margin() {
        // Parallel loses at 10/12, then wins comfortably from 14 up.
        let timings = vec![
            SizeTiming {
                n: 10,
                seq_ns: 100.0,
                par_ns: 120.0,
            },
            SizeTiming {
                n: 12,
                seq_ns: 100.0,
                par_ns: 105.0,
            },
            SizeTiming {
                n: 14,
                seq_ns: 100.0,
                par_ns: 50.0,
            },
            SizeTiming {
                n: 16,
                seq_ns: 100.0,
                par_ns: 25.0,
            },
            SizeTiming {
                n: 18,
                seq_ns: 100.0,
                par_ns: 20.0,
            },
        ];
        assert_eq!(select_threshold(&timings), 14);
    }

    #[test]
    fn select_threshold_requires_a_comfortable_margin_not_a_tie() {
        // A win below the 15% margin (here ~10% faster) must NOT latch
        // parallelism on: it would not pay for the pool overhead with headroom.
        let timings = vec![SizeTiming {
            n: 10,
            seq_ns: 100.0,
            par_ns: 91.0,
        }];
        assert_eq!(select_threshold(&timings), PARALLELISM_DISABLED);
    }

    #[test]
    fn select_threshold_latches_just_past_the_margin() {
        // A win just *past* the 15% margin (here ~16.6% faster) does latch: this
        // pins the tighter margin down from the winning side, complementing the
        // near-tie test above.
        let timings = vec![SizeTiming {
            n: 12,
            seq_ns: 100.0,
            par_ns: 85.0,
        }];
        assert_eq!(select_threshold(&timings), 12);
    }

    #[test]
    fn median_threshold_returns_the_middle_session_decision() {
        // Odd count: the median is one real session's choice, order-independent.
        assert_eq!(median_threshold(&mut [12, 18, 14]), 14);
        assert_eq!(median_threshold(&mut [14, 12, 18]), 14);
        // Unanimous sessions return that value.
        assert_eq!(median_threshold(&mut [16, 16, 16]), 16);
        // A single dissenting session (e.g. one that disabled parallelism) is
        // outvoted by the two that agreed.
        assert_eq!(median_threshold(&mut [12, 12, PARALLELISM_DISABLED]), 12);
    }

    #[test]
    fn select_threshold_disables_when_parallel_never_wins() {
        let timings: Vec<SizeTiming> = CALIBRATION_SIZES
            .iter()
            .map(|&n| SizeTiming {
                n,
                seq_ns: 100.0,
                par_ns: 130.0,
            })
            .collect();
        assert_eq!(select_threshold(&timings), PARALLELISM_DISABLED);
    }

    #[test]
    fn decide_uses_the_entry_for_the_current_key() {
        let cache = cached(&[(XEON_8, 16), (XEON_32, 18)]);
        // A key with an entry uses it.
        assert_eq!(
            decide(Some(cache.clone()), XEON_8),
            Decision::Cached(lone(16))
        );
        assert_eq!(
            decide(Some(cache.clone()), XEON_32),
            Decision::Cached(lone(18))
        );
        // A key absent from a populated cache — here the same thread count on
        // *different hardware* — is the routine size-uncalibrated case, NOT a
        // warnable fallback, and never borrows the other CPU's threshold.
        assert_eq!(decide(Some(cache), EPYC_8), Decision::SizeUncalibrated);
        // A cache with no entries at all, and no cache at all, are both the
        // serious "never calibrated" fallback.
        assert_eq!(
            decide(Some(cached(&[])), XEON_8),
            Decision::Fallback(FallbackReason::NotCalibrated)
        );
        assert_eq!(
            decide(None, XEON_8),
            Decision::Fallback(FallbackReason::NotCalibrated)
        );
    }

    #[test]
    fn reuse_requires_no_force_and_an_entry_for_the_current_key() {
        let cache = cached(&[(XEON_8, 14)]);
        // force=True always recalibrates, even with a perfectly valid entry.
        assert_eq!(
            threshold_to_reuse(true, Some(cache.clone()), XEON_8, 1),
            None
        );
        // An entry for the current key reuses without measuring.
        assert_eq!(
            threshold_to_reuse(false, Some(cache.clone()), XEON_8, 1),
            Some(lone(14))
        );
        // A thread count without an entry recalibrates (only that size) ...
        assert_eq!(
            threshold_to_reuse(false, Some(cache.clone()), XEON_32, 1),
            None
        );
        // ... and so does the same thread count on different hardware.
        assert_eq!(threshold_to_reuse(false, Some(cache), EPYC_8, 1), None);
        // No cache recalibrates.
        assert_eq!(threshold_to_reuse(false, None, XEON_8, 1), None);
    }

    #[test]
    fn merged_cache_updates_one_entry_and_preserves_the_rest() {
        // Calibrating key B must not drop the entry calibrated for A: calibrate
        // A (8 threads on a Xeon → 16), then B (8 threads on an EPYC → 18, the
        // clobbering pair under the old thread-count-only key), and confirm both.
        let after_a = merged_cache(None, XEON_8.to_owned(), lone(16));
        let after_b = merged_cache(Some(after_a), EPYC_8.to_owned(), lone(18));
        assert_eq!(
            decide(Some(after_b.clone()), XEON_8),
            Decision::Cached(lone(16))
        );
        assert_eq!(
            decide(Some(after_b.clone()), EPYC_8),
            Decision::Cached(lone(18))
        );

        // Recalibrating A (force, same key) updates only A's entry and leaves B
        // untouched.
        let after_a_again = merged_cache(Some(after_b), XEON_8.to_owned(), lone(20));
        assert_eq!(
            decide(Some(after_a_again.clone()), XEON_8),
            Decision::Cached(lone(20))
        );
        assert_eq!(
            decide(Some(after_a_again), EPYC_8),
            Decision::Cached(lone(18))
        );
    }

    #[test]
    fn merged_cache_starts_fresh_from_an_unreadable_or_absent_cache() {
        // A `None` (absent, or an incompatible older schema `read_cache` rejected)
        // yields a single-entry map, never an error and never a lost write.
        let fresh = merged_cache(None, XEON_8.to_owned(), lone(16));
        assert_eq!(decide(Some(fresh), XEON_8), Decision::Cached(lone(16)));
    }

    #[test]
    fn cache_key_qualifies_the_thread_count_with_the_cpu_fingerprint() {
        assert_eq!(
            cache_key(8, Some(8), Some("cpu A|1 KB|1"), CODE_A),
            "8|cpus=8|cpu A|1 KB|1|code=0123456789abcdef"
        );
        // Same thread count, different hardware ⇒ different keys: the
        // acceptance criterion the schema-3 key existed for.
        assert_ne!(
            cache_key(8, Some(8), Some("cpu A|1 KB|1"), CODE_A),
            cache_key(8, Some(8), Some("cpu B|1 KB|1"), CODE_A)
        );
        // Same hardware, different thread count ⇒ different keys, as before.
        assert_ne!(
            cache_key(8, Some(8), Some("cpu A|1 KB|1"), CODE_A),
            cache_key(32, Some(8), Some("cpu A|1 KB|1"), CODE_A)
        );
    }

    #[test]
    fn cache_key_separates_allowed_cpu_counts() {
        // Issue #593: 16 rayon threads on 16 CPUs and on 64 CPUs are different
        // machines for the crossover, so they must not share an entry.
        let on_16 = cache_key(16, Some(16), Some("cpu A|1 KB|1"), CODE_A);
        let on_64 = cache_key(16, Some(64), Some("cpu A|1 KB|1"), CODE_A);
        assert_ne!(on_16, on_64);
        assert_eq!(on_16, "16|cpus=16|cpu A|1 KB|1|code=0123456789abcdef");
        assert_eq!(on_64, "16|cpus=64|cpu A|1 KB|1|code=0123456789abcdef");
        // Without a CPU fingerprint the count still tells them apart.
        assert_ne!(
            cache_key(16, Some(16), None, CODE_A),
            cache_key(16, Some(64), None, CODE_A)
        );
        // An unknown count leaves the segment out, never an error.
        assert_eq!(
            cache_key(16, None, Some("cpu A|1 KB|1"), CODE_A),
            "16|cpu A|1 KB|1|code=0123456789abcdef"
        );
    }

    #[test]
    fn cache_key_separates_code_fingerprints() {
        // Issue #593: two builds of the simulator never share an entry ...
        assert_ne!(
            cache_key(8, Some(8), Some("cpu A|1 KB|1"), CODE_A),
            cache_key(8, Some(8), Some("cpu A|1 KB|1"), CODE_B)
        );
        // ... and the code fingerprint is there whatever else is unknown: with
        // neither /proc/cpuinfo nor a CPU count (the bare thread count was the
        // whole key before), the key is the thread count plus the build.
        assert_eq!(cache_key(8, None, None, CODE_A), "8|code=0123456789abcdef");
        assert_ne!(
            cache_key(8, None, None, CODE_A),
            cache_key(8, None, None, CODE_B)
        );
        assert_eq!(
            cache_key(8, Some(8), None, CODE_B),
            "8|cpus=8|code=fedcba9876543210"
        );
    }

    #[test]
    fn hardware_key_carries_this_process_cpu_count_and_build() {
        // The key the cache really uses, not the pure `cache_key`: it must carry
        // this process's allowed CPU count and the fingerprint `build.rs` made.
        let key = hardware_key(8);
        assert!(key.ends_with(&format!("|code={CODE_FINGERPRINT}")), "{key}");
        if let Ok(n) = std::thread::available_parallelism() {
            assert!(key.starts_with(&format!("8|cpus={n}")), "{key}");
        }
    }

    #[test]
    fn an_entry_from_another_build_is_not_reused() {
        // The phase-1 finding of issue #593: an entry calibrated by an earlier
        // build was reused for ever. Same machine, same allotment, other code.
        let key_a = cache_key(16, Some(16), Some("cpu A|1 KB|1"), CODE_A);
        let key_b = cache_key(16, Some(16), Some("cpu A|1 KB|1"), CODE_B);
        let cache = cached(&[(&key_a, 12)]);
        // The new build finds no entry for itself: it runs on the default and
        // its auto-calibration measures instead of reusing the old 12 ...
        assert_eq!(
            decide(Some(cache.clone()), &key_b),
            Decision::SizeUncalibrated
        );
        assert_eq!(
            threshold_to_reuse(false, Some(cache.clone()), &key_b, 1),
            None
        );
        // ... while the build that measured it still uses it.
        assert_eq!(
            decide(Some(cache.clone()), &key_a),
            Decision::Cached(lone(12))
        );
        assert_eq!(
            threshold_to_reuse(false, Some(cache), &key_a, 1),
            Some(lone(12))
        );
    }

    #[test]
    fn code_fingerprint_matches_the_sources_it_was_built_from() {
        // `build.rs` and this test must hash the same files in the same order:
        // recompute the fingerprint from the sources on disk with the shared
        // function and compare it with the one the crate was built with.
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let contents: Vec<Vec<u8>> = FINGERPRINTED_SOURCES
            .iter()
            .map(|path| std::fs::read(root.join(path)).expect("the crate's sources are readable"))
            .collect();
        let files: Vec<(&str, &[u8])> = FINGERPRINTED_SOURCES
            .iter()
            .zip(&contents)
            .map(|(path, bytes)| (*path, bytes.as_slice()))
            .collect();
        let recomputed =
            code_fingerprint::code_fingerprint(&files, env!("POLYPUS_SIM_BUILD_OPT_LEVEL"));
        assert_eq!(recomputed, CODE_FINGERPRINT);
        // The shape `cache_key` documents: 16 lowercase hex digits.
        assert_eq!(CODE_FINGERPRINT.len(), 16);
        assert!(CODE_FINGERPRINT
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    }

    #[test]
    fn code_fingerprint_changes_with_each_input() {
        use code_fingerprint::{code_fingerprint, fnv1a_64};
        // Reference vectors of 64-bit FNV-1a, checked against an independent
        // implementation.
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);

        // Two files `a.rs` and `b.rs` with the given contents.
        let two =
            |a: &[u8], b: &[u8], opt: &str| code_fingerprint(&[("a.rs", a), ("b.rs", b)], opt);
        let base = two(b"abc", b"def", "3");
        assert_eq!(base.len(), 16);
        // A changed byte in either file.
        assert_ne!(base, two(b"abd", b"def", "3"));
        assert_ne!(base, two(b"abc", b"deg", "3"));
        // A byte moved from one file to the next: same concatenation, other files.
        assert_ne!(base, two(b"ab", b"cdef", "3"));
        // Bytes moved across a field boundary, here from a file's contents into
        // the next file's path: without the length prefixes both would hash the
        // same stream, `a.rs abcb .rs def 3`.
        assert_ne!(
            base,
            code_fingerprint(&[("a.rs", b"abcb"), (".rs", b"def")], "3")
        );
        // A renamed file.
        assert_ne!(
            base,
            code_fingerprint(&[("c.rs", b"abc"), ("b.rs", b"def")], "3")
        );
        // Another optimisation level (a debug build against a release one).
        assert_ne!(base, two(b"abc", b"def", "0"));
        // And the same inputs, the same fingerprint.
        assert_eq!(base, two(b"abc", b"def", "3"));
    }

    #[test]
    fn parse_cpuinfo_reads_model_cache_and_socket_count() {
        // Padding collapsed, one model/cache taken, two distinct physical ids.
        assert_eq!(
            parse_cpuinfo(CPUINFO_X86_2S).as_deref(),
            Some("Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz|49152 KB|2")
        );
        // One socket reporting many logical CPUs still counts as one socket.
        let one_socket = CPUINFO_X86_2S.replace("physical id\t: 1", "physical id\t: 0");
        assert_eq!(
            parse_cpuinfo(&one_socket).as_deref(),
            Some("Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz|49152 KB|1")
        );
    }

    #[test]
    fn parse_cpuinfo_tells_different_cpus_apart() {
        let epyc = CPUINFO_X86_2S
            .replace(
                "Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz",
                "AMD EPYC 7763 64-Core Processor",
            )
            .replace("49152 KB", "512 KB");
        assert_ne!(parse_cpuinfo(CPUINFO_X86_2S), parse_cpuinfo(&epyc));
    }

    #[test]
    fn parse_cpuinfo_falls_back_to_arm_implementer_and_part() {
        // aarch64 kernels commonly print no `model name`, `cache size` or
        // `physical id`: the core design (implementer:part) identifies it.
        let arm = "processor\t: 0\nBogoMIPS\t: 50.00\nCPU implementer\t: 0x41\n\
                   CPU architecture: 8\nCPU variant\t: 0x3\nCPU part\t: 0xd0c\n";
        assert_eq!(parse_cpuinfo(arm).as_deref(), Some("arm 0x41:0xd0c|?|0"));
    }

    #[test]
    fn parse_cpuinfo_returns_none_when_nothing_identifies_the_cpu() {
        // Empty, or nothing recognisable: no fingerprint, so the key degrades to
        // the thread count instead of lumping every unknown machine together.
        assert_eq!(parse_cpuinfo(""), None);
        assert_eq!(parse_cpuinfo("processor\t: 0\nflags\t: fpu vme\n"), None);
    }

    #[test]
    fn parse_cpuinfo_cannot_forge_the_key_separator() {
        // A `|` inside a field must not shift the key's components.
        let text = "model name\t: weird | cpu\ncache size\t: 1 KB\nphysical id\t: 0\n";
        assert_eq!(parse_cpuinfo(text).as_deref(), Some("weird / cpu|1 KB|1"));
    }

    /// An environment lookup over fixed `(name, value)` pairs, for
    /// [`cache_dir_from`]; the process environment is never read or changed.
    fn env_of<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| OsString::from(value))
        }
    }

    const XDG: &str = "/var/empty/xdg";
    const LOCAL: &str = r"C:\Users\u\AppData\Local";
    const HOME: &str = "/var/empty/h";

    fn home_cache() -> PathBuf {
        PathBuf::from(HOME).join(".cache").join("polypus")
    }

    #[test]
    fn cache_dir_on_windows_uses_localappdata() {
        let only_local = [("LOCALAPPDATA", LOCAL)];
        assert_eq!(
            cache_dir_from(true, env_of(&only_local)),
            Some(PathBuf::from(LOCAL).join("polypus"))
        );
    }

    #[test]
    fn cache_dir_on_windows_prefers_localappdata_to_home() {
        // Git Bash defines HOME and PowerShell does not: the cache must not move
        // with the shell.
        let both = [("HOME", HOME), ("LOCALAPPDATA", LOCAL)];
        assert_eq!(
            cache_dir_from(true, env_of(&both)),
            Some(PathBuf::from(LOCAL).join("polypus"))
        );
    }

    #[test]
    fn cache_dir_on_windows_still_prefers_xdg_cache_home() {
        let all = [
            ("XDG_CACHE_HOME", XDG),
            ("LOCALAPPDATA", LOCAL),
            ("HOME", HOME),
        ];
        assert_eq!(
            cache_dir_from(true, env_of(&all)),
            Some(PathBuf::from(XDG).join("polypus"))
        );
    }

    #[test]
    fn cache_dir_on_windows_skips_an_empty_localappdata() {
        let empty_local = [("LOCALAPPDATA", ""), ("HOME", HOME)];
        assert_eq!(
            cache_dir_from(true, env_of(&empty_local)),
            Some(home_cache())
        );
    }

    #[test]
    fn cache_dir_outside_windows_ignores_localappdata() {
        let both = [("LOCALAPPDATA", LOCAL), ("HOME", HOME)];
        assert_eq!(cache_dir_from(false, env_of(&both)), Some(home_cache()));
        let only_local = [("LOCALAPPDATA", LOCAL)];
        assert_eq!(cache_dir_from(false, env_of(&only_local)), None);
    }

    #[test]
    fn cache_dir_outside_windows_prefers_a_non_empty_xdg_cache_home() {
        let both = [("XDG_CACHE_HOME", XDG), ("HOME", HOME)];
        assert_eq!(
            cache_dir_from(false, env_of(&both)),
            Some(PathBuf::from(XDG).join("polypus"))
        );
        let empty_xdg = [("XDG_CACHE_HOME", ""), ("HOME", HOME)];
        assert_eq!(
            cache_dir_from(false, env_of(&empty_xdg)),
            Some(home_cache())
        );
        assert_eq!(cache_dir_from(false, env_of(&[])), None);
    }

    #[test]
    fn cache_round_trips_through_disk() {
        let dir = temp_dir("roundtrip");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        let original = cached(&[(XEON_32, 16), (XEON_8, 14), ("8", 12)]);
        write_cache_to(&path, &original).expect("temp dir is writable");
        let read = read_cache_from(&path).expect("just-written cache parses");
        assert_eq!(read, original);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_cache_is_a_rename_that_leaves_no_temp_file() {
        // Overwriting an existing cache goes through a temp file + rename: the
        // result is the new content, and no `.tmp` sibling is left behind.
        let dir = temp_dir("atomic");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        write_cache_to(&path, &cached(&[(XEON_8, 14)])).expect("temp dir is writable");
        write_cache_to(&path, &cached(&[(XEON_8, 16)])).expect("temp dir is writable");
        assert_eq!(read_cache_from(&path), Some(cached(&[(XEON_8, 16)])));
        let names: Vec<String> = std::fs::read_dir(&dir)
            .expect("temp dir is readable")
            .map(|e| {
                e.expect("dir entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(names, vec!["parallel_threshold.json".to_owned()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_cache_rejects_wrong_schema() {
        let dir = temp_dir("schema");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, br#"{"schema":999,"entries":{"8":14}}"#).unwrap();
        assert_eq!(read_cache_from(&path), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_cache_treats_the_old_flat_schema_as_absent() {
        // A `schema = 1` file (the pre-map flat layout) must be treated as absent,
        // not migrated and not an error: the worst case is one ~1s recalibration
        // of the current size. Both the schema guard and the shape mismatch reject
        // it; either way the result is `None`.
        let dir = temp_dir("flat-schema");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, br#"{"schema":1,"threshold":18,"num_threads":32}"#).unwrap();
        assert_eq!(read_cache_from(&path), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_cache_treats_the_hardware_keyed_schema_3_as_absent() {
        // A `schema = 3` file has the same JSON shape and valid entries, but its
        // keys say nothing about the build that measured them (issue #593), so
        // it is treated as absent: one recalibration, never a stale reuse.
        let dir = temp_dir("schema-3");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            br#"{"schema":3,"entries":{"16|Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz|49152 KB|2":12,"8":14}}"#,
        )
        .unwrap();
        assert_eq!(read_cache_from(&path), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_cache_treats_the_thread_count_only_schema_as_absent() {
        // A `schema = 2` file has the same JSON shape but keys by thread count
        // alone, so its entries may be another node's: treated as absent (one
        // recalibration), never trusted under the hardware-qualified meaning.
        let dir = temp_dir("schema-2");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, br#"{"schema":2,"entries":{"8":14,"32":18}}"#).unwrap();
        assert_eq!(read_cache_from(&path), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_cache_drops_out_of_range_thresholds() {
        // #353: a tampered or corrupt entry (`0` would force the parallel path
        // at every size) is a miss for its key; valid neighbours survive.
        let dir = temp_dir("out-of-range");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        let json = format!(
            r#"{{"schema":{CACHE_SCHEMA},"entries":{{"{XEON_8}":{{"1":0}},"{EPYC_8}":{{"1":1}},"{XEON_32}":{{"1":16}},"64":{{"1":{}}},"128":{{"1":{}}}}}}}"#,
            PARALLELISM_DISABLED,
            PARALLELISM_DISABLED + 1
        );
        std::fs::write(&path, json).unwrap();
        let cache = read_cache_from(&path).expect("the file itself is well formed");
        assert_eq!(
            cache,
            cached(&[(XEON_32, 16), ("64", PARALLELISM_DISABLED)])
        );
        // The dropped key resolves as uncalibrated, never as the bad value.
        assert_eq!(
            decide(Some(cache.clone()), XEON_8),
            Decision::SizeUncalibrated
        );
        assert_eq!(threshold_to_reuse(false, Some(cache), XEON_8, 1), None);

        // A file holding only bad entries is the "never calibrated" fallback.
        std::fs::write(
            &path,
            format!(r#"{{"schema":{CACHE_SCHEMA},"entries":{{"{XEON_8}":{{"1":0}}}}}}"#),
        )
        .unwrap();
        assert_eq!(
            decide(read_cache_from(&path), XEON_8),
            Decision::Fallback(FallbackReason::NotCalibrated)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_existing_cache_s_disabled_sentinel_still_disables_parallelism_428() {
        // Caches written while the qubit ceiling was 30 store "disabled" as 31
        // (`MAX_QUBITS + 1` then). Raising the ceiling must not turn that into
        // "parallel from 31 qubits on": the stored value is pinned …
        assert_eq!(PARALLELISM_DISABLED, 31);
        let dir = temp_dir("disabled-sentinel-428");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            format!(
                r#"{{"schema":{CACHE_SCHEMA},"entries":{{"{XEON_8}":{{"1":31}},"{XEON_32}":{{"1":16}}}}}}"#
            ),
        )
        .unwrap();
        let cache = read_cache_from(&path).expect("an old cache is still read");
        assert_eq!(
            decide(Some(cache.clone()), XEON_8),
            Decision::Cached(lone(31))
        );
        assert_eq!(decide(Some(cache), XEON_32), Decision::Cached(lone(16)));
        // … and a simulator never reaches it, whatever the ceiling.
        assert_eq!(effective_threshold(31), usize::MAX);
        assert!(effective_threshold(31) > crate::MAX_QUBITS);
        // A real crossover is used as calibrated.
        assert_eq!(effective_threshold(16), 16);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Issue #428 review: the public results still report `31` for *never*,
    /// and fed straight into a simulator's `parallel_threshold` that would turn
    /// the parallel path on from 31 qubits. `parallel_threshold()` is the value
    /// to feed it instead.
    #[test]
    fn the_public_results_give_a_sentinel_free_threshold() {
        let result = |threshold| CalibrationResult {
            threshold,
            num_threads: 8,
            duration: Duration::ZERO,
        };
        let outcome = |threshold| CalibrationOutcome {
            threshold,
            num_threads: 8,
            duration: Duration::ZERO,
            reused_cache: false,
            cache_path: None,
            cache_written: false,
        };
        assert_eq!(
            result(PARALLELISM_DISABLED).parallel_threshold(),
            usize::MAX
        );
        assert_eq!(
            outcome(PARALLELISM_DISABLED).parallel_threshold(),
            usize::MAX
        );
        // A 31- to 40-qubit circuit stays on the sequential path.
        assert!(result(PARALLELISM_DISABLED).parallel_threshold() > crate::MAX_QUBITS);
        // A real crossover is passed through unchanged.
        assert_eq!(result(16).parallel_threshold(), 16);
        assert_eq!(outcome(16).parallel_threshold(), 16);
    }

    #[test]
    fn calibration_only_produces_valid_thresholds() {
        for &n in &CALIBRATION_SIZES {
            assert!(is_valid_threshold(n), "{n}");
        }
        assert!(is_valid_threshold(DEFAULT_PARALLEL_THRESHOLD));
        assert!(is_valid_threshold(PARALLELISM_DISABLED));
    }

    #[test]
    fn read_cache_tolerates_missing_and_garbage() {
        let missing = temp_dir("missing").join("none.json");
        assert_eq!(read_cache_from(&missing), None);

        let dir = temp_dir("garbage");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, b"not json at all").unwrap();
        assert_eq!(read_cache_from(&path), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_cache_errors_when_directory_is_unwritable() {
        // The parent is an existing *file*, so `create_dir_all` must fail: this
        // is the read-only-filesystem / container case, surfaced as an `Err`
        // (never a panic) that `calibrate_and_cache` turns into
        // `cache_written = false` — for the raw write (whose temp file cannot be
        // created in a missing directory) and the locked merge alike.
        let file = temp_dir("file");
        std::fs::write(&file, b"x").unwrap();
        let path = file.join("sub").join("parallel_threshold.json");
        assert!(write_cache_to(&path, &cached(&[(XEON_8, 14)])).is_err());
        assert!(persist_entry(&path, XEON_8.to_owned(), lone(14), LOCK_TIMEOUT).is_err());
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn persist_entry_merges_into_the_existing_cache() {
        let dir = temp_dir("persist");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        let path = dir.join("parallel_threshold.json");
        persist_entry(&path, XEON_8.to_owned(), lone(16), LOCK_TIMEOUT).expect("writable");
        persist_entry(&path, EPYC_8.to_owned(), lone(18), LOCK_TIMEOUT).expect("writable");
        assert_eq!(
            read_cache_from(&path),
            Some(cached(&[(XEON_8, 16), (EPYC_8, 18)]))
        );
        // The sibling lock file exists (and is never deleted) next to the cache.
        assert!(lock_path_for(&path).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lock_is_exclusive_and_times_out_instead_of_hanging() {
        // While one handle holds the lock, a second (independent open, as another
        // process would have) cannot take it and gives up after its timeout
        // rather than blocking forever; once released, it can.
        let dir = temp_dir("lock");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        std::fs::create_dir_all(&dir).unwrap();
        let lock = dir.join("parallel_threshold.json.lock");
        let held =
            acquire_cache_lock(&lock, LOCK_TIMEOUT, &mut SystemClock).expect("uncontended lock");
        let start = Instant::now();
        assert!(acquire_cache_lock(&lock, Duration::from_millis(50), &mut SystemClock).is_none());
        assert!(start.elapsed() >= Duration::from_millis(50));
        drop(held);
        assert!(acquire_cache_lock(&lock, LOCK_TIMEOUT, &mut SystemClock).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_entry_still_writes_when_the_lock_cannot_be_taken() {
        // A stuck lock (stale NFS lock, another writer wedged) must degrade to an
        // unlocked atomic write — the entry lands, the file stays whole — never a
        // hang and never a skipped write.
        let dir = temp_dir("stuck-lock");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        let _held = acquire_cache_lock(&lock_path_for(&path), LOCK_TIMEOUT, &mut SystemClock)
            .expect("lock");
        persist_entry(
            &path,
            XEON_8.to_owned(),
            lone(16),
            Duration::from_millis(20),
        )
        .expect("degraded write still succeeds");
        assert_eq!(read_cache_from(&path), Some(cached(&[(XEON_8, 16)])));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_writers_never_lose_an_entry_or_corrupt_the_file() {
        // The regression test for the lost-update race: two writers (independent
        // OS threads, each opening its own handles, as two SLURM ranks would)
        // hammer the *same* cache path, each merging its own distinct keys. With
        // an unlocked read-merge-write, both would read the same old map and the
        // last rename would drop the other's entry; under the lock every entry
        // must survive, and the file must parse after every step.
        const PER_WRITER: usize = 50;
        let dir = temp_dir("concurrent");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        let path = dir.join("parallel_threshold.json");
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            for writer in ["rank-a", "rank-b"] {
                let (path, barrier) = (&path, &barrier);
                s.spawn(move || {
                    barrier.wait();
                    for i in 0..PER_WRITER {
                        persist_entry(
                            path,
                            format!("{i}|{writer}"),
                            lone(valid_threshold(i)),
                            LOCK_TIMEOUT,
                        )
                        .expect("temp dir is writable");
                        assert!(
                            read_cache_from(path).is_some(),
                            "cache must parse after every write"
                        );
                    }
                });
            }
        });
        let cache = read_cache_from(&path).expect("final cache parses");
        assert_eq!(cache.entries.len(), 2 * PER_WRITER, "an entry was lost");
        for writer in ["rank-a", "rank-b"] {
            for i in 0..PER_WRITER {
                assert_eq!(
                    cache.entries.get(&format!("{i}|{writer}")),
                    Some(&lone(valid_threshold(i)))
                );
            }
        }
        // Every temp file was renamed away; only the cache and its lock remain.
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .expect("temp dir is readable")
            .map(|e| {
                e.expect("dir entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "parallel_threshold.json".to_owned(),
                "parallel_threshold.json.lock".to_owned()
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A [`LockClock`] whose time moves only when the waiter pauses: each poll
    /// advances it by exactly the pause, then runs `holder` with the time since
    /// the start, standing in for what the lock holder does meanwhile. The lock
    /// tests below run their holder on it rather than on a thread of its own: a
    /// holder thread descheduled past the waiter's timeout (a loaded CI runner, a
    /// stolen vCPU) is indistinguishable from a stale lock, so the waiter rightly
    /// gave up and the test failed at random. The lock and the cache are real;
    /// only the interleaving is scripted.
    struct ScriptedClock<F: FnMut(Duration)> {
        start: Instant,
        elapsed: Duration,
        holder: F,
    }

    impl<F: FnMut(Duration)> ScriptedClock<F> {
        fn new(holder: F) -> Self {
            Self {
                start: Instant::now(),
                elapsed: Duration::ZERO,
                holder,
            }
        }
    }

    impl<F: FnMut(Duration)> LockClock for ScriptedClock<F> {
        fn now(&self) -> Instant {
            self.start + self.elapsed
        }

        fn sleep(&mut self, pause: Duration) {
            self.elapsed += pause;
            (self.holder)(self.elapsed);
        }
    }

    #[test]
    fn waiter_waits_while_another_writer_keeps_making_progress() {
        // The regression test for the starved waiter: a live writer holds the
        // lock far longer than the waiter's timeout, but keeps rewriting the
        // cache the whole time — standing in for a queue of live writers, each
        // with a slow `sync_all`, that keep winning the lock ahead of the
        // waiter. The waiter's timeout means "no progress for this long",
        // so it must keep waiting and take the real lock. Under a plain elapsed
        // deadline it would give up after `lock_timeout`, write unlocked, and
        // the holder's next rewrite — built from its own snapshot — would erase
        // the waiter's key: the lost update the lock exists to prevent.
        const WAITER_KEY: &str = "waiter";
        let lock_timeout = Duration::from_millis(200);
        let holder_runs_for = 5 * lock_timeout;
        let rewrite_every = lock_timeout / 5;
        let dir = temp_dir("starved-waiter");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("parallel_threshold.json");
        write_cache_to(&path, &cached(&[("seed", 2)])).expect("temp dir is writable");
        let mut lock = Some(
            acquire_cache_lock(&lock_path_for(&path), LOCK_TIMEOUT, &mut SystemClock)
                .expect("uncontended lock"),
        );
        // One snapshot, as a real holder takes: every rewrite below is built from
        // it, so an entry added behind its back is dropped.
        let snapshot = read_cache_from(&path).expect("seed parses");
        let mut holder_keys = Vec::new();
        let mut clock = ScriptedClock::new(|now| {
            if lock.is_none() {
                return;
            }
            if now >= holder_runs_for {
                lock = None;
            } else if now >= rewrite_every * (holder_keys.len() as u32 + 1) {
                holder_keys.push(format!("holder-{}", holder_keys.len()));
                let mut next = snapshot.clone();
                for key in &holder_keys {
                    next.entries.insert(key.clone(), lone(2));
                }
                write_cache_to(&path, &next).expect("temp dir is writable");
            }
        });
        persist_entry_with(
            &path,
            WAITER_KEY.to_owned(),
            lone(7),
            lock_timeout,
            &mut clock,
        )
        .expect("temp dir is writable");
        let waited = clock.elapsed;
        assert!(
            lock.is_none(),
            "the waiter wrote without the lock while a live writer still held it"
        );
        assert!(
            waited > 2 * lock_timeout,
            "waiter returned after {waited:?}: it never waited past its timeout"
        );
        let cache = read_cache_from(&path).expect("final cache parses");
        assert_eq!(
            cache.entries.get(WAITER_KEY),
            Some(&lone(7)),
            "waiter's entry lost"
        );
        assert!(!holder_keys.is_empty());
        for key in &holder_keys {
            assert!(cache.entries.contains_key(key), "holder's {key} lost");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lock_goes_stale_a_timeout_after_the_last_progress() {
        // The boundary of "no progress": a holder writes for a while, then goes
        // silent while still holding the lock (a wedged writer, or one stuck on a
        // `sync_all` longer than the timeout — the documented limit). The waiter
        // must give up a timeout after the last write: no sooner, and no later
        // than the poll that first sees the deadline passed.
        let lock_timeout = Duration::from_millis(200);
        let progress_for = Duration::from_millis(300);
        let rewrite_every = lock_timeout / 5;
        let dir = temp_dir("stale-after-progress");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("parallel_threshold.json");
        let lock_path = lock_path_for(&path);
        let lock = acquire_cache_lock(&lock_path, LOCK_TIMEOUT, &mut SystemClock)
            .expect("uncontended lock");
        let mut rounds = 0u32;
        let mut last_write = None;
        let mut clock = ScriptedClock::new(|now| {
            // Silent once `progress_for` has passed, still holding the lock.
            if now < progress_for && now >= rewrite_every * (rounds + 1) {
                rounds += 1;
                let next = CachedCalibration {
                    schema: CACHE_SCHEMA,
                    entries: (0..rounds as usize)
                        .map(|i| (format!("holder-{i}"), lone(i)))
                        .collect(),
                };
                write_cache_to(&path, &next).expect("temp dir is writable");
                last_write = Some(now);
            }
        });
        let took_lock = acquire_cache_lock(&lock_path, lock_timeout, &mut clock).is_some();
        let gave_up_at = clock.elapsed;
        drop(lock);
        let last_write = last_write.expect("the holder wrote before going silent");
        assert!(
            !took_lock,
            "the lock was held throughout: the waiter must give up"
        );
        assert!(
            gave_up_at >= last_write + lock_timeout,
            "{}, short of its {lock_timeout:?} timeout",
            match gave_up_at.checked_sub(last_write) {
                Some(after) => format!("gave up {after:?} after the last write"),
                None => "gave up before the last write".to_owned(),
            }
        );
        assert!(
            gave_up_at <= last_write + lock_timeout + LOCK_POLL,
            "gave up {:?} after the last write: the deadline must restart from it, \
             not from anything later",
            gave_up_at - last_write
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_path_for_lock_inverts_lock_path_for() {
        for cache in [
            "/home/u/.cache/polypus/parallel_threshold.json",
            "relative/parallel_threshold.json",
            "/dir/.hidden",
            "/dir/no_extension",
        ] {
            let cache = Path::new(cache);
            assert_eq!(
                cache_path_for_lock(&lock_path_for(cache)).as_deref(),
                Some(cache)
            );
        }
        // Not a lock file name: nothing to watch.
        assert_eq!(cache_path_for_lock(Path::new("/dir/cache.json")), None);
        assert_eq!(cache_path_for_lock(Path::new("/dir/lock")), None);
        assert_eq!(cache_path_for_lock(Path::new("/dir/.lock")), None);
    }

    #[test]
    fn progress_stamp_changes_when_the_cache_appears_or_is_replaced() {
        let dir = temp_dir("progress-stamp");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("parallel_threshold.json");
        assert_eq!(progress_stamp(None), None);
        assert_eq!(progress_stamp(Some(&path)), None, "no file yet");
        write_cache_to(&path, &cached(&[(XEON_8, 16)])).expect("temp dir is writable");
        let first = progress_stamp(Some(&path));
        assert!(first.is_some(), "a file that appears is a change");
        assert_eq!(progress_stamp(Some(&path)), first, "stable while untouched");
        // A different length, so the change shows even where mtime is coarse.
        write_cache_to(&path, &cached(&[(XEON_8, 16), (EPYC_8, 18)]))
            .expect("temp dir is writable");
        let second = progress_stamp(Some(&path));
        assert!(second.is_some());
        assert_ne!(second, first, "a rewrite is a change");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reader_never_sees_a_half_written_cache() {
        // The regression test for reading the file mid-write: a writer rewrites
        // a multi-kilobyte cache over and over while a reader parses it as fast
        // as it can, taking no lock (as `read_cache_from` does not). With the old
        // truncate-then-write, the reader could see an empty or truncated file;
        // with temp file + rename, every read is a complete, valid cache.
        let dir = temp_dir("reader");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        let big = |t: usize| -> CachedCalibration {
            let mut c = cached(&[]);
            for i in 0..200 {
                c.entries
                    .insert(format!("{i}|{XEON_8}"), lone(valid_threshold(t)));
            }
            c
        };
        write_cache_to(&path, &big(0)).expect("temp dir is writable");
        let done = std::sync::atomic::AtomicBool::new(false);
        let reads = std::thread::scope(|s| {
            let reader = s.spawn(|| {
                let mut reads = 0usize;
                while !done.load(Ordering::Acquire) {
                    let bytes = std::fs::read(&path).expect("the cache always exists");
                    let parsed: Result<RawCache, _> = serde_json::from_slice(&bytes);
                    assert!(
                        parsed.is_ok(),
                        "reader saw a torn cache ({} bytes)",
                        bytes.len()
                    );
                    reads += 1;
                }
                reads
            });
            for t in 1..=200 {
                write_cache_to(&path, &big(t)).expect("temp dir is writable");
            }
            done.store(true, Ordering::Release);
            reader.join().expect("reader thread")
        });
        assert!(reads > 0, "the reader must actually have raced the writer");
        assert_eq!(read_cache_from(&path), Some(big(200)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- Window sizes (issue #593) ----

    /// A key for a 16-thread pool, whose entries hold window sizes 1, 2, 4 and 8.
    const XEON_16: &str =
        "16|cpus=16|Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz|49152 KB|2|code=0123456789abcdef";

    /// A `window → threshold` map, spelled out for a test.
    fn windows(pairs: &[(usize, usize)]) -> WindowThresholds {
        pairs.iter().copied().collect()
    }

    #[test]
    fn calibrated_window_sizes_are_one_and_the_powers_of_two_below_the_pool() {
        assert_eq!(calibrated_window_sizes(1), vec![1]);
        assert_eq!(calibrated_window_sizes(2), vec![1]);
        assert_eq!(calibrated_window_sizes(3), vec![1, 2]);
        assert_eq!(calibrated_window_sizes(12), vec![1, 2, 4, 8]);
        assert_eq!(calibrated_window_sizes(16), vec![1, 2, 4, 8]);
        assert_eq!(calibrated_window_sizes(17), vec![1, 2, 4, 8, 16]);
        // An absurd pool ends at the last power of two that fits, never wraps.
        let widest = calibrated_window_sizes(usize::MAX);
        assert_eq!(widest.last(), Some(&(1usize << (usize::BITS - 1))));
    }

    /// The buffers the window probe hands its work and the threads it runs it
    /// on: `(address, length, on a pool thread)` of every call, for
    /// [`measure_median_ns_with`] called from this (non-pool) test thread.
    fn probe_calls(n: usize, window: usize) -> HashSet<(usize, usize, bool)> {
        let calls = std::sync::Mutex::new(HashSet::new());
        measure_median_ns_with(n, window, &|data: &mut [C64]| {
            let on_pool = rayon::current_thread_index().is_some();
            calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((data.as_ptr() as usize, data.len(), on_pool));
        });
        calls
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn a_window_probe_runs_its_own_buffers_together_on_the_pool() {
        // A window of 3: three distinct buffers of 2^2 amplitudes, every call
        // on a pool thread, as the native backend runs a window of circuits.
        let window = probe_calls(2, 3);
        let buffers: HashSet<usize> = window.iter().map(|&(address, _, _)| address).collect();
        assert_eq!(buffers.len(), 3, "{window:?}");
        assert!(
            window.iter().all(|&(_, len, on_pool)| len == 4 && on_pool),
            "{window:?}"
        );
        // A lone run: one buffer, driven from the calling thread.
        let lone = probe_calls(2, 1);
        assert_eq!(lone.len(), 1, "{lone:?}");
        assert!(
            lone.iter().all(|&(_, len, on_pool)| len == 4 && !on_pool),
            "{lone:?}"
        );
    }

    #[test]
    fn window_thresholds_are_made_non_decreasing() {
        // A larger window that measured a smaller crossover takes the previous
        // one's: it shares the pool with more runs, so it cannot gain more.
        assert_eq!(
            monotone_thresholds(&windows(&[(1, 16), (2, 14), (4, 18)])),
            windows(&[(1, 16), (2, 16), (4, 18)])
        );
        // *Never* carries over to every larger window.
        assert_eq!(
            monotone_thresholds(&windows(&[
                (1, 16),
                (2, PARALLELISM_DISABLED),
                (4, 18),
                (8, 16)
            ])),
            windows(&[
                (1, 16),
                (2, PARALLELISM_DISABLED),
                (4, PARALLELISM_DISABLED),
                (8, PARALLELISM_DISABLED)
            ])
        );
        // An already non-decreasing map is left as it is.
        let rising = windows(&[(1, 12), (2, 14), (4, 14), (8, 18)]);
        assert_eq!(monotone_thresholds(&rising), rising);
    }

    /// A measurer with fixed timings: parallel loses by far below
    /// `crossover(window)` and wins by far from it up, and every request is
    /// recorded as `(n, window, parallel)`.
    fn scripted_measurer<'a>(
        crossover: impl Fn(usize) -> usize + 'a,
        requests: &'a mut Vec<(usize, usize, bool)>,
    ) -> impl FnMut(usize, usize, bool) -> f64 + 'a {
        move |n, window, parallel| {
            requests.push((n, window, parallel));
            match (parallel, n >= crossover(window)) {
                (false, _) => 100.0,
                (true, true) => 50.0,
                (true, false) => 120.0,
            }
        }
    }

    /// The sizes a run of requests probed, for `window`, in order and without
    /// repeats, checking that each one was timed on both paths.
    fn probed_sizes(requests: &[(usize, usize, bool)], window: usize) -> Vec<usize> {
        let mut sizes: Vec<usize> = Vec::new();
        for &(n, w, _) in requests.iter().filter(|r| r.1 == window) {
            assert!(requests.contains(&(n, w, false)) && requests.contains(&(n, w, true)));
            if !sizes.contains(&n) {
                sizes.push(n);
            }
        }
        sizes
    }

    #[test]
    fn a_session_stops_at_the_first_size_that_wins_and_chooses_as_before() {
        // Parallel wins from 14 on: the session probes 10, 12 and 14, no more,
        // and picks what `select_threshold` picks over every size.
        let mut requests = Vec::new();
        let threshold = session_threshold(1, 0, &mut scripted_measurer(|_| 14, &mut requests));
        assert_eq!(threshold, 14);
        assert_eq!(probed_sizes(&requests, 1), vec![10, 12, 14]);
        let all: Vec<SizeTiming> = CALIBRATION_SIZES
            .iter()
            .map(|&n| SizeTiming {
                n,
                seq_ns: 100.0,
                par_ns: if n >= 14 { 50.0 } else { 120.0 },
            })
            .collect();
        assert_eq!(select_threshold(&all), threshold);

        // A near tie (under the margin) does not stop it: 12 is 10% faster
        // only, so it goes on to 14.
        let mut requests = Vec::new();
        let mut near_tie = |n: usize, window: usize, parallel: bool| {
            requests.push((n, window, parallel));
            match (parallel, n) {
                (false, _) => 100.0,
                (true, 12) => 91.0,
                (true, n) if n >= 14 => 50.0,
                (true, _) => 120.0,
            }
        };
        assert_eq!(session_threshold(1, 0, &mut near_tie), 14);
        assert_eq!(probed_sizes(&requests, 1), vec![10, 12, 14]);

        // Nothing wins: every size is probed and the answer is *never*.
        let mut requests = Vec::new();
        let threshold =
            session_threshold(1, 0, &mut scripted_measurer(|_| usize::MAX, &mut requests));
        assert_eq!(threshold, PARALLELISM_DISABLED);
        assert_eq!(probed_sizes(&requests, 1), CALIBRATION_SIZES.to_vec());
    }

    #[test]
    fn each_window_size_starts_at_the_previous_threshold() {
        // Crossovers 14, 16, 16 and 18 for windows 1, 2, 4 and 8: each window
        // probes from the previous one's threshold up to its own, nothing else.
        let crossover = |window: usize| match window {
            1 => 14,
            2 | 4 => 16,
            _ => 18,
        };
        let mut requests = Vec::new();
        let thresholds =
            calibrate_windows_with(16, &mut scripted_measurer(crossover, &mut requests));
        assert_eq!(thresholds, windows(&[(1, 14), (2, 16), (4, 16), (8, 18)]));
        assert_eq!(probed_sizes(&requests, 1), vec![10, 12, 14]);
        assert_eq!(probed_sizes(&requests, 2), vec![14, 16]);
        assert_eq!(probed_sizes(&requests, 4), vec![16]);
        assert_eq!(probed_sizes(&requests, 8), vec![16, 18]);
        // Only the windows of a 16-thread pool, and every session of each.
        let windows_seen: HashSet<usize> = requests.iter().map(|r| r.1).collect();
        assert_eq!(windows_seen, HashSet::from([1, 2, 4, 8]));
        let sessions_of =
            |window: usize, n: usize| requests.iter().filter(|&&r| r == (n, window, true)).count();
        assert_eq!(sessions_of(1, 14), CALIBRATION_SESSIONS);
        assert_eq!(sessions_of(8, 18), WINDOW_CALIBRATION_SESSIONS);

        // A window that never wins makes every larger one *never* without
        // probing a single size.
        let mut requests = Vec::new();
        let never_from_2 = |window: usize| if window == 1 { 14 } else { usize::MAX };
        let thresholds =
            calibrate_windows_with(16, &mut scripted_measurer(never_from_2, &mut requests));
        assert_eq!(
            thresholds,
            windows(&[
                (1, 14),
                (2, PARALLELISM_DISABLED),
                (4, PARALLELISM_DISABLED),
                (8, PARALLELISM_DISABLED)
            ])
        );
        assert!(probed_sizes(&requests, 4).is_empty());
        assert!(probed_sizes(&requests, 8).is_empty());

        // A one-thread pool measures the lone run only.
        let mut requests = Vec::new();
        assert_eq!(
            calibrate_windows_with(1, &mut scripted_measurer(|_| 14, &mut requests)),
            windows(&[(1, 14)])
        );
        assert!(requests.iter().all(|r| r.1 == 1));
    }

    #[test]
    fn a_window_takes_the_threshold_of_the_next_calibrated_size() {
        let table = windows(&[(1, 12), (2, 14), (4, 16), (8, 18)]);
        let at = |window: usize| window_threshold_in(&table, 16, window, 16);
        // The lone run, and an empty window counted as one.
        assert_eq!(at(1), Some(12));
        assert_eq!(at(0), Some(12));
        // Calibrated sizes, and the ones between, rounded up.
        assert_eq!(at(2), Some(14));
        assert_eq!(at(3), Some(16));
        assert_eq!(at(5), Some(18));
        assert_eq!(at(8), Some(18));
        // Above the largest calibrated size but below the pool: the largest.
        assert_eq!(at(9), Some(18));
        assert_eq!(at(15), Some(18));
        // As many runs as threads or more: the sequential kernels.
        assert_eq!(at(16), Some(usize::MAX));
        assert_eq!(at(17), Some(usize::MAX));
        assert_eq!(at(usize::MAX), Some(usize::MAX));
        // *Never* reaches a simulator as `usize::MAX`.
        let never = windows(&[(1, 16), (2, PARALLELISM_DISABLED)]);
        assert_eq!(window_threshold_in(&never, 16, 2, 16), Some(usize::MAX));
        assert_eq!(window_threshold_in(&never, 16, 1, 16), Some(16));
        // A pool of another size than the one calibrated has no table.
        assert_eq!(window_threshold_in(&table, 16, 2, 8), None);
        assert_eq!(window_threshold_in(&table, 16, 20, 32), None);
    }

    #[test]
    fn a_window_map_round_trips_through_disk() {
        let dir = temp_dir("window-roundtrip");
        let _ = std::fs::remove_dir_all(&dir); // debris from an aborted earlier run
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        let table = windows(&[(1, 16), (2, 16), (4, 18), (8, PARALLELISM_DISABLED)]);
        let original = CachedCalibration {
            schema: CACHE_SCHEMA,
            entries: HashMap::from([(XEON_16.to_owned(), table.clone())]),
        };
        write_cache_to(&path, &original).expect("temp dir is writable");
        assert_eq!(read_cache_from(&path), Some(original));
        // On disk each value is an object keyed by window size.
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(json["schema"], CACHE_SCHEMA);
        assert_eq!(json["entries"][XEON_16]["1"], 16);
        assert_eq!(json["entries"][XEON_16]["8"], PARALLELISM_DISABLED);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_schema_4_file_with_single_thresholds_is_absent() {
        // The layout of the unreleased first `schema = 4`: one threshold per key.
        let dir = temp_dir("schema-4-flat");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            format!(r#"{{"schema":4,"entries":{{"{XEON_16}":16}}}}"#),
        )
        .unwrap();
        assert_eq!(read_cache_from(&path), None);
        assert_eq!(
            decide(read_cache_from(&path), XEON_16),
            Decision::Fallback(FallbackReason::NotCalibrated)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bad_window_drops_alone_and_a_bad_lone_run_drops_its_entry() {
        let dir = temp_dir("window-drops");
        let path = dir.join("parallel_threshold.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            format!(
                r#"{{"schema":{CACHE_SCHEMA},"entries":{{
                    "{XEON_16}":{{"1":16,"2":0,"4":18,"8":{},"x":16,"0":16,"01":16,"-1":16,"+2":16}},
                    "{XEON_8}":{{"1":0,"2":16}},
                    "{EPYC_8}":{{"2":16}},
                    "{XEON_32}":{{"1":14}}
                }}}}"#,
                PARALLELISM_DISABLED + 1
            ),
        )
        .unwrap();
        let (cache, dropped) = read_cache_quietly(&path);
        let cache = cache.expect("the file itself is well formed");
        // The out-of-range and malformed window sizes go, the others stay.
        assert_eq!(cache.entries[XEON_16], windows(&[(1, 16), (4, 18)]));
        // Without a valid lone run the whole entry goes: its key is a miss.
        assert!(!cache.entries.contains_key(XEON_8));
        assert!(!cache.entries.contains_key(EPYC_8));
        assert_eq!(cache.entries[XEON_32], windows(&[(1, 14)]));
        assert_eq!(decide(Some(cache), XEON_8), Decision::SizeUncalibrated);
        // Each one is reported.
        for window in ["x", "0", "01", "-1", "+2"] {
            assert!(dropped.contains(&Dropped::Window {
                key: XEON_16.to_owned(),
                window: window.to_owned()
            }));
        }
        for (window, threshold) in [(2, 0), (8, PARALLELISM_DISABLED + 1)] {
            assert!(dropped.contains(&Dropped::Threshold {
                key: XEON_16.to_owned(),
                window,
                threshold
            }));
        }
        assert!(dropped.contains(&Dropped::Entry {
            key: XEON_8.to_owned()
        }));
        assert!(dropped.contains(&Dropped::Entry {
            key: EPYC_8.to_owned()
        }));
        assert_eq!(dropped.len(), 10);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_entry_missing_a_window_size_of_this_pool_is_measured_again() {
        let complete = windows(&[(1, 16), (2, 16), (4, 18), (8, 18)]);
        let cache = |table: &WindowThresholds| CachedCalibration {
            schema: CACHE_SCHEMA,
            entries: HashMap::from([(XEON_16.to_owned(), table.clone())]),
        };
        assert_eq!(
            threshold_to_reuse(false, Some(cache(&complete)), XEON_16, 16),
            Some(complete.clone())
        );
        // One window size short (say it was dropped as out of range).
        let mut short = complete.clone();
        short.remove(&8);
        assert_eq!(
            threshold_to_reuse(false, Some(cache(&short)), XEON_16, 16),
            None
        );
        // A pool of 17 threads also calibrates 16.
        assert_eq!(
            threshold_to_reuse(false, Some(cache(&complete)), XEON_16, 17),
            None
        );
        // `force` measures whatever the entry holds.
        assert_eq!(
            threshold_to_reuse(true, Some(cache(&complete)), XEON_16, 16),
            None
        );
    }
}
