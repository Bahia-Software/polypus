use crate::attach::{attach_for_cleanup, attach_or, InterpreterUnavailable};
use crate::error::BackendError;
use crate::execution_config::AER_SEED_LIMIT;
use crate::transpiler::{IdentityTranspiler, TranspileOptions, Transpiler};
use crate::{
    record_cleanup_failure, BoundCircuit, CallSeeds, CircuitTask, InfrastructureError,
    QuantumBackend, RunParams,
};
use polypus_backend::{shot_groups, stream_seed};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// The QPU-release operation, boxed so it can capture the CUNQA family handle
/// obtained at construction, and injectable so the panic-safety of `Drop` can be
/// tested (see [`CunqaBackend::with_releaser`]).
///
/// It receives the `Python` token rather than attaching itself: attaching
/// happens in exactly one place, [`CunqaBackend::close`], through
/// [`attach_for_cleanup`], and no error a release operation raises can leave
/// `close` as a `PyErr`. An `attach` written inside a release operation reuses
/// the attachment it was handed, without re-checking the interpreter's state,
/// as long as it runs on the same thread and outside a `detach`. A release
/// operation that detaches (`py.detach(|| Python::attach(..))`) makes that inner
/// attach a fresh one again, which can panic or hang at shutdown; don't.
type ReleaseFn = Box<dyn Fn(Python<'_>) -> PyResult<()> + Send + Sync>;

/// Why the CUNQA path refuses a dynamic circuit (a mid-circuit measurement, a
/// reset or an `IfBit`; for a Qiskit circuit, also classical control flow),
/// before `qraise` at the entry points and before conversion in the seal.
/// CUNQA 3.x's dynamic executor reads neither the conditions nor the resets
/// its converter writes, logs the failure and runs the job without them, so
/// the counts would be wrong with no error (ADR 0011, "CUNQA"). The gate opens
/// when the opt-in real test passes with the seal's rewrite.
pub const CUNQA_REJECTS_DYNAMIC: &str =
    "infrastructure=\"cunqa\" does not run dynamic circuits (a mid-circuit measurement, a \
     reset or a classically controlled gate) yet: CUNQA's dynamic executor drops conditions \
     and resets without an error; see docs/adr/0011-dynamic-circuits.md";

/// SLURM walltime of the virtual QPUs when the caller does not set one.
pub const DEFAULT_WALLTIME: &str = "10:00:00";

/// Circuits a wave sends to each QPU when the caller does not set it (#437):
/// a vQPU queues its jobs, so the second one is ready when the first ends.
pub const DEFAULT_CIRCUITS_PER_QPU: u32 = 2;

/// A walltime string that is not `HH:MM:SS` (see [`validate_walltime`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidWalltime {
    /// The rejected value.
    pub value: String,
    reason: &'static str,
}

impl std::fmt::Display for InvalidWalltime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "invalid walltime {:?}: {}; expected \"HH:MM:SS\" (hours: one or more digits, \
             minutes and seconds: two digits below 60, total above zero), e.g. \"48:00:00\"",
            self.value, self.reason
        )
    }
}

impl std::error::Error for InvalidWalltime {}

/// Check that `walltime` is a SLURM walltime in the `HH:MM:SS` form.
///
/// Grammar: `HH ":" MM ":" SS`, where `HH` is one or more ASCII digits (it may
/// exceed 24, so `48:00:00` is valid), `MM` and `SS` are exactly two digits
/// below 60, and the total is greater than zero. SLURM's `D-HH:MM:SS` and the
/// shorter `MM:SS` / `MM` forms are rejected.
pub fn validate_walltime(walltime: &str) -> Result<(), InvalidWalltime> {
    parse_walltime(walltime).map(|_| ())
}

/// Parse a walltime accepted by [`validate_walltime`] into its duration.
pub fn parse_walltime(walltime: &str) -> Result<Duration, InvalidWalltime> {
    let err = |reason| InvalidWalltime {
        value: walltime.to_string(),
        reason,
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let mut parts = walltime.split(':');
    let (Some(h), Some(m), Some(s), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(err("it must have exactly three ':'-separated fields"));
    };
    if !digits(h) {
        return Err(err("hours must be one or more digits"));
    }
    if m.len() != 2 || s.len() != 2 || !digits(m) || !digits(s) {
        return Err(err("minutes and seconds must be two digits"));
    }
    // Two ASCII digits always parse.
    if m.parse::<u8>().unwrap_or(99) >= 60 || s.parse::<u8>().unwrap_or(99) >= 60 {
        return Err(err("minutes and seconds must be below 60"));
    }
    if [h, m, s].iter().all(|f| f.bytes().all(|b| b == b'0')) {
        return Err(err("the walltime must be greater than zero"));
    }
    // Fields are validated digits; an hour count beyond `u64` saturates.
    let field = |f: &str| f.parse::<u64>().unwrap_or(u64::MAX);
    let seconds = field(h)
        .saturating_mul(3600)
        .saturating_add(field(m) * 60)
        .saturating_add(field(s));
    Ok(Duration::from_secs(seconds))
}

/// CunqaBackend: runs quantum circuits on the CUNQA distributed QPU platform.
pub struct CunqaBackend {
    /// Guards against double-release of the QPU allocation (explicit `close()`
    /// followed by `Drop`, or vice versa).
    closed: AtomicBool,
    /// Simulation method for CUNQA's simulated QPUs.
    sim_method: String,
    /// Number of QPUs in the allocation.
    n_qpus: u32,
    /// Circuits a planner wave sends to each QPU, which queues them (#437).
    circuits_per_qpu: u32,
    /// SLURM walltime the QPUs were raised with (see [`QuantumBackend::walltime`]).
    walltime: Option<Duration>,
    /// Native-circuit transpiler applied before submission. CUNQA's simulated
    /// QPUs transpile internally, so this defaults to the no-op
    /// [`IdentityTranspiler`] and the observable behavior is unchanged.
    transpiler: Box<dyn Transpiler>,
    /// Releases the QPU allocation on `close`/`Drop`. Captured at construction
    /// (holding the family handle) so `Drop` needs nothing but this field, and
    /// so panic-safety is testable with an injected operation.
    release: ReleaseFn,
    /// The seed of each call: the run's on the first, then one derived from it
    /// and the call's index (contract C-7). QPU `k` of a call runs with
    /// [`qpu_seed`]`(call seed, k)`; a call of more than `n_qpus` circuits
    /// counts as one per `n_qpus` of them ([`wave_seeds`]).
    seeds: CallSeeds,
}

/// The seed CUNQA runs QPU `qpu` of a call with, from the call's seed `c`
/// (contract C-7, issue #635): `c` itself on QPU 0, so a run of one call
/// replays on QPU 0 with the seed it reports, and output `qpu` of a SplitMix64
/// stream started at [`stream_seed`]`(c, 0)` on the others. Masked to the 63
/// bits Aer takes, since CUNQA's simulated QPUs are Aer-based.
///
/// A plain `c + qpu` made neighbouring seeds share QPUs shifted by one (QPU `k`
/// of seed `s` ran with QPU `k - 1` of seed `s + 1`'s seed, the overlap #348
/// removed from the native backend); the mixed stream puts distinct call
/// seeds on unrelated positions. The QPUs' stream starts at
/// `stream_seed(c, 0)` rather than at `c` because [`CallSeeds`] gives call `n`
/// of a run `stream_seed(base, n)`: QPU `k` of the first call would otherwise
/// run with the seed of the whole call `k`, and two calls would share shot
/// noise. `CallSeeds` never derives a call from index 0, so that start is the
/// QPUs' own.
fn qpu_seed(call_seed: u64, qpu: usize) -> u64 {
    // `usize` is at most 64 bits on every supported target, so this never
    // falls back; the fallback only keeps the conversion panic-free.
    let seed = match u64::try_from(qpu).unwrap_or(u64::MAX) {
        0 => call_seed,
        k => stream_seed(stream_seed(call_seed, 0), k),
    };
    seed & (AER_SEED_LIMIT - 1)
}

/// The seeds of a `run_circuits` call of `len` circuits on `n_qpus` QPUs: each
/// `n_qpus` of them, in order, seeded as a call of its own, circuit `i` of it
/// with [`qpu_seed`]`(that call's seed, i)`. A wave of `circuits_per_qpu *
/// n_qpus` circuits thus runs every circuit with the seed it had in the waves
/// of `n_qpus` it replaces (C-7, #437). Counts at least one call, as a call of
/// no circuit always did; `None` when the run is unseeded.
fn wave_seeds(seeds: &CallSeeds, base: Option<u64>, n_qpus: usize, len: usize) -> Option<Vec<u64>> {
    let n_qpus = n_qpus.max(1);
    let mut out = base.map(|_| Vec::with_capacity(len));
    for call in 0..len.div_ceil(n_qpus).max(1) {
        let seed = seeds.next(base);
        let chunk = len.saturating_sub(call * n_qpus).min(n_qpus);
        if let (Some(out), Some(seed)) = (out.as_mut(), seed) {
            out.extend((0..chunk).map(|i| qpu_seed(seed, i)));
        }
    }
    out
}

impl CunqaBackend {
    /// The parameters of one call: `config` with the call's seed (C-7).
    fn call_params(&self, config: &RunParams) -> RunParams {
        RunParams {
            seed: self.seeds.next(config.seed),
            ..config.clone()
        }
    }

    /// Runs `qcs` on the family's QPUs from `qpu_offset` on, circuit `i` on
    /// QPU `(qpu_offset + i) % n_qpus` with `seeds[i]` (contracts C-1, C-7);
    /// `None` leaves CUNQA unseeded.
    fn submit(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
        qpu_offset: usize,
        seeds: Option<Vec<u64>>,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
        // An empty batch is a valid request with no results, as on the native
        // backend; do not reach the seal with it.
        if qcs.is_empty() {
            return Ok(Vec::new());
        }
        // The seal's own C-4 gate for native circuits (ADR 0011): refused
        // before anything is converted. The entry points refuse every dynamic
        // circuit before `qraise`, and the Python seal the Qiskit ones.
        if qcs
            .iter()
            .any(|qc| matches!(qc, BoundCircuit::Native(cc) if cc.is_dynamic()))
        {
            log::error!("CUNQA refused a circuit: {CUNQA_REJECTS_DYNAMIC}");
            return Err(BackendError::Cunqa(CUNQA_REJECTS_DYNAMIC.to_string()));
        }
        // Native circuits are transpiled in pure Rust and written as OpenQASM
        // 2.0 before attaching, so the export does not hold the GIL (#430);
        // Qiskit circuits pass through untouched. An error here is reported
        // once attached, after the interpreter check, as it always was.
        let prepared = crate::circuit::prepare_for_seal(
            qcs,
            self.transpiler.as_ref(),
            &TranspileOptions {
                level: config.opt_level,
            },
        );
        // Called while the run is detached, so this attach is a fresh one: an
        // unreachable interpreter is a typed error, never a panic or a hang
        // (docs/ENGINEERING.md §9).
        attach_or(
            || Err(InterpreterUnavailable.into()),
            |py| {
                let qcs_pylist = crate::circuit::seal_list(py, prepared?)?;

                let module = PyModule::import(py, "polypus_python").map_err(crate::seam_error)?;
                let kwargs = PyDict::new(py);
                let conv = |e: PyErr| BackendError::Conversion(e.to_string());
                kwargs.set_item("family_id", &config.id).map_err(conv)?;
                kwargs.set_item("qcs", qcs_pylist).map_err(conv)?;
                kwargs.set_item("shots", config.shots).map_err(conv)?;
                // Where this call's circuits start among the family's QPUs, so the
                // replicas of an uneven shot split, sent as one call per batch size,
                // still land on distinct QPUs with distinct seeds (#370).
                kwargs.set_item("qpu_offset", qpu_offset).map_err(conv)?;
                kwargs
                    .set_item("sim_method", &self.sim_method)
                    .map_err(conv)?;
                // One seed per circuit, the one it runs with (contract C-7,
                // issue #635), forwarded to its QPU's `run(..., seed=...)` on the
                // Python side as is; `None` is simply omitted, so CUNQA's own
                // unseeded default behavior is unchanged.
                if let Some(seeds) = &seeds {
                    kwargs.set_item("seeds", seeds).map_err(conv)?;
                }

                let result = module
                    .call_method("run_qcs", ("cunqa",), Some(&kwargs))
                    .map_err(|e| {
                        // Surface the failure at error level (mirrors the QMIO/local
                        // error paths) before it crosses the FFI as an exception.
                        log::error!("CUNQA circuit execution failed: {e}");
                        crate::seam_error(e)
                    })?;
                // `run_qcs` returned successfully; a wrong-shaped value is a
                // Rust-side conversion failure, not a seam exception (contract C-1).
                result.extract::<Vec<HashMap<String, u64>>>().map_err(|e| {
                    BackendError::Conversion(format!(
                        "expected run_qcs() to return list[dict[str, int]] (contract C-1): {e}"
                    ))
                })
            },
        )
    }
}

impl QuantumBackend for CunqaBackend {
    fn run_circuits(
        &self,
        qcs: &[BoundCircuit],
        config: &RunParams,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
        let seeds = wave_seeds(&self.seeds, config.seed, self.n_qpus as usize, qcs.len());
        self.submit(qcs, config, 0, seeds)
    }

    /// The default grouping (one submission per batch size), with each
    /// submission's QPU offset set to its first replica's index, so replica `i`
    /// runs on QPU `i` with the seed `qpu_seed(seed, i)`, `seed` this call's,
    /// however the shots split (contract C-7).
    fn run_shots_distributed(
        &self,
        qc: &BoundCircuit,
        shot_batches: &[u32],
        params: &RunParams,
    ) -> Result<Vec<HashMap<String, u64>>, BackendError> {
        let params = self.call_params(params);
        let mut out = Vec::with_capacity(shot_batches.len());
        for (start, shots, len) in shot_groups(shot_batches) {
            if shots == 0 {
                out.extend((0..len).map(|_| HashMap::new()));
                continue;
            }
            let qcs: Vec<BoundCircuit> = (0..len).map(|_| qc.duplicate()).collect();
            let mut cfg = params.clone();
            cfg.shots = shots;
            let seeds = params
                .seed
                .map(|seed| (start..start + len).map(|k| qpu_seed(seed, k)).collect());
            out.extend(self.submit(&qcs, &cfg, start, seeds)?);
        }
        Ok(out)
    }

    /// `n_qpus`: what sizes QML windows and shot replicas, which must not move
    /// with `circuits_per_qpu`.
    fn capabilities(&self) -> super::BackendCapabilities {
        super::BackendCapabilities {
            max_concurrency: self.n_qpus as usize,
            supports_shot_distribution: true,
        }
    }

    /// A planner wave: `circuits_per_qpu` circuits on each QPU, which runs
    /// them one after another (#437). `run_circuits` seeds it as waves of
    /// `n_qpus` (`wave_seeds`).
    fn capabilities_for(
        &self,
        tasks: &[CircuitTask<'_>],
    ) -> Result<super::BackendCapabilities, InfrastructureError> {
        let _ = tasks;
        Ok(super::BackendCapabilities {
            max_concurrency: (self.n_qpus as usize).saturating_mul(self.circuits_per_qpu as usize),
            ..self.capabilities()
        })
    }

    /// CUNQA allocated exactly `n_qpus` QPUs, so a shot-distributing planner paired
    /// with it must split into the same number of replicas (validated in
    /// `Resources::new`).
    fn replica_count(&self) -> Option<u32> {
        Some(self.n_qpus)
    }

    /// The QPUs are released when their SLURM walltime runs out.
    fn walltime(&self) -> Option<Duration> {
        self.walltime
    }

    fn close(&self) {
        // Idempotent: only the first call actually releases the allocation.
        if self.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        log::info!("Dropping QPUs");
        // Panic-free by construction: `attach_for_cleanup` never panics (an
        // unreachable interpreter, e.g. at shutdown, is an error), and it turns
        // any Python exception into an owned message while still attached, so
        // logging `e` below cannot attach again. A failure is logged and
        // recorded in the process-wide counter instead of propagated. This is
        // what makes `Drop` safe even mid-unwind, and it is reached identically
        // from the explicit `close()` calls in the orchestration algorithms.
        match attach_for_cleanup(|py| (self.release)(py)) {
            Ok(()) => log::info!("QPUs dropped successfully"),
            Err(e) => {
                log::error!("CUNQA QPU release failed: {e}");
                record_cleanup_failure();
            }
        }
    }
}

/// RAII guarantee: QPUs are released even if the algorithm panics or returns
/// early. This is essential for the HPC use case, where leaking a SLURM
/// allocation would keep nodes reserved for the full requested walltime.
///
/// `close` can never panic (it only logs and counts a failed release), so this
/// `Drop` is safe to run while another panic is already unwinding — the double
/// panic that would abort the process cannot occur.
impl Drop for CunqaBackend {
    fn drop(&mut self) {
        self.close();
    }
}

impl CunqaBackend {
    pub fn new(
        n_qpus: u32,
        nodes: u32,
        id: &str,
        cores_per_qpu: u32,
        circuits_per_qpu: u32,
        walltime: &str,
        sim_method: String,
    ) -> Result<Self, BackendError> {
        // Allocating QPUs reserves an HPC (SLURM) allocation — a rare, coarse
        // lifecycle event an operator wants to see at the default level.
        log::info!(
            "Raising QPUs in CUNQA: n_qpus={n_qpus}, nodes={nodes}, id={id}, cores_per_qpu={cores_per_qpu}, circuits_per_qpu={circuits_per_qpu}, walltime={walltime}"
        );
        let family = raise_qpus(n_qpus, nodes, id, cores_per_qpu, walltime)?;
        // The edge validated the string; one that does not parse here only loses
        // the overrun warning, never the run.
        let walltime = parse_walltime(walltime).ok();
        // Capture the family handle in the release closure; it is the only thing
        // `drop_qpus` needs, and keeping it here (rather than as a struct field)
        // keeps the release operation self-contained and injectable.
        let release: ReleaseFn = Box::new(move |py| drop_qpus(py, &family));
        Ok(CunqaBackend {
            closed: AtomicBool::new(false),
            sim_method,
            n_qpus,
            circuits_per_qpu,
            walltime,
            transpiler: Box::new(IdentityTranspiler),
            release,
            seeds: CallSeeds::new(),
        })
    }

    /// Construct a backend with an injected release operation, bypassing the
    /// real CUNQA allocation. Test-only hook that lets the `Drop` panic-safety
    /// tests force a cleanup failure without SLURM or the `polypus_python`
    /// seam.
    #[cfg(test)]
    fn with_releaser(release: ReleaseFn) -> Self {
        CunqaBackend {
            closed: AtomicBool::new(false),
            sim_method: String::new(),
            n_qpus: 1,
            circuits_per_qpu: DEFAULT_CIRCUITS_PER_QPU,
            walltime: None,
            transpiler: Box::new(IdentityTranspiler),
            release,
            seeds: CallSeeds::new(),
        }
    }
}

/// Raise the SLURM QPU allocation via the `polypus_python` seam, returning the
/// opaque CUNQA family handle.
///
/// Reached while detached (`create_backend` runs inside `detach` for
/// `run_quantum_circuit` and `qml.predict`), so it attaches with [`attach_or`]:
/// an unreachable interpreter fails before anything is asked of SLURM.
fn raise_qpus(
    n_qpus: u32,
    nodes: u32,
    id: &str,
    cores_per_qpu: u32,
    walltime: &str,
) -> Result<Py<PyAny>, BackendError> {
    attach_or(
        || Err(InterpreterUnavailable.into()),
        |py| {
            let kwargs = PyDict::new(py);
            let conv = |e: PyErr| BackendError::Conversion(e.to_string());
            kwargs.set_item("n", n_qpus).map_err(conv)?;
            kwargs.set_item("t", walltime).map_err(conv)?;
            kwargs.set_item("n_nodes", nodes).map_err(conv)?;
            kwargs.set_item("family_name", id).map_err(conv)?;
            kwargs
                .set_item("cores_per_qpu", cores_per_qpu)
                .map_err(conv)?;

            let module = PyModule::import(py, "polypus_python").map_err(crate::seam_error)?;
            let connection = module
                .call_method("connect_to_infrastructure", ("cunqa",), Some(&kwargs))
                .map_err(|e| {
                    log::error!("CUNQA QPU allocation failed: {e}");
                    crate::seam_error(e)
                })?;
            let family: Py<PyAny> = connection.extract().map_err(|e| {
                BackendError::Cunqa(format!("could not extract the CUNQA family handle: {e}"))
            })?;
            log::info!("QPUs raised successfully");
            Ok(family)
        },
    )
}

/// Release the QPU allocation identified by `family` through the
/// `polypus_python` seam. Installed as the backend's [`ReleaseFn`], so it runs
/// only from [`CunqaBackend::close`], already attached.
fn drop_qpus(py: Python<'_>, family: &Py<PyAny>) -> PyResult<()> {
    let module = PyModule::import(py, "polypus_python")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("family", family.clone_ref(py))?;
    module.call_method("disconnect_from_infrastructure", ("cunqa",), Some(&kwargs))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cleanup_failure_count;
    use pyo3::exceptions::PyValueError;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    /// The CUNQA backend transpiles and writes its circuits as OpenQASM
    /// without holding the GIL (#430): another thread attaches while it does.
    #[test]
    fn openqasm_is_written_without_the_gil() {
        use crate::circuit::gil_probe::{one_qubit, GilProbe, Seen};
        use crate::OptLevel;
        pyo3::Python::initialize();
        let seen = Arc::new(Seen::default());
        let mut backend = CunqaBackend::with_releaser(Box::new(|_py| Ok(())));
        backend.transpiler = Box::new(GilProbe(Arc::clone(&seen)));
        let params = RunParams {
            id: "cunqa-test".to_string(),
            shots: 8,
            seed: Some(1),
            opt_level: OptLevel::default(),
        };

        let result = backend.run_circuits(&[one_qubit()], &params);

        assert_eq!(
            seen.attached(),
            Some(true),
            "another thread must attach while the backend writes OpenQASM"
        );
        assert!(
            matches!(result, Err(BackendError::UnsupportedCircuit(_))),
            "{result:?}"
        );
    }

    /// QPU 0 runs with the call's seed, so a one-call run replays on it with
    /// the seed it reports; every seed is below 2**63 (contract C-7, #635).
    #[test]
    fn qpu_zero_keeps_the_call_seed_and_every_seed_fits_aer() {
        for seed in [0, 1, 7, AER_SEED_LIMIT - 1] {
            assert_eq!(qpu_seed(seed, 0), seed);
        }
        // A later call's seed is a full 64-bit value: masked like the rest.
        assert_eq!(qpu_seed(AER_SEED_LIMIT + 5, 0), 5);
        assert_eq!(qpu_seed(u64::MAX, 0), AER_SEED_LIMIT - 1);
        for seed in [0, 3, u64::MAX] {
            for qpu in 0..64 {
                assert!(qpu_seed(seed, qpu) < AER_SEED_LIMIT, "{seed} {qpu}");
            }
        }
        // The other QPUs take a SplitMix64 stream of their own (pinned, C-7).
        // The values tests/python/seed_reference.py computes, so the Python
        // reference the seam tests use is this derivation bit for bit.
        assert_eq!(stream_seed(42, 9), 0x3E69_C285_108D_BB77);
        assert_eq!(qpu_seed(42, 9), 0x2066_7245_060A_8EED);
    }

    /// No two QPUs of a run share a seed, across its calls too: QPU `k` of the
    /// first call is not the whole call `k`, which `CallSeeds` seeds with
    /// `stream_seed(base, k)` (C-7: no two calls of a run share shot noise).
    #[test]
    fn every_qpu_of_every_call_of_a_run_gets_its_own_seed() {
        for base in [0, 3, 41, AER_SEED_LIMIT - 1] {
            let calls = CallSeeds::new();
            let mut seen = std::collections::HashSet::new();
            for call in 0..64 {
                let Some(seed) = calls.next(Some(base)) else {
                    panic!("a seeded run seeds every call");
                };
                for qpu in 0..32 {
                    assert!(
                        seen.insert(qpu_seed(seed, qpu)),
                        "base {base}, call {call}, QPU {qpu}"
                    );
                }
            }
        }
    }

    /// #635: QPU `k` of seed `s` does not run with QPU `k - 1` of seed `s + 1`'s
    /// seed, as it always did with `s + k` (now a SplitMix64 collision, of
    /// chance about 2**-63); and the QPUs of one call run with distinct seeds.
    #[test]
    fn neighbouring_seeds_do_not_share_qpus_shifted_by_one() {
        for seed in 0..512u64 {
            for qpu in 1..32 {
                assert_ne!(
                    qpu_seed(seed, qpu),
                    qpu_seed(seed + 1, qpu - 1),
                    "seed {seed}, QPU {qpu}"
                );
            }
            let call: std::collections::HashSet<u64> =
                (0..32).map(|qpu| qpu_seed(seed, qpu)).collect();
            assert_eq!(call.len(), 32, "seed {seed}");
        }
    }

    /// #437: a wave of `k * n_qpus` circuits is seeded as `k` calls of
    /// `n_qpus` circuits, so no circuit's seed depends on `circuits_per_qpu`
    /// (C-7).
    #[test]
    fn a_wave_draws_one_call_seed_per_n_qpus_circuits() {
        let chunked = CallSeeds::new();
        let mut split = Vec::new();
        for len in [2, 2, 1] {
            split.extend(wave_seeds(&chunked, Some(42), 2, len).unwrap());
        }
        assert_eq!(
            wave_seeds(&CallSeeds::new(), Some(42), 2, 5).unwrap(),
            split
        );
        let second = stream_seed(42, 1);
        assert_eq!(split[..3], [42, qpu_seed(42, 1), qpu_seed(second, 0)]);
        // An unseeded wave counts its calls all the same, and an empty one
        // counts one, as a call of no circuit always did.
        let unseeded = CallSeeds::new();
        assert_eq!(wave_seeds(&unseeded, None, 2, 5), None);
        assert_eq!(wave_seeds(&unseeded, Some(42), 2, 0), Some(Vec::new()));
        assert_eq!(unseeded.next(Some(42)), Some(stream_seed(42, 4)));
    }

    /// #437: only the planner's wave holds `circuits_per_qpu` circuits per QPU;
    /// the batch-agnostic cap stays `n_qpus`, which sizes QML windows and shot
    /// replicas.
    #[test]
    fn a_wave_holds_circuits_per_qpu_circuits_on_each_qpu() {
        let mut backend = CunqaBackend::with_releaser(Box::new(|_py| Ok(())));
        backend.n_qpus = 3;
        backend.circuits_per_qpu = 2;
        assert_eq!(backend.capabilities().max_concurrency, 3);
        assert_eq!(backend.capabilities_for(&[]).unwrap().max_concurrency, 6);
        backend.circuits_per_qpu = u32::MAX;
        assert_eq!(
            backend.capabilities_for(&[]).unwrap().max_concurrency,
            3 * u32::MAX as usize
        );
    }

    #[test]
    fn walltime_accepts_hh_mm_ss() {
        for ok in [
            DEFAULT_WALLTIME,
            "48:00:00",
            "1:02:03",
            "100:59:59",
            "00:00:01",
            "000:01:00",
        ] {
            assert_eq!(validate_walltime(ok), Ok(()), "{ok:?} must be accepted");
        }
    }

    #[test]
    fn parse_walltime_returns_the_duration() {
        for (text, secs) in [
            (DEFAULT_WALLTIME, 36_000),
            ("48:00:00", 172_800),
            ("1:02:03", 3_723),
            ("00:00:01", 1),
            ("99999999999999999999:00:00", u64::MAX),
        ] {
            assert_eq!(
                parse_walltime(text),
                Ok(Duration::from_secs(secs)),
                "{text:?}"
            );
        }
        assert!(parse_walltime("00:00:00").is_err());
    }

    #[test]
    fn walltime_rejects_everything_else() {
        for bad in [
            "00:00:00",
            "000:00:00",
            "1:2:3",
            "10:0:00",
            "10:00:5",
            "10:60:00",
            "10:00:60",
            "1-12:00:00",
            "10:00",
            "10",
            "10:00:00:00",
            "",
            " 10:00:00",
            "10:00:00 ",
            "-1:00:00",
            "+1:00:00",
            "1e1:00:00",
            "aa:00:00",
            ":00:00",
            "1\u{0663}:00:00",
        ] {
            let err = validate_walltime(bad).expect_err(bad);
            assert_eq!(err.value, bad);
            assert!(err.to_string().contains("HH:MM:SS"), "{err}");
        }
    }

    /// Failure-injection test (issue acceptance criterion 2): a `CunqaBackend`
    /// whose release raises a Python exception is dropped *while another panic
    /// is already unwinding*. A panic in `Drop` mid-unwind would abort the
    /// process; this test proves it does not, and that the failure is recorded.
    ///
    /// The release operation receives a `Python` token, so this needs a bare
    /// interpreter (no package imported), like the other tests in this crate
    /// that call `Python::initialize()`.
    #[test]
    fn drop_during_unwind_is_panic_free_and_records_failure() {
        Python::initialize();
        let attempts = Arc::new(AtomicUsize::new(0));
        let before = cleanup_failure_count();
        let attempts_in = Arc::clone(&attempts);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _backend = CunqaBackend::with_releaser(Box::new(move |_py| {
                attempts_in.fetch_add(1, Ordering::SeqCst);
                Err(PyValueError::new_err("injected release failure"))
            }));
            // Drop runs while THIS panic unwinds out of the closure.
            panic!("forced unwind with a live CunqaBackend");
        }));

        assert!(
            result.is_err(),
            "the forced panic must propagate — a double panic would have aborted the process"
        );
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            1,
            "Drop must attempt the release exactly once during the unwind"
        );
        assert!(
            cleanup_failure_count() > before,
            "the failed cleanup must be recorded in the process-wide counter"
        );
    }

    /// `close()` is idempotent and never releases more than once, whether it is
    /// called explicitly (orchestration path) or via `Drop`.
    #[test]
    fn close_is_idempotent_across_explicit_close_and_drop() {
        Python::initialize();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_in = Arc::clone(&calls);
        let backend = CunqaBackend::with_releaser(Box::new(move |_py| {
            calls_in.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }));
        backend.close();
        backend.close();
        drop(backend);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "release must run exactly once across close/close/drop"
        );
    }

    /// CUNQA's dynamic executor drops conditions and resets silently (ADR
    /// 0011), so the seal refuses a dynamic native circuit, typed, before it
    /// converts anything or attaches to the interpreter; the entry points
    /// refuse it before `qraise`.
    #[test]
    fn cunqa_rejects_dynamic_before_qraise() {
        use crate::OptLevel;
        let backend = CunqaBackend::with_releaser(Box::new(|_py| Ok(())));
        let params = RunParams {
            id: "dynamic".to_string(),
            shots: 8,
            seed: Some(1),
            opt_level: OptLevel::default(),
        };
        let dynamic = BoundCircuit::Native(
            polypus_circuit::ParameterizedCircuit::new(1)
                .measure(0, 0)
                .x(0)
                .assign_parameters(&[])
                .unwrap(),
        );
        let attached = crate::attach::attach_calls();
        for result in [
            backend.run_circuits(std::slice::from_ref(&dynamic), &params),
            backend.run_shots_distributed(&dynamic, &[4, 4], &params),
        ] {
            match result {
                Err(BackendError::Cunqa(message)) => {
                    assert_eq!(message, CUNQA_REJECTS_DYNAMIC)
                }
                other => panic!("expected Cunqa, got {other:?}"),
            }
        }
        // Every seal call (conversion, run, `qraise`) attaches first: none was
        // made.
        assert_eq!(
            crate::attach::attach_calls(),
            attached,
            "the seal was reached"
        );
    }

    /// Raising the QPUs and running circuits, both reached while the run is
    /// detached (`create_backend` runs inside `detach` for `run_quantum_circuit`
    /// and `qml.predict`), fail with a typed `InterpreterUnavailable` when the
    /// interpreter cannot be attached to: no panic, nothing asked of SLURM, and
    /// the interpreter is never initialized. Runs in a fresh process that never
    /// initializes Python; see the drop test below for why that state.
    #[test]
    fn seams_fail_typed_without_an_interpreter() {
        use crate::{InterpreterUnavailable, OptLevel};
        if !crate::attach::is_fresh_process() {
            crate::attach::run_in_fresh_process(
                "cunqa::tests::seams_fail_typed_without_an_interpreter",
            );
            return;
        }
        let unavailable = |result: Result<(), BackendError>| match result {
            Err(BackendError::External(boxed)) => boxed.is::<InterpreterUnavailable>(),
            other => panic!("expected External(InterpreterUnavailable), got {other:?}"),
        };
        let raised = CunqaBackend::new(
            2,
            1,
            "no-interpreter",
            1,
            DEFAULT_CIRCUITS_PER_QPU,
            DEFAULT_WALLTIME,
            String::new(),
        );
        assert!(unavailable(raised.map(|_backend| ())));

        let backend = CunqaBackend::with_releaser(Box::new(|_py| Ok(())));
        let circuit = BoundCircuit::Native(
            polypus_circuit::ParameterizedCircuit::new(1)
                .x(0)
                .measure_all()
                .assign_parameters(&[])
                .unwrap(),
        );
        let params = RunParams {
            id: "no-interpreter".to_string(),
            shots: 8,
            seed: None,
            opt_level: OptLevel::default(),
        };
        // An empty batch, and replicas apportioned no shots, have nothing to
        // run, so they need no interpreter.
        assert!(backend.run_circuits(&[], &params).unwrap().is_empty());
        assert_eq!(
            backend
                .run_shots_distributed(&circuit, &[0, 0], &params)
                .unwrap(),
            [HashMap::new(), HashMap::new()]
        );
        assert!(unavailable(
            backend.run_circuits(&[circuit], &params).map(|_counts| ())
        ));
        assert!(
            Python::try_attach(|_py| ()).is_none(),
            "a seam must never initialize the interpreter"
        );
    }

    /// Set if the release operation of the test below ever runs.
    static RELEASE_RAN: AtomicBool = AtomicBool::new(false);

    /// A backend dropped when the interpreter cannot be attached to — even
    /// while another panic unwinds — records a cleanup failure instead of
    /// panicking, and never runs its release operation. This covers the one
    /// place the release path attaches (`close`, through `attach_for_cleanup`):
    /// a release operation, `new`'s included, only receives a `Python` token and
    /// cannot attach on its own.
    ///
    /// The unavailable state exercised is "not initialized", the only one a
    /// Rust test can produce deterministically. It is also how a shutting-down
    /// interpreter looks to PyO3 on every Python version (CPython clears its
    /// `initialized` flag right after marking itself finalizing), but a real
    /// shutdown cannot be reproduced here. The test runs in a fresh process
    /// because other tests in this binary initialize the interpreter, which
    /// cannot be undone.
    #[test]
    fn drop_without_interpreter_records_a_failure_instead_of_panicking() {
        if !crate::attach::is_fresh_process() {
            crate::attach::run_in_fresh_process(
                "cunqa::tests::drop_without_interpreter_records_a_failure_instead_of_panicking",
            );
            return;
        }
        let before = cleanup_failure_count();
        let result = std::panic::catch_unwind(|| {
            let _backend = CunqaBackend::with_releaser(Box::new(|_py| {
                RELEASE_RAN.store(true, Ordering::SeqCst);
                Ok(())
            }));
            // Drop runs while THIS panic unwinds out of the closure.
            panic!("forced unwind with a live CunqaBackend");
        });
        assert!(
            result.is_err(),
            "the forced panic must propagate — a double panic would have aborted the process"
        );
        assert!(
            cleanup_failure_count() > before,
            "the failed release must be recorded in the process-wide counter"
        );
        assert!(
            !RELEASE_RAN.load(Ordering::SeqCst),
            "the release operation must not run without an interpreter"
        );
    }
}
