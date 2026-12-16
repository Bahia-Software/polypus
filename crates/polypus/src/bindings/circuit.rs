//! PyO3 bindings for the native Rust circuit layer (`polypus-circuit`).
//!
//! Exposes `polypus.Circuit` and `polypus.Param` so Python users can build
//! GIL-free circuits and pass them to `polypus.run_quantum_circuit` /
//! `polypus.train` exactly like a Qiskit `QuantumCircuit`.

use numpy::{IntoPyArray, PyArray1};
use polypus_circuit::draw::TextOptions;
use polypus_circuit::{
    CircuitError, ConcreteCircuit, GateInstruction, GateParam, ParameterizedCircuit,
};
use polypus_sim::{SimError, Simulator, Statevector, StatevectorSimulator};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::expr::{self, Operand, ParamExpr};
use super::extract::{builder_integer, real_arg, RealReader, UnsignedArg};
use crate::infrastructure::{
    active_budget, attach_or, check_statevector_against, InterpreterUnavailable, StatevectorRefusal,
};

/// Map a native [`CircuitError`] onto a Python `ValueError`.
fn to_py_err(e: CircuitError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// An integer argument of the builder (a qubit, a classical bit, `num_qubits`,
/// `fold`, a parameter's `index`) as Python passes it: read the way the binding
/// reads every integer (contract C-11, **Builder integers**), a `bool` or
/// another type being a `TypeError` as the arguments are read.
type Index = UnsignedArg<usize>;

/// The integer argument `name` within a `usize`, or a plain `ValueError`
/// naming it and the value (`qubit must be an integer >= 0, got -1`), as the
/// circuit's other checks raise. Each method reads its integers before it
/// changes the circuit, so a refused one leaves it as it was.
fn index(name: &str, value: &Index) -> PyResult<usize> {
    builder_integer(name, value, usize::MAX)
}

/// [`index`] for each integer of the list `name`, named by its position
/// (`qubits[1]`); `None` stays `None`.
fn indices(name: &str, values: Option<Vec<Index>>) -> PyResult<Option<Vec<usize>>> {
    values
        .map(|values| {
            values
                .iter()
                .enumerate()
                .map(|(position, value)| index(&format!("{name}[{position}]"), value))
                .collect()
        })
        .transpose()
}

/// Reference to the trainable parameter at a given index.
///
/// ```python
/// qc = polypus.Circuit(2).rx(0, polypus.Param(0)).rzz(0, 1, polypus.Param(1))
/// ```
///
/// `index` is an integer from 0 to the largest `usize`: another one raises
/// `ValueError`, and a `bool` `TypeError` (contract C-11, **Builder
/// integers**).
#[pyclass(module = "polypus", frozen, skip_from_py_object)]
#[derive(Clone, Copy)]
pub struct Param {
    /// Index into the parameter vector bound at execution time.
    #[pyo3(get)]
    pub index: usize,
}

#[pymethods]
impl Param {
    #[new]
    fn new(index: Index) -> PyResult<Self> {
        Ok(Param {
            index: self::index("index", &index)?,
        })
    }

    fn __repr__(&self) -> String {
        format!("Param({})", self.index)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.index == other.index
    }

    fn __add__(&self, rhs: Operand) -> ParamExpr {
        (self.expr() + rhs.0).into()
    }

    fn __radd__(&self, lhs: Operand) -> ParamExpr {
        (lhs.0 + self.expr()).into()
    }

    fn __sub__(&self, rhs: Operand) -> ParamExpr {
        (self.expr() - rhs.0).into()
    }

    fn __rsub__(&self, lhs: Operand) -> ParamExpr {
        (lhs.0 - self.expr()).into()
    }

    fn __mul__(&self, rhs: Operand) -> ParamExpr {
        (self.expr() * rhs.0).into()
    }

    fn __rmul__(&self, lhs: Operand) -> ParamExpr {
        (lhs.0 * self.expr()).into()
    }

    fn __truediv__(&self, rhs: Operand) -> ParamExpr {
        (self.expr() / rhs.0).into()
    }

    fn __rtruediv__(&self, lhs: Operand) -> ParamExpr {
        (lhs.0 / self.expr()).into()
    }

    fn __pow__(&self, exponent: Operand, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<ParamExpr> {
        expr::pow(self.expr(), exponent.0, modulo)
    }

    fn __rpow__(&self, base: Operand, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<ParamExpr> {
        expr::pow(base.0, self.expr(), modulo)
    }

    fn __neg__(&self) -> ParamExpr {
        (-self.expr()).into()
    }
}

impl Param {
    fn expr(&self) -> polypus_circuit::ParamExpr {
        polypus_circuit::ParamExpr::param(self.index)
    }
}

/// An angle argument: a number (fixed angle), a [`Param`] reference or a
/// [`ParamExpr`] expression. A complex number, Python's or NumPy's, whatever
/// its imaginary part, is a `TypeError` (`angle is …, a complex number`)
/// rather than an angle cut to its real part (#637).
pub(crate) enum AngleArg {
    Fixed(f64),
    Param(usize),
    Expr(polypus_circuit::ParamExpr),
}

impl<'a, 'py> FromPyObject<'a, 'py> for AngleArg {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(p) = ob.extract::<PyRef<'_, Param>>() {
            return Ok(AngleArg::Param(p.index));
        }
        if let Ok(e) = ob.extract::<PyRef<'_, ParamExpr>>() {
            return Ok(AngleArg::Expr(e.inner.clone()));
        }
        // Before `float()`, which drops the imaginary part of a NumPy complex
        // number with a `ComplexWarning` (#637). The parameter's name is not
        // known here: PyO3 adds it in a note, on Python 3.11 and later.
        RealReader::new(ob.py())?.refuse_complex(&ob, || "angle".to_string())?;
        if let Ok(v) = ob.extract::<f64>() {
            return Ok(AngleArg::Fixed(v));
        }
        Err(PyTypeError::new_err(
            "angle must be a number, polypus.Param or polypus.ParamExpr",
        ))
    }
}

/// Native Rust quantum circuit with OpenQASM 2.0 and OpenQASM 3 import and
/// export.
///
/// Construction and parameter binding run in pure Rust (no GIL), which makes
/// per-candidate binding during training parallelisable in ways a Qiskit
/// circuit can never be. Methods return `self`, so calls can be chained:
///
/// ```python
/// qc = (polypus.Circuit(3)
///       .h(0).h(1).h(2)
///       .rzz(0, 1, polypus.Param(0))
///       .rx(0, polypus.Param(1))
///       .measure_all())
/// polypus.train(qc, polypus.DE(...), dimensions=2, ...)
/// ```
///
/// Every integer of the builder (`num_qubits`, each qubit and classical bit,
/// `barrier`'s and `compose`'s `qubits`, `draw`'s `fold`) is an integer from 0
/// to the largest `usize`: another one raises `ValueError` naming the argument
/// and the value, and a value that is not an integer (a `bool`, NumPy's
/// `bool_` or a `float` too) `TypeError`, leaving the circuit unchanged
/// (contract C-11, **Builder integers**).
#[pyclass(module = "polypus")]
pub struct Circuit {
    pub(crate) inner: ParameterizedCircuit,
    /// The `with circuit.if_bit(k):` block in progress, if any.
    pub(crate) block: Option<OpenBlock>,
}

/// A conditional block in progress: the gates it holds are checked as they
/// come but appended only when the block exits cleanly, so a block either
/// adds all its gates or none.
pub(crate) struct OpenBlock {
    cbit: usize,
    gates: Vec<GateInstruction>,
    /// A gate was refused inside the block: the block is discarded on exit.
    poisoned: bool,
}

impl Circuit {
    /// Access the wrapped native circuit (used by the entry points to build
    /// `CircuitSource::Native` / `BoundCircuit::Qasm2`).
    ///
    /// Raises `ValueError` while an `if_bit` block is open: the block's
    /// pending gates are not in the circuit yet, so any reader would miss them.
    pub(crate) fn native(&self) -> PyResult<&ParameterizedCircuit> {
        self.ensure_closed()?;
        Ok(&self.inner)
    }

    /// The one guard every reader of the circuit's contents goes through.
    fn ensure_closed(&self) -> PyResult<()> {
        match &self.block {
            None => Ok(()),
            Some(block) => Err(PyValueError::new_err(format!(
                "the circuit cannot be read inside an open if_bit({}) block: its {} pending \
                 gate(s) are added when the block exits",
                block.cbit,
                block.gates.len()
            ))),
        }
    }

    /// The gate angle for `arg`; an expression is stored in the circuit
    /// ([`ParameterizedCircuit::add_expr`]), which validates it.
    fn angle(&mut self, arg: AngleArg) -> PyResult<GateParam> {
        Ok(match arg {
            AngleArg::Fixed(v) => GateParam::Fixed(v),
            AngleArg::Param(i) => GateParam::Param(i),
            AngleArg::Expr(e) => self.inner.add_expr(e).map_err(to_py_err)?,
        })
    }
}

/// Push `gate` onto the builder, translating errors to Python exceptions and
/// returning `self` for chaining.
fn push(mut slf: PyRefMut<'_, Circuit>, gate: GateInstruction) -> PyResult<PyRefMut<'_, Circuit>> {
    let this = &mut *slf;
    match this.block.as_mut() {
        // Inside `if_bit`: check now, append on a clean exit.
        Some(block) => match this.inner.check_if_bit(block.cbit, &gate) {
            Ok(()) => block.gates.push(gate),
            Err(e) => {
                block.poisoned = true;
                return Err(to_py_err(e));
            }
        },
        None => this.inner.try_push(gate).map_err(to_py_err)?,
    }
    Ok(slf)
}

/// The context manager `Circuit.if_bit` returns.
#[pyclass(module = "polypus", skip_from_py_object)]
struct IfBitBlock {
    circuit: Py<Circuit>,
    cbit: usize,
    /// Entered and not yet exited.
    open: bool,
}

#[pymethods]
impl IfBitBlock {
    fn __enter__(&mut self, py: Python<'_>) -> PyResult<Py<Circuit>> {
        if self.open {
            return Err(PyValueError::new_err("this if_bit block is already open"));
        }
        let mut circuit = self.circuit.try_borrow_mut(py)?;
        if circuit.block.is_some() {
            return Err(PyValueError::new_err(
                "if_bit blocks cannot be nested: a conditional gate must be a single unitary",
            ));
        }
        // A bit past the classical bound fails here, not at the first gate.
        if let Some(e) = circuit
            .inner
            .check_if_bit(self.cbit, &GateInstruction::Id(0))
            .err()
        {
            if !matches!(e, CircuitError::QubitOutOfRange { .. }) {
                return Err(to_py_err(e));
            }
        }
        circuit.block = Some(OpenBlock {
            cbit: self.cbit,
            gates: Vec::new(),
            poisoned: false,
        });
        self.open = true;
        drop(circuit);
        Ok(self.circuit.clone_ref(py))
    }

    #[pyo3(signature = (exc_type=None, exc_value=None, traceback=None))]
    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: Option<&Bound<'_, PyAny>>,
        exc_value: Option<&Bound<'_, PyAny>>,
        traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let _ = (exc_value, traceback);
        if !self.open {
            return Ok(false);
        }
        self.open = false;
        let mut circuit = self.circuit.try_borrow_mut(py)?;
        let Some(block) = circuit.block.take() else {
            return Ok(false);
        };
        if exc_type.is_some() {
            return Ok(false);
        }
        if block.poisoned {
            return Err(PyValueError::new_err(
                "an if_bit block that refused a gate adds nothing; the block was discarded",
            ));
        }
        circuit
            .inner
            .push_if_bit_block(block.cbit, block.gates)
            .map_err(to_py_err)?;
        Ok(false)
    }
}

/// Compute the full statevector of a native `polypus.Circuit` with the pure-Rust
/// `polypus-sim` backend (no Qiskit, no OpenQASM round-trip).
///
/// `params` supplies one value per free parameter; omit it for a circuit that
/// has none. Returns the `2^n` complex amplitudes as a **`numpy.ndarray` of
/// `dtype=complex128`**, in Qiskit little-endian order (qubit 0 is the
/// least-significant bit), so it can be compared directly with
/// `qiskit.quantum_info.Statevector` (whose `.data` is the same dtype) and fed
/// straight into NumPy without a conversion step.
///
/// The simulation runs **GIL-free** — only the cheap parameter binding and the
/// conversion of the result hold the GIL — so other Python threads keep making
/// progress while it runs (see `docs/ENGINEERING.md` §3).
///
/// **Interruptible.** A `KeyboardInterrupt` takes effect *mid-simulation*
/// (issue #110): the gate loop calls back into this function at checkpoints at
/// least ~25ms apart, each of which reacquires the GIL just long enough to
/// check for a pending signal — and, if one is pending, abandons the run and
/// raises that original exception verbatim. The throttling lives inside
/// `polypus-sim` and is what keeps this cheap: a circuit that finishes inside
/// one interval never calls back at all, the frequency does not depend on how
/// expensive an individual gate is, and the interval stretches to keep the
/// callback under ~5% of the run (which matters when another Python thread
/// holds the GIL and reacquiring it costs milliseconds). What is *not*
/// interruptible is the `2^n` allocation below.
///
/// **Qubit ceiling.** A dense statevector needs `2^n` complex amplitudes
/// (`16 · 2^n` bytes), so the backend refuses circuits with more than
/// [`polypus_sim::MAX_QUBITS`] qubits (40 ≈ 16 TiB) and raises a `ValueError`
/// naming the requested and the supported count **before** attempting any
/// allocation. Below 40, the memory budget decides (see below); where no memory
/// limit is detected (macOS, Windows) the ceiling stays at 30 qubits (≈ 16 GiB),
/// with the same `ValueError`, unless `POLYPUS_MEM_BUDGET` is set (issue #428). `polypus.Circuit` itself is deliberately unbounded (see
/// `Circuit::new`): the ceiling belongs to this backend, not to the IR. Note
/// that what a call near the ceiling spends its time on is *allocating* that
/// buffer, not handing it to Python: even a gateless 30-qubit circuit costs ~5s
/// (measured), essentially all of it `Statevector::new`'s 16 GiB allocation. The
/// ceiling bounds memory, not wall-clock time — cost scales with gates × `2^n`
/// and nothing bounds the gate count, which is why the run has to stay
/// interruptible (see above) rather than relying on being short.
///
/// **Memory budget.** Below the ceiling, the `16 · 2^n`-byte statevector is also
/// checked against the same memory budget the native backend applies (issue
/// #215): `POLYPUS_MEM_BUDGET` when set, else the detected RAM/cgroup limit minus
/// a safety reserve. One that does not fit raises
/// `polypus.InsufficientMemoryError` (a `polypus.PolypusError`) before anything
/// is allocated, instead of the process being killed by the out-of-memory killer;
/// one that fits runs, whatever its width up to the ceiling. With no limit
/// detected (macOS, Windows) nothing below 30 qubits is refused. The ceiling's
/// `ValueError` is checked first.
///
/// **`fusion`** (default `true`) controls [`polypus_sim::StatevectorSimulator::fusion`]:
/// whether consecutive gates may be fused into fewer buffer passes before
/// applying them. Fusion only changes performance, never the result (up to
/// floating-point rounding order); pass `fusion=False` for a strictly
/// gate-by-gate simulation of exactly the circuit as written.
///
/// ```python
/// import polypus
/// qc = polypus.Circuit(2).h(0).cx(0, 1)
/// amps = polypus.statevector(qc)          # array([0.707…+0j, 0j, 0j, 0.707…+0j])
/// ```
#[pyfunction(signature = (qc, params = None, fusion = true))]
pub fn statevector<'py>(
    qc: PyRef<'py, Circuit>,
    #[pyo3(from_py_with = real_arg::params)] params: Option<Vec<f64>>,
    fusion: bool,
) -> PyResult<Bound<'py, PyArray1<polypus_sim::C64>>> {
    let params = params.unwrap_or_default();
    // Read Python's log levels before the GIL is released below (`python_log`).
    super::python_log::refresh_levels(qc.py());
    // This entry point is always the native statevector path: calibrate the
    // gate-parallel threshold lazily on the first call (#351), then surface the
    // one-time, default-visible warning if it fell back to the static default
    // (stale calibration).
    super::calibration::prepare_native_threshold(qc.py())?;
    // Binding stays on this side of the release: it is O(gates), allocates
    // nothing of size `2^n`, and reads the circuit through the `PyRef`.
    let concrete = qc.native()?.assign_parameters(&params).map_err(to_py_err)?;
    // A dynamic circuit has no single final state (contract C-4, ADR 0011):
    // refused first, so one too wide to fit is still refused as dynamic.
    polypus_sim::reject_dynamic(&concrete).map_err(|e| PyValueError::new_err(e.to_string()))?;
    // Refuse a statevector the memory budget cannot hold before allocating it
    // (issue #215). Above the ceiling the simulator's `ValueError` stays the error.
    statevector_memory_check(concrete.num_qubits(), active_budget())?;
    // The simulation is the expensive, pure-Rust part: release the GIL for it
    // so it cannot stall every other Python thread (docs/ENGINEERING.md §3).
    //
    // Cancellation hook: `polypus-sim`'s gate loop calls this closure
    // periodically (throttled on its side to ≥25ms apart *and* to a small
    // fraction of the run, so the frequency is decoupled from gate cost and a
    // fast circuit never pays for it). Reacquiring the GIL from inside
    // `detach` is a *fresh* attach, not a reuse: `detach` resets the thread's
    // attachment, so `Python::attach` here could panic, hang, or attach to a
    // finalizing interpreter, if the interpreter were shutting down (e.g. a
    // daemon thread at exit, on any Python version). The hook therefore
    // attaches with `attach_or` (§9, see `poll_for_cancellation`) and, when the
    // interpreter cannot be reached, reports a cancellation: the run's result
    // could never be handed back to Python anyway, so it stops at once.
    // `check_signals()` is what turns a pending SIGINT into a
    // `KeyboardInterrupt` *mid-run*, since releasing the GIL does not by itself
    // process signals (§3).
    //
    // The `PyErr` cannot travel back through `SimError` (`polypus-sim` is
    // Python-free by design, §2), so it is stashed here and recovered below —
    // the same problem `OracleErrorSlot` solves for the optimizer oracles, and
    // the same reason: a generic trait boundary must not downgrade the real
    // exception. No `Arc<Mutex<...>>` is needed, though: `statevector` is
    // single-shot, and the hook runs on this very thread (the simulation is
    // inline in `detach`, not on a worker), so a `&mut` local is enough.
    // That is also why `check_signals()` is effective at all: it is a no-op off
    // the main thread, and this closure runs on whichever thread called us.
    let mut pending: Option<PyErr> = None;
    let outcome = qc
        .py()
        .detach(|| simulate_cancellable(&concrete, fusion, &mut pending));
    let sv = match outcome {
        Ok(sv) => sv,
        // Propagate the *real* pending exception verbatim. Mapping this through
        // `PyValueError::new_err(e.to_string())` like the variants below would
        // silently downgrade a `KeyboardInterrupt` into a bogus `ValueError`
        // (and `check_signals()` cannot be re-run to recover it: raising it
        // cleared the pending flag).
        Err(SimError::Cancelled) => return Err(cancellation_error(pending)),
        Err(e) => return Err(PyValueError::new_err(e.to_string())),
    };
    // A signal that arrived after the last checkpoint (or during the `2^n`
    // allocation, which has no checkpoint) is still honored here, the moment
    // the GIL is reacquired and before the amplitudes are handed to NumPy.
    qc.py().check_signals()?;
    // `into_amplitudes` (not `amplitudes().to_vec()`) so the `2^n`-element
    // buffer moves into the array instead of being copied: `sv` is owned here
    // and dropped immediately after.
    Ok(sv.into_amplitudes().into_pyarray(qc.py()))
}

/// What `statevector` checks before allocating a `num_qubits`-qubit statevector
/// under `budget` (issue #428): with a known limit, the budget decides up to
/// [`polypus_sim::MAX_QUBITS`] (`polypus.InsufficientMemoryError` when it does
/// not fit); with no limit detected, statevectors stop at 30 qubits with the
/// simulator's ceiling `ValueError`, naming `POLYPUS_MEM_BUDGET`. Above
/// `MAX_QUBITS` nothing is checked here: the simulator's own `ValueError` is the
/// error.
pub(super) fn statevector_memory_check(
    num_qubits: usize,
    budget: crate::infrastructure::MemBudget,
) -> PyResult<()> {
    match check_statevector_against(num_qubits, polypus_sim::MAX_QUBITS, budget) {
        Ok(()) => Ok(()),
        Err(StatevectorRefusal::Ceiling(refused)) => {
            let ceiling = SimError::TooManyQubits {
                requested: refused.num_qubits,
                max: refused.max,
            };
            Err(PyValueError::new_err(format!(
                "{ceiling}; {}",
                refused.hint()
            )))
        }
        Err(StatevectorRefusal::Memory(e)) => {
            Err(crate::exceptions::insufficient_memory_to_pyerr(&e))
        }
    }
}

/// The part of `statevector` that runs detached: simulate `circuit`, polling
/// [`poll_for_cancellation`] at the simulator's checkpoints. A pending signal
/// is stashed in `pending`. Pure Rust apart from that hook, so it can be tested
/// without an interpreter.
pub(super) fn simulate_cancellable(
    circuit: &ConcreteCircuit,
    fusion: bool,
    pending: &mut Option<PyErr>,
) -> Result<Statevector, SimError> {
    let mut cancelled = || poll_for_cancellation(pending);
    StatevectorSimulator {
        fusion,
        ..StatevectorSimulator::new()
    }
    .run_cancellable(circuit, Some(&mut cancelled))
}

/// The exception a cancelled `statevector` raises: the pending signal's own
/// (a Ctrl+C stays a `KeyboardInterrupt`), or, when the hook cancelled because
/// the interpreter became unreachable (shutdown), the `KeyboardInterrupt` every
/// other site reached while detached ends in for the same event
/// ([`InterpreterUnavailable`]): it is an abort, not an invalid input.
pub(super) fn cancellation_error(pending: Option<PyErr>) -> PyErr {
    pending.unwrap_or_else(|| {
        crate::exceptions::interpreter_unavailable_to_pyerr(InterpreterUnavailable)
    })
}

/// Body of the `statevector` cancellation hook, run while detached: `true`
/// cancels the simulation. A pending signal is stashed in `pending` so the real
/// exception can be re-raised; an interpreter that cannot be attached to
/// (shutting down) cancels too, without a pending exception.
pub(super) fn poll_for_cancellation(pending: &mut Option<PyErr>) -> bool {
    attach_or(
        || true,
        |py| match py.check_signals() {
            Ok(()) => false,
            Err(err) => {
                *pending = Some(err);
                true
            }
        },
    )
}

#[pymethods]
impl Circuit {
    /// Build an empty circuit on `num_qubits` qubits.
    ///
    /// **Intentionally unbounded.** A `Circuit` is backend-agnostic IR: the same
    /// object is routed by `polypus.run_quantum_circuit` to the native
    /// statevector simulator, CUNQA, QMIO or Aer, and those capacities differ.
    /// [`polypus_sim::MAX_QUBITS`] is the dense-statevector limit and is
    /// enforced where it applies — when a circuit is *simulated* (see
    /// [`statevector`]) — so checking it here would reject circuits that are
    /// perfectly valid for the other backends.
    #[new]
    fn new(num_qubits: Index) -> PyResult<Self> {
        Ok(Circuit {
            inner: ParameterizedCircuit::new(index("num_qubits", &num_qubits)?),
            block: None,
        })
    }

    /// Import an OpenQASM 2.0 program (inverse of [`to_qasm2`](Circuit::to_qasm2)).
    ///
    /// Accepts the QASM this class exports plus Qiskit's `qasm2.dumps` output,
    /// `gate` declarations included (every instruction — `p`, `u1`, `u2`, `u`,
    /// `id` and calls of declared gates included — is kept one-to-one under its
    /// own spelling; only the builtins `U`/`CX` become `u`/`cx`; multiple
    /// registers are flattened in declaration order). Two shapes come back in
    /// canonical form: a barrier listing every qubit in order is the
    /// whole-register `barrier()`, and the measurements `q[k] -> c[k]` of
    /// every qubit in order are one `measure_all()`. The
    /// result is fully concrete (`num_params == 0`); builder methods can keep
    /// extending it.
    ///
    /// ```python
    /// qc = polypus.Circuit.from_qasm2(qiskit.qasm2.dumps(qiskit_circuit))
    /// ```
    #[staticmethod]
    fn from_qasm2(source: &str) -> PyResult<Self> {
        Ok(Circuit {
            inner: ParameterizedCircuit::from_qasm2(source).map_err(to_py_err)?,
            block: None,
        })
    }

    /// Import a program in the **OpenQASM 3 profile with Qiskit phase
    /// conventions** (inverse of [`to_qasm3`](Circuit::to_qasm3)).
    ///
    /// The profile is the straight-line part of OpenQASM 3 that carries a
    /// parameterised, terminal-measurement circuit: `include "stdgates.inc";`
    /// (provided internally; no file is ever read), `qubit` and `bit`
    /// registers, `input float[64]` parameters, calls of `U`, of the
    /// `stdgates.inc` gates and of gates declared with `gate` blocks,
    /// `barrier`, and measurements assigned to bits. Angles are expressions of
    /// the inputs and the constants `pi`, `tau` and `euler`, evaluated in
    /// binary64 exactly as written. Anything else — control flow, `reset`,
    /// classical computation, subroutines, gate modifiers, `gphase`, timing,
    /// arrays, physical qubits — raises `ValueError` naming the construct and
    /// its line, as does a division of two integers (`1/2`, integer division
    /// in OpenQASM 3: write `1.0/2`).
    ///
    /// Each `input` is a free parameter, in declaration order (unused ones
    /// included) and under its name ([`param_names`](Circuit::param_names)):
    /// bind values in that order. `U` becomes `u`, `CX` becomes `cx`, `phase`
    /// becomes `p` and `cphase` becomes `cp`; every other gate keeps its name,
    /// and a declared gate stays a declared gate whatever its name.
    ///
    /// **Phase convention.** `U`, `u2` and `u3` are read with Qiskit's
    /// matrices, which differ from the OpenQASM 3 specification's by the
    /// global phases e^{-iθ/2} (`U`) and e^{i(φ+λ)/2} (`u2`, `u3`).
    /// Statevector amplitudes may therefore differ from those of a reader that
    /// follows the specification by these factors; probabilities, counts and
    /// expectation values do not. Every other `stdgates.inc` gate follows the
    /// specification. That Polypus reads Qiskit's `qasm3.dumps` output as
    /// Qiskit does is tested for the Qiskit versions the test suite pins, not
    /// guaranteed in general.
    ///
    /// ```python
    /// qc = polypus.Circuit.from_qasm3(qiskit.qasm3.dumps(qiskit_circuit))
    /// qc.param_names          # Qiskit's (mangled) input names, in order
    /// ```
    #[staticmethod]
    fn from_qasm3(py: Python<'_>, source: &str) -> PyResult<Self> {
        // Pure Rust, bounded by the importer's budgets but not instant on a
        // large program: do not hold the GIL (docs/ENGINEERING.md §3).
        let inner = py
            .detach(|| ParameterizedCircuit::from_qasm3(source))
            .map_err(to_py_err)?;
        Ok(Circuit { inner, block: None })
    }

    /// The name of each free parameter, in index order (`num_params` names).
    ///
    /// Parameters imported from OpenQASM 3 keep their `input` names; every
    /// other one is `theta_<index>` (or, if that is taken, the first free
    /// `theta_<index>_<k>`), including indices no gate uses. The names belong
    /// to the circuit: they survive copies and the OpenQASM 3 round trip, and
    /// `to_qasm3` writes them as the program's inputs.
    #[getter]
    fn param_names(&self) -> PyResult<Vec<String>> {
        self.ensure_closed()?;
        Ok(self.inner.param_names())
    }

    /// Number of qubits in the quantum register.
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Number of free (trainable) parameters.
    #[getter]
    fn num_params(&self) -> PyResult<usize> {
        self.ensure_closed()?;
        Ok(self.inner.num_params())
    }

    /// Size of the implicit classical register: the bits the measurements
    /// need (`max(cbit) + 1`, `num_qubits` with `measure_all`, 0 without
    /// measurements).
    #[getter]
    fn num_clbits(&self) -> PyResult<usize> {
        self.ensure_closed()?;
        Ok(self.inner.num_clbits())
    }

    /// Width of the classical register the exports write and a measured
    /// circuit's counts are keyed at: the bits an imported program declares,
    /// or `num_clbits` if that is wider or nothing was declared (contract C-3).
    #[getter]
    fn clbits_width(&self) -> PyResult<usize> {
        self.ensure_closed()?;
        Ok(self.inner.clbits_width())
    }

    // ── Single-qubit gates ───────────────────────────────────────────────

    fn h(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::H(qubit))
    }

    fn x(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::X(qubit))
    }

    fn y(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::Y(qubit))
    }

    fn z(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::Z(qubit))
    }

    fn s(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::S(qubit))
    }

    fn t(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::T(qubit))
    }

    fn sdg(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::Sdg(qubit))
    }

    fn tdg(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::Tdg(qubit))
    }

    /// Identity gate `id`: no effect on the state, but kept as an instruction
    /// (it counts towards gate count and depth, as in Qiskit).
    fn id(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::Id(qubit))
    }

    fn rx(
        mut slf: PyRefMut<'_, Self>,
        qubit: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let theta = slf.angle(theta)?;
        push(slf, GateInstruction::Rx { qubit, theta })
    }

    fn ry(
        mut slf: PyRefMut<'_, Self>,
        qubit: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let theta = slf.angle(theta)?;
        push(slf, GateInstruction::Ry { qubit, theta })
    }

    fn rz(
        mut slf: PyRefMut<'_, Self>,
        qubit: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let theta = slf.angle(theta)?;
        push(slf, GateInstruction::Rz { qubit, theta })
    }

    /// Generic single-qubit gate `u3(theta, phi, lam)`.
    fn u(
        mut slf: PyRefMut<'_, Self>,
        qubit: Index,
        theta: AngleArg,
        phi: AngleArg,
        lam: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let theta = slf.angle(theta)?;
        let phi = slf.angle(phi)?;
        let lam = slf.angle(lam)?;
        push(
            slf,
            GateInstruction::U {
                qubit,
                theta,
                phi,
                lam,
            },
        )
    }

    // ── Two-qubit gates ──────────────────────────────────────────────────

    fn cx(slf: PyRefMut<'_, Self>, control: Index, target: Index) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::Cx(control, target))
    }

    fn cz(slf: PyRefMut<'_, Self>, control: Index, target: Index) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::Cz(control, target))
    }

    /// SWAP: exchange the states of qubits `q0` and `q1`.
    fn swap(slf: PyRefMut<'_, Self>, q0: Index, q1: Index) -> PyResult<PyRefMut<'_, Self>> {
        let q0 = index("q0", &q0)?;
        let q1 = index("q1", &q1)?;
        push(slf, GateInstruction::Swap(q0, q1))
    }

    fn rzz(
        mut slf: PyRefMut<'_, Self>,
        q0: Index,
        q1: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let q0 = index("q0", &q0)?;
        let q1 = index("q1", &q1)?;
        let theta = slf.angle(theta)?;
        push(slf, GateInstruction::Rzz { q0, q1, theta })
    }

    fn rxx(
        mut slf: PyRefMut<'_, Self>,
        q0: Index,
        q1: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let q0 = index("q0", &q0)?;
        let q1 = index("q1", &q1)?;
        let theta = slf.angle(theta)?;
        push(slf, GateInstruction::Rxx { q0, q1, theta })
    }

    /// Controlled phase gate `cp(theta)` on `(q0, q1)`.
    fn cp(
        mut slf: PyRefMut<'_, Self>,
        q0: Index,
        q1: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let q0 = index("q0", &q0)?;
        let q1 = index("q1", &q1)?;
        let theta = slf.angle(theta)?;
        push(slf, GateInstruction::Cp { q0, q1, theta })
    }

    // ── The rest of qelib1.inc ───────────────────────────────────────────

    /// √X gate `sx`.
    fn sx(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::Sx(qubit))
    }

    /// √X† gate `sxdg`.
    fn sxdg(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::Sxdg(qubit))
    }

    /// Controlled-Y `cy(control, target)`.
    fn cy(slf: PyRefMut<'_, Self>, control: Index, target: Index) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::Cy(control, target))
    }

    /// Controlled-Hadamard `ch(control, target)`.
    fn ch(slf: PyRefMut<'_, Self>, control: Index, target: Index) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::Ch(control, target))
    }

    /// Controlled-√X `csx(control, target)`.
    fn csx(slf: PyRefMut<'_, Self>, control: Index, target: Index) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::Csx(control, target))
    }

    /// Toffoli `ccx(control0, control1, target)`.
    fn ccx(
        slf: PyRefMut<'_, Self>,
        control0: Index,
        control1: Index,
        target: Index,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let control0 = index("control0", &control0)?;
        let control1 = index("control1", &control1)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::Ccx(control0, control1, target))
    }

    /// Fredkin `cswap(control, target0, target1)`.
    fn cswap(
        slf: PyRefMut<'_, Self>,
        control: Index,
        target0: Index,
        target1: Index,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target0 = index("target0", &target0)?;
        let target1 = index("target1", &target1)?;
        push(slf, GateInstruction::Cswap(control, target0, target1))
    }

    /// Controlled X-rotation `crx(control, target, theta)`.
    fn crx(
        mut slf: PyRefMut<'_, Self>,
        control: Index,
        target: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        let theta = slf.angle(theta)?;
        push(
            slf,
            GateInstruction::Crx {
                control,
                target,
                theta,
            },
        )
    }

    /// Controlled Y-rotation `cry(control, target, theta)`.
    fn cry(
        mut slf: PyRefMut<'_, Self>,
        control: Index,
        target: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        let theta = slf.angle(theta)?;
        push(
            slf,
            GateInstruction::Cry {
                control,
                target,
                theta,
            },
        )
    }

    /// Controlled Z-rotation `crz(control, target, theta)`.
    fn crz(
        mut slf: PyRefMut<'_, Self>,
        control: Index,
        target: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        let theta = slf.angle(theta)?;
        push(
            slf,
            GateInstruction::Crz {
                control,
                target,
                theta,
            },
        )
    }

    /// Controlled phase in its `cu1` spelling, `cu1(q0, q1, theta)`: the same
    /// operator as `cp`, exported as `cu1`.
    fn cu1(
        mut slf: PyRefMut<'_, Self>,
        q0: Index,
        q1: Index,
        theta: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let q0 = index("q0", &q0)?;
        let q1 = index("q1", &q1)?;
        let theta = slf.angle(theta)?;
        push(slf, GateInstruction::Cu1 { q0, q1, theta })
    }

    /// Controlled `u3`: `cu3(control, target, theta, phi, lam)`.
    fn cu3(
        mut slf: PyRefMut<'_, Self>,
        control: Index,
        target: Index,
        theta: AngleArg,
        phi: AngleArg,
        lam: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        let theta = slf.angle(theta)?;
        let phi = slf.angle(phi)?;
        let lam = slf.angle(lam)?;
        push(
            slf,
            GateInstruction::Cu3 {
                control,
                target,
                theta,
                phi,
                lam,
            },
        )
    }

    /// Controlled `u` with phase `gamma` on the controlled branch (Qiskit's
    /// `cu`): `cu(control, target, theta, phi, lam, gamma)`.
    fn cu(
        mut slf: PyRefMut<'_, Self>,
        control: Index,
        target: Index,
        theta: AngleArg,
        phi: AngleArg,
        lam: AngleArg,
        gamma: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let control = index("control", &control)?;
        let target = index("target", &target)?;
        let theta = slf.angle(theta)?;
        let phi = slf.angle(phi)?;
        let lam = slf.angle(lam)?;
        let gamma = slf.angle(gamma)?;
        push(
            slf,
            GateInstruction::Cu {
                control,
                target,
                theta,
                phi,
                lam,
                gamma,
            },
        )
    }

    /// Phase gate `p(qubit, lam)`.
    fn p(mut slf: PyRefMut<'_, Self>, qubit: Index, lam: AngleArg) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let lam = slf.angle(lam)?;
        push(slf, GateInstruction::P { qubit, lam })
    }

    /// `u1(qubit, lam)`: the phase gate in its `u1` spelling.
    fn u1(
        mut slf: PyRefMut<'_, Self>,
        qubit: Index,
        lam: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let lam = slf.angle(lam)?;
        push(slf, GateInstruction::U1 { qubit, lam })
    }

    /// `u2(qubit, phi, lam)` (= `u3(π/2, phi, lam)`).
    fn u2(
        mut slf: PyRefMut<'_, Self>,
        qubit: Index,
        phi: AngleArg,
        lam: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let phi = slf.angle(phi)?;
        let lam = slf.angle(lam)?;
        push(slf, GateInstruction::U2 { qubit, phi, lam })
    }

    /// `u0(gamma)`: the identity ("idle for `gamma` units"), kept as an
    /// instruction like `id`.
    fn u0(
        mut slf: PyRefMut<'_, Self>,
        qubit: Index,
        gamma: AngleArg,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let gamma = slf.angle(gamma)?;
        push(slf, GateInstruction::U0 { qubit, gamma })
    }

    /// Simplified Toffoli `rccx(control0, control1, target)`, up to relative
    /// phases.
    fn rccx(
        slf: PyRefMut<'_, Self>,
        control0: Index,
        control1: Index,
        target: Index,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let control0 = index("control0", &control0)?;
        let control1 = index("control1", &control1)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::Rccx(control0, control1, target))
    }

    /// Simplified 3-controlled Toffoli `rc3x(c0, c1, c2, target)`, up to
    /// relative phases.
    fn rc3x(
        slf: PyRefMut<'_, Self>,
        c0: Index,
        c1: Index,
        c2: Index,
        target: Index,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let c0 = index("c0", &c0)?;
        let c1 = index("c1", &c1)?;
        let c2 = index("c2", &c2)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::Rc3x(c0, c1, c2, target))
    }

    /// 3-controlled X `c3x(c0, c1, c2, target)`.
    fn c3x(
        slf: PyRefMut<'_, Self>,
        c0: Index,
        c1: Index,
        c2: Index,
        target: Index,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let c0 = index("c0", &c0)?;
        let c1 = index("c1", &c1)?;
        let c2 = index("c2", &c2)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::C3x(c0, c1, c2, target))
    }

    /// 3-controlled √X `c3sqrtx(c0, c1, c2, target)`.
    fn c3sqrtx(
        slf: PyRefMut<'_, Self>,
        c0: Index,
        c1: Index,
        c2: Index,
        target: Index,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let c0 = index("c0", &c0)?;
        let c1 = index("c1", &c1)?;
        let c2 = index("c2", &c2)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::C3sqrtx(c0, c1, c2, target))
    }

    /// 4-controlled X `c4x(c0, c1, c2, c3, target)`.
    fn c4x(
        slf: PyRefMut<'_, Self>,
        c0: Index,
        c1: Index,
        c2: Index,
        c3: Index,
        target: Index,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let c0 = index("c0", &c0)?;
        let c1 = index("c1", &c1)?;
        let c2 = index("c2", &c2)?;
        let c3 = index("c3", &c3)?;
        let target = index("target", &target)?;
        push(slf, GateInstruction::C4x(c0, c1, c2, c3, target))
    }

    // ── Non-unitary instructions ─────────────────────────────────────────

    /// Barrier on all qubits, or on `qubits` when given.
    #[pyo3(signature = (qubits=None))]
    fn barrier(
        slf: PyRefMut<'_, Self>,
        qubits: Option<Vec<Index>>,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let qubits = indices("qubits", qubits)?;
        push(slf, GateInstruction::Barrier(qubits.unwrap_or_default()))
    }

    /// Measure `qubit` into classical bit `cbit`.
    fn measure(slf: PyRefMut<'_, Self>, qubit: Index, cbit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        let cbit = index("cbit", &cbit)?;
        push(slf, GateInstruction::Measure { qubit, cbit })
    }

    /// Measure every qubit `i` into classical bit `i`.
    fn measure_all(slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        push(slf, GateInstruction::MeasureAll)
    }

    /// Reset `qubit` to `|0>`. The circuit becomes dynamic.
    fn reset(slf: PyRefMut<'_, Self>, qubit: Index) -> PyResult<PyRefMut<'_, Self>> {
        let qubit = index("qubit", &qubit)?;
        push(slf, GateInstruction::Reset(qubit))
    }

    /// Context manager: every gate added inside the `with` block is applied
    /// only when classical bit `cbit` holds 1 (an unwritten bit reads 0).
    ///
    /// Each gate becomes one conditional instruction. The block is atomic: it
    /// adds all its gates or, when a gate is refused or an exception leaves
    /// the block, none. Only unitary gates may be conditioned: `measure`,
    /// `measure_all`, `reset`, `barrier`, `compose` and a nested `if_bit`
    /// raise `ValueError`. Catching a refused gate inside the block does not
    /// save it: the block is discarded on exit. While the block is open the
    /// circuit cannot be read (`len`, `is_dynamic`, the exports, `draw`, runs,
    /// `statevector`): they raise `ValueError`, because the pending gates are
    /// not in the circuit yet. The circuit becomes dynamic.
    ///
    /// ```python
    /// qc = polypus.Circuit(2).h(0).measure(0, 0)
    /// with qc.if_bit(0):
    ///     qc.x(1)
    /// ```
    fn if_bit(slf: &Bound<'_, Self>, cbit: Index) -> PyResult<IfBitBlock> {
        let cbit = index("cbit", &cbit)?;
        if slf.try_borrow()?.block.is_some() {
            return Err(PyValueError::new_err(
                "if_bit blocks cannot be nested: a conditional gate must be a single unitary",
            ));
        }
        Ok(IfBitBlock {
            circuit: slf.clone().unbind(),
            cbit,
            open: false,
        })
    }

    /// Whether the circuit needs one run per branch: it holds a `reset`, a
    /// conditional gate, or a gate after a measurement of one of its qubits.
    /// Dynamic circuits run on the native and Aer backends only.
    #[getter]
    fn is_dynamic(&self) -> PyResult<bool> {
        Ok(self.native()?.is_dynamic())
    }

    // ── Composition ──────────────────────────────────────────────────────

    /// Append the instructions of `other`, placing its qubit `i` on
    /// `qubits[i]` (by default its qubit `i` on qubit `i`), and return `self`.
    ///
    /// Use it to put a template on a subregister or to run one circuit after
    /// another. Free parameters are shared by index: `Param(0)` of `other` is
    /// `Param(0)` here, so a parameter both circuits use is bound once, and the
    /// result takes the names `other` gives to parameters this circuit does not
    /// name. Classical bits are not renumbered: a measurement keeps its bit,
    /// and `measure_all` placed on a subregister measures `qubits[i]` into bit
    /// `i`. `qc.compose(qc)` appends a copy of `qc`.
    ///
    /// ```python
    /// import polypus
    /// from polypus.circuits.templates import qft
    ///
    /// qc = polypus.Circuit(3).x(0).compose(qft(2), qubits=[1, 2])
    /// assert repr(qc) == "Circuit(num_qubits=3, num_params=0, gates=5)"
    /// ```
    ///
    /// Raises `ValueError`, leaving the circuit unchanged, when an integer of
    /// `qubits` is negative or larger than a `usize` holds (named by its
    /// position, `qubits[1]`), when `qubits` does not give one distinct qubit
    /// of this circuit per qubit of `other`, when an instruction acts on a
    /// qubit this circuit has measured, or when `other` names a parameter
    /// differently; `TypeError` when `other` is not a `Circuit`.
    #[pyo3(signature = (other, qubits = None))]
    fn compose<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, Circuit>,
        qubits: Option<Vec<Index>>,
    ) -> PyResult<Bound<'py, Self>> {
        let qubits = indices("qubits", qubits)?;
        // `qc.compose(qc)` would borrow the same object twice: copy it first.
        // A circuit a call in progress holds (an argument's `__index__` that
        // composes it) raises `RuntimeError` instead of panicking.
        let copy;
        let borrowed;
        let other = if other.is(slf) {
            copy = other.try_borrow()?.native()?.clone();
            &copy
        } else {
            borrowed = other.try_borrow()?;
            borrowed.native()?
        };
        let qubits = qubits.unwrap_or_else(|| (0..other.num_qubits()).collect());
        let mut this = slf.try_borrow_mut()?;
        if this.block.is_some() {
            return Err(PyValueError::new_err(
                "compose is not allowed inside an if_bit block",
            ));
        }
        let target = &mut this.inner;
        slf.py()
            .detach(|| target.try_compose(other, &qubits))
            .map_err(to_py_err)?;
        drop(this);
        Ok(slf.clone())
    }

    // ── Export ───────────────────────────────────────────────────────────

    /// Serialize to OpenQASM 2.0.
    ///
    /// For a parameterised circuit, pass `params` (one value per free
    /// parameter). For a fully fixed circuit, call with no arguments. A gate
    /// declared in OpenQASM 3 is written from its definition, renamed where
    /// OpenQASM 2.0 cannot take its name; one whose body uses `arcsin`,
    /// `arccos` or `arctan`, which OpenQASM 2.0 lacks, raises `ValueError`.
    ///
    /// The output is canonical, so `from_qasm2` followed by `to_qasm2` gives
    /// it back byte for byte: a barrier on every qubit in order is written as
    /// `barrier q;`, and `measure(k, k)` of every qubit in order as
    /// `measure q -> c;` (bit by bit when the classical register is wider
    /// than the qubits). It is the same program; `from_qasm2` reads them back
    /// as `barrier()` and `measure_all()`.
    #[pyo3(signature = (params=None))]
    fn to_qasm2(
        &self,
        #[pyo3(from_py_with = real_arg::params)] params: Option<Vec<f64>>,
    ) -> PyResult<String> {
        self.native()?
            .to_qasm2_with_params(&params.unwrap_or_default())
            .map_err(to_py_err)
    }

    /// Serialize to the **OpenQASM 3 profile with Qiskit phase conventions**
    /// (see [`from_qasm3`](Circuit::from_qasm3)).
    ///
    /// Without `params`, each free parameter is an `input float[64]` under its
    /// name ([`param_names`](Circuit::param_names)) and angles are written as
    /// the expressions they are. With `params` (one value per free parameter),
    /// the circuit is bound first and the program has no inputs.
    ///
    /// The output is canonical: importing it and exporting again gives the
    /// same text. `u` is written as the builtin `U` (with Qiskit's matrix, see
    /// the phase convention of `from_qasm3`); instructions `stdgates.inc`
    /// lacks (`rzz`, `rxx`, `sxdg`, `csx`, `cu1`, `cu3`, `u0`, `rccx`,
    /// `rc3x`, `c3x`, `c3sqrtx`, `c4x`) are calls of gates the output defines
    /// with the same matrices. Raises `ValueError` for a declared gate
    /// OpenQASM 3 cannot express (an OpenQASM 2.0 body with a barrier) or a
    /// program beyond what `from_qasm3` reads back (its size limits).
    ///
    /// ```python
    /// text = polypus.Circuit(1).rx(0, polypus.Param(0)).to_qasm3()
    /// qiskit.qasm3.loads(text)   # needs qiskit-qasm3-import
    /// ```
    #[pyo3(signature = (params=None))]
    fn to_qasm3(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = real_arg::params)] params: Option<Vec<f64>>,
    ) -> PyResult<String> {
        let circuit = self.native()?;
        py.detach(|| match &params {
            None => circuit.to_qasm3(),
            Some(values) => circuit.to_qasm3_with_params(values),
        })
        .map_err(to_py_err)
    }

    /// Serialize to a QIR Base Profile LLVM IR module (text `.ll`).
    ///
    /// For a parameterised circuit, pass `params` (one value per free
    /// parameter); for a fully fixed circuit, call with no arguments. Most
    /// gates map to a standard QIS intrinsic; `rzz`/`rxx`/`u3` are decomposed
    /// to the standard set and `barrier` is dropped. The output targets QIR
    /// Alliance consumers (e.g. Azure Quantum, Quantinuum).
    ///
    /// ```python
    /// qc = polypus.Circuit(2).h(0).cx(0, 1).measure_all()
    /// qir = qc.to_qir()                       # complete LLVM IR module
    /// ```
    #[pyo3(signature = (params=None))]
    fn to_qir(
        &self,
        #[pyo3(from_py_with = real_arg::params)] params: Option<Vec<f64>>,
    ) -> PyResult<String> {
        self.native()?
            .to_qir_with_params(&params.unwrap_or_default())
            .map_err(to_py_err)
    }

    /// Serialize to QIR LLVM bitcode (`.bc`) as Python `bytes`.
    ///
    /// Requires `llvm-as` to be available on `PATH`.
    #[pyo3(signature = (params=None))]
    fn to_qir_bitcode<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = real_arg::params)] params: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bitcode = self
            .native()?
            .to_qir_bitcode_with_params(&params.unwrap_or_default())
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bitcode))
    }

    /// Draw the circuit, natively (no Qiskit, no plotting library).
    ///
    /// * `output` — `"text"` (default): one wire per qubit drawn with Unicode
    ///   box characters, and a bundled classical wire `c` when the circuit
    ///   measures; `"svg"`: a standalone SVG document.
    /// * `ascii` — text only: draw with plain ASCII (`-`, `|`, `+`, `*`, `pi`)
    ///   for terminals and logs without Unicode.
    /// * `fold` — text only: wrap into pages at most this many characters wide
    ///   (default 80), an integer from 0 to the largest `usize` (another one
    ///   raises `ValueError`); `None` never wraps.
    ///
    /// Angles show as the circuit holds them: a free parameter by its name
    /// ([`param_names`](Circuit::param_names)), an expression as written, a
    /// fixed value as a multiple of π when it is one. `print(qc)` shows the
    /// text drawing, and Jupyter displays the SVG one.
    ///
    /// ```python
    /// qc = polypus.Circuit(2).h(0).cx(0, 1).measure_all()
    /// print(qc.draw())
    /// open("bell.svg", "w").write(qc.draw("svg"))
    /// ```
    #[pyo3(
        signature = (output="text", *, ascii=false, fold=Some(UnsignedArg::of(80))),
        text_signature = "($self, output='text', *, ascii=False, fold=80)"
    )]
    fn draw(&self, output: &str, ascii: bool, fold: Option<Index>) -> PyResult<String> {
        self.ensure_closed()?;
        let fold = fold.map(|fold| index("fold", &fold)).transpose()?;
        match output {
            "text" => Ok(self.inner.draw_text(TextOptions { ascii, fold })),
            "svg" => Ok(self.inner.draw_svg()),
            other => Err(PyValueError::new_err(format!(
                "output must be \"text\" or \"svg\", got {other:?}"
            ))),
        }
    }

    fn __str__(&self) -> PyResult<String> {
        Ok(self.native()?.draw_text(TextOptions::default()))
    }

    /// The SVG drawing, which IPython/Jupyter displays for a circuit.
    fn _repr_svg_(&self) -> PyResult<String> {
        Ok(self.native()?.draw_svg())
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.native()?.gates().len())
    }

    fn __repr__(&self) -> String {
        let dynamic = if self.inner.is_dynamic() {
            ", dynamic=True"
        } else {
            ""
        };
        // Inside an open block the repr shows the block instead of raising.
        let open = self.block.as_ref().map_or_else(String::new, |b| {
            format!(
                ", open if_bit({}) block with {} pending gate(s)",
                b.cbit,
                b.gates.len()
            )
        });
        format!(
            "Circuit(num_qubits={}, num_params={}, gates={}{dynamic}{open})",
            self.inner.num_qubits(),
            self.inner.num_params(),
            self.inner.gates().len()
        )
    }
}

/// Quantum Fourier Transform on `num_qubits` qubits, as a `polypus.Circuit`.
///
/// Follows the Qiskit `QFT` convention (big-endian, trailing qubit-reversal
/// swaps). The returned circuit has no free parameters and no measurements, so
/// it composes like any hand-built circuit — keep chaining gates, add
/// `measure_all()`, or run it directly.
///
/// * `inverse` — build the inverse transform (QFT†), the exact adjoint of the
///   forward circuit with the same arguments.
/// * `swaps` — include the qubit-reversal swaps (default `True`); set
///   `False` when the surrounding circuit already handles bit order.
///
/// Raises `ValueError` above 2827 qubits: the gate count grows quadratically,
/// and 2827 is the largest QFT the OpenQASM importers read back. A negative
/// `num_qubits` raises `ValueError` too, and a `bool` `TypeError`.
///
/// ```python
/// import polypus
/// qft = polypus.circuits.templates.qft(4)
/// result = polypus.run_quantum_circuit(qft.measure_all(), shots=1024,
///                                      infrastructure="local", backend="polypus")
/// counts = result.merged_counts
/// ```
#[pyfunction]
#[pyo3(signature = (num_qubits, inverse = false, swaps = true))]
pub fn qft(py: Python<'_>, num_qubits: Index, inverse: bool, swaps: bool) -> PyResult<Circuit> {
    let num_qubits = index("num_qubits", &num_qubits)?;
    let inner = py
        .detach(|| polypus_circuit::templates::qft_with_options(num_qubits, inverse, swaps))
        .map_err(to_py_err)?;
    Ok(Circuit { inner, block: None })
}

/// The order-finding circuit of Shor's algorithm, as a `polypus.Circuit`:
/// measuring its counting register estimates the order `r` of `a` modulo
/// `modulus`, the smallest `r > 0` with `a**r % modulus == 1`.
///
/// With `n = modulus.bit_length()` and `t = counting_qubits` (`2n` by
/// default), the qubits are the counting register `0..t`, then `x` (`n`
/// qubits, set to 1), `b` (`n + 1` qubits) and one ancilla: `t + 2n + 2` in
/// all. The circuit is Beauregard's: Hadamards on the counting register, a
/// multiplication of `x` by `a**(2**k) % modulus` controlled by counting qubit
/// `k`, and the inverse QFT of the counting register. Read as an integer
/// (qubit 0 is the least-significant bit), the counting register concentrates
/// on the values closest to `s * 2**t / r` for `s` in `range(r)`.
///
/// The circuit has no free parameters and no measurements: measure the
/// counting register yourself. It is built without the GIL. Moduli go up to 24
/// bits (98 qubits and 3.7 million gates), the largest whose circuit the
/// OpenQASM importers read back; with the default counting register `to_qasm3`
/// exports up to 16 bits, beyond which the text passes 32 MiB. Raises
/// `ValueError` for a `modulus` below 3 or above 24 bits, an `a` that is not
/// between 1 and `modulus - 1` or shares a factor with `modulus` (that factor
/// already divides it), and a `counting_qubits` not between 1 and `2n`. A
/// negative `a`, `modulus` or `counting_qubits`, or one larger than its type
/// holds, raises `ValueError` too, naming it; a `bool` raises `TypeError`.
///
/// ```python
/// import polypus
/// from polypus.circuits.templates import shor_order_finding
///
/// qc = shor_order_finding(7, 15)  # 8 counting qubits, then x, b and the ancilla
/// for k in range(8):
///     qc.measure(k, k)
/// result = polypus.run_quantum_circuit(qc, shots=1024,
///                                      infrastructure="local", backend="polypus")
/// counts = result.merged_counts   # peaks at 0, 64, 128 and 192: s * 256 / 4
/// ```
#[pyfunction]
#[pyo3(signature = (a, modulus, counting_qubits = None))]
pub fn shor_order_finding(
    py: Python<'_>,
    a: UnsignedArg<u64>,
    modulus: UnsignedArg<u64>,
    counting_qubits: Option<Index>,
) -> PyResult<Circuit> {
    let a = builder_integer("a", &a, u64::MAX)?;
    let modulus = builder_integer("modulus", &modulus, u64::MAX)?;
    let counting_qubits = counting_qubits
        .map(|counting_qubits| index("counting_qubits", &counting_qubits))
        .transpose()?;
    let inner = py
        .detach(|| polypus_circuit::templates::shor_order_finding(a, modulus, counting_qubits))
        .map_err(to_py_err)?;
    Ok(Circuit { inner, block: None })
}

/// The order-finding circuit of `shor_order_finding` with a semiclassical
/// inverse QFT: one counting qubit, measured and recycled once per round, in
/// place of the counting register.
///
/// With `n = modulus.bit_length()` and `t = rounds` (`2n` by default), qubit
/// 0 is the counting qubit, then come `x` (`n` qubits, set to 1), `b`
/// (`n + 1` qubits) and one ancilla: `2n + 3` qubits for any `t`. Round `j`
/// applies `h(0)`, the multiplication of `x` by `a**(2**(t-1-j)) % modulus`
/// controlled by qubit 0, a phase correction on qubit 0 conditioned on each
/// earlier bit, `h(0)` and `measure(0, j)`; but for the last round, an `x`
/// conditioned on bit `j` then returns qubit 0 to `|0>`. Classical bit `j`
/// holds bit `j` of the phase estimate `y`, least-significant first, so a
/// counts key read as an integer is `y`, as with the textbook circuit
/// measured qubit `k` into bit `k`.
///
/// The circuit measures its own counting qubit and, from two rounds on, is
/// dynamic: it runs on the native and Aer backends. It is built without the
/// GIL. Raises `ValueError` as `shor_order_finding` does, with `rounds` in
/// place of `counting_qubits`.
///
/// ```python
/// import polypus
/// from polypus.circuits.templates import shor_order_finding_semiclassical
///
/// qc = shor_order_finding_semiclassical(7, 15)  # 8 rounds on 11 qubits
/// result = polypus.run_quantum_circuit(qc, shots=1024,
///                                      infrastructure="local", backend="polypus")
/// counts = result.merged_counts   # peaks at 0, 64, 128 and 192: s * 256 / 4
/// ```
#[pyfunction]
#[pyo3(signature = (a, modulus, rounds = None))]
pub fn shor_order_finding_semiclassical(
    py: Python<'_>,
    a: UnsignedArg<u64>,
    modulus: UnsignedArg<u64>,
    rounds: Option<Index>,
) -> PyResult<Circuit> {
    let a = builder_integer("a", &a, u64::MAX)?;
    let modulus = builder_integer("modulus", &modulus, u64::MAX)?;
    let rounds = rounds.map(|rounds| index("rounds", &rounds)).transpose()?;
    let inner = py
        .detach(|| polypus_circuit::templates::shor_order_finding_semiclassical(a, modulus, rounds))
        .map_err(to_py_err)?;
    Ok(Circuit { inner, block: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #428: `polypus.statevector`'s memory check. Above 30 qubits a known
    /// budget decides (`InsufficientMemoryError` when the statevector does not
    /// fit, through when it does); the blind fallback keeps 30 as the ceiling,
    /// with the simulator's ceiling `ValueError` naming `POLYPUS_MEM_BUDGET`;
    /// above `MAX_QUBITS` the simulator's own error is left to the run.
    #[test]
    fn statevector_memory_check_lets_a_known_budget_decide_above_30_qubits() {
        use crate::infrastructure::{BudgetSource, MemBudget, FALLBACK_MAX_QUBITS};
        Python::initialize();
        Python::attach(|py| {
            let wide = FALLBACK_MAX_QUBITS + 4; // 256 GiB
            for source in [BudgetSource::Explicit, BudgetSource::Detected] {
                let roomy = MemBudget {
                    bytes: 1 << 40,
                    source,
                };
                assert!(statevector_memory_check(wide, roomy).is_ok());
                let tight = MemBudget {
                    bytes: 64 << 30,
                    source,
                };
                let refused = statevector_memory_check(wide, tight).unwrap_err();
                assert!(
                    refused.is_instance_of::<crate::exceptions::InsufficientMemoryError>(py),
                    "{refused}"
                );
            }
            let fallback = MemBudget {
                bytes: 16 << 30,
                source: BudgetSource::Fallback,
            };
            assert!(statevector_memory_check(FALLBACK_MAX_QUBITS, fallback).is_ok());
            let refused = statevector_memory_check(FALLBACK_MAX_QUBITS + 1, fallback).unwrap_err();
            assert!(refused.is_instance_of::<PyValueError>(py));
            assert!(
                !refused.is_instance_of::<crate::exceptions::InsufficientMemoryError>(py),
                "the ceiling error stays a plain ValueError: {refused}"
            );
            let message = refused.value(py).to_string();
            assert!(message.contains("at most 30"), "{message}");
            assert!(message.contains("POLYPUS_MEM_BUDGET"), "{message}");
            // Above the simulator's ceiling the run's own ValueError is the error.
            assert!(statevector_memory_check(polypus_sim::MAX_QUBITS + 1, fallback).is_ok());
        });
    }
}
