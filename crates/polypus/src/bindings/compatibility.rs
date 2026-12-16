//! `polypus.backend_compatibility`: which backend can run a circuit, and why
//! not (issues #218 and #254).
//!
//! Aer runs dynamic circuits (a mid-circuit measurement, a reset or a
//! classically controlled gate; contract C-4,
//! `docs/adr/0011-dynamic-circuits.md`): a dynamic `polypus.Circuit` reaches it
//! as OpenQASM 2.0 with one-bit registers for the bits its conditions read.
//! Aer alone runs Qiskit circuits. CUNQA runs terminal circuits
//! on Aer-based vQPUs behind its own converter, and QMIO takes a terminal
//! polypus circuit or OpenQASM 2.0 text only. This
//! check tells a caller, before switching backends, what each one would reject.
//! It runs nothing and connects to nothing; it looks at resources (the native
//! qubit ceiling and memory budget) only when asked to.
//!
//! Each entry reuses what the backend itself decides. The native one calls
//! [`NativeStatevectorBackend::check_circuit`] (the OpenQASM importer, the same
//! call execution makes) and the entry point's Qiskit guard, and reports the
//! message the run would raise; with `resources=True` it also calls
//! [`NativeStatevectorBackend::check_resources`]. The Aer one parses with the parser the Aer path
//! uses (`QuantumCircuit.from_qasm_str`). For a circuit that reaches Aer as
//! OpenQASM (a `polypus.Circuit` or a `str`) it does not compare instructions
//! with Aer's target: the local backend lowers what is outside Aer's basis
//! before running it (`python/polypus_python/local.py`, contract C-2), so an
//! instruction outside the basis is no reason to reject. For a Qiskit
//! `QuantumCircuit` the Aer entry replays that lowering: when an instruction is
//! outside the basis it calls the rewrite the run calls
//! (`_rewrite_into_aer_basis`), so one that cannot be lowered (an opaque
//! instruction without a definition, a `box`) is reported with the error the run
//! would raise. The rewrite is shared with `local.py`; the decision to rewrite
//! is copied from it, and `tests/python/test_backend_compatibility.py` keeps the
//! two in step. The CUNQA one calls the seal's `_convert`
//! (`python/polypus_python/cunqa.py`), which prepares the circuit as a run does
//! and hands it to CUNQA's converter, as CUNQA's `run` does before sending it.
//! The QMIO one repeats the checks the QMIO path makes before it sends a
//! program.

use std::collections::HashSet;

use polypus_circuit::ParameterizedCircuit;
use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::exceptions::{
    backend_error_to_pyerr, describe_python_error, qiskit_error_to_pyerr, BackendError,
};
use crate::infrastructure::{
    to_py_object, BoundCircuit, NativeStatevectorBackend, CUNQA_REJECTS_DYNAMIC,
    QMIO_REJECTS_DYNAMIC,
};

/// Qiskit's classical control-flow operations: each makes a dynamic circuit.
const CONTROL_FLOW: [&str; 4] = ["if_else", "while_loop", "for_loop", "switch_case"];

/// For each backend (`"aer"`, `"polypus"`, `"cunqa"`, `"qmio"`), the reasons it
/// would reject `circuit`; an empty list means it accepts it.
///
/// `circuit` is a `polypus.Circuit`, an OpenQASM 2.0 `str` or a Qiskit
/// `QuantumCircuit`, classified exactly as `run_quantum_circuit` does. The check
/// runs nothing and connects to nothing. Without `resources`, it is structural:
/// a circuit accepted here can still fail for lack of resources (qubits, memory,
/// a QPU's size).
///
/// - `"polypus"` rejects what the native backend rejects, with the message the
///   run would raise: an OpenQASM program that does not parse (an `if` other
///   than `== 1` on a one-bit register included), and any Qiskit
///   `QuantumCircuit`, for which the dynamic features found in it are listed
///   as well. A dynamic `polypus.Circuit` or OpenQASM program is accepted: the
///   run samples it by branch splitting (C-4). With `resources=True`, a
///   circuit it accepts structurally is also
///   checked against the native qubit ceiling and the statevector memory
///   budget (`POLYPUS_MEM_BUDGET`, issue #215), and a failure is reported with
///   the message of the error the run raises (`polypus.NativeCircuitError`,
///   `polypus.InsufficientMemoryError`).
/// - `"aer"` rejects an OpenQASM program Qiskit cannot parse; if Qiskit Aer is
///   not installed, that is the reason. An instruction outside Aer's basis (such
///   as `ch` or a declared gate) is no reason: the local backend lowers it
///   (synthesis and basis translation) before running it. A Qiskit
///   `QuantumCircuit` with such an instruction is rewritten here by the run's
///   own rewrite, so one that cannot be lowered (an opaque instruction without
///   a definition, a `box`) is rejected with the error the run would raise
///   (`polypus.BackendError`'s message); checking it costs the rewrite the run
///   would pay, which a circuit in the basis does not. Like the run, it lowers
///   into the basis of the default `AerSimulator()` whatever `sim_method` or
///   `noise_model` a run is given (either one narrows the simulator's target,
///   not what Aer runs), with no cap on the width. A dynamic `polypus.Circuit`
///   is accepted: the run exports it as OpenQASM 2.0 (one-bit registers for the
///   bits its conditions read) and Aer runs it. `resources` does not apply.
/// - `"cunqa"` rejects a dynamic circuit, in any of the three forms, with the
///   one reason its entry points raise before `qraise` (`polypus.CunqaError`,
///   C-4: CUNQA's dynamic executor drops conditions and resets silently), and
///   otherwise what the CUNQA path raises before it sends a circuit:
///   the circuit is prepared as a run prepares it (parsed, lowered into what
///   CUNQA converts, read out in full if it measures nothing) and converted by
///   CUNQA's own converter (`cunqa.circuit.ir.to_ir`, CUNQA 3.x), with the
///   error the run would raise. If CUNQA cannot be imported (it is a
///   site-installed dependency, `POLYPUS_CUNQA_PATH`), that is the reason. A
///   QPU's size is not checked: it needs a raised family.
/// - `"qmio"` rejects a Qiskit `QuantumCircuit`, which the QMIO path cannot
///   serialize, a dynamic `polypus.Circuit`, and a program it cannot build as a
///   terminal circuit (`reset`, `if`, a gate after a measurement, a syntax
///   error; QIR Base Profile, C-4), with the message its QIR formats raise. In
///   a build without the `qmio` feature (the default wheel), that is the first
///   reason.
/// - A circuit with free parameters (a `polypus.Circuit` or a Qiskit
///   `QuantumCircuit`) cannot be run by any backend; every entry gives the
///   `ValueError` message the run raises first, then any reason binding would
///   not remove.
///
/// Raises `TypeError` for any other object.
///
/// ```python
/// report = polypus.backend_compatibility(qasm, resources=True)
/// if not report["polypus"]:
///     result = polypus.run_quantum_circuit(qasm, shots=1000,
///                                          infrastructure="local", backend="polypus")
/// ```
#[pyfunction]
#[pyo3(signature = (circuit, *, resources = false))]
pub(crate) fn backend_compatibility<'py>(
    circuit: &Bound<'py, PyAny>,
    resources: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let py = circuit.py();
    let report = reasons(circuit, resources).map_err(qiskit_error_to_pyerr)?;
    let dict = PyDict::new(py);
    dict.set_item("aer", PyList::new(py, report.aer)?)?;
    dict.set_item("polypus", PyList::new(py, report.native)?)?;
    dict.set_item("cunqa", PyList::new(py, report.cunqa)?)?;
    dict.set_item("qmio", PyList::new(py, report.qmio)?)?;
    Ok(dict)
}

/// The rejection reasons of each backend.
struct Report {
    aer: Vec<String>,
    native: Vec<String>,
    cunqa: Vec<String>,
    qmio: Vec<String>,
}

/// The rejection reasons for `circuit`, with the native resource check when
/// `resources` is set.
fn reasons(circuit: &Bound<'_, PyAny>, resources: bool) -> PyResult<Report> {
    let py = circuit.py();
    // An open `if_bit` block is an error of its own, not a reason a backend
    // rejects the circuit: raise it instead of folding it into the report.
    if let Ok(native) = circuit.extract::<pyo3::PyRef<'_, super::circuit::Circuit>>() {
        native.native()?;
    }
    let bound = match super::extract::extract_bound_circuit(circuit) {
        Ok(bound) => bound,
        // A circuit with free parameters: no backend can run it. Each entry
        // also keeps what binding would not fix.
        Err(err) if err.is_instance_of::<PyValueError>(py) => {
            let reason = message(py, &err);
            let foreign = quantum_circuit(circuit).ok();
            let mut native = vec![reason.clone()];
            let mut qmio = vec![reason.clone()];
            qmio.extend(qmio_not_compiled());
            if let Some(qc) = foreign {
                native.push(super::prepare::NATIVE_REJECTS_QISKIT.to_string());
                native.extend(dynamic_features(qc)?);
                qmio.push(super::prepare::QMIO_REJECTS_QISKIT.to_string());
            }
            let mut cunqa = vec![reason.clone()];
            cunqa.extend(cunqa_missing(py));
            return Ok(Report {
                aer: vec![reason],
                native,
                cunqa,
                qmio,
            });
        }
        Err(err) => return Err(err),
    };
    // The CUNQA entry points refuse a dynamic circuit before anything else
    // they do with it (C-4, ADR 0011).
    let cunqa_dynamic =
        sends_a_dynamic_circuit(circuit, &bound).then(|| vec![CUNQA_REJECTS_DYNAMIC.to_string()]);
    if bound.is_foreign() {
        let qc = quantum_circuit(circuit)?;
        let mut native = vec![super::prepare::NATIVE_REJECTS_QISKIT.to_string()];
        native.extend(dynamic_features(qc)?);
        let mut qmio = qmio_not_compiled();
        qmio.push(super::prepare::QMIO_REJECTS_QISKIT.to_string());
        return Ok(Report {
            aer: aer_quantum_circuit_rejections(qc)?,
            native,
            cunqa: match cunqa_dynamic {
                Some(reason) => reason,
                None => cunqa_rejections(qc)?,
            },
            qmio,
        });
    }
    let mut native = match NativeStatevectorBackend::check_circuit(&bound) {
        Ok(()) => Vec::new(),
        Err(err) => vec![message(py, &backend_error_to_pyerr(err))],
    };
    if resources && native.is_empty() {
        if let Err(err) = NativeStatevectorBackend::check_resources(&bound) {
            native.push(message(py, &backend_error_to_pyerr(err)));
        }
    }
    let mut qmio = qmio_not_compiled();
    qmio.extend(qmio_program_rejection(&bound));
    // What Aer and the CUNQA seal receive: the circuit as OpenQASM 2.0 text.
    // A native circuit the export refuses is refused by both runs with its
    // error, which is then their reason.
    let (aer, cunqa) = match to_py_object(&bound, py) {
        Ok(qasm) => (
            aer_qasm_rejections(py, qasm.bind(py))?,
            match cunqa_dynamic {
                Some(reason) => reason,
                None => cunqa_rejections(qasm.bind(py))?,
            },
        ),
        Err(err) => {
            let reason = message(py, &backend_error_to_pyerr(err));
            let aer = match aer_parser(py) {
                Some(_) => vec![reason.clone()],
                None => vec![aer_missing(py)],
            };
            (aer, cunqa_dynamic.unwrap_or_else(|| vec![reason]))
        }
    };
    Ok(Report {
        aer,
        native,
        cunqa,
        qmio,
    })
}

/// `str(err)`: what a caller reads from the exception a run would raise.
fn message(py: Python<'_>, err: &PyErr) -> String {
    err.value(py)
        .str()
        .map_or_else(|_| err.to_string(), |m| m.to_string())
}

/// `circuit` itself when it is a Qiskit `QuantumCircuit`, else the `TypeError`
/// for an object that is no circuit at all. Without Qiskit installed nothing
/// can be a `QuantumCircuit`.
fn quantum_circuit<'a, 'py>(circuit: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, PyAny>> {
    let py = circuit.py();
    let is_circuit = PyModule::import(py, "qiskit")
        .and_then(|qiskit| qiskit.getattr("QuantumCircuit"))
        .and_then(|class| circuit.is_instance(&class))
        .unwrap_or(false);
    if is_circuit {
        Ok(circuit)
    } else {
        Err(PyTypeError::new_err(format!(
            "backend_compatibility expects a polypus.Circuit, an OpenQASM 2.0 str or a \
             qiskit QuantumCircuit, got {}",
            circuit.get_type().name()?
        )))
    }
}

/// The Aer reasons for a native or OpenQASM circuit, given as the OpenQASM 2.0
/// text it reaches Aer as: it is parsed there by `QuantumCircuit.from_qasm_str`, so a
/// parse failure is quoted as the run would raise it (`polypus.BackendError`'s
/// `module.Class: message`). A circuit that parses is accepted.
fn aer_qasm_rejections(py: Python<'_>, qasm: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let Some(from_qasm_str) = aer_parser(py) else {
        return Ok(vec![aer_missing(py)]);
    };
    match from_qasm_str.call1((qasm,)) {
        Ok(_) => Ok(Vec::new()),
        Err(err) => Ok(vec![describe_python_error(py, &err)]),
    }
}

/// `QuantumCircuit.from_qasm_str`, if Qiskit and Qiskit Aer are importable.
fn aer_parser(py: Python<'_>) -> Option<Bound<'_, PyAny>> {
    PyModule::import(py, "qiskit_aer").ok()?;
    PyModule::import(py, "qiskit")
        .and_then(|qiskit| qiskit.getattr("QuantumCircuit"))
        .and_then(|class| class.getattr("from_qasm_str"))
        .ok()
}

/// The reason given when Aer cannot run anything: it is not installed, or
/// `QuantumCircuit.from_qasm_str` is missing from what is.
fn aer_missing(py: Python<'_>) -> String {
    match PyModule::import(py, "qiskit_aer").and(PyModule::import(py, "qiskit")) {
        Ok(_) => "Qiskit Aer is not available".to_string(),
        Err(err) => format!(
            "Qiskit Aer is not installed ({}), so backend=\"aer\" cannot run",
            describe_python_error(py, &err)
        ),
    }
}

/// The Aer reasons for a Qiskit `QuantumCircuit`, decided as the local backend
/// prepares it for Aer (`_lower_to_aer_basis` in `python/polypus_python/local.py`,
/// contract C-2). A circuit whose instructions are all in the basis of the
/// default `AerSimulator()` reaches Aer as it is, so it is accepted without
/// being rewritten. One with an instruction outside it, at any depth
/// ([`outside_basis`]), is rewritten as the run rewrites it
/// (`_rewrite_into_aer_basis`; the result is a new circuit and is discarded, the
/// caller's is not modified). A failure follows the run's own rule
/// ([`qiskit_error_to_pyerr`]): what the run would raise as
/// `polypus.BackendError` (a Qiskit exception) is quoted as its message
/// (`module.Class: message`); anything else, a Qiskit class that is also a
/// `ValueError`, `TypeError` or `KeyboardInterrupt` included, propagates as the
/// run would raise it. The rewrite is looked up on every call.
fn aer_quantum_circuit_rejections(qc: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let py = qc.py();
    let Some(aer_simulator) = aer_simulator_class(py) else {
        return Ok(vec![aer_missing(py)]);
    };
    let basis = aer_simulator
        .call0()?
        .getattr(intern!(py, "target"))?
        .getattr(intern!(py, "operation_names"))?;
    let supported = names(&basis)?;
    let control_flow = names(
        &PyModule::import(py, "qiskit.circuit")?.getattr(intern!(py, "CONTROL_FLOW_OP_NAMES"))?,
    )?;
    if !outside_basis(qc, &supported, &control_flow)? {
        return Ok(Vec::new());
    }
    let rewrite = PyModule::import(py, "polypus_python.local")?
        .getattr(intern!(py, "_rewrite_into_aer_basis"))?;
    match rewrite.call1((qc, basis)) {
        Ok(_) => Ok(Vec::new()),
        Err(err) => {
            let raised = qiskit_error_to_pyerr(err);
            if raised.is_instance_of::<BackendError>(py) {
                Ok(vec![message(py, &raised)])
            } else {
                Err(raised)
            }
        }
    }
}

/// The CUNQA reasons for `circuit`, the object the CUNQA seal receives (OpenQASM
/// 2.0 text or a Qiskit `QuantumCircuit`). The seal's `_convert` prepares it as
/// `run_qcs` does and converts it with CUNQA's converter, as CUNQA's `run` does
/// before it sends anything, so an exception it raises is what the run would
/// raise, quoted as the run raises it ([`qiskit_error_to_pyerr`]: a Qiskit
/// exception as `polypus.BackendError`'s message, CUNQA's own `ValueError` as
/// it is). Anything that is no `Exception` (a `KeyboardInterrupt`) propagates.
/// If the seal cannot be imported, that is the reason.
fn cunqa_rejections(circuit: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let py = circuit.py();
    let seal = match cunqa_seal(py) {
        Ok(seal) => seal,
        Err(reason) => return Ok(vec![reason]),
    };
    match seal.call_method1(intern!(py, "_convert"), (circuit,)) {
        Ok(_) => Ok(Vec::new()),
        Err(err) if err.is_instance_of::<PyException>(py) => {
            Ok(vec![message(py, &qiskit_error_to_pyerr(err))])
        }
        Err(err) => Err(err),
    }
}

/// The reason CUNQA cannot run anything, if its seal cannot be imported.
fn cunqa_missing(py: Python<'_>) -> Vec<String> {
    cunqa_seal(py).err().into_iter().collect()
}

/// The CUNQA seal, `polypus_python.cunqa`, or the reason it cannot be
/// imported: CUNQA is a site-installed dependency, found on the path or through
/// `POLYPUS_CUNQA_PATH`.
fn cunqa_seal(py: Python<'_>) -> Result<Bound<'_, PyModule>, String> {
    PyModule::import(py, "polypus_python.cunqa").map_err(|err| {
        format!(
            "CUNQA is not available ({}), so infrastructure=\"cunqa\" cannot run",
            describe_python_error(py, &err)
        )
    })
}

/// The reason `infrastructure="qmio"` rejects every circuit in a build without
/// the `qmio` feature; none with it.
fn qmio_not_compiled() -> Vec<String> {
    #[cfg(not(feature = "qmio"))]
    {
        vec![super::backend_config::QMIO_NOT_COMPILED.to_string()]
    }
    #[cfg(feature = "qmio")]
    {
        Vec::new()
    }
}

/// Why the QMIO path cannot build `circuit` as a terminal program
/// (`QmioError::Circuit`). A dynamic circuit, a `polypus.Circuit` or OpenQASM
/// 2.0 text with a `reset`, an `if` or a gate after a measurement, is refused
/// by every format before it is serialized, with [`QMIO_REJECTS_DYNAMIC`]
/// (C-4). Otherwise an OpenQASM 2.0 program is imported as the QIR formats
/// import it, so a syntax error is a reason (the default OpenQASM format
/// forwards such text unread), and a terminal `polypus.Circuit` is checked by
/// the OpenQASM 2.0 export the default format sends. `None` for a Qiskit
/// circuit, which is reported on its own.
fn qmio_program_rejection(circuit: &BoundCircuit) -> Option<String> {
    // The run's own decision (`qmio_rejects_as_dynamic`), so both agree.
    if crate::infrastructure::qmio_rejects_as_dynamic(circuit) {
        return Some(format!(
            "could not build a circuit for QMIO: {QMIO_REJECTS_DYNAMIC}"
        ));
    }
    let built = match circuit {
        BoundCircuit::Native(cc) => cc.try_to_qasm2().map(drop),
        BoundCircuit::Qasm2(qasm) => ParameterizedCircuit::from_qasm2(qasm)
            .and_then(|pc| pc.assign_parameters(&[]))
            .map(drop),
        BoundCircuit::Foreign(_) => return None,
    };
    built
        .err()
        .map(|e| format!("could not build a circuit for QMIO: {e}"))
}

/// `qiskit_aer.AerSimulator`, if Qiskit and Qiskit Aer are importable.
fn aer_simulator_class(py: Python<'_>) -> Option<Bound<'_, PyAny>> {
    PyModule::import(py, "qiskit").ok()?;
    PyModule::import(py, "qiskit_aer")
        .and_then(|aer| aer.getattr("AerSimulator"))
        .ok()
}

/// The strings in the Python iterable `iterable` (a set of names, or the keys
/// of a `count_ops()` dict).
fn names(iterable: &Bound<'_, PyAny>) -> PyResult<HashSet<String>> {
    iterable
        .try_iter()?
        .map(|name| name?.extract::<String>())
        .collect()
}

/// Whether the Qiskit circuit `qc` holds an instruction whose name is not in
/// `supported`, at any depth: `_outside_basis` in `python/polypus_python/local.py`,
/// rule for rule. `barrier` is accepted everywhere; the names come from
/// `count_ops()`, and `qc.data` is walked only when one of them is in
/// `control_flow` (Qiskit's `CONTROL_FLOW_OP_NAMES`), to look into the bodies
/// of those operations. A control-flow operation outside `supported` (for Aer,
/// today `box`) is outside by its name, before any body is looked at.
fn outside_basis(
    qc: &Bound<'_, PyAny>,
    supported: &HashSet<String>,
    control_flow: &HashSet<String>,
) -> PyResult<bool> {
    let py = qc.py();
    let used = names(&qc.call_method0(intern!(py, "count_ops"))?)?;
    if used
        .iter()
        .any(|name| name != "barrier" && !supported.contains(name))
    {
        return Ok(true);
    }
    if used.is_disjoint(control_flow) {
        return Ok(false);
    }
    for instruction in qc.getattr(intern!(py, "data"))?.try_iter()? {
        let operation = instruction?.getattr(intern!(py, "operation"))?;
        let name: String = operation.getattr(intern!(py, "name"))?.extract()?;
        if !control_flow.contains(&name) {
            continue;
        }
        for block in operation.getattr(intern!(py, "blocks"))?.try_iter()? {
            if outside_basis(&block?, supported, control_flow)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The dynamic-circuit features of the Qiskit circuit `qc` (contract C-4, ADR
/// 0011), as `polypus_circuit::is_dynamic` classifies them: a `reset`, a gate
/// on an already-measured qubit, an `if_else` and a legacy `c_if` condition.
/// An `if_else` a Polypus circuit can express (`IfBit`: one classical bit
/// equal to 1, no `else`, unitary gates in the body) is listed as dynamic; any
/// other control flow as what a Polypus circuit cannot express. A `barrier`,
/// and measuring a qubit again, are not dynamic. Bodies are not walked: an
/// `if_else` is one feature.
pub(super) fn dynamic_features(qc: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let py = qc.py();
    let mut measured = HashSet::new();
    let mut reasons: Vec<String> = Vec::new();
    let mut report = |reason: String| {
        if !reasons.contains(&reason) {
            reasons.push(reason);
        }
    };
    for instruction in qc.getattr(intern!(py, "data"))?.try_iter()? {
        let instruction = instruction?;
        let operation = instruction.getattr(intern!(py, "operation"))?;
        let name: String = operation.getattr(intern!(py, "name"))?.extract()?;
        if CONTROL_FLOW.contains(&name.as_str()) {
            report(if name == "if_else" && is_single_bit_if(qc, &operation)? {
                format!(
                    "instruction 'if_else' conditions gates on one classical bit, which makes \
                     the circuit dynamic ({ADR_0011})"
                )
            } else {
                format!(
                    "instruction '{name}' is classical control flow a Polypus circuit cannot \
                     express: only an 'if' on one classical bit equal to 1, with unitary gates \
                     and no 'else' ({ADR_0011})"
                )
            });
            continue;
        }
        // Qiskit < 2 conditioned single gates with `c_if`; 2.x has no such
        // attribute, so this only fires on circuits built with an older Qiskit.
        if operation
            .getattr(intern!(py, "condition"))
            .is_ok_and(|condition| !condition.is_none())
        {
            report(format!(
                "instruction '{name}' is classically conditioned, which makes the circuit \
                 dynamic ({ADR_0011})"
            ));
        }
        for qubit in instruction.getattr(intern!(py, "qubits"))?.try_iter()? {
            let index: usize = qc
                .call_method1(intern!(py, "find_bit"), (qubit?,))?
                .getattr(intern!(py, "index"))?
                .extract()?;
            match name.as_str() {
                "measure" => {
                    measured.insert(index);
                }
                "barrier" => {}
                "reset" => report(format!(
                    "'reset' on qubit {index} makes the circuit dynamic ({ADR_0011})"
                )),
                _ if measured.contains(&index) => report(format!(
                    "'{name}' acts on qubit {index} after it was measured, which makes the \
                     circuit dynamic ({ADR_0011})"
                )),
                _ => {}
            }
        }
    }
    Ok(reasons)
}

/// Where the dynamic-circuit reasons point.
const ADR_0011: &str = "contract C-4, docs/adr/0011-dynamic-circuits.md";

/// Whether the `if_else` `operation` of `qc` is one a Polypus `IfBit` expresses:
/// a condition on one classical bit (a `Clbit`, not a register or an
/// expression) equal to 1, no `else` body, and a body of gates only (no
/// `measure`, `reset`, `barrier` or control flow).
fn is_single_bit_if(qc: &Bound<'_, PyAny>, operation: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = qc.py();
    let blocks: Vec<Bound<'_, PyAny>> = operation
        .getattr(intern!(py, "blocks"))?
        .try_iter()?
        .collect::<PyResult<_>>()?;
    let [body] = blocks.as_slice() else {
        return Ok(false);
    };
    let Ok((target, value)) = operation
        .getattr(intern!(py, "condition"))?
        .extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()
    else {
        return Ok(false);
    };
    let clbit = PyModule::import(py, "qiskit.circuit")?.getattr(intern!(py, "Clbit"))?;
    if !target.is_instance(&clbit)? || !value.eq(1)? {
        return Ok(false);
    }
    for instruction in body.getattr(intern!(py, "data"))?.try_iter()? {
        let name: String = instruction?
            .getattr(intern!(py, "operation"))?
            .getattr(intern!(py, "name"))?
            .extract()?;
        if matches!(name.as_str(), "measure" | "reset" | "barrier")
            || CONTROL_FLOW.contains(&name.as_str())
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the Qiskit circuit `qc` is dynamic ([`dynamic_features`]). An object
/// that cannot be read as a Qiskit circuit is not: the run then fails on its
/// own terms.
fn qiskit_is_dynamic(qc: &Bound<'_, PyAny>) -> bool {
    dynamic_features(qc).is_ok_and(|features| !features.is_empty())
}

/// Whether the circuit a run sends, `circuit` as given (`bound` as extracted),
/// is dynamic: a native circuit by `is_dynamic`, a Qiskit circuit by
/// [`dynamic_features`], and an OpenQASM 2.0 program by those of the Qiskit
/// circuit `QuantumCircuit.from_qasm_str` parses it into, as the CUNQA seal
/// parses it. A program Qiskit cannot parse (or no Qiskit at all) is not: the
/// run reports that failure itself.
pub(super) fn sends_a_dynamic_circuit(circuit: &Bound<'_, PyAny>, bound: &BoundCircuit) -> bool {
    match bound {
        BoundCircuit::Native(cc) => cc.is_dynamic(),
        BoundCircuit::Qasm2(qasm) => {
            let py = circuit.py();
            PyModule::import(py, "qiskit")
                .and_then(|qiskit| qiskit.getattr("QuantumCircuit"))
                .and_then(|class| class.call_method1("from_qasm_str", (qasm.as_str(),)))
                .is_ok_and(|qc| qiskit_is_dynamic(&qc))
        }
        BoundCircuit::Foreign(_) => qiskit_is_dynamic(circuit),
    }
}

/// [`sends_a_dynamic_circuit`] for a `train` template: a native
/// `ParameterizedCircuit` or a Qiskit circuit with free parameters.
pub(super) fn template_is_dynamic(
    py: Python<'_>,
    source: &crate::evaluation::CircuitSource,
) -> bool {
    match source {
        crate::evaluation::CircuitSource::Native(pc) => pc.is_dynamic(),
        crate::evaluation::CircuitSource::Qiskit(qc) => qiskit_is_dynamic(qc.bind(py)),
    }
}

/// Contract C-4 on QMIO: the reason `backend_compatibility` gives for an
/// OpenQASM 2.0 string and the error its QMIO run fails with agree, in every
/// program format: a `reset` or a gate after a measurement is refused by both
/// before any socket exists (the endpoint is dead, so a forwarded program would
/// fail to connect instead), and a terminal program has no such reason.
#[cfg(all(test, feature = "qmio"))]
mod qmio_agreement_tests {
    use super::qmio_program_rejection;
    use crate::infrastructure::execution_config::QmioProgramFormat;
    use crate::infrastructure::{
        BoundCircuit, OptLevel, QmioBackend, QuantumBackend, RunParams, QMIO_REJECTS_DYNAMIC,
    };

    const HEAD: &str = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\ncreg c[1];\n";

    #[test]
    fn the_check_and_the_run_agree_on_a_dynamic_openqasm_string() {
        let reset = format!("{HEAD}x q[0];\nreset q[0];\nmeasure q[0] -> c[0];\n");
        let measure_x = format!("{HEAD}measure q[0] -> c[0];\nx q[0];\n");
        let terminal = format!("{HEAD}h q[0];\nmeasure q[0] -> c[0];\n");
        assert_eq!(qmio_program_rejection(&BoundCircuit::Qasm2(terminal)), None);
        let params = RunParams {
            id: "qmio-agreement".to_string(),
            shots: 8,
            seed: Some(1),
            opt_level: OptLevel::default(),
        };
        for program in [reset, measure_x] {
            let circuit = BoundCircuit::Qasm2(program.clone());
            let reason = qmio_program_rejection(&circuit).expect("a dynamic program is refused");
            assert_eq!(
                reason,
                format!("could not build a circuit for QMIO: {QMIO_REJECTS_DYNAMIC}")
            );
            for format in [
                QmioProgramFormat::OpenQasm,
                QmioProgramFormat::QirText,
                QmioProgramFormat::QirBitcode,
            ] {
                let backend = QmioBackend::new(
                    "tcp://127.0.0.1:1".to_string(),
                    format,
                    0,
                    None,
                    "binary_count".to_string(),
                )
                .unwrap();
                let message = backend
                    .run_circuits(std::slice::from_ref(&circuit), &params)
                    .unwrap_err()
                    .to_string();
                assert!(
                    message.contains(QMIO_REJECTS_DYNAMIC),
                    "{format:?}, {program}: check {reason:?}, run {message:?}"
                );
            }
        }
    }
}
