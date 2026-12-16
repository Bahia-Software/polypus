//! Circuit types: [`ParameterizedCircuit`] (free parameters) and
//! [`ConcreteCircuit`] (all angles bound).

use crate::custom_gate::GateDefinition;
use crate::error::CircuitError;
use crate::expr::{evaluate_constant, Classified, ExprArena, ParamExpr};
use crate::gate::{
    first_repeated_qubit, is_dynamic, qubit_index_violation, DynamicCache, GateInstruction,
    GateParam,
};
use crate::limits::MAX_REGISTER_BITS;
use crate::qasm;
use crate::qasm_import;
use crate::qir;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::sync::Arc;

/// A quantum circuit that may contain free parameters ([`GateParam::Param`])
/// and angle expressions of them ([`GateParam::Expr`], see
/// [`add_expr`](Self::add_expr)).
///
/// Built with a fluent API; bind values with [`assign_parameters`](Self::assign_parameters)
/// or export directly with [`to_qasm2_with_params`](Self::to_qasm2_with_params).
///
/// ```
/// use polypus_circuit::{ParameterizedCircuit, Param};
///
/// let qc = ParameterizedCircuit::new(3)
///     .h(0).h(1).h(2)
///     .rzz(0, 1, Param(0))
///     .rx(0, Param(1))
///     .measure_all();
///
/// let qasm = qc.to_qasm2_with_params(&[0.4, 0.8]).unwrap();
/// assert!(qasm.starts_with("OPENQASM 2.0;"));
/// ```
///
/// # Panics
///
/// Builder methods panic immediately on structurally invalid input (qubit
/// index out of range, two-qubit gate on identical qubits). These are
/// programming errors, mirroring how Qiskit raises `CircuitError` at
/// construction time. Parameter *values* are validated fallibly at binding
/// time instead, returning [`CircuitError`].
#[derive(Debug, Clone)]
pub struct ParameterizedCircuit {
    // The fields are private so the invariants `try_push` establishes (qubits
    // in range, distinct operands, unitary `IfBit` bodies, `num_params`
    // covering every `Param`) hold for every circuit built outside this crate.
    /// Number of qubits in the (single) quantum register.
    pub(crate) num_qubits: usize,
    /// Number of free parameters. Kept in sync automatically by the builder:
    /// adding a gate with `Param(i)` grows it to at least `i + 1`.
    pub(crate) num_params: usize,
    /// The instruction sequence, in execution order. Read-only outside this
    /// crate (through [`gates`](Self::gates)), so the `dynamic` cache cannot
    /// go stale behind `try_push`'s back:
    ///
    /// ```compile_fail,E0616
    /// let mut qc = polypus_circuit::ParameterizedCircuit::new(1).measure_all();
    /// qc.gates.clear();
    /// ```
    pub(crate) gates: Vec<GateInstruction>,
    /// Push-time cache answering [`is_dynamic`](Self::is_dynamic). Derived
    /// from `gates`, never part of the circuit's identity. A circuit assembled
    /// with a struct literal (the importers, `from_parts_unchecked`) starts
    /// with `DynamicCache::default()`, its "not derived yet" state, and the
    /// next push rebuilds it from `gates`. Once derived, it is only kept in
    /// sync by `try_push` itself: in-crate code that changes `gates` of an
    /// existing circuit any other way must reset it to the default too.
    pub(crate) dynamic: DynamicCache,
    /// The expressions [`GateParam::Expr`] angles refer to.
    pub(crate) exprs: ExprArena,
    /// The names given to free parameters `0..param_names.len()` (by an
    /// importer). Every other parameter has a default name; see
    /// [`param_names`](Self::param_names).
    pub(crate) param_names: Vec<String>,
    /// The total size of the classical registers the OpenQASM program this
    /// circuit was imported from declares (the sum of its `creg`s, or of its
    /// `bit` registers in OpenQASM 3); `None` when it declares none or the
    /// circuit was built, not imported. Read through the hidden
    /// `declared_clbits` getter; see [`clbits_width`](Self::clbits_width).
    pub(crate) declared_clbits: Option<usize>,
}

/// Structural equality over the circuit itself. The `dynamic` cache is derived
/// from `gates`, so two circuits that differ only in whether that cache has been
/// materialised yet are the same circuit. Expressions compare by content, not
/// by where they are stored: two circuits whose gates use equal expressions are
/// equal even if one of them also stores an expression no gate uses. The
/// parameters' names ([`ParameterizedCircuit::param_names`]) are part of the
/// circuit, and so is its classical width
/// ([`clbits_width`](ParameterizedCircuit::clbits_width)), which every export
/// writes: a `creg c[3]` program measuring two bits is not a `creg c[2]` one.
impl PartialEq for ParameterizedCircuit {
    fn eq(&self, other: &Self) -> bool {
        self.num_qubits == other.num_qubits
            && self.num_params == other.num_params
            && self.clbits_width() == other.clbits_width()
            && self.gates.len() == other.gates.len()
            && self
                .gates
                .iter()
                .zip(&other.gates)
                .all(|(a, b)| same_instruction(a, &self.exprs, b, &other.exprs))
            && self.names().eq(other.names())
    }
}

/// Whether `a`, with its expressions in `a_exprs`, and `b`, with its
/// expressions in `b_exprs`, are the same instruction: equal once their angles
/// are set aside, and with equal angles, where two expressions are equal if
/// their content is.
fn same_instruction(
    a: &GateInstruction,
    a_exprs: &ExprArena,
    b: &GateInstruction,
    b_exprs: &ExprArena,
) -> bool {
    let without_angles = |g: &GateInstruction| {
        g.try_map_params(|_| Ok::<_, Infallible>(GateParam::Fixed(0.0)))
            .unwrap_or_else(|never| match never {})
    };
    a.params().count() == b.params().count()
        && a.params().zip(b.params()).all(|(p, q)| match (p, q) {
            (GateParam::Expr(x), GateParam::Expr(y)) => {
                match (a_exprs.nodes(*x), b_exprs.nodes(*y)) {
                    (Some(n), Some(m)) => n == m,
                    (None, None) => x == y,
                    _ => false,
                }
            }
            _ => p == q,
        })
        && without_angles(a) == without_angles(b)
}

/// The checks [`ParameterizedCircuit::try_push`] makes before it appends
/// `gate` to a circuit of `num_qubits` qubits whose expressions are `exprs`.
/// The first that fails is the error. [`ParameterizedCircuit::try_compose`]
/// makes them for every instruction it appends, before appending any.
fn check_instruction(
    gate: &GateInstruction,
    num_qubits: usize,
    exprs: &ExprArena,
) -> Result<(), CircuitError> {
    // An `IfBit` conditions one unitary; the checks below then apply to it
    // through delegation (operands, angles), and to the bit it reads.
    if let GateInstruction::IfBit { gate: inner, .. } = gate {
        let refused = match **inner {
            GateInstruction::Measure { .. } => Some("measure"),
            GateInstruction::MeasureAll => Some("measure_all"),
            GateInstruction::Reset(_) => Some("reset"),
            GateInstruction::Barrier(_) => Some("barrier"),
            GateInstruction::IfBit { .. } => Some("a nested IfBit"),
            _ => None,
        };
        if let Some(what) = refused {
            return Err(CircuitError::InvalidConditionalGate {
                reason: format!("it conditions {what}; only a unitary gate may be conditioned"),
            });
        }
    }
    // Every qubit reference in range: unitary operands, a measurement or reset
    // target and barrier operands (`MeasureAll` spans the register by definition).
    if let Some(qubit) = qubit_index_violation(std::slice::from_ref(gate), num_qubits) {
        return Err(CircuitError::QubitOutOfRange { qubit, num_qubits });
    }
    // A measurement target or the bit an `IfBit` reads within the classical
    // bound, so `num_clbits` and every export stay finite and agree with what
    // an importer accepts.
    if let Some(cbit) = gate.max_cbit().filter(|&c| c >= MAX_REGISTER_BITS) {
        return Err(CircuitError::ClbitOutOfRange {
            cbit,
            max: MAX_REGISTER_BITS,
        });
    }
    // A unitary never names the same qubit twice (a barrier may).
    if let Some(qubit) = first_repeated_qubit(gate.acts_on().qubits()) {
        return Err(CircuitError::IdenticalQubits { qubit });
    }
    // Every angle is validated before any is tracked, so a rejected gate
    // leaves `num_params` untouched.
    for param in gate.params() {
        check_param(param, exprs)?;
    }
    Ok(())
}

/// Reject, at construction time, a `Fixed` angle that is not finite (`NaN`
/// or infinity) and an `Expr` that `exprs` does not hold. `Param` angles are
/// unchecked here — their values are only known at binding time, where
/// [`GateParam::resolve`] enforces the same rule.
fn check_param(param: &GateParam, exprs: &ExprArena) -> Result<(), CircuitError> {
    match param {
        GateParam::Fixed(v) if !v.is_finite() => Err(CircuitError::NonFiniteParam),
        GateParam::Expr(id) if exprs.nodes(*id).is_none() => Err(CircuitError::UnknownExpression),
        _ => Ok(()),
    }
}

impl ParameterizedCircuit {
    /// Create an empty circuit over `num_qubits` qubits with no parameters.
    pub fn new(num_qubits: usize) -> Self {
        ParameterizedCircuit {
            num_qubits,
            num_params: 0,
            gates: Vec::new(),
            dynamic: DynamicCache::default(),
            exprs: ExprArena::default(),
            param_names: Vec::new(),
            declared_clbits: None,
        }
    }

    /// A circuit with these raw parts and **no validation**: qubit range,
    /// distinct operands, `IfBit` bodies and `num_params` are not
    /// checked. For tests of the consumers' own defensive checks only; build
    /// circuits with the builder or [`try_push`](Self::try_push).
    #[doc(hidden)]
    pub fn from_parts_unchecked(
        num_qubits: usize,
        num_params: usize,
        gates: Vec<GateInstruction>,
    ) -> Self {
        ParameterizedCircuit {
            num_params,
            gates,
            ..ParameterizedCircuit::new(num_qubits)
        }
    }

    /// Import an OpenQASM 2.0 program (the inverse of
    /// [`to_qasm2_with_params`](Self::to_qasm2_with_params)).
    ///
    /// Supports the `qelib1.inc` vocabulary produced by Qiskit's `qasm2.dumps`
    /// (`u`, `p`, `u1`, `u2`, `sx`, `ccx`, `cu3`, `id`, …), `gate`
    /// declarations (each call becomes one [`GateInstruction::Custom`], never
    /// its expanded body), multiple `qreg`/`creg` declarations (flattened in
    /// declaration order), register broadcasting, and angle expressions such
    /// as `pi/2`.
    ///
    /// Since OpenQASM 2.0 has no free parameters, the result is always fully
    /// concrete (`num_params == 0`). Round-trip guarantee: for any circuit
    /// `qc` produced by this crate,
    /// `from_qasm2(&qc.to_qasm2_with_params(&p)?)?` exports byte-identical
    /// QASM again.
    ///
    /// Known model differences (semantics-preserving):
    /// - The language builtins `U` and `CX` are re-emitted as `u` and `cx`
    ///   (what Qiskit names them too). Every other instruction — `p`, `u1`,
    ///   `u2`, `u`, `u3`, `id` included — is kept one-to-one, as spelled.
    /// - Gate declarations are re-emitted right after the include, in source
    ///   order; a declaration no instruction uses is not re-emitted.
    /// - The classical registers are flattened into one, `c`, as wide as the
    ///   program declares (the sum of its `creg`s), trailing unmeasured bits
    ///   included: every backend keys the counts at that width, as Aer does
    ///   for the source (contract C-3). See [`clbits_width`](Self::clbits_width).
    /// - A barrier that lists every qubit in order reads back as the
    ///   whole-register barrier ([`GateInstruction::Barrier`] with no
    ///   operands), and a run `measure q[k] -> c[k]` of every qubit in order as
    ///   one [`GateInstruction::MeasureAll`]: the canonical form the export
    ///   writes (`barrier q;`, `measure q -> c;`), contract C-2.
    ///
    /// # Errors
    ///
    /// [`CircuitError::Parse`] (with a 1-based line number) on malformed
    /// input, undeclared registers, out-of-range indices, unsupported
    /// statements (`opaque`, `if`, `reset`) or gates that are neither built in
    /// nor declared — each naming the construct.
    pub fn from_qasm2(source: &str) -> Result<Self, CircuitError> {
        qasm_import::parse_qasm2(source)
    }

    /// Import a program in the OpenQASM 3 profile (the inverse of
    /// [`to_qasm3`](Self::to_qasm3)).
    ///
    /// **OpenQASM 3 profile with Qiskit phase conventions.** The profile is
    /// the straight-line part of OpenQASM 3 that carries a parameterised,
    /// terminal-measurement circuit: `include "stdgates.inc";` (provided
    /// internally; no file is ever read), `qubit` and `bit` registers,
    /// `input float[64]` parameters, calls of `U`, of the `stdgates.inc`
    /// gates and of gates declared with `gate` blocks, `barrier`, and
    /// measurements assigned to bits. Angles are expressions of the inputs
    /// and the constants `pi`, `tau` and `euler` with `+ - * / **`, unary
    /// minus and `sin cos tan arcsin arccos arctan exp log sqrt`, evaluated
    /// in binary64 exactly as written. Everything else — control flow,
    /// `reset`, other classical types and computation, subroutines, gate
    /// modifiers, `gphase`, timing, pulses, arrays, physical qubits,
    /// annotations — is rejected with the construct and its line. So is a
    /// division of two integer expressions (`1/2`), which OpenQASM 3 types as
    /// integer division: write `1.0/2`.
    ///
    /// `U`, `u2` and `u3` are read with **Qiskit's** matrices (Polypus's `u`,
    /// `u2` and `u3`), which differ from the OpenQASM 3 specification's by the
    /// global phases `e^{-iθ/2}` (`U`) and `e^{i(φ+λ)/2}` (`u2`, `u3`).
    /// Amplitudes, as [`polypus_sim`](https://docs.rs/polypus-sim)'s
    /// statevector reports them, may therefore differ from those of a reader
    /// that follows the specification by these global factors; probabilities,
    /// counts and expectation values do not. This is sound only because the
    /// profile rejects gate modifiers and `gphase`, under which a global phase
    /// would become observable. Every other `stdgates.inc` gate follows the
    /// specification exactly. That Polypus reads Qiskit's `qasm3.dumps`
    /// output as Qiskit does is tested for the Qiskit versions and circuits
    /// the test suite lists, not guaranteed in general.
    ///
    /// The inputs are the circuit's free parameters, in declaration order
    /// (unused ones included), under their names
    /// ([`param_names`](Self::param_names)). The builtin `U` becomes `u`, `CX`
    /// becomes `cx`, `phase` becomes `p` and `cphase` becomes `cp`; every
    /// other gate keeps its name, and a declared gate stays a declared gate
    /// ([`GateInstruction::Custom`]) whatever its name. Registers are
    /// flattened in declaration order.
    ///
    /// # Errors
    ///
    /// [`CircuitError::Parse`], with a 1-based line number, for malformed
    /// input, a construct outside the profile, a gate that is neither built in
    /// nor declared, a gate after a measurement of one of its qubits (contract
    /// C-4), or an input beyond the importer's budgets (source size, token
    /// length, inputs, declarations, expression size and depth, register size,
    /// instructions, declared-gate nesting and expansion).
    pub fn from_qasm3(source: &str) -> Result<Self, CircuitError> {
        crate::qasm3_import::parse_qasm3(source)
    }

    // ── Expressions ──────────────────────────────────────────────────────

    /// Store the angle expression `expr` in this circuit and return the angle
    /// to pass to a gate.
    ///
    /// The angle is canonical: a bare free parameter comes back as
    /// [`GateParam::Param`]; an expression without free parameters is
    /// evaluated now and comes back as [`GateParam::Fixed`]; anything else is
    /// stored and comes back as a [`GateParam::Expr`], which only this circuit
    /// (and its clones, or a circuit holding the identical expression) can
    /// resolve. An expression already stored comes back as the same angle. Like a `Param`, the free parameters an
    /// expression refers to count towards [`num_params`](Self::num_params)
    /// once a gate that uses it is pushed. Binding evaluates the expression
    /// exactly as it is written, left to right and without reassociation.
    ///
    /// # Errors
    ///
    /// - [`CircuitError::NonFiniteParam`] if a number in `expr` is `NaN` or
    ///   infinite, or a constant expression evaluates to one.
    /// - [`CircuitError::DivisionByZero`] if a constant expression divides by
    ///   zero.
    /// - [`CircuitError::InvalidExpression`] if `expr` has more than 1 000 000
    ///   nodes, or nests more than 64 levels deep as OpenQASM writes it (one
    ///   level per parenthesised subexpression, unary minus, function argument
    ///   and exponent; a chain such as `a + b + c` does not nest). Beyond that
    ///   depth an exported expression could not be imported again.
    pub fn add_expr(&mut self, expr: ParamExpr) -> Result<GateParam, CircuitError> {
        Ok(match ExprArena::classify(&expr)? {
            Classified::Param(index) => GateParam::Param(index),
            Classified::Constant => GateParam::Fixed(evaluate_constant(&expr)?),
            Classified::Expr { max_input } => GateParam::Expr(self.exprs.insert(&expr, max_input)?),
        })
    }

    // ── Parameter names ──────────────────────────────────────────────────

    /// The name of each free parameter, in index order: exactly
    /// [`num_params`](Self::num_params) names.
    ///
    /// A parameter that was given a name keeps it (an importer names the
    /// parameters it reads). Every other parameter, including an index no gate
    /// uses, is named `theta_<index>` — or, if that name is already taken by a
    /// named parameter or by a declared gate the circuit calls (directly or
    /// through other declarations), the first free `theta_<index>_<k>` for
    /// `k = 1, 2, …`. The names are therefore a deterministic function of the
    /// circuit. They are part of its identity (`==`) and kept by `clone`.
    /// Names belong to the circuit, not to its gates: a gate pushed from
    /// another circuit refers to parameters by index and takes this circuit's
    /// names. Binding removes the parameters, and their names with them (a
    /// [`ConcreteCircuit`] has neither).
    ///
    /// ```
    /// use polypus_circuit::{Param, ParameterizedCircuit};
    ///
    /// let qc = ParameterizedCircuit::new(1).rx(0, Param(2));
    /// assert_eq!(qc.param_names(), ["theta_0", "theta_1", "theta_2"]);
    /// ```
    pub fn param_names(&self) -> Vec<String> {
        self.names().map(Cow::into_owned).collect()
    }

    /// [`Self::param_names`], one name at a time.
    fn names(&self) -> impl Iterator<Item = Cow<'_, str>> + '_ {
        let mut taken: BTreeSet<&str> = self.param_names.iter().map(String::as_str).collect();
        taken.extend(self.declared_gate_names());
        (0..self.num_params).map(move |index| match self.param_names.get(index) {
            Some(name) => Cow::Borrowed(name.as_str()),
            None => Cow::Owned(default_param_name(index, &taken)),
        })
    }

    /// The names of the declared gates the circuit calls, directly or through
    /// other declarations. Each definition is visited once.
    fn declared_gate_names(&self) -> BTreeSet<&str> {
        let mut names = BTreeSet::new();
        let mut visited: BTreeSet<*const GateDefinition> = BTreeSet::new();
        let mut pending: Vec<&GateDefinition> = self
            .gates
            .iter()
            .filter_map(|gate| match gate.unconditioned() {
                GateInstruction::Custom(call) => Some(call.definition()),
                _ => None,
            })
            .collect();
        while let Some(definition) = pending.pop() {
            if visited.insert(definition) {
                names.insert(definition.name());
                pending.extend(definition.callees().map(|callee| &**callee));
            }
        }
        names
    }

    // ── Internal validation helpers ──────────────────────────────────────

    fn track_param(&mut self, param: &GateParam) {
        let highest = match param {
            GateParam::Fixed(_) => None,
            GateParam::Param(i) => Some(*i),
            GateParam::Expr(id) => self.exprs.max_input(*id),
        };
        if let Some(i) = highest {
            self.num_params = self.num_params.max(i + 1);
        }
    }

    /// Fallible version of [`push`](Self::push): append a raw
    /// [`GateInstruction`], validating qubit and classical bit indices (a
    /// `cbit` must be below `MAX_REGISTER_BITS`, the bound the importers put
    /// on declared classical bits) and keeping `num_params`
    /// in sync. Use this from host languages (e.g. Python bindings) where
    /// invalid input must surface as a recoverable error, not a panic.
    ///
    /// A gate after a measurement of one of its qubits, a
    /// [`Reset`](GateInstruction::Reset) and an
    /// [`IfBit`](GateInstruction::IfBit) are accepted and make the circuit
    /// dynamic ([`is_dynamic`](Self::is_dynamic)); an `IfBit` must condition a
    /// unitary ([`CircuitError::InvalidConditionalGate`] otherwise).
    pub fn try_push(&mut self, gate: GateInstruction) -> Result<(), CircuitError> {
        check_instruction(&gate, self.num_qubits, &self.exprs)?;
        for param in gate.params() {
            self.track_param(param);
        }
        // The incremental cache keeps `is_dynamic` O(1) per push; rescanning
        // `gates` would make building a circuit quadratic in its gate count.
        self.dynamic.sync(&self.gates);
        self.dynamic.record(&gate);
        self.gates.push(gate);
        Ok(())
    }

    /// Whether the circuit is dynamic: it holds a reset, an `IfBit`, or a
    /// gate after a measurement of one of its qubits (see
    /// [`is_dynamic`](crate::is_dynamic), ADR 0011).
    pub fn is_dynamic(&self) -> bool {
        if self.dynamic.is_derived() {
            self.dynamic.is_dynamic()
        } else {
            is_dynamic(&self.gates)
        }
    }

    /// Append a raw [`GateInstruction`], validating qubit indices and keeping
    /// `num_params` in sync. All fluent builder methods funnel through here;
    /// it is also useful for programmatic construction (e.g. loops over graph
    /// edges).
    ///
    /// # Panics
    ///
    /// Panics on out-of-range qubit or classical bit indices, a two-qubit
    /// gate whose qubits coincide (see type-level docs), or a non-finite fixed
    /// angle (`NaN` or infinity). For a fallible variant, use [`try_push`](Self::try_push).
    pub fn push(mut self, gate: GateInstruction) -> Self {
        if let Err(e) = self.try_push(gate) {
            panic!("{e}");
        }
        self
    }

    /// Append the instructions of `other` with qubit `i` of `other` placed on
    /// qubit `qubits[i]` of this circuit: a template on a subregister, or one
    /// circuit after another.
    ///
    /// - Free parameters are shared by index: `Param(i)` of `other` is
    ///   `Param(i)` here, and [`num_params`](Self::num_params) becomes the
    ///   larger of the two. Expressions are copied into this circuit, and this
    ///   circuit adopts the names `other` gives to parameters it does not name
    ///   ([`param_names`](Self::param_names)).
    /// - Classical bits are not renumbered: a measurement keeps its bit, and so
    ///   does an `IfBit`; two measurements into one bit follow the last-write
    ///   rule of contract C-3.
    /// - [`MeasureAll`](GateInstruction::MeasureAll) and a barrier over all
    ///   qubits stay as they are when both circuits have `n` qubits and
    ///   `qubits` is `0..n`. Otherwise they become a measurement of
    ///   `qubits[i]` into bit `i` for each `i`, and a barrier over `qubits`.
    ///
    /// Every instruction is checked as [`try_push`](Self::try_push) checks it,
    /// before any is appended: on error the circuit is unchanged. Nothing of
    /// this circuit is copied to achieve that, and a call costs what `other`
    /// holds rather than what this circuit holds, so composing in a loop stays
    /// linear.
    ///
    /// ```
    /// use polypus_circuit::templates::qft;
    /// use polypus_circuit::{GateInstruction, ParameterizedCircuit};
    ///
    /// let mut qc = ParameterizedCircuit::new(3).x(0);
    /// qc.try_compose(&qft(2).unwrap(), &[1, 2]).unwrap();
    /// assert_eq!(qc.gates().len(), 5);
    /// assert_eq!(qc.gates()[1], GateInstruction::H(2));
    /// ```
    ///
    /// # Errors
    ///
    /// - [`CircuitError::InvalidQubitMap`] if `qubits` does not give one qubit
    ///   per qubit of `other`, or gives one twice.
    /// - [`CircuitError::QubitOutOfRange`] if a qubit of `qubits` is not in
    ///   this circuit.
    /// - [`CircuitError::ConflictingParamNames`] if `other` names a parameter
    ///   differently from this circuit, or gives it a name this circuit gives
    ///   to another parameter.
    /// - Any error [`try_push`](Self::try_push) would return for one of the
    ///   instructions.
    pub fn try_compose(
        &mut self,
        other: &ParameterizedCircuit,
        qubits: &[usize],
    ) -> Result<(), CircuitError> {
        let n = other.num_qubits;
        if qubits.len() != n {
            return Err(CircuitError::InvalidQubitMap {
                reason: format!("expected {n} target qubits, got {}", qubits.len()),
            });
        }
        if let Some(&qubit) = qubits.iter().find(|&&q| q >= self.num_qubits) {
            return Err(CircuitError::QubitOutOfRange {
                qubit,
                num_qubits: self.num_qubits,
            });
        }
        if let Some(qubit) = first_repeated_qubit(qubits) {
            return Err(CircuitError::InvalidQubitMap {
                reason: format!("qubit {qubit} is targeted twice"),
            });
        }
        // Only a circuit assembled unchecked (`from_parts_unchecked`) refers to
        // qubits outside its register, which the map cannot place.
        if let Some(qubit) = qubit_index_violation(&other.gates, n) {
            return Err(CircuitError::QubitOutOfRange {
                qubit,
                num_qubits: n,
            });
        }
        let adopted_names = self.adopted_param_names(other)?;

        let whole_register = self.num_qubits == n && qubits.iter().copied().eq(0..n);
        let mut placed = Vec::with_capacity(other.gates.len());
        for gate in &other.gates {
            match gate {
                GateInstruction::MeasureAll if !whole_register => {
                    placed.extend(
                        qubits
                            .iter()
                            .enumerate()
                            .map(|(cbit, &qubit)| GateInstruction::Measure { qubit, cbit }),
                    );
                }
                GateInstruction::Barrier(operands) if operands.is_empty() && !whole_register => {
                    placed.push(GateInstruction::Barrier(qubits.to_vec()));
                }
                // In range: every qubit `other` refers to is below `n`, checked above.
                _ => placed.push(gate.map_qubits(|q| qubits[q])),
            }
        }

        // Each instruction passes the checks `try_push` makes before any is
        // appended. Its expressions are still `other`'s, so they must resolve
        // there.
        for gate in &placed {
            check_instruction(gate, self.num_qubits, &other.exprs)?;
        }

        // Nothing below fails: every expression resolves in `other` and every
        // instruction passed the checks `try_push` repeats.
        self.gates.reserve(placed.len());
        for gate in placed {
            let gate = if gate.params().any(|p| matches!(p, GateParam::Expr(_))) {
                gate.try_map_params(|param| match param {
                    GateParam::Expr(id) => match other.exprs.nodes(*id) {
                        Some(nodes) => self.add_expr(ParamExpr::from_nodes(nodes.to_vec())),
                        None => Err(CircuitError::UnknownExpression),
                    },
                    _ => Ok(*param),
                })?
            } else {
                gate
            };
            self.try_push(gate)?;
        }
        self.param_names.extend_from_slice(adopted_names);
        self.num_params = self.num_params.max(other.num_params);
        self.declared_clbits = self.declared_clbits.max(other.declared_clbits);
        Ok(())
    }

    /// Append the instructions of `other` with qubit `i` of `other` placed on
    /// qubit `qubits[i]` of this circuit. See [`try_compose`](Self::try_compose).
    ///
    /// # Panics
    ///
    /// Panics with the error's message wherever
    /// [`try_compose`](Self::try_compose) returns one, as [`push`](Self::push)
    /// does.
    pub fn compose(mut self, other: &ParameterizedCircuit, qubits: &[usize]) -> Self {
        if let Err(e) = self.try_compose(other, qubits) {
            panic!("{e}");
        }
        self
    }

    /// The names this circuit adopts when it composes `other`: those `other`
    /// gives to the parameters this circuit does not name, in index order.
    fn adopted_param_names<'a>(
        &self,
        other: &'a ParameterizedCircuit,
    ) -> Result<&'a [String], CircuitError> {
        let ours = &self.param_names;
        let adopted = other.param_names.get(ours.len()..).unwrap_or_default();
        // Only an adopted name can clash with one of ours at another index, so
        // the set of ours is built only when there is one: a call goes over no
        // more names than `other` gives.
        let taken: BTreeSet<&str> = if adopted.is_empty() {
            BTreeSet::new()
        } else {
            ours.iter().map(String::as_str).collect()
        };
        for (index, name) in other.param_names.iter().enumerate() {
            let conflicts = match ours.get(index) {
                Some(our_name) => our_name != name,
                None => taken.contains(name.as_str()),
            };
            if conflicts {
                return Err(CircuitError::ConflictingParamNames {
                    index,
                    name: name.clone(),
                });
            }
        }
        Ok(adopted)
    }

    // ── Single-qubit gates ───────────────────────────────────────────────

    /// Hadamard gate on `qubit`.
    pub fn h(self, qubit: usize) -> Self {
        self.push(GateInstruction::H(qubit))
    }

    /// Pauli-X gate on `qubit`.
    pub fn x(self, qubit: usize) -> Self {
        self.push(GateInstruction::X(qubit))
    }

    /// Pauli-Y gate on `qubit`.
    pub fn y(self, qubit: usize) -> Self {
        self.push(GateInstruction::Y(qubit))
    }

    /// Pauli-Z gate on `qubit`.
    pub fn z(self, qubit: usize) -> Self {
        self.push(GateInstruction::Z(qubit))
    }

    /// S gate on `qubit`.
    pub fn s(self, qubit: usize) -> Self {
        self.push(GateInstruction::S(qubit))
    }

    /// T gate on `qubit`.
    pub fn t(self, qubit: usize) -> Self {
        self.push(GateInstruction::T(qubit))
    }

    /// S† gate on `qubit`.
    pub fn sdg(self, qubit: usize) -> Self {
        self.push(GateInstruction::Sdg(qubit))
    }

    /// T† gate on `qubit`.
    pub fn tdg(self, qubit: usize) -> Self {
        self.push(GateInstruction::Tdg(qubit))
    }

    /// Identity gate on `qubit` (`id`): no effect on the state, but it is kept
    /// as an instruction, so it counts towards gate count and depth.
    pub fn id(self, qubit: usize) -> Self {
        self.push(GateInstruction::Id(qubit))
    }

    /// X-rotation on `qubit`; `theta` is a fixed `f64` or a [`Param`](GateParam::Param).
    pub fn rx(self, qubit: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Rx {
            qubit,
            theta: theta.into(),
        })
    }

    /// Y-rotation on `qubit`; `theta` is a fixed `f64` or a [`Param`](GateParam::Param).
    pub fn ry(self, qubit: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Ry {
            qubit,
            theta: theta.into(),
        })
    }

    /// Z-rotation on `qubit`; `theta` is a fixed `f64` or a [`Param`](GateParam::Param).
    pub fn rz(self, qubit: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Rz {
            qubit,
            theta: theta.into(),
        })
    }

    /// Controlled phase gate: control, target, angle.
    pub fn cp(self, q0: usize, q1: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Cp {
            q0,
            q1,
            theta: theta.into(),
        })
    }

    /// Generic single-qubit gate `u3(theta, phi, lambda)` on `qubit`.
    pub fn u(
        self,
        qubit: usize,
        theta: impl Into<GateParam>,
        phi: impl Into<GateParam>,
        lam: impl Into<GateParam>,
    ) -> Self {
        self.push(GateInstruction::U {
            qubit,
            theta: theta.into(),
            phi: phi.into(),
            lam: lam.into(),
        })
    }

    // ── Two-qubit gates ──────────────────────────────────────────────────

    /// Controlled-NOT with `control` and `target`.
    pub fn cx(self, control: usize, target: usize) -> Self {
        self.push(GateInstruction::Cx(control, target))
    }

    /// Controlled-Z with `control` and `target`.
    pub fn cz(self, control: usize, target: usize) -> Self {
        self.push(GateInstruction::Cz(control, target))
    }

    /// SWAP: exchange the states of qubits `q0` and `q1`.
    pub fn swap(self, q0: usize, q1: usize) -> Self {
        self.push(GateInstruction::Swap(q0, q1))
    }

    /// ZZ-interaction rotation on `(q0, q1)`.
    pub fn rzz(self, q0: usize, q1: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Rzz {
            q0,
            q1,
            theta: theta.into(),
        })
    }

    /// XX-interaction rotation on `(q0, q1)`.
    pub fn rxx(self, q0: usize, q1: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Rxx {
            q0,
            q1,
            theta: theta.into(),
        })
    }

    // ── The rest of qelib1.inc ───────────────────────────────────────────

    /// √X gate on `qubit`.
    pub fn sx(self, qubit: usize) -> Self {
        self.push(GateInstruction::Sx(qubit))
    }

    /// √X† gate on `qubit`.
    pub fn sxdg(self, qubit: usize) -> Self {
        self.push(GateInstruction::Sxdg(qubit))
    }

    /// Controlled-Y with `control` and `target`.
    pub fn cy(self, control: usize, target: usize) -> Self {
        self.push(GateInstruction::Cy(control, target))
    }

    /// Controlled-Hadamard with `control` and `target`.
    pub fn ch(self, control: usize, target: usize) -> Self {
        self.push(GateInstruction::Ch(control, target))
    }

    /// Controlled-√X with `control` and `target`.
    pub fn csx(self, control: usize, target: usize) -> Self {
        self.push(GateInstruction::Csx(control, target))
    }

    /// Toffoli: flips `target` when both `control0` and `control1` are 1.
    pub fn ccx(self, control0: usize, control1: usize, target: usize) -> Self {
        self.push(GateInstruction::Ccx(control0, control1, target))
    }

    /// Fredkin: swaps `target0` and `target1` when `control` is 1.
    pub fn cswap(self, control: usize, target0: usize, target1: usize) -> Self {
        self.push(GateInstruction::Cswap(control, target0, target1))
    }

    /// Controlled X-rotation.
    pub fn crx(self, control: usize, target: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Crx {
            control,
            target,
            theta: theta.into(),
        })
    }

    /// Controlled Y-rotation.
    pub fn cry(self, control: usize, target: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Cry {
            control,
            target,
            theta: theta.into(),
        })
    }

    /// Controlled Z-rotation.
    pub fn crz(self, control: usize, target: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Crz {
            control,
            target,
            theta: theta.into(),
        })
    }

    /// Controlled phase in its `cu1` spelling (the same operator as
    /// [`cp`](Self::cp), exported as `cu1`).
    pub fn cu1(self, q0: usize, q1: usize, theta: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::Cu1 {
            q0,
            q1,
            theta: theta.into(),
        })
    }

    /// Controlled `u3(theta, phi, lam)`.
    pub fn cu3(
        self,
        control: usize,
        target: usize,
        theta: impl Into<GateParam>,
        phi: impl Into<GateParam>,
        lam: impl Into<GateParam>,
    ) -> Self {
        self.push(GateInstruction::Cu3 {
            control,
            target,
            theta: theta.into(),
            phi: phi.into(),
            lam: lam.into(),
        })
    }

    /// Controlled `u(theta, phi, lam)` with phase `gamma` on the controlled
    /// branch (Qiskit's `cu`).
    pub fn cu(
        self,
        control: usize,
        target: usize,
        theta: impl Into<GateParam>,
        phi: impl Into<GateParam>,
        lam: impl Into<GateParam>,
        gamma: impl Into<GateParam>,
    ) -> Self {
        self.push(GateInstruction::Cu {
            control,
            target,
            theta: theta.into(),
            phi: phi.into(),
            lam: lam.into(),
            gamma: gamma.into(),
        })
    }

    /// Phase gate `p(lam)` on `qubit`.
    pub fn p(self, qubit: usize, lam: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::P {
            qubit,
            lam: lam.into(),
        })
    }

    /// `u1(lam)` on `qubit`: the phase gate in its `u1` spelling.
    pub fn u1(self, qubit: usize, lam: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::U1 {
            qubit,
            lam: lam.into(),
        })
    }

    /// `u2(phi, lam)` on `qubit` (= `u3(π/2, phi, lam)`).
    pub fn u2(self, qubit: usize, phi: impl Into<GateParam>, lam: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::U2 {
            qubit,
            phi: phi.into(),
            lam: lam.into(),
        })
    }

    /// `u0(gamma)` on `qubit`: the identity ("idle for `gamma` units"), kept
    /// as an instruction like [`id`](Self::id).
    pub fn u0(self, qubit: usize, gamma: impl Into<GateParam>) -> Self {
        self.push(GateInstruction::U0 {
            qubit,
            gamma: gamma.into(),
        })
    }

    /// Simplified Toffoli (`rccx`): a Toffoli up to relative phases.
    pub fn rccx(self, control0: usize, control1: usize, target: usize) -> Self {
        self.push(GateInstruction::Rccx(control0, control1, target))
    }

    /// Simplified 3-controlled Toffoli (`rc3x`), up to relative phases.
    pub fn rc3x(self, c0: usize, c1: usize, c2: usize, target: usize) -> Self {
        self.push(GateInstruction::Rc3x(c0, c1, c2, target))
    }

    /// 3-controlled X (`c3x`).
    pub fn c3x(self, c0: usize, c1: usize, c2: usize, target: usize) -> Self {
        self.push(GateInstruction::C3x(c0, c1, c2, target))
    }

    /// 3-controlled √X (`c3sqrtx`).
    pub fn c3sqrtx(self, c0: usize, c1: usize, c2: usize, target: usize) -> Self {
        self.push(GateInstruction::C3sqrtx(c0, c1, c2, target))
    }

    /// 4-controlled X (`c4x`).
    pub fn c4x(self, c0: usize, c1: usize, c2: usize, c3: usize, target: usize) -> Self {
        self.push(GateInstruction::C4x(c0, c1, c2, c3, target))
    }

    // ── Non-unitary instructions ─────────────────────────────────────────

    /// Barrier across the whole quantum register (`barrier q;`).
    pub fn barrier(self) -> Self {
        self.push(GateInstruction::Barrier(Vec::new()))
    }

    /// Barrier on a subset of qubits (`barrier q[i],q[j],…;`).
    pub fn barrier_on(self, qubits: &[usize]) -> Self {
        self.push(GateInstruction::Barrier(qubits.to_vec()))
    }

    /// Measure `qubit` into classical bit `cbit`. Classical bits are allocated
    /// implicitly: the classical register is sized to the largest index used.
    pub fn measure(self, qubit: usize, cbit: usize) -> Self {
        self.push(GateInstruction::Measure { qubit, cbit })
    }

    /// Measure every qubit `i` into classical bit `i` (`measure q -> c;`).
    pub fn measure_all(self) -> Self {
        self.push(GateInstruction::MeasureAll)
    }

    // ── Dynamic instructions (ADR 0011) ──────────────────────────────────

    /// Reset `qubit` to `|0⟩`. Makes the circuit dynamic.
    ///
    /// # Panics
    ///
    /// Where [`try_reset`](Self::try_reset) returns an error.
    pub fn reset(self, qubit: usize) -> Self {
        self.push(GateInstruction::Reset(qubit))
    }

    /// Fallible version of [`reset`](Self::reset).
    ///
    /// # Errors
    ///
    /// [`CircuitError::QubitOutOfRange`] for a qubit outside the register.
    pub fn try_reset(mut self, qubit: usize) -> Result<Self, CircuitError> {
        self.try_push(GateInstruction::Reset(qubit))?;
        Ok(self)
    }

    /// Apply `gate` when classical bit `cbit` holds 1 (an unwritten bit reads
    /// 0). Makes the circuit dynamic.
    ///
    /// ```
    /// use polypus_circuit::{GateInstruction, ParameterizedCircuit};
    ///
    /// let teleport_fixup = ParameterizedCircuit::new(3)
    ///     .measure(1, 1)
    ///     .if_bit(1, GateInstruction::X(2));
    /// assert!(teleport_fixup.is_dynamic());
    /// ```
    ///
    /// # Panics
    ///
    /// Where [`try_if_bit`](Self::try_if_bit) returns an error.
    pub fn if_bit(self, cbit: usize, gate: GateInstruction) -> Self {
        self.push(GateInstruction::IfBit {
            cbit,
            gate: Box::new(gate),
        })
    }

    /// Fallible version of [`if_bit`](Self::if_bit).
    ///
    /// # Errors
    ///
    /// - [`CircuitError::InvalidConditionalGate`] if `gate` is not a unitary
    ///   (a measurement, a reset, a barrier or an `IfBit`);
    /// - [`CircuitError::ClbitOutOfRange`] for a bit at or above the bound a
    ///   measurement has;
    /// - the errors [`try_push`](Self::try_push) returns for `gate` itself.
    pub fn try_if_bit(mut self, cbit: usize, gate: GateInstruction) -> Result<Self, CircuitError> {
        self.try_push(GateInstruction::IfBit {
            cbit,
            gate: Box::new(gate),
        })?;
        Ok(self)
    }

    /// Apply every gate of `gates`, in order, when classical bit `cbit` holds
    /// 1: one [`IfBit`](GateInstruction::IfBit) per gate. Exact, because no
    /// unitary can change the bit.
    ///
    /// # Panics
    ///
    /// Where [`try_if_bit_block`](Self::try_if_bit_block) returns an error.
    pub fn if_bit_block(
        self,
        cbit: usize,
        gates: impl IntoIterator<Item = GateInstruction>,
    ) -> Self {
        self.try_if_bit_block(cbit, gates)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible version of [`if_bit_block`](Self::if_bit_block). On an error
    /// no gate of the block is appended.
    ///
    /// # Errors
    ///
    /// Those of [`try_if_bit`](Self::try_if_bit), for the first gate refused.
    pub fn try_if_bit_block(
        mut self,
        cbit: usize,
        gates: impl IntoIterator<Item = GateInstruction>,
    ) -> Result<Self, CircuitError> {
        self.push_if_bit_block(cbit, gates)?;
        Ok(self)
    }

    /// Check that [`try_push`](Self::try_push) would accept
    /// `IfBit { cbit, gate }`, without appending it.
    ///
    /// # Errors
    ///
    /// Those of [`try_if_bit`](Self::try_if_bit).
    #[doc(hidden)]
    pub fn check_if_bit(&self, cbit: usize, gate: &GateInstruction) -> Result<(), CircuitError> {
        let probe = GateInstruction::IfBit {
            cbit,
            gate: Box::new(gate.clone()),
        };
        check_instruction(&probe, self.num_qubits, &self.exprs)
    }

    /// Append the block of [`try_if_bit_block`](Self::try_if_bit_block) in
    /// place. Every instruction is checked before any is appended, so on an
    /// error `self` is unchanged.
    ///
    /// # Errors
    ///
    /// Those of [`try_if_bit_block`](Self::try_if_bit_block).
    pub fn push_if_bit_block(
        &mut self,
        cbit: usize,
        gates: impl IntoIterator<Item = GateInstruction>,
    ) -> Result<(), CircuitError> {
        let block: Vec<GateInstruction> = gates
            .into_iter()
            .map(|gate| GateInstruction::IfBit {
                cbit,
                gate: Box::new(gate),
            })
            .collect();
        for gate in &block {
            check_instruction(gate, self.num_qubits, &self.exprs)?;
        }
        for gate in block {
            self.try_push(gate)?;
        }
        Ok(())
    }

    // ── Introspection ────────────────────────────────────────────────────

    /// Number of qubits in the (single) quantum register.
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Number of free parameters: one past the highest `Param(i)` any gate
    /// uses (0 for a circuit without free parameters).
    pub fn num_params(&self) -> usize {
        self.num_params
    }

    /// The instruction sequence, in execution order.
    pub fn gates(&self) -> &[GateInstruction] {
        &self.gates
    }

    /// Size of the implicit classical register: `num_qubits` if the circuit
    /// contains a `MeasureAll`, otherwise `max(cbit) + 1` over all `Measure`
    /// instructions (0 when nothing is measured).
    pub fn num_clbits(&self) -> usize {
        num_clbits(self.num_qubits, &self.gates)
    }

    /// The width of the classical register every export writes: the classical
    /// bits the OpenQASM program this circuit was imported from declares (the
    /// sum of its `creg`s, or of its `bit` registers in OpenQASM 3), or the
    /// implicit register ([`num_clbits`](Self::num_clbits)) if that is wider or
    /// nothing was declared. Kept by [`assign_parameters`](Self::assign_parameters),
    /// so a measured program's counts are keyed at this width on every backend,
    /// as on Aer (contract C-3). The QIR export declares it as
    /// `required_num_results`, and records only the measured results.
    pub fn clbits_width(&self) -> usize {
        clbits_width(self.declared_clbits, self.num_clbits())
    }

    /// The number of classical bits declared by the OpenQASM program this
    /// circuit was imported from, or `None` when it declares none or the
    /// circuit was built rather than imported.
    #[doc(hidden)]
    pub fn declared_clbits(&self) -> Option<usize> {
        self.declared_clbits
    }

    // ── Binding and export ───────────────────────────────────────────────

    /// Bind concrete values to the circuit's free parameters, producing a
    /// [`ConcreteCircuit`] in which every [`GateParam`] is `Fixed`. Every
    /// expression is evaluated with these values.
    ///
    /// # Errors
    ///
    /// - [`CircuitError::WrongNumberOfParams`] if `params.len() != self.num_params`.
    /// - [`CircuitError::ParamIndexOutOfBounds`] if a gate references an index
    ///   `>= params.len()` (only possible for manually assembled circuits).
    /// - [`CircuitError::NonFiniteParam`] if a value bound to a parameter a
    ///   gate uses, or the value of an angle, is `NaN` or infinite. Only the
    ///   final value of an expression is an angle: an infinite intermediate
    ///   whose result is finite (`1/exp(x)` for a large `x`) is accepted.
    /// - [`CircuitError::DivisionByZero`] if an expression divides by zero.
    ///   The same two errors report an angle of a declared gate's body that
    ///   the values bound to the call make unusable.
    /// - [`CircuitError::UnknownExpression`] if a gate refers to an expression
    ///   this circuit does not hold (only possible for a circuit from the
    ///   hidden `from_parts_unchecked`).
    pub fn assign_parameters(&self, params: &[f64]) -> Result<ConcreteCircuit, CircuitError> {
        if params.len() != self.num_params {
            return Err(CircuitError::WrongNumberOfParams {
                expected: self.num_params,
                got: params.len(),
            });
        }

        // Scratch space for expression evaluation; never allocates for
        // circuits without expressions.
        let mut stack = Vec::new();
        let mut resolve = |p: &GateParam| -> Result<GateParam, CircuitError> {
            Ok(GateParam::Fixed(p.resolve(
                params,
                &self.exprs,
                &mut stack,
            )?))
        };

        let mut gates = Vec::with_capacity(self.gates.len());
        for gate in &self.gates {
            let bound = match gate {
                // A call with free angles is checked through its body now that
                // they have values; one with fixed angles already was.
                GateInstruction::Custom(call) if call.has_free_angles() => {
                    GateInstruction::Custom(call.bind(&mut resolve)?)
                }
                GateInstruction::IfBit { cbit, gate: inner } => match &**inner {
                    GateInstruction::Custom(call) if call.has_free_angles() => {
                        GateInstruction::IfBit {
                            cbit: *cbit,
                            gate: Box::new(GateInstruction::Custom(call.bind(&mut resolve)?)),
                        }
                    }
                    _ => gate.try_map_params(&mut resolve)?,
                },
                // `try_map_params` is exhaustive over the vocabulary (it has no
                // wildcard arm), so a new parameterised gate can never slip
                // through unbound.
                _ => gate.try_map_params(&mut resolve)?,
            };
            gates.push(bound);
        }

        Ok(ConcreteCircuit {
            num_qubits: self.num_qubits,
            gates: Arc::new(gates),
            declared_clbits: self.declared_clbits,
        })
    }

    /// Bind `params` and serialize to OpenQASM 2.0 in one step.
    /// Equivalent to `self.assign_parameters(params)?.try_to_qasm2()`, so the
    /// output is canonical in the same way (see
    /// [`ConcreteCircuit::try_to_qasm2`]).
    ///
    /// # Errors
    ///
    /// Those of [`assign_parameters`](Self::assign_parameters) and of
    /// [`ConcreteCircuit::try_to_qasm2`].
    pub fn to_qasm2_with_params(&self, params: &[f64]) -> Result<String, CircuitError> {
        if params.len() != self.num_params {
            return Err(CircuitError::WrongNumberOfParams {
                expected: self.num_params,
                got: params.len(),
            });
        }
        qasm::write_qasm2(
            self.num_qubits,
            self.clbits_width(),
            &self.gates,
            params,
            &self.exprs,
        )
    }

    /// Serialize to a program in the OpenQASM 3 profile with Qiskit phase
    /// conventions (see [`from_qasm3`](Self::from_qasm3)), free parameters
    /// included: each is an `input float[64]` under its name
    /// ([`param_names`](Self::param_names)), and angles are written as the
    /// expressions they are.
    ///
    /// The output is canonical: `to_qasm3(from_qasm3(to_qasm3(c)))` is
    /// byte-identical to `to_qasm3(c)`. Every instruction keeps its name,
    /// except that `u` is written as the builtin `U`; the Polypus instructions
    /// `stdgates.inc` lacks (`rzz`, `rxx`, `sxdg`, `csx`, `cu1`, `cu3`, `u0`,
    /// `rccx`, `rc3x`, `c3x`, `c3sqrtx`, `c4x`) are written as calls of gates
    /// the output defines, whose bodies reproduce their matrices exactly under
    /// the profile's (Qiskit's) phase conventions. Declared gates are printed
    /// from their definitions. A gate or register name that OpenQASM 3 does
    /// not accept, or that would clash, is renamed deterministically; a
    /// parameter's name never changes. Numbers are written as the shortest
    /// decimal that reads back as the same `f64`.
    ///
    /// `U`, `u2` and `u3` mean Qiskit's matrices, which differ from the
    /// OpenQASM 3 specification's by global phases: a reader that follows the
    /// specification computes the same probabilities, counts and expectation
    /// values, but amplitudes that may differ by those global factors (see
    /// [`from_qasm3`](Self::from_qasm3)).
    ///
    /// # Errors
    ///
    /// [`CircuitError::GateNotExpressible`] for a declared gate OpenQASM 3
    /// cannot express (an OpenQASM 2.0 body with a barrier, or a number too
    /// large for binary64); [`CircuitError::ExportLimit`] if the program would
    /// exceed the importer's source-size limit, so it could not be read back;
    /// the errors of [`assign_parameters`](Self::assign_parameters) for a
    /// hand-assembled circuit whose angles cannot be written.
    pub fn to_qasm3(&self) -> Result<String, CircuitError> {
        crate::qasm3::write_qasm3(self, None)
    }

    /// Bind `params` and serialize the bound circuit to the OpenQASM 3
    /// profile, with no inputs. Equivalent to exporting
    /// `self.assign_parameters(params)?` with [`to_qasm3`](Self::to_qasm3).
    pub fn to_qasm3_with_params(&self, params: &[f64]) -> Result<String, CircuitError> {
        crate::qasm3::write_qasm3(self, Some(params))
    }

    /// Bind `params` and serialize to a QIR Base Profile LLVM IR module in one
    /// step. Equivalent to `self.assign_parameters(params)?.try_to_qir()`.
    ///
    /// See [`ConcreteCircuit::to_qir`] for the gate-to-intrinsic mapping and
    /// the decompositions applied to `rzz`/`rxx`/`u3`.
    pub fn to_qir_with_params(&self, params: &[f64]) -> Result<String, CircuitError> {
        if params.len() != self.num_params {
            return Err(CircuitError::WrongNumberOfParams {
                expected: self.num_params,
                got: params.len(),
            });
        }
        qir::write_qir(
            self.num_qubits,
            self.clbits_width(),
            &self.gates,
            params,
            &self.exprs,
        )
    }

    /// Bind `params` and serialize to QIR LLVM bitcode (`.bc`) in one step.
    /// Equivalent to `self.assign_parameters(params)?.to_qir_bitcode()`.
    ///
    /// Requires `llvm-as` on `PATH`.
    pub fn to_qir_bitcode_with_params(&self, params: &[f64]) -> Result<Vec<u8>, CircuitError> {
        if params.len() != self.num_params {
            return Err(CircuitError::WrongNumberOfParams {
                expected: self.num_params,
                got: params.len(),
            });
        }
        qir::write_qir_bitcode(
            self.num_qubits,
            self.clbits_width(),
            &self.gates,
            params,
            &self.exprs,
        )
    }
}

/// A quantum circuit whose angles are all concrete values
/// ([`GateParam::Fixed`]). Produced by
/// [`ParameterizedCircuit::assign_parameters`], which keeps the classical width
/// the source program declares, or built with [`new`](Self::new); ready for
/// OpenQASM 2.0 export.
///
/// Cloning one is O(1): its clones share one instruction list, which no
/// method changes once the circuit is built. The planner and the transpiler
/// pass-through clone a bound circuit for every wave, so the copy no longer
/// grows with the circuit.
#[derive(Debug, Clone)]
pub struct ConcreteCircuit {
    // Private, like `ParameterizedCircuit`'s: every constructor but
    // `new_unchecked` validates the gates against `num_qubits`.
    /// Number of qubits in the (single) quantum register.
    pub(crate) num_qubits: usize,
    /// The instruction sequence; every [`GateParam`] is `Fixed`. Shared by
    /// the circuit's clones and never mutated in place.
    pub(crate) gates: Arc<Vec<GateInstruction>>,
    /// See [`ParameterizedCircuit::clbits_width`].
    declared_clbits: Option<usize>,
}

/// Same qubits, same instructions and same classical width
/// ([`clbits_width`](ConcreteCircuit::clbits_width)): the same program.
impl PartialEq for ConcreteCircuit {
    fn eq(&self, other: &Self) -> bool {
        self.num_qubits == other.num_qubits
            && self.gates == other.gates
            && self.clbits_width() == other.clbits_width()
    }
}

impl ConcreteCircuit {
    /// A circuit on `num_qubits` qubits running `gates`, whose classical
    /// register is implicit (sized by the measurements).
    ///
    /// # Panics
    ///
    /// Where [`try_new`](Self::try_new) returns an error.
    pub fn new(num_qubits: usize, gates: Vec<GateInstruction>) -> Self {
        Self::try_new(num_qubits, gates).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible version of [`new`](Self::new): every gate is checked as
    /// [`ParameterizedCircuit::try_push`] checks it, and every angle must be a
    /// finite `Fixed` value.
    ///
    /// # Errors
    ///
    /// - [`CircuitError::QubitOutOfRange`] / [`CircuitError::IdenticalQubits`]
    ///   for an operand outside the register or named twice by one gate;
    /// - [`CircuitError::InvalidConditionalGate`] for an `IfBit` that does not
    ///   condition a unitary;
    /// - [`CircuitError::ClbitOutOfRange`] for a measurement into a classical
    ///   bit at or above the register bound;
    /// - [`CircuitError::ParamIndexOutOfBounds`] for a free `Param`,
    ///   [`CircuitError::UnknownExpression`] for an `Expr`, and
    ///   [`CircuitError::NonFiniteParam`] for a `NaN` or infinite angle.
    pub fn try_new(num_qubits: usize, gates: Vec<GateInstruction>) -> Result<Self, CircuitError> {
        let mut checked = ParameterizedCircuit::new(num_qubits);
        for gate in gates {
            // A concrete circuit binds no parameters, so any `Param` is out of
            // bounds; `try_push` would instead grow `num_params` for it.
            if let Some(index) = gate.params().find_map(|p| match p {
                GateParam::Param(i) => Some(*i),
                _ => None,
            }) {
                return Err(CircuitError::ParamIndexOutOfBounds {
                    index,
                    num_params: 0,
                });
            }
            checked.try_push(gate)?;
        }
        Ok(ConcreteCircuit {
            num_qubits,
            gates: Arc::new(checked.gates),
            declared_clbits: None,
        })
    }

    /// The same circuit (qubit count and declared classical width) running
    /// `gates` instead, validated like [`try_new`](Self::try_new): how a
    /// transpiler builds the circuit it returns.
    ///
    /// # Errors
    ///
    /// Those of [`try_new`](Self::try_new).
    pub fn try_with_gates(&self, gates: Vec<GateInstruction>) -> Result<Self, CircuitError> {
        Ok(ConcreteCircuit {
            declared_clbits: self.declared_clbits,
            ..Self::try_new(self.num_qubits, gates)?
        })
    }

    /// A circuit with **no validation** of `gates`. For tests of the
    /// consumers' own defensive checks (the simulator re-validates every
    /// circuit, so this cannot cause undefined behaviour there); use
    /// [`try_new`](Self::try_new) otherwise.
    #[doc(hidden)]
    pub fn new_unchecked(num_qubits: usize, gates: Vec<GateInstruction>) -> Self {
        ConcreteCircuit {
            num_qubits,
            gates: Arc::new(gates),
            declared_clbits: None,
        }
    }

    /// Number of qubits in the (single) quantum register.
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Whether the circuit is dynamic (see
    /// [`ParameterizedCircuit::is_dynamic`]). O(G) in the gate count.
    pub fn is_dynamic(&self) -> bool {
        is_dynamic(&self.gates)
    }

    /// The instruction sequence; every angle is a finite `Fixed` value.
    pub fn gates(&self) -> &[GateInstruction] {
        &self.gates
    }

    /// The instruction sequence, by value. Moved out without a copy when no
    /// clone of this circuit shares it, copied when one does.
    pub fn into_gates(self) -> Vec<GateInstruction> {
        Arc::try_unwrap(self.gates).unwrap_or_else(|shared| shared.as_ref().clone())
    }

    /// Size of the implicit classical register (see
    /// [`ParameterizedCircuit::num_clbits`]).
    pub fn num_clbits(&self) -> usize {
        num_clbits(self.num_qubits, &self.gates)
    }

    /// The width of the classical register the exports write and the counts
    /// are keyed at (see [`ParameterizedCircuit::clbits_width`]).
    pub fn clbits_width(&self) -> usize {
        clbits_width(self.declared_clbits, self.num_clbits())
    }

    /// The classical bits the source program declares, if any (see
    /// [`clbits_width`](Self::clbits_width)).
    #[doc(hidden)]
    pub fn declared_clbits(&self) -> Option<usize> {
        self.declared_clbits
    }

    /// The inverse circuit `U†`: the instructions in reverse order, each
    /// replaced by its inverse in the vocabulary, on the same qubits and with
    /// the same classical width. Exact, global phase included, so `c`
    /// followed by `c.inverse()` is the identity:
    ///
    /// - a gate that is its own inverse is kept, and so is a barrier;
    /// - `s`↔`sdg`, `t`↔`tdg`, `sx`↔`sxdg`;
    /// - every angle is negated: a rotation or phase by `−θ`, and
    ///   `u3(θ, φ, λ)† = u3(−θ, −λ, −φ)` under each spelling (`u`, `u3`, and the
    ///   controlled `cu3` and `cu`, whose phase `γ` is negated too);
    /// - `u2(φ, λ)` becomes `u3(−π/2, −λ, −φ)`, its inverse having no `u2`
    ///   spelling;
    /// - `csx`, `rc3x` and `c3sqrtx`, whose inverses are not instructions of the
    ///   vocabulary, become several: `h`, `cp(−π/2)`, `h` for `csx`, and the
    ///   inverse of the gate's [`lowering`](GateInstruction::lowering) for the
    ///   other two (see [`GateInstruction::push_inverse`], the table this
    ///   builds on).
    ///
    /// So `c.inverse()?.inverse()? == c` for a circuit without `u2`, `csx`,
    /// `rc3x` or `c3sqrtx`; for those it is the same operator, not the same
    /// instructions.
    ///
    /// ```
    /// use polypus_circuit::{GateInstruction, ParameterizedCircuit};
    ///
    /// let u = ParameterizedCircuit::new(2).h(0).s(0).rzz(0, 1, 0.5);
    /// let inverse = u.assign_parameters(&[]).unwrap().inverse().unwrap();
    /// assert_eq!(
    ///     inverse.gates()[0],
    ///     GateInstruction::Rzz { q0: 0, q1: 1, theta: (-0.5).into() }
    /// );
    /// assert_eq!(inverse.gates()[1], GateInstruction::Sdg(0));
    /// ```
    ///
    /// # Errors
    ///
    /// - [`CircuitError::DynamicCircuit`] for a dynamic circuit (a reset, an
    ///   `IfBit` or a gate after a measurement), which has no inverse;
    /// - [`CircuitError::NotInvertible`] for the first measurement (`measure`,
    ///   `measure_all`), which is not unitary, or call of a declared gate,
    ///   whose inverse is not an instruction of the vocabulary;
    /// - the errors of [`try_new`](Self::try_new) for a circuit built with
    ///   `new_unchecked` that it would reject (a free parameter, an
    ///   expression, an operand out of range).
    pub fn inverse(&self) -> Result<Self, CircuitError> {
        if self.is_dynamic() {
            return Err(CircuitError::DynamicCircuit {
                operation: "inverse",
            });
        }
        // Each instruction's inverse, in its own order of application, in
        // circuit order, so an error names the first instruction refused.
        let mut parts = Vec::with_capacity(self.gates.len());
        let mut starts = Vec::with_capacity(self.gates.len());
        for (position, gate) in self.gates.iter().enumerate() {
            starts.push(parts.len());
            gate.push_inverse(position, &mut parts)?;
        }
        // Then the inverses from the last instruction's to the first's, each
        // kept as it is: several instructions undo `csx`, `rc3x` or `c3sqrtx`.
        let mut gates = Vec::with_capacity(parts.len());
        let mut end = parts.len();
        for &start in starts.iter().rev() {
            gates.extend_from_slice(&parts[start..end]);
            end = start;
        }
        self.try_with_gates(gates)
    }

    /// Serialize to OpenQASM 2.0.
    ///
    /// # Panics
    ///
    /// Panics where [`try_to_qasm2`](Self::try_to_qasm2) returns an error:
    /// if the circuit calls a gate declared in OpenQASM 3 whose body OpenQASM
    /// 2.0 cannot express ([`CircuitError::GateNotExpressible`]), or two
    /// different gates declared in OpenQASM 2.0 under one name
    /// ([`CircuitError::ConflictingGateDefinitions`], only possible when calls
    /// from different imported programs are combined in one circuit), or if a
    /// gate parameter cannot be resolved: an unbound [`GateParam::Param`] or
    /// [`GateParam::Expr`], or a [`GateParam::Fixed`] holding a non-finite
    /// value (`NaN` or infinity). The last cannot happen for circuits produced
    /// by [`ParameterizedCircuit::assign_parameters`] (which rejects
    /// non-finite values at binding time) or by [`try_new`](Self::try_new); it
    /// is only possible for a circuit from the hidden `new_unchecked`.
    #[deprecated(
        since = "0.8.0",
        note = "panics on circuits it cannot export; use `try_to_qasm2`"
    )]
    pub fn to_qasm2(&self) -> String {
        self.try_to_qasm2().expect(
            "ConcreteCircuit contains an unbound Param or Expr, a non-finite fixed angle, two different declared gates under one name, or a declared gate OpenQASM 2.0 cannot express; use ParameterizedCircuit::assign_parameters and to_qasm2_with_params, or try_to_qasm2",
        )
    }

    /// Serialize to OpenQASM 2.0, or report why the circuit cannot be
    /// written in it.
    ///
    /// The output is canonical: `to_qasm2(from_qasm2(to_qasm2(c)))` is
    /// `to_qasm2(c)` byte for byte (contract C-2). A barrier that lists every
    /// qubit in order is written as `barrier q;`, and a run
    /// `measure q[k] -> c[k]` of every qubit in order as `measure q -> c;`
    /// (bit by bit when the classical register is wider than the qubits);
    /// [`ParameterizedCircuit::from_qasm2`] reads them back as the
    /// whole-register barrier and [`GateInstruction::MeasureAll`].
    ///
    /// # Errors
    ///
    /// [`CircuitError::GateNotExpressible`] for a declared gate imported
    /// from OpenQASM 3 whose body uses `arcsin`, `arccos` or `arctan`, which
    /// OpenQASM 2.0 lacks; [`CircuitError::ConflictingGateDefinitions`] if the
    /// circuit calls two different gates declared in OpenQASM 2.0 under one
    /// name; and, for a circuit from the hidden `new_unchecked` only, the
    /// errors of an unbound or non-finite angle.
    pub fn try_to_qasm2(&self) -> Result<String, CircuitError> {
        qasm::write_qasm2(
            self.num_qubits,
            self.clbits_width(),
            &self.gates,
            &[],
            &ExprArena::EMPTY,
        )
    }

    /// Serialize to a QIR Base Profile LLVM IR module.
    ///
    /// Most gates map to a standard QIS intrinsic; `rzz`/`rxx`/`u3` are
    /// decomposed to the standard set and `barrier` is dropped. The result is
    /// a complete, self-contained `.ll` module with a single `@main` entry
    /// point, suitable for any QIR Base Profile consumer.
    ///
    /// # Panics
    ///
    /// Panics if a gate parameter cannot be resolved (an unbound
    /// [`GateParam::Param`] or [`GateParam::Expr`], or a [`GateParam::Fixed`]
    /// holding a non-finite value), which is only possible for a circuit from
    /// the hidden `new_unchecked`, or if the circuit is dynamic (a reset, an
    /// `IfBit` or a gate after a measurement; ADR 0011), which the Base
    /// Profile cannot express. For a fallible export, use
    /// [`try_to_qir`](Self::try_to_qir).
    #[deprecated(
        since = "0.8.0",
        note = "panics on circuits it cannot export; use `try_to_qir`"
    )]
    pub fn to_qir(&self) -> String {
        self.try_to_qir().expect(
            "ConcreteCircuit cannot be exported to QIR (a dynamic circuit, which the Base Profile cannot express, or an unbound Param or Expr or a non-finite fixed angle); use try_to_qir",
        )
    }

    /// Serialize to a QIR Base Profile LLVM IR module, or report why the
    /// circuit cannot be written in it. The module is the one described
    /// under [`to_qir`](Self::to_qir).
    ///
    /// # Errors
    ///
    /// [`CircuitError::DynamicCircuit`] for a dynamic circuit (ADR 0011), and,
    /// for a circuit from the hidden `new_unchecked` only, the errors of an
    /// unbound or non-finite angle.
    pub fn try_to_qir(&self) -> Result<String, CircuitError> {
        qir::write_qir(
            self.num_qubits,
            self.clbits_width(),
            &self.gates,
            &[],
            &ExprArena::EMPTY,
        )
    }

    /// Serialize to QIR LLVM bitcode (`.bc`).
    ///
    /// Requires `llvm-as` on `PATH`.
    ///
    /// # Errors
    ///
    /// Returns an error when `llvm-as` is unavailable or fails to assemble the
    /// generated textual QIR module.
    pub fn to_qir_bitcode(&self) -> Result<Vec<u8>, CircuitError> {
        qir::write_qir_bitcode(
            self.num_qubits,
            self.clbits_width(),
            &self.gates,
            &[],
            &ExprArena::EMPTY,
        )
    }
}

/// The default name of parameter `index`: `theta_<index>`, or the first
/// `theta_<index>_<k>` (k = 1, 2, …) not in `taken`. Default names never
/// collide with each other: `<index>` has no underscore, so every candidate
/// names one index only.
fn default_param_name(index: usize, taken: &BTreeSet<&str>) -> String {
    let base = format!("theta_{index}");
    if !taken.contains(base.as_str()) {
        return base;
    }
    (1usize..)
        .map(|k| format!("{base}_{k}"))
        .find(|name| !taken.contains(name.as_str()))
        .unwrap_or(base)
}

/// The classical width of a program that declares `declared` bits and
/// measures into an implicit register of `implicit` bits.
fn clbits_width(declared: Option<usize>, implicit: usize) -> usize {
    declared.map_or(implicit, |declared| declared.max(implicit))
}

/// Shared classical-register sizing logic. Saturates rather than overflows on a
/// `cbit` of `usize::MAX`, which only an unchecked circuit can carry.
pub(crate) fn num_clbits(num_qubits: usize, gates: &[GateInstruction]) -> usize {
    let mut n = 0;
    for gate in gates {
        if matches!(gate, GateInstruction::MeasureAll) {
            n = n.max(num_qubits);
        } else if let Some(cbit) = gate.max_cbit() {
            n = n.max(cbit.saturating_add(1));
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn if_bit_block_is_atomic() {
        let mut qc = ParameterizedCircuit::new(2).h(0).measure(0, 0);
        let gates = qc.gates().to_vec();
        let dynamic = qc.is_dynamic();
        let err = qc
            .push_if_bit_block(0, [GateInstruction::X(1), GateInstruction::X(9)])
            .unwrap_err();
        assert!(matches!(
            err,
            CircuitError::QubitOutOfRange { qubit: 9, .. }
        ));
        assert_eq!(qc.gates(), gates);
        assert_eq!(qc.is_dynamic(), dynamic);
        assert!(!qc.is_dynamic());
        // The same block without the bad gate lands, and turns it dynamic.
        qc.push_if_bit_block(0, [GateInstruction::X(1)]).unwrap();
        assert!(qc.is_dynamic());
    }
    use crate::Param;

    fn named(names: &[&str]) -> ParameterizedCircuit {
        let mut qc = ParameterizedCircuit::new(1).rx(0, Param(names.len().saturating_sub(1)));
        qc.param_names = names.iter().map(|n| n.to_string()).collect();
        qc
    }

    #[test]
    fn given_names_are_kept_and_the_rest_default() {
        let mut qc = named(&["gamma", "beta"]);
        assert_eq!(qc.param_names(), ["gamma", "beta"]);
        qc = qc.rz(0, Param(3));
        assert_eq!(qc.param_names(), ["gamma", "beta", "theta_2", "theta_3"]);
        // Names beyond `num_params` are not reported.
        qc.num_params = 1;
        assert_eq!(qc.param_names(), ["gamma"]);
    }

    #[test]
    fn default_names_avoid_given_ones() {
        // Parameter 0 was named like parameter 1's default.
        let qc = named(&["theta_1"]).ry(0, Param(1));
        assert_eq!(qc.param_names(), ["theta_1", "theta_1_1"]);
        let qc = named(&["theta_1", "theta_1_1"]).ry(0, Param(2));
        assert_eq!(qc.param_names(), ["theta_1", "theta_1_1", "theta_2"]);
        let qc = named(&["theta_2", "theta_2_1"]).ry(0, Param(2));
        assert_eq!(qc.param_names(), ["theta_2", "theta_2_1", "theta_2_2"]);
    }

    #[test]
    fn names_are_part_of_the_circuit() {
        assert_eq!(named(&["a", "b"]), named(&["a", "b"]));
        assert_ne!(named(&["a", "b"]), named(&["a", "c"]));
        // A given name equal to the default is the same name.
        assert_eq!(
            named(&["theta_0"]),
            ParameterizedCircuit::new(1).rx(0, Param(0))
        );
        let qc = named(&["gamma"]);
        assert_eq!(qc.clone().param_names(), ["gamma"]);
    }

    fn bound_circuit() -> ConcreteCircuit {
        ParameterizedCircuit::new(2)
            .h(0)
            .cx(0, 1)
            .rx(1, Param(0))
            .measure_all()
            .assign_parameters(&[0.25])
            .unwrap()
    }

    /// A clone shares the original's instruction list instead of copying it:
    /// the planner clones every bound circuit for every wave (#430).
    #[test]
    fn a_clone_shares_the_gate_list() {
        let a = bound_circuit();
        let b = a.clone();
        assert!(std::ptr::eq(a.gates().as_ptr(), b.gates().as_ptr()));
        assert_eq!(a, b);
    }

    /// `into_gates` moves the list out of a circuit no clone shares, and
    /// copies it out of a shared one, leaving the other clone as it was.
    #[test]
    fn into_gates_copies_only_a_shared_list() {
        let a = bound_circuit();
        let before = a.gates().to_vec();
        let shared = a.clone();
        assert_eq!(shared.into_gates(), before);
        assert_eq!(a.gates(), before.as_slice());

        let alone = bound_circuit();
        let address = alone.gates().as_ptr();
        let gates = alone.into_gates();
        assert!(std::ptr::eq(gates.as_ptr(), address), "moved, not copied");
        assert_eq!(gates, before);
    }
}
