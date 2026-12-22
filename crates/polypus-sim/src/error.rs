//! Error type for the statevector simulator.

use std::fmt;

/// Errors that can occur while preparing or running a simulation.
/// `#[non_exhaustive]`: new failure modes are added as variants.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SimError {
    /// The circuit needs more qubits than the backend will allocate
    /// (see [`MAX_QUBITS`](crate::MAX_QUBITS)). A statevector requires `2^n`
    /// complex amplitudes, so this guards against doomed allocations and
    /// `1 << n` overflow.
    TooManyQubits {
        /// Qubits requested by the circuit.
        requested: usize,
        /// Largest supported qubit count.
        max: usize,
    },
    /// The `2^n`-amplitude statevector could not be allocated: the system
    /// refused the memory. Raised by [`Statevector::new`](crate::Statevector::new)
    /// (and the adjoint gradient's second statevector) instead of aborting the
    /// process. On Linux with memory overcommit the system may grant the
    /// memory and the process be killed later when it is written, so this is a
    /// last line of defence: a memory budget checked before the run is the
    /// first.
    AllocationFailed {
        /// Qubits of the statevector that could not be allocated.
        num_qubits: usize,
        /// Bytes it needed (`16 · 2^num_qubits`).
        bytes: u64,
    },
    /// A gate still references a free parameter `Param(index)`. A
    /// [`ConcreteCircuit`](polypus_circuit::ConcreteCircuit) produced by
    /// `assign_parameters` is always fully bound; this can only happen for a
    /// manually assembled circuit. Bind all parameters before simulating.
    UnboundParameter {
        /// The offending parameter index.
        index: usize,
    },
    /// A gate angle is still an expression of free parameters
    /// ([`GateParam::Expr`](polypus_circuit::GateParam::Expr)). Only the
    /// circuit that holds the expression can evaluate it, and `assign_parameters`
    /// always does; like an unbound parameter, this can only happen for a
    /// manually assembled circuit.
    UnboundExpression,
    /// A gate angle resolved to a non-finite value (`NaN` or infinity), which
    /// would corrupt the statevector.
    NonFiniteAmplitude,
    /// The circuit is dynamic (a reset, an `IfBit`, or a gate after a
    /// measurement of one of its qubits; see
    /// [`polypus_circuit::is_dynamic`] and `docs/adr/0011-dynamic-circuits.md`),
    /// and the operation needs one final state. Rejected before any
    /// allocation.
    DynamicCircuit {
        /// The operation that refused the circuit.
        operation: &'static str,
    },
    /// A gate references a qubit index outside the circuit's register
    /// (`qubit >= num_qubits`). The fluent builder rejects this at construction,
    /// as does [`ConcreteCircuit::try_new`](polypus_circuit::ConcreteCircuit::try_new),
    /// but a gate passed to [`Statevector::apply`](crate::Statevector::apply) can
    /// carry one. The
    /// simulator rejects it *before any kernel runs*: an out-of-range qubit index
    /// yields an out-of-bounds amplitude index (`1 << qubit`), which the kernels
    /// would otherwise only catch with a panic.
    QubitIndexOutOfRange {
        /// The offending qubit index.
        qubit: usize,
        /// The circuit's qubit count; valid indices are `0..num_qubits`.
        num_qubits: usize,
    },
    /// A measurement targets a classical bit index `>= max`
    /// ([`MAX_CLBITS`](crate::MAX_CLBITS)), which a sampled outcome's `usize`
    /// key cannot represent. Rejected before sampling: shifting the bit in would
    /// overflow (a panic with overflow checks, a silently wrong key without).
    ClbitOutOfRange {
        /// The offending classical bit index.
        cbit: usize,
        /// Valid indices are `0..max`.
        max: usize,
    },
    /// A unitary names the same qubit more than once (e.g. `Cx(0, 0)`). The
    /// fluent builder rejects this at construction, but a hand-assembled
    /// [`ConcreteCircuit`](polypus_circuit::ConcreteCircuit) can carry one. The
    /// multi-qubit kernels assume distinct operands, so it is rejected before
    /// any kernel runs.
    RepeatedQubit {
        /// The qubit named more than once.
        qubit: usize,
    },
    /// The instruction is newer than this simulator: [`GateInstruction`] is
    /// `#[non_exhaustive]`, so a gate added to `polypus-circuit` reaches here
    /// until the simulator implements it.
    ///
    /// [`GateInstruction`]: polypus_circuit::GateInstruction
    UnsupportedInstruction {
        /// The instruction's `Debug` rendering.
        instruction: String,
    },
    /// The caller asked for the simulation to stop before it finished, through
    /// the cancellation hook passed to
    /// [`Simulator::run_cancellable`](crate::Simulator::run_cancellable) (or to
    /// [`StatevectorSimulator::adjoint_gradient`](crate::StatevectorSimulator::adjoint_gradient)).
    /// The partially evolved statevector is discarded: a run that stopped
    /// part-way through the gate sequence is not a state any circuit describes.
    Cancelled,
    /// A gate to differentiate is named by a position past the end of the
    /// circuit's instruction list
    /// ([`StatevectorSimulator::adjoint_gradient`](crate::StatevectorSimulator::adjoint_gradient)).
    GateIndexOutOfRange {
        /// The offending position.
        index: usize,
        /// The circuit's instruction count; valid positions are `0..num_gates`.
        num_gates: usize,
    },
    /// A gate to differentiate has no angle
    /// [`StatevectorSimulator::adjoint_gradient`](crate::StatevectorSimulator::adjoint_gradient)
    /// takes the derivative with respect to: a gate without angles, or the
    /// call of a declared gate (whose body may use its angles in any way).
    NotDifferentiable {
        /// The gate's position in the circuit.
        index: usize,
        /// The gate's `Debug` rendering.
        instruction: String,
    },
    /// An [`AngleRef`](crate::AngleRef) names an angle the gate at its
    /// position does not have
    /// ([`StatevectorSimulator::adjoint_gradient`](crate::StatevectorSimulator::adjoint_gradient)).
    AngleIndexOutOfRange {
        /// The gate's position in the circuit.
        index: usize,
        /// The angle named.
        angle: usize,
        /// The gate's angle count; valid angles are `0..num_angles`.
        num_angles: usize,
        /// The gate's `Debug` rendering.
        instruction: String,
    },
    /// A circuit given to
    /// [`StatevectorSimulator::adjoint_gradient`](crate::StatevectorSimulator::adjoint_gradient)
    /// measures an individual qubit. The expectation is read on the full
    /// register (a terminal `MeasureAll`, or no measurement), as the exact
    /// probabilities are.
    PartialMeasurement {
        /// The measured qubit.
        qubit: usize,
    },
    /// The observable's weight of some basis state is `NaN` or infinite
    /// ([`StatevectorSimulator::adjoint_gradient`](crate::StatevectorSimulator::adjoint_gradient)),
    /// which would make the expectation and every derivative non-finite.
    NonFiniteWeight,
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::TooManyQubits { requested, max } => write!(
                f,
                "circuit requests {requested} qubits but the statevector backend supports at most {max} (a statevector needs 2^n complex amplitudes)"
            ),
            SimError::AllocationFailed { num_qubits, bytes } => write!(
                f,
                "could not allocate the statevector of {num_qubits} qubits ({bytes} bytes, {gib:.1} GiB): the system refused the memory",
                gib = *bytes as f64 / (1u64 << 30) as f64
            ),
            SimError::UnboundParameter { index } => write!(
                f,
                "circuit contains an unbound free parameter (index {index}); bind all parameters before simulating"
            ),
            SimError::UnboundExpression => write!(
                f,
                "circuit contains an unbound parameter expression; bind all parameters before simulating"
            ),
            SimError::NonFiniteAmplitude => {
                write!(f, "a gate angle resolved to a non-finite value (NaN or infinity)")
            }
            SimError::DynamicCircuit { operation } => write!(
                f,
                "{operation} does not support dynamic circuits (a mid-circuit measurement, reset or IfBit); see docs/adr/0011-dynamic-circuits.md"
            ),
            SimError::QubitIndexOutOfRange { qubit, num_qubits } => write!(
                f,
                "gate references qubit {qubit} but the circuit has only {num_qubits} qubit(s) (valid indices are 0..{num_qubits})"
            ),
            SimError::ClbitOutOfRange { cbit, max } => write!(
                f,
                "measurement targets classical bit {cbit} but the statevector backend keys counts on at most {max} classical bits (valid indices are 0..{max})"
            ),
            SimError::RepeatedQubit { qubit } => write!(
                f,
                "gate names qubit {qubit} more than once; a gate's qubit operands must be distinct"
            ),
            SimError::UnsupportedInstruction { instruction } => write!(
                f,
                "the statevector simulator does not support the instruction {instruction}"
            ),
            SimError::Cancelled => {
                write!(f, "the simulation was cancelled before it completed")
            }
            SimError::GateIndexOutOfRange { index, num_gates } => write!(
                f,
                "gate position {index} is out of range for a circuit of {num_gates} instruction(s) (valid positions are 0..{num_gates})"
            ),
            SimError::NotDifferentiable { index, instruction } => write!(
                f,
                "the gate at position {index} ({instruction}) has no angle the adjoint gradient differentiates (it takes none, or it is the call of a declared gate)"
            ),
            SimError::AngleIndexOutOfRange {
                index,
                angle,
                num_angles,
                instruction,
            } => write!(
                f,
                "the gate at position {index} ({instruction}) has {num_angles} angle(s); angle {angle} is out of range (valid angles are 0..{num_angles})"
            ),
            SimError::PartialMeasurement { qubit } => write!(
                f,
                "the circuit measures qubit {qubit} on its own; the adjoint gradient reads the full register (measure_all, or no measurement)"
            ),
            SimError::NonFiniteWeight => write!(
                f,
                "the observable's weight of a basis state is not finite (NaN or infinity)"
            ),
        }
    }
}

impl std::error::Error for SimError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_failed_names_the_qubits_and_the_size() {
        let s = SimError::AllocationFailed {
            num_qubits: 34,
            bytes: 16 << 34,
        }
        .to_string();
        assert!(s.contains("34 qubits"), "{s}");
        assert!(s.contains("256.0 GiB"), "{s}");
        assert!(s.contains("refused the memory"), "{s}");
    }

    /// The adjoint gradient's argument errors name the position, the gate and
    /// what is wrong with it.
    #[test]
    fn adjoint_argument_errors_say_which_gate_and_why() {
        let s = SimError::NotDifferentiable {
            index: 4,
            instruction: "H(0)".to_string(),
        }
        .to_string();
        assert!(s.contains("position 4") && s.contains("H(0)"), "{s}");
        assert!(s.contains("no angle"), "{s}");
        let s = SimError::AngleIndexOutOfRange {
            index: 2,
            angle: 3,
            num_angles: 2,
            instruction: "U2 { .. }".to_string(),
        }
        .to_string();
        assert!(s.contains("position 2") && s.contains("U2 { .. }"), "{s}");
        assert!(s.contains("angle 3") && s.contains("0..2"), "{s}");
    }
}
