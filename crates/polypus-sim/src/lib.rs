//! # polypus-sim
//!
//! A pure-Rust statevector simulator for [`polypus_circuit`] circuits.
//!
//! Unlike the Qiskit path, this backend consumes a
//! [`ConcreteCircuit`](polypus_circuit::ConcreteCircuit) **directly** — there
//! is no OpenQASM round-trip and no Python interpreter, so simulation runs
//! entirely in Rust and free of the GIL. With the `parallel` feature it spreads
//! each gate across a rayon thread pool.
//!
//! ## Example: a Bell state
//!
//! ```
//! use polypus_circuit::ParameterizedCircuit;
//! use polypus_sim::{Simulator, StatevectorSimulator};
//!
//! let circuit = ParameterizedCircuit::new(2)
//!     .h(0)
//!     .cx(0, 1)
//!     .assign_parameters(&[])
//!     .unwrap();
//!
//! let sv = StatevectorSimulator::new().run(&circuit).unwrap();
//! let amps = sv.amplitudes();
//!
//! // (|00> + |11>) / sqrt(2)
//! assert!((amps[0].norm_sqr() - 0.5).abs() < 1e-12);
//! assert!((amps[3].norm_sqr() - 0.5).abs() < 1e-12);
//! assert!(amps[1].norm_sqr() < 1e-12);
//! assert!(amps[2].norm_sqr() < 1e-12);
//! ```
//!
//! ## Scalability
//!
//! A statevector stores `2^n` complex amplitudes (`16 · 2^n` bytes), so memory
//! — not Rust — is the ceiling: ~16 MiB at 20 qubits, ~16 GiB at 30, ~16 TiB
//! at 40. Requests above [`MAX_QUBITS`] return [`SimError::TooManyQubits`]
//! instead of attempting a doomed allocation; below it, an allocation the
//! system refuses is [`SimError::AllocationFailed`], not an abort. Deciding
//! whether a statevector fits the host is the caller's memory budget (the
//! `polypus-backend` crate's, which also keeps 30 qubits as the ceiling when it
//! cannot detect any memory limit). Gate kernels are applied in place (no
//! per-gate allocation), with a diagonal fast path and optional parallelism.
//!
//! ## Cancellation
//!
//! That ceiling bounds *memory*, not time: a run costs gates × `2^n` and
//! nothing bounds the gate count, so a circuit far below the ceiling can still
//! run for minutes. [`Simulator::run_cancellable`] therefore takes an optional
//! `FnMut() -> bool` that the gate loop polls periodically; returning `true`
//! abandons the run with [`SimError::Cancelled`]. The hook is deliberately
//! opaque — this crate never learns *why* the caller wants to stop, which is
//! what lets a signal-driven caller (`polypus`'s `statevector` checks for a
//! pending Ctrl+C in it) stay on the far side of the Python boundary. Calls are
//! throttled on a wall-clock cadence — never per gate, so the frequency does not
//! depend on how expensive a single gate is, and a fast circuit pays nothing —
//! and the cadence adapts to the hook's own measured cost, so even a hook that
//! turns out to take milliseconds cannot eat the run.
//!
//! ## Exact gradients
//!
//! [`StatevectorSimulator::adjoint_gradient`] differentiates the expectation of
//! a diagonal observable with respect to gate angles ([`AngleRef`]) by adjoint
//! differentiation: one sweep forward and one back, holding
//! [`ADJOINT_STATEVECTORS`] statevectors, where the parameter-shift rule runs
//! two circuits per gate. It takes the Pauli rotations (`Rx`, `Ry`, `Rz`,
//! `Rxx`, `Rzz`) and, through each angle's generator, the controlled
//! rotations, the phase gates and the `u` family, which the two-term shift
//! rule does not.

#![warn(missing_docs)]

/// 64-bit complex amplitude type used throughout the simulator.
pub type C64 = num_complex::Complex<f64>;

mod adjoint;
// Machine-aware calibration of the gate-parallel threshold. Only meaningful —
// and only compiled — when the `parallel` feature provides a path to calibrate.
#[cfg(feature = "parallel")]
mod calibration;
mod dynamic;
mod error;
mod gates;
mod kernels;
mod measure;
mod simulator;
mod statevector;

pub use adjoint::AdjointGradient;
#[cfg(feature = "parallel")]
pub use calibration::{
    calibrate_and_cache, calibrate_parallel_threshold, resolved_fallback_reason,
    CalibrationOutcome, CalibrationResult, FallbackReason,
};
pub use dynamic::engine::{live_statevectors, statevectors_per_circuit};
pub use error::SimError;
/// Re-exported from `polypus-circuit`, where the workspace's generator is
/// defined: the shot sampler's stream ([`Statevector::sample`]).
pub use polypus_circuit::rng::SplitMix64;
/// Re-exported from `polypus-circuit`, where gates and their angles are
/// defined: the argument of [`StatevectorSimulator::adjoint_gradient`].
pub use polypus_circuit::AngleRef;
pub use simulator::{
    reject_dynamic, sample_projected, sample_projected_runs, Simulator, StatevectorSimulator,
};
pub use statevector::Statevector;

/// Maximum number of qubits the statevector backend will allocate: its
/// technical ceiling.
///
/// A statevector needs `2^n` complex amplitudes (`16 · 2^n` bytes): 30 qubits
/// take 16 GiB, 34 take 256 GiB and 40 take 16 TiB. Requests above this return
/// [`SimError::TooManyQubits`] rather than attempting the allocation. Below it,
/// whether a statevector fits is the caller's memory budget's decision (the
/// `polypus-backend` budget, issue #428); a direct caller of this crate gets
/// [`SimError::AllocationFailed`] when the system refuses the memory, instead
/// of an abort. The value keeps `16 · 2^n` (the statevector's bytes) within
/// `usize`, so neither `1 << n` nor the byte count can overflow.
pub const MAX_QUBITS: usize = 40;

// `16 · 2^MAX_QUBITS` bytes must fit in a `usize` (64-bit targets; a 32-bit one
// would need a lower ceiling and fails to build here instead of overflowing).
const _: () = assert!(MAX_QUBITS + 4 < usize::BITS as usize);

/// Statevectors [`StatevectorSimulator::adjoint_gradient`] holds at once: the
/// state `ψ` and the pulled-back observable `λ`. A caller that budgets memory
/// per statevector (`16 · 2^n` bytes each) reserves this many per gradient in
/// flight.
pub const ADJOINT_STATEVECTORS: usize = 2;

/// Maximum classical register width a counts key can hold. Sampled outcomes are
/// keyed by a `usize` whose bit `i` is classical bit `i`, so a measurement into
/// a classical bit at or above this index returns
/// [`SimError::ClbitOutOfRange`] instead of shifting out of the key.
pub const MAX_CLBITS: usize = usize::BITS as usize;

/// Static fallback for the qubit count at which circuits switch to the parallel
/// kernels (only when the `parallel` feature is enabled). Smaller circuits run
/// sequentially to avoid thread-pool overhead that would dwarf the tiny
/// workload.
///
/// This constant is hardware-oblivious, so it is only the *fallback*: with the
/// `parallel` feature a per-machine value measured by the `calibration` module
/// and cached on disk supersedes it (see [`StatevectorSimulator::new`]). It is
/// still what a process uses when no calibration has been run or the cached one
/// was made for different hardware.
pub(crate) const DEFAULT_PARALLEL_THRESHOLD: usize = 12;
