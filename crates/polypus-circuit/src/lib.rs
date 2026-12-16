//! # polypus-circuit
//!
//! Pure-Rust quantum circuit representation with OpenQASM 2.0 and QIR Base
//! Profile export.
//!
//! This crate is the GIL-free circuit layer of Polypus: circuits can be
//! defined, parameterized and serialized entirely in Rust, with no PyO3 or
//! Qiskit dependency. The resulting OpenQASM 2.0 can be sent to any simulator
//! or backend that accepts it (e.g. Qiskit Aer, CUNQA), and the QIR Base
//! Profile output (LLVM IR) targets QIR-consuming providers (Azure Quantum,
//! Quantinuum, and other QIR Alliance adopters).
//!
//! ## Example: QAOA MaxCut ansatz
//!
//! ```
//! use polypus_circuit::{ParameterizedCircuit, Param};
//!
//! let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
//!
//! // One QAOA layer: mixer parameter Param(0), cost parameter Param(1).
//! let mut qc = ParameterizedCircuit::new(4);
//! for q in 0..4 {
//!     qc = qc.h(q);
//! }
//! for &(a, b) in &edges {
//!     qc = qc.rzz(a, b, Param(1));
//! }
//! for q in 0..4 {
//!     qc = qc.rx(q, Param(0));
//! }
//! let qc = qc.measure_all();
//!
//! // Bind (beta, gamma) and export.
//! let qasm = qc.to_qasm2_with_params(&[0.8, 0.4]).unwrap();
//! assert!(qasm.contains("rzz(0.4) q[0],q[1];"));
//! assert!(qasm.ends_with("measure q -> c;\n"));
//! ```

mod circuit;
mod custom_gate;
pub mod draw;
mod error;
pub mod expr;
mod gate;
mod limits;
mod naming;
mod qasm;
mod qasm3;
mod qasm3_import;
mod qasm_import;
mod qir;
pub mod rng;
mod single_frequency;
pub mod templates;

pub use circuit::{ConcreteCircuit, ParameterizedCircuit};
pub use custom_gate::{CustomGate, GateDefinition};
pub use error::CircuitError;
pub use expr::{ExprId, ParamExpr};
pub use gate::{
    is_dynamic, measures_anything, qubit_index_violation, repeated_qubit_violation, AngleRef,
    GateInstruction, GateParam,
};
pub use qasm_import::qasm2_has_dynamic_statement;
// Variant re-exports so call sites can write `Param(0)` / `Fixed(0.5)` directly.
pub use gate::GateParam::{Fixed, Param};
pub use single_frequency::{AngleForm, SingleFrequencyError};
