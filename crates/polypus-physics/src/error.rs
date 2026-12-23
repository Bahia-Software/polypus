//! Error types for the physics layer.

use std::fmt;

/// Errors raised by physics calculations, validation, and Monte Carlo
/// transport.
///
/// This crate has no dependency on `polypus-circuit`, so there is
/// deliberately **no** `From<CircuitError>` conversion here.
///
/// `#[non_exhaustive]`: new variants are not breaking changes, so a `match`
/// on it outside this crate needs a wildcard arm.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PhysicsError {
    /// Energy is zero or negative where a positive value is required.
    NonPositiveEnergy {
        /// The offending energy value (MeV).
        energy_mev: f64,
    },
    /// A cross-section is undefined at this energy / medium combination.
    CrossSectionUndefined {
        /// Human-readable description of the problem.
        message: String,
    },
    /// The medium has unphysical parameters (e.g. negative density).
    InvalidMedium {
        /// Human-readable description of the problem.
        message: String,
    },
    /// A Monte Carlo run was aborted (e.g. `max_steps` exceeded with no
    /// absorption, or a state failed validation mid-transport).
    SimulationError {
        /// Human-readable description of the problem.
        message: String,
    },
    /// A particle energy spectrum was configured with invalid parameters
    /// (e.g. non-positive energies, `min ≥ max`, or empty / all-zero bins).
    InvalidSpectrum {
        /// Human-readable description of the problem.
        message: String,
    },
    /// The symbol is not a chemical element with Z between 1 and 100.
    UnknownElement {
        symbol: String,
    },
    /// The ENDF-6 file does not have the expected format.
    MalformedEndfData {
        message: String,
    },
    /// A CSV export (or other file I/O) operation failed.
    IoError {
        message: String,
    },
    /// A chemical formula string is not well-formed (e.g. does not start
    /// with an uppercase letter, or has an invalid atom count).
    InvalidChemicalFormula {
        message: String,
    },
    /// The constituent elements of a compound/mixture have no overlapping
    /// energy range in their ENDF-6 evaluations, so no common energy grid
    /// can be built.
    NoEnergyOverlap,
    UntabulatedMedium {
        message: String,
    },
    /// Could not read an ENDF-6 evaluation from the data directory. This crate
    /// never downloads data over the network — see the error message for how
    /// to make it available.
    EndfDataNotFound {
        /// Atomic number that could not be found.
        z: u32,
        message: String,
    },
    /// A Pauli string or Pauli sum is malformed (repeated qubit, qubit out of
    /// range, non-finite coefficient, or unparsable text).
    InvalidPauliSum {
        /// Human-readable description of the problem.
        message: String,
    },
    /// A valid input is outside what an operation supports (e.g. a dense
    /// matrix beyond the qubit limit, or a complex matrix where only real
    /// ones are built).
    UnsupportedOperation {
        /// Human-readable description of the problem.
        message: String,
    },
    /// A fermionic operator is malformed (mode out of range or non-finite
    /// coefficient).
    InvalidFermionOperator {
        /// Human-readable description of the problem.
        message: String,
    },
    /// Molecular integrals are malformed (wrong size, non-finite values, or
    /// symmetries broken beyond the tolerance).
    InvalidIntegrals {
        /// Human-readable description of the problem.
        message: String,
    },
    /// An FCIDUMP file cannot be read: malformed header or integral line,
    /// an index out of range, an unsupported variant (unrestricted or
    /// complex integrals), or an impossible electron count.
    InvalidFcidump {
        /// The 1-based line the problem is on, when it is on one line.
        line: Option<usize>,
        /// Human-readable description of the problem.
        message: String,
    },
    /// An electron sector `(N↑, N↓)` does not exist for the system: more
    /// electrons of one spin than spatial orbitals, or a charge and
    /// multiplicity that give no sector (a negative electron count, a
    /// multiplicity of zero, of the wrong parity, or above `N + 1`).
    InvalidSector {
        /// Human-readable description of the problem.
        message: String,
    },
    /// A molecule's geometry is unusable: no atoms, a coordinate that is not
    /// finite, two nuclei at the same position, or two so close that their
    /// repulsion is not finite.
    InvalidMolecule {
        /// Human-readable description of the problem.
        message: String,
    },
}

impl fmt::Display for PhysicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PhysicsError::NonPositiveEnergy { energy_mev } => {
                write!(f, "non-positive energy: {energy_mev} MeV")
            }
            PhysicsError::CrossSectionUndefined { message } => {
                write!(f, "cross-section undefined: {message}")
            }
            PhysicsError::InvalidMedium { message } => {
                write!(f, "invalid medium: {message}")
            }
            PhysicsError::SimulationError { message } => {
                write!(f, "simulation error: {message}")
            }
            PhysicsError::InvalidSpectrum { message } => {
                write!(f, "invalid spectrum: {message}")
            }
            PhysicsError::UnknownElement { symbol } => {
                write!(f, "unknown element symbol: {symbol}")
            }
            PhysicsError::MalformedEndfData { message } => {
                write!(f, "malformed ENDF-6 data: {message}")
            }
            PhysicsError::IoError { message } => {
                write!(f, "I/O error: {message}")
            }
            PhysicsError::InvalidChemicalFormula { message } => {
                write!(f, "invalid chemical formula: {message}")
            }
            PhysicsError::NoEnergyOverlap => {
                write!(f, "constituent elements have no overlapping energy range")
            }
            PhysicsError::UntabulatedMedium { message } => {
                write!(f, "untabulated medium: {message}")
            }
            PhysicsError::EndfDataNotFound { z, message } => {
                write!(f, "ENDF-6 data not found for Z={z}: {message}")
            }
            PhysicsError::InvalidPauliSum { message } => {
                write!(f, "invalid Pauli sum: {message}")
            }
            PhysicsError::UnsupportedOperation { message } => {
                write!(f, "unsupported operation: {message}")
            }
            PhysicsError::InvalidFermionOperator { message } => {
                write!(f, "invalid fermion operator: {message}")
            }
            PhysicsError::InvalidIntegrals { message } => {
                write!(f, "invalid molecular integrals: {message}")
            }
            PhysicsError::InvalidFcidump {
                line: Some(line),
                message,
            } => write!(f, "invalid FCIDUMP, line {line}: {message}"),
            PhysicsError::InvalidFcidump {
                line: None,
                message,
            } => write!(f, "invalid FCIDUMP: {message}"),
            PhysicsError::InvalidSector { message } => {
                write!(f, "invalid electron sector: {message}")
            }
            PhysicsError::InvalidMolecule { message } => {
                write!(f, "invalid molecule: {message}")
            }
        }
    }
}

impl std::error::Error for PhysicsError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_includes_energy_value() {
        let err = PhysicsError::NonPositiveEnergy { energy_mev: -1.0 };
        assert!(err.to_string().contains("-1"));
    }

    #[test]
    fn error_trait_is_implemented() {
        fn assert_error<E: std::error::Error>(_: &E) {}
        assert_error(&PhysicsError::SimulationError {
            message: "x".into(),
        });
    }
}
