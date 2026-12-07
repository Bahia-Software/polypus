//! Quantum chemistry: molecular integrals for electronic Hamiltonians.
//!
//! This layer is chemistry-specific; it produces integrals that the generic
//! [`crate::hamiltonians`] layer turns into fermionic and qubit operators.
//! Units are atomic: lengths in bohr, energies in hartree; [`Molecule`] takes
//! its positions in ångström and converts them.
//!
//! | Module | Content |
//! |---|---|
//! | [`sto3g`] | Integrals over contracted s-type Gaussians; STO-3G 1s orbitals of H and He |
//! | [`molecule`] | [`Molecule`]: H and He atoms, any geometry, charge and multiplicity; Löwdin orbitals and the energy of its electron sector |
//! | [`h2`] | [`H2Molecule`]: H₂ over `σ`/`σ*`, in Jordan–Wigner or tapered parity |
//! | [`fcidump`] | [`Fcidump`]: integrals of any molecule from an FCIDUMP file |
//!
//! ```
//! use polypus_physics::chemistry::{overlap, ContractedGaussian};
//!
//! // H₂ at 1.4 bohr: overlap of the two STO-3G 1s orbitals (Szabo & Ostlund).
//! let a = ContractedGaussian::sto3g_hydrogen_1s([0.0, 0.0, 0.0]).unwrap();
//! let b = ContractedGaussian::sto3g_hydrogen_1s([0.0, 0.0, 1.4]).unwrap();
//! assert!((overlap(&a, &b) - 0.6593).abs() < 5e-5);
//! ```

pub mod fcidump;
pub mod h2;
pub mod molecule;
pub mod sto3g;

pub use fcidump::{Fcidump, MAX_FCIDUMP_ORBITALS};
pub use h2::{H2Encoding, H2Molecule, H2_ROUNDING_TOLERANCE};
pub use molecule::{Atom, Molecule, MAX_MOLECULE_ATOMS};
pub use sto3g::{
    electron_repulsion, kinetic, nuclear_attraction, overlap, ContractedGaussian, Nucleus,
};
