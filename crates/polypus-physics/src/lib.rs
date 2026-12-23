//! # polypus-physics
//!
//! Pure-Rust physics layer for Polypus: classical Monte Carlo particle
//! transport, and quantum Hamiltonians, including molecular ones (H₂, STO-3G).
//! No Python, no PyO3, no external physics framework.
//!
//! ## Layers
//!
//! | Layer | Responsibility |
//! |---|---|
//! | [`particle`] | Species definitions and kinematic state |
//! | [`medium`] | Material properties |
//! | [`interactions`] | Cross-sections and kinematic sampling |
//! | [`monte_carlo`] | Classical MC transport engine |
//! | [`hamiltonians`] | Quantum Hamiltonians as Pauli sums: fermionic operators, qubit mappings, Z-type `Z₂`-symmetry tapering, exact diagonalization (whole space, or one electron sector) |
//! | [`chemistry`] | Molecular integrals (STO-3G, or read from FCIDUMP files) and molecules (H₂) built on [`hamiltonians`] |
//!
//! ## ENDF-6 photon data
//!
//! [`medium::compound::CompoundMedium`] and
//! [`interactions::photon::mass_attenuation_coefficients`] read the EPDL2023
//! photon cross-sections (`ZA{Z:03}000.txt`, one file per element) at runtime
//! from a local directory. The data is not part of the crate and is never
//! downloaded. The directory is `POLYPUS_ENDF_DATA_DIR` if set, otherwise
//! `reference-data/endf-epdl-2023/` of the Polypus repository, which holds the
//! files and their provenance. Outside a checkout (e.g. a dependency from
//! crates.io), fetch that folder and point `POLYPUS_ENDF_DATA_DIR` at it:
//!
//! ```text
//! git clone --depth 1 --filter=blob:none --sparse \
//!     https://github.com/Bahia-Software/polypus.git polypus-data
//! git -C polypus-data sparse-checkout set reference-data/endf-epdl-2023
//! export POLYPUS_ENDF_DATA_DIR=$PWD/polypus-data/reference-data/endf-epdl-2023
//! ```
//!
//! The files are the unmodified IAEA evaluations, so saving
//! `https://www-nds.iaea.org/epics/ENDF2023/EPDL.ELEMENTS/ZA{Z:03}000` from a
//! browser as `ZA{Z:03}000.txt` for the elements you use works too (the site
//! may refuse non-browser clients). The example below needs the data.
//!
//! ## Classical Monte Carlo — 1.25 MeV photon in water
//!
//! ```
//! use polypus_physics::{
//!     particle::photon::Photon,
//!     medium::compound::CompoundMedium,
//!     interactions::photon::PhotonInteractionModel,
//!     monte_carlo::{MonteCarloEngine, RunConfig},
//! };
//! use rand::SeedableRng;
//! use rand::rngs::StdRng;
//!
//! let water = CompoundMedium::new("H2O", 1000.0, 5000).unwrap();
//! let engine = MonteCarloEngine::new(
//!     Photon,
//!     water,
//!     PhotonInteractionModel,
//!     RunConfig { n_histories: 1_000, seed: 42, ..Default::default() },
//! );
//! let mut rng = StdRng::seed_from_u64(42);
//! let result  = engine.run(Photon::state_along_z(1.25), &mut rng).unwrap();
//! println!("Mean deposit: {:.4} MeV", result.mean_deposit_mev);
//! ```
//!
//! ## Quantum Hamiltonians
//!
//! Every Hamiltonian is a [`hamiltonians::PauliSum`] with real coefficients
//! over multi-qubit Pauli strings, the input that VQE, QPE or Trotter
//! compilation will consume. A molecule goes from integrals to qubits in
//! [`chemistry`]; small sums can be diagonalized exactly as a reference.
//!
//! ```
//! use polypus_physics::chemistry::{H2Encoding, H2Molecule};
//! use polypus_physics::hamiltonians::PhysicsHamiltonian;
//!
//! // H₂ at its equilibrium bond length, reduced to 2 qubits.
//! let h = H2Molecule::new(0.7414, H2Encoding::ParityTapered)
//!     .unwrap()
//!     .to_pauli_sum();
//! println!("{h}"); // -0.3399… I, +0.1812… X0 X1, +0.3939… Z0, …
//! assert!((h.ground_energy().unwrap() + 1.137270).abs() < 1e-5);
//! ```
//!
//! Any small molecule of H and He atoms, with a charge and a spin
//! multiplicity, is a [`chemistry::Molecule`]; its energy is that of its
//! electron sector, not the lowest eigenvalue over every electron number.
//!
//! ```
//! use polypus_physics::chemistry::{Atom, Molecule};
//!
//! // HeH⁺ at 0.772 Å: a closed-shell singlet of two electrons.
//! let atoms = vec![Atom::new("He", [0.0, 0.0, 0.0]), Atom::new("H", [0.0, 0.0, 0.772])];
//! let heh = Molecule::new(atoms, 1, 1).unwrap();
//! assert_eq!(heh.sector(), (1, 1));
//! assert!((heh.ground_energy().unwrap() + 2.851024).abs() < 1e-6);
//! ```
//!
//! The single-photon polarization Hamiltonian `ω σ_z + Ω σ_x` is in
//! [`hamiltonians::photon_polarization`].

pub mod chemistry;
pub mod constants;
pub mod error;
pub mod hamiltonians;
pub mod interactions;
pub mod medium;
pub mod monte_carlo;
pub mod particle;

#[cfg(feature = "plotters")]
pub(crate) mod fonts;

/// Test support shared by this crate's modules.
#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};

    /// A scratch directory under the system temp dir, removed on drop (also on
    /// panic). Its name holds the process id and a tag unique to the test, so
    /// neither parallel tests nor concurrent runs on a shared machine write to
    /// the same path.
    pub(crate) struct ScratchDir(PathBuf);

    impl ScratchDir {
        pub(crate) fn new(tag: &str) -> ScratchDir {
            let dir =
                std::env::temp_dir().join(format!("polypus-physics-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("create the scratch directory");
            ScratchDir(dir)
        }

        pub(crate) fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            // Report, never panic: a panic while unwinding aborts the test run.
            if let Err(e) = std::fs::remove_dir_all(&self.0) {
                eprintln!("could not remove {}: {e}", self.0.display());
            }
        }
    }

    /// Deterministic pseudo-random numbers in `[0, 1)` for tests (a small
    /// LCG, no dependency).
    pub(crate) struct TestRng(u64);

    impl TestRng {
        pub(crate) fn new(seed: u64) -> Self {
            TestRng(seed)
        }

        pub(crate) fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Deterministic molecular integrals for `k` spatial orbitals with every
    /// real-orbital symmetry and magnitudes of order 1, as the raw
    /// `(nuclear_repulsion, one_body, two_body)` arrays that
    /// `FermionHamiltonian::new` takes.
    pub(crate) fn symmetric_integral_arrays(k: usize, seed: u64) -> (f64, Vec<f64>, Vec<f64>) {
        let mut rng = TestRng::new(seed);
        let mut next = move || rng.next_f64() - 0.5;
        let mut one = vec![0.0; k * k];
        for p in 0..k {
            for q in p..k {
                let v = next();
                one[p * k + q] = v;
                one[q * k + p] = v;
            }
        }
        let idx = |p: usize, q: usize, r: usize, s: usize| ((p * k + q) * k + r) * k + s;
        let mut two = vec![f64::NAN; k * k * k * k];
        for p in 0..k {
            for q in 0..k {
                for r in 0..k {
                    for s in 0..k {
                        if !two[idx(p, q, r, s)].is_nan() {
                            continue;
                        }
                        let v = next();
                        for (a, b, c, d) in
                            crate::hamiltonians::fermion::chemist_permutations(p, q, r, s)
                        {
                            two[idx(a, b, c, d)] = v;
                        }
                    }
                }
            }
        }
        (next(), one, two)
    }

    /// [`symmetric_integral_arrays`] as a `FermionHamiltonian`.
    pub(crate) fn symmetric_integrals(
        k: usize,
        seed: u64,
    ) -> crate::hamiltonians::FermionHamiltonian {
        let (nuclear_repulsion, one, two) = symmetric_integral_arrays(k, seed);
        crate::hamiltonians::FermionHamiltonian::new(k, nuclear_repulsion, one, two)
            .expect("generated integrals are symmetric and finite")
    }

    /// Asserts two equally long slices agree element-wise within `tol`.
    pub(crate) fn assert_close(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol, "{a:?} vs {b:?}");
        }
    }
}
