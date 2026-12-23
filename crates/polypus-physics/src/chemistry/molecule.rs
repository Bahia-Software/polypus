//! Molecules of hydrogen and helium atoms in the STO-3G basis, with any
//! geometry, charge and spin multiplicity (issue #640).
//!
//! [`Molecule::new`] runs the whole chain:
//!
//! 1. the electron count `N = ΣZ − charge` and the sector
//!    `(N↑, N↓) = ((N + M − 1)/2, (N − M + 1)/2)` of multiplicity `M = 2S + 1`
//!    (the component `M_S = S`, as [`super::Fcidump::sector`] reads `MS2`);
//! 2. one STO-3G 1s orbital per atom ([`super::sto3g`]; data for H and He) and
//!    the atomic-orbital integrals;
//! 3. orthonormal orbitals by Löwdin symmetric orthogonalization,
//!    `C = S^{-1/2}` of the overlap matrix `S`;
//! 4. the one- and two-electron integrals over them and the
//!    [`FermionHamiltonian`] (spin-orbitals in block order).
//!
//! There is no SCF: the FCI energy of a sector does not depend on which
//! orthonormal basis spans the atomic orbitals. [`Molecule::ground_energy`]
//! is the lowest eigenvalue of the molecule's sector
//! ([`FermionHamiltonian::sector_ground_energy`]), a state of total spin
//! `S' ≥ S` (see [`crate::hamiltonians::sector`]). The lowest eigenvalue of the
//! whole qubit Hamiltonian is not: it may have another number of electrons
//! (for H₂⁺, that of neutral H₂).
//!
//! # Orbitals
//!
//! The Löwdin orbitals are, as a set, the orthonormal orbitals closest in the
//! least-squares sense to the atomic 1s orbitals; orbital `p` belongs to atom
//! `p`, in the order given. They are not symmetry adapted: a point-group
//! operation permutes them instead of giving each a sign, and is not a Pauli
//! string of `Z`. [`Molecule::tapered`] therefore removes the two spin
//! parities only, 2 qubits (H₂ keeps 2 of its 4, where `σ`/`σ*` orbitals
//! would leave 1). Energies are unaffected. [`super::H2Molecule`] builds H₂
//! over `σ, σ*` instead.

use super::sto3g::{
    electron_repulsion, kinetic, nuclear_attraction, overlap, ContractedGaussian, Nucleus,
};
use crate::constants::BOHR_RADIUS_ANGSTROM;
use crate::error::PhysicsError;
use crate::hamiltonians::{
    FermionHamiltonian, PauliAxis, PauliString, PauliSum, QubitMapping, Tapering,
};
use crate::interactions::photon::mass_attenuation_coefficients::z_for_symbol;

/// The most atoms [`Molecule::new`] accepts: one orbital each, so the `2K`
/// spin-orbitals of a determinant fit in a 64-bit mask, as for
/// [`super::MAX_FCIDUMP_ORBITALS`]. At the limit, the `K⁴` two-electron
/// integrals take a few seconds in an optimized build.
pub const MAX_MOLECULE_ATOMS: usize = 32;

/// Below this smallest eigenvalue of the overlap matrix the atomic orbitals
/// are too close to linearly dependent for `S^{-1/2}`. For H₂ it is `1 − S`,
/// which crosses `1e-5` near `R = 3e-3` Å; at `1e-3` Å (`1 − S ≈ 1e-6`)
/// rounding in the transformed integrals already breaks their permutation
/// symmetry.
const MIN_OVERLAP_EIGENVALUE: f64 = 1e-5;

/// Sweeps of the Jacobi eigenvalue method before giving up; it converges
/// quadratically, in well under 20 sweeps for the matrices here.
const MAX_JACOBI_SWEEPS: usize = 64;

/// An atom: a chemical symbol and a position in ångström.
#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    /// The chemical symbol, as in the periodic table (`"H"`, `"He"`).
    pub element: String,
    /// Position (Å).
    pub position: [f64; 3],
}

impl Atom {
    /// An atom of `element` at `position` (Å). Nothing is checked until
    /// [`Molecule::new`].
    pub fn new(element: &str, position: [f64; 3]) -> Self {
        Self {
            element: element.to_string(),
            position,
        }
    }
}

/// A molecule of H and He atoms in STO-3G, with a charge and a spin
/// multiplicity (see the [module docs](self)).
///
/// The integrals and the [`FermionHamiltonian`] are computed on
/// construction; [`ground_energy`](Self::ground_energy) diagonalizes the
/// sector on each call, up to
/// [`MAX_SECTOR_DIMENSION`](crate::hamiltonians::MAX_SECTOR_DIMENSION)
/// determinants.
///
/// ```
/// use polypus_physics::chemistry::{Atom, Molecule};
///
/// // H₂⁺ at 1 Å: one electron, a doublet.
/// let atoms = vec![Atom::new("H", [0.0, 0.0, 0.0]), Atom::new("H", [0.0, 0.0, 1.0])];
/// let cation = Molecule::new(atoms, 1, 2).unwrap();
/// assert_eq!(cation.sector(), (1, 0));
/// assert!((cation.ground_energy().unwrap() + 0.581667).abs() < 1e-6);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Molecule {
    atoms: Vec<Atom>,
    charge: i32,
    multiplicity: u32,
    n_up: usize,
    n_down: usize,
    /// `C[μ·K + p]`: coefficient of atomic orbital `μ` in orbital `p` (Löwdin's,
    /// unless built by `with_orbitals`).
    orbitals: Vec<f64>,
    fermion: FermionHamiltonian,
}

impl Molecule {
    /// Builds the molecule from its atoms (positions in Å), its charge (in
    /// units of `e`) and its spin multiplicity `2S + 1`.
    ///
    /// # Errors
    /// - [`PhysicsError::InvalidMolecule`] if there are no atoms, a
    ///   coordinate is not finite, two atoms are at the same position, or two
    ///   nuclei are so close that their repulsion is not finite.
    /// - [`PhysicsError::UnknownElement`] if a symbol is not a chemical element
    ///   (symbols are case-sensitive: `"He"`, not `"he"`).
    /// - [`PhysicsError::UnsupportedOperation`] for an element other than H
    ///   and He (they enter through FCIDUMP, [`super::Fcidump`]), more than
    ///   [`MAX_MOLECULE_ATOMS`] atoms, or atoms so close that their orbitals
    ///   are nearly linearly dependent (smallest overlap eigenvalue below
    ///   `1e-5`).
    /// - [`PhysicsError::InvalidSector`] if the charge leaves a negative
    ///   number of electrons, the multiplicity is 0, has the wrong parity for
    ///   the electron count or exceeds `N + 1`, or more electrons of one spin
    ///   than orbitals result.
    /// - [`PhysicsError::InvalidIntegrals`] if a coordinate is finite but so
    ///   large that the position in bohr, or an integral, is not.
    /// - [`PhysicsError::SimulationError`] if the diagonalization of the
    ///   overlap matrix does not converge, which no known geometry causes.
    pub fn new(atoms: Vec<Atom>, charge: i32, multiplicity: u32) -> Result<Self, PhysicsError> {
        Self::with_orbitals(atoms, charge, multiplicity, lowdin)
    }

    /// As [`new`](Self::new), over the orthonormal orbitals
    /// `orbitals(S, K)` returns from the overlap matrix `S` (row-major,
    /// `C[μ·K + p]` as the `orbitals` field) instead of Löwdin's.
    ///
    /// # Errors
    /// As [`new`](Self::new), the errors of `orbitals`, and
    /// [`PhysicsError::InvalidIntegrals`] also if it returns other than `K²`
    /// coefficients.
    pub(crate) fn with_orbitals(
        atoms: Vec<Atom>,
        charge: i32,
        multiplicity: u32,
        orbitals: impl FnOnce(&[f64], usize) -> Result<Vec<f64>, PhysicsError>,
    ) -> Result<Self, PhysicsError> {
        let charges = nuclear_charges(&atoms)?;
        let k = atoms.len();
        let (n_up, n_down) = sector(charges.iter().sum(), k, charge, multiplicity)?;

        let centers: Vec<[f64; 3]> = atoms
            .iter()
            .map(|atom| atom.position.map(|x| x / BOHR_RADIUS_ANGSTROM))
            .collect();
        let mut basis = Vec::with_capacity(k);
        let mut nuclei = Vec::with_capacity(k);
        for (&center, &z) in centers.iter().zip(&charges) {
            // `nuclear_charges` admits Z = 1 and Z = 2 only.
            basis.push(match z {
                1 => ContractedGaussian::sto3g_hydrogen_1s(center)?,
                _ => ContractedGaussian::sto3g_helium_1s(center)?,
            });
            nuclei.push(Nucleus::new(center, f64::from(z))?);
        }

        let mut s = vec![0.0; k * k];
        let mut h = vec![0.0; k * k];
        for (m, a) in basis.iter().enumerate() {
            for (n, b) in basis.iter().enumerate() {
                s[m * k + n] = overlap(a, b);
                h[m * k + n] = kinetic(a, b) + nuclear_attraction(a, b, &nuclei);
            }
        }
        let orbitals = orbitals(&s, k)?;
        if orbitals.len() != k * k {
            return Err(PhysicsError::InvalidIntegrals {
                message: format!(
                    "{} orbital coefficients for {k} orbitals, expected {}",
                    orbitals.len(),
                    k * k
                ),
            });
        }
        let nuclear_repulsion = nuclear_repulsion(&nuclei)?;
        let (one_body, two_body) =
            transform(k, &h, &electron_repulsion_integrals(&basis), &orbitals);
        let fermion = FermionHamiltonian::new(k, nuclear_repulsion, one_body, two_body)?;
        Ok(Self {
            atoms,
            charge,
            multiplicity,
            n_up,
            n_down,
            orbitals,
            fermion,
        })
    }

    /// The atoms, as given (positions in Å).
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// The charge (units of `e`).
    pub fn charge(&self) -> i32 {
        self.charge
    }

    /// The spin multiplicity `2S + 1`.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    /// The number of electrons, `N = ΣZ − charge`.
    pub fn num_electrons(&self) -> usize {
        self.n_up + self.n_down
    }

    /// The electron sector `(N↑, N↓)`, with `N↑ − N↓ = multiplicity − 1`.
    pub fn sector(&self) -> (usize, usize) {
        (self.n_up, self.n_down)
    }

    /// The electronic Hamiltonian over the Löwdin orbitals (orbital `p` on
    /// atom `p`; spin-orbitals in block order), with the nuclear repulsion as
    /// its constant.
    pub fn fermion_hamiltonian(&self) -> &FermionHamiltonian {
        &self.fermion
    }

    /// The qubit Hamiltonian over all `2K` spin-orbitals in `mapping`, without
    /// rounding residues ([`PauliSum::without_residues`], as
    /// [`tapered`](Self::tapered) drops them). It acts on every number of
    /// electrons: its lowest eigenvalue is not the molecule's energy in
    /// general.
    ///
    /// # Errors
    /// As [`FermionOperator::to_qubits`](crate::hamiltonians::FermionOperator::to_qubits)
    /// and [`PauliSum::without_residues`].
    pub fn qubit_hamiltonian(&self, mapping: QubitMapping) -> Result<PauliSum, PhysicsError> {
        self.fermion
            .to_fermion_operator()
            .to_qubits(mapping)?
            .without_residues()
    }

    /// [`qubit_hamiltonian`](Self::qubit_hamiltonian) in `mapping`, tapered by
    /// the two spin parities `(−1)^{N↑}` and `(−1)^{N↓}` with this molecule's
    /// values, so `2K − 2` qubits remain (see the [module docs](self)). The
    /// tapered space holds every sector with the same parities; the
    /// molecule's own determinants are [`Tapering::sector_basis`].
    ///
    /// No other Z-type symmetry is tapered: with Löwdin orbitals the point
    /// group gives none, and those that appear where hopping terms round away
    /// (H₂ beyond about 10 Å) would take their values from a reference
    /// determinant that is not the ground state.
    ///
    /// # Errors
    /// As [`qubit_hamiltonian`](Self::qubit_hamiltonian),
    /// [`Tapering::with_values`] and [`Tapering::apply`].
    pub fn tapered(&self, mapping: QubitMapping) -> Result<(Tapering, PauliSum), PhysicsError> {
        let k = self.fermion.num_spatial_orbitals();
        // Spin-up modes are 0..K and spin-down K..2K. In the parity mapping
        // qubit j holds the parity of modes 0..=j.
        let (up, down): (Vec<usize>, Vec<usize>) = match mapping {
            QubitMapping::JordanWigner => ((0..k).collect(), (k..2 * k).collect()),
            QubitMapping::Parity => (vec![k - 1], vec![k - 1, 2 * k - 1]),
        };
        let z =
            |qubits: Vec<usize>| PauliString::new(qubits.into_iter().map(|q| (q, PauliAxis::Z)));
        let sign = |n: usize| if n % 2 == 0 { 1 } else { -1 };
        let tapering = Tapering::with_values(
            2 * k,
            &[z(up)?, z(down)?],
            &[sign(self.n_up), sign(self.n_down)],
        )?;
        let tapered = tapering.apply(&self.qubit_hamiltonian(mapping)?)?;
        Ok((tapering, tapered))
    }

    /// The exact (FCI) energy of the molecule: the lowest eigenvalue of its
    /// sector `(N↑, N↓)` (hartree).
    ///
    /// # Errors
    /// As [`FermionHamiltonian::sector_ground_energy`].
    pub fn ground_energy(&self) -> Result<f64, PhysicsError> {
        self.fermion.sector_ground_energy(self.n_up, self.n_down)
    }
}

/// The nuclear charge of each atom, after checking the atoms.
fn nuclear_charges(atoms: &[Atom]) -> Result<Vec<u32>, PhysicsError> {
    let invalid = |message: String| PhysicsError::InvalidMolecule { message };
    if atoms.is_empty() {
        return Err(invalid(
            "a molecule needs at least one atom, got no atoms".into(),
        ));
    }
    if atoms.len() > MAX_MOLECULE_ATOMS {
        return Err(PhysicsError::UnsupportedOperation {
            message: format!(
                "{} atoms: a molecule has at most {MAX_MOLECULE_ATOMS} (one orbital each)",
                atoms.len()
            ),
        });
    }
    let mut charges = Vec::with_capacity(atoms.len());
    for (i, atom) in atoms.iter().enumerate() {
        let z = z_for_symbol(&atom.element).ok_or_else(|| PhysicsError::UnknownElement {
            symbol: atom.element.clone(),
        })?;
        if z > 2 {
            return Err(PhysicsError::UnsupportedOperation {
                message: format!(
                    "no STO-3G data for {} (Z = {z}): only H and He are built in; heavier \
                     elements enter through FCIDUMP (chemistry::Fcidump)",
                    atom.element
                ),
            });
        }
        if atom.position.iter().any(|x| !x.is_finite()) {
            return Err(invalid(format!(
                "atom {i} ({}): position {:?} Å is not finite",
                atom.element, atom.position
            )));
        }
        if let Some(j) = atoms[..i].iter().position(|a| a.position == atom.position) {
            return Err(invalid(format!(
                "atoms {j} and {i} are at the same position {:?} Å",
                atom.position
            )));
        }
        charges.push(z);
    }
    Ok(charges)
}

/// The sector `(N↑, N↓)` of `nuclear_charge − charge` electrons in `k`
/// orbitals with multiplicity `multiplicity`.
fn sector(
    nuclear_charge: u32,
    k: usize,
    charge: i32,
    multiplicity: u32,
) -> Result<(usize, usize), PhysicsError> {
    let invalid = |message: String| PhysicsError::InvalidSector { message };
    let electrons = i64::from(nuclear_charge) - i64::from(charge);
    if electrons < 0 {
        return Err(invalid(format!(
            "charge {charge:+} leaves {electrons} electrons (nuclear charge {nuclear_charge})"
        )));
    }
    if multiplicity == 0 {
        return Err(invalid(
            "the multiplicity 2S + 1 is at least 1, got 0".to_string(),
        ));
    }
    let unpaired = i64::from(multiplicity) - 1;
    if (electrons - unpaired) % 2 != 0 {
        return Err(invalid(format!(
            "{electrons} electrons cannot have multiplicity {multiplicity}: the electron count \
             and the multiplicity − 1 must have the same parity"
        )));
    }
    if unpaired > electrons {
        return Err(invalid(format!(
            "multiplicity {multiplicity} needs at least {unpaired} electrons, got {electrons}"
        )));
    }
    // 0 ≤ N↓ ≤ N↑ ≤ N ≤ 2·32 + 2³¹: the conversion fails only where
    // `usize` is narrower than 32 bits.
    let (n_up, n_down) = (
        usize::try_from((electrons + unpaired) / 2),
        usize::try_from((electrons - unpaired) / 2),
    );
    match (n_up, n_down) {
        (Ok(n_up), Ok(n_down)) if n_up <= k => Ok((n_up, n_down)),
        _ => Err(invalid(format!(
            "{} spin-up and {} spin-down electrons do not fit in {k} spatial orbitals",
            (electrons + unpaired) / 2,
            (electrons - unpaired) / 2
        ))),
    }
}

/// `Σ_{i<j} Z_i Z_j / |R_i − R_j|` (hartree).
fn nuclear_repulsion(nuclei: &[Nucleus]) -> Result<f64, PhysicsError> {
    let mut energy = 0.0;
    for (j, b) in nuclei.iter().enumerate() {
        for (i, a) in nuclei[..j].iter().enumerate() {
            let (pa, pb) = (a.position(), b.position());
            let distance = (0..3).map(|x| (pa[x] - pb[x]).powi(2)).sum::<f64>().sqrt();
            let term = a.charge() * b.charge() / distance;
            if !term.is_finite() {
                return Err(PhysicsError::InvalidMolecule {
                    message: format!(
                        "nuclei {i} and {j} are {distance} bohr apart: their nuclear repulsion \
                         is not finite"
                    ),
                });
            }
            energy += term;
        }
    }
    Ok(energy)
}

/// `(μν|λσ)` over `basis`, at `((μ·K + ν)·K + λ)·K + σ`. Every entry is
/// computed, not copied from one of its 8 permutations: copies leave the
/// integrals that a symmetry makes zero (for H₂ over `σ, σ*`) with rounding
/// residues about 5 times larger, measured over 0.2–10 Å.
/// [`FermionHamiltonian::new`] averages each group of 8 afterwards.
fn electron_repulsion_integrals(basis: &[ContractedGaussian]) -> Vec<f64> {
    let k = basis.len();
    let mut eri = Vec::with_capacity(k * k * k * k);
    for a in basis {
        for b in basis {
            for c in basis {
                for d in basis {
                    eri.push(electron_repulsion(a, b, c, d));
                }
            }
        }
    }
    eri
}

/// `S^{-1/2}` of the `k × k` overlap matrix `s` (row-major), whose columns
/// are the Löwdin orbitals.
fn lowdin(s: &[f64], k: usize) -> Result<Vec<f64>, PhysicsError> {
    let (values, vectors) = symmetric_eigen(s, k)?;
    // `f64::min` would skip a NaN; this keeps it.
    let min_or_nan = |a: f64, b: f64| if b.is_nan() || b < a { b } else { a };
    let smallest = values.iter().copied().fold(f64::INFINITY, min_or_nan);
    if smallest.is_nan() || smallest < MIN_OVERLAP_EIGENVALUE {
        return Err(PhysicsError::UnsupportedOperation {
            message: format!(
                "the atomic orbitals are nearly linearly dependent (smallest overlap eigenvalue \
                 {smallest:e}, below {MIN_OVERLAP_EIGENVALUE:e}): two atoms are too close"
            ),
        });
    }
    let weights: Vec<f64> = values.iter().map(|v| v.sqrt().recip()).collect();
    let mut x = vec![0.0; k * k];
    for m in 0..k {
        for n in 0..k {
            x[m * k + n] = (0..k)
                .map(|i| vectors[m * k + i] * weights[i] * vectors[n * k + i])
                .sum();
        }
    }
    Ok(x)
}

/// Eigenvalues and eigenvectors (the columns of the second, row-major) of
/// the symmetric `k × k` matrix `a`, by the cyclic Jacobi method.
fn symmetric_eigen(a: &[f64], k: usize) -> Result<(Vec<f64>, Vec<f64>), PhysicsError> {
    let mut a = a.to_vec();
    let mut v = vec![0.0; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    let norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let converged = |a: &[f64]| {
        let off: f64 = (0..k)
            .flat_map(|p| (p + 1..k).map(move |q| (p, q)))
            .map(|(p, q)| a[p * k + q].powi(2))
            .sum();
        off.sqrt() <= f64::EPSILON * norm
    };
    for _ in 0..MAX_JACOBI_SWEEPS {
        if converged(&a) {
            break;
        }
        for p in 0..k {
            for q in p + 1..k {
                let apq = a[p * k + q];
                if apq == 0.0 {
                    continue;
                }
                // The rotation that zeroes a[p][q], with |t| = |tan φ| ≤ 1.
                let theta = (a[q * k + q] - a[p * k + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = t.hypot(1.0).recip();
                let s = t * c;
                for r in 0..k {
                    let (arp, arq) = (a[r * k + p], a[r * k + q]);
                    a[r * k + p] = c * arp - s * arq;
                    a[r * k + q] = s * arp + c * arq;
                }
                for r in 0..k {
                    let (apr, aqr) = (a[p * k + r], a[q * k + r]);
                    a[p * k + r] = c * apr - s * aqr;
                    a[q * k + r] = s * apr + c * aqr;
                }
                // Zero by construction; set so rounding does not keep it.
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;
                for r in 0..k {
                    let (vrp, vrq) = (v[r * k + p], v[r * k + q]);
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    if !converged(&a) {
        return Err(PhysicsError::SimulationError {
            message: format!(
                "the Jacobi eigenvalue method did not converge in {MAX_JACOBI_SWEEPS} sweeps"
            ),
        });
    }
    let values = (0..k).map(|i| a[i * k + i]).collect();
    Ok((values, v))
}

/// Integrals over the orbitals `Σ_μ c[μ·K + p] φ_μ`: `Cᵀ h C`, and
/// `(μν|λσ)` contracted with `C` on each index in turn (`O(K⁵)`).
fn transform(k: usize, one: &[f64], two: &[f64], c: &[f64]) -> (Vec<f64>, Vec<f64>) {
    // Contracts the index of stride `stride` of `t` with `C`.
    let contract = |t: &[f64], stride: usize| -> Vec<f64> {
        (0..t.len())
            .map(|index| {
                let p = index / stride % k;
                let base = index - p * stride;
                (0..k).map(|m| c[m * k + p] * t[base + m * stride]).sum()
            })
            .collect()
    };
    let one = contract(&contract(one, 1), k);
    let mut two = two.to_vec();
    for stride in [1, k, k * k, k * k * k] {
        two = contract(&two, stride);
    }
    (one, two)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chemistry::sto3g::{overlap, ContractedGaussian};
    use crate::chemistry::{H2Encoding, H2Molecule};
    use crate::hamiltonians::PhysicsHamiltonian;

    fn h2(r: f64, charge: i32, multiplicity: u32) -> Result<Molecule, PhysicsError> {
        Molecule::new(
            vec![Atom::new("H", [0.0; 3]), Atom::new("H", [0.0, 0.0, r])],
            charge,
            multiplicity,
        )
    }

    /// A scalene triangle, so no symmetry hides an error.
    fn h3_triangle() -> Vec<Atom> {
        vec![
            Atom::new("H", [0.0, 0.0, 0.0]),
            Atom::new("H", [0.93, 0.0, 0.0]),
            Atom::new("H", [0.31, 0.82, 0.0]),
        ]
    }

    fn heh() -> Vec<Atom> {
        vec![
            Atom::new("He", [0.0, 0.0, 0.0]),
            Atom::new("H", [0.0, 0.0, 0.772]),
        ]
    }

    /// Clusters whose overlap matrices have degenerate eigenvalues, with a
    /// charge and multiplicity each: equilateral H₃⁺ (a pair), tetrahedral
    /// H₄ (a triple) and hexagonal H₆ (two pairs).
    fn symmetric_clusters() -> [(Vec<Atom>, i32, u32); 3] {
        let ring = |n: u32, radius: f64| -> Vec<Atom> {
            (0..n)
                .map(|i| {
                    let angle = std::f64::consts::TAU * f64::from(i) / f64::from(n);
                    Atom::new("H", [radius * angle.cos(), radius * angle.sin(), 0.0])
                })
                .collect()
        };
        let a = 0.9 / 8f64.sqrt();
        let tetrahedron = [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
        .map(|x: [f64; 3]| Atom::new("H", x.map(|c| a * c)))
        .to_vec();
        [
            (ring(3, 0.87 / 3f64.sqrt()), 1, 1),
            (tetrahedron, 0, 1),
            (ring(6, 1.0), 0, 1),
        ]
    }

    fn assert_close(a: f64, b: f64, tolerance: f64, what: &str) {
        assert!((a - b).abs() <= tolerance, "{what}: {a} vs {b}");
    }

    #[test]
    fn sector_follows_charge_and_multiplicity() {
        // (atoms, charge, multiplicity) -> (electrons, (n_up, n_down)), by hand.
        type Case = (Vec<Atom>, i32, u32, usize, (usize, usize));
        let h3 = h3_triangle;
        let cases: [Case; 8] = [
            (h3(), 1, 1, 2, (1, 1)),
            (h3(), 0, 2, 3, (2, 1)),
            (h3(), 0, 4, 3, (3, 0)),
            (h3(), -1, 1, 4, (2, 2)),
            (heh(), 1, 1, 2, (1, 1)),
            (heh(), 0, 2, 3, (2, 1)),
            (heh(), 2, 2, 1, (1, 0)),
            (heh(), 3, 1, 0, (0, 0)),
        ];
        for (atoms, charge, multiplicity, electrons, sector) in cases {
            let m = Molecule::new(atoms, charge, multiplicity).unwrap();
            assert_eq!(m.num_electrons(), electrons, "{charge} {multiplicity}");
            assert_eq!(m.sector(), sector, "{charge} {multiplicity}");
            assert_eq!((m.charge(), m.multiplicity()), (charge, multiplicity));
        }
        for (charge, multiplicity, sector) in [(0, 1, (1, 1)), (1, 2, (1, 0)), (0, 3, (2, 0))] {
            assert_eq!(h2(0.74, charge, multiplicity).unwrap().sector(), sector);
        }
    }

    #[test]
    fn lowdin_orbitals_of_h2_have_the_closed_form() {
        // S^{-1/2} of [[1, S], [S, 1]] is [[a, b], [b, a]] with
        // a, b = ((1 + S)^{-1/2} ± (1 − S)^{-1/2}) / 2.
        for r in [0.3, 0.7414, 2.5] {
            let m = h2(r, 0, 1).unwrap();
            let bohr = r / BOHR_RADIUS_ANGSTROM;
            let s = overlap(
                &ContractedGaussian::sto3g_hydrogen_1s([0.0; 3]).unwrap(),
                &ContractedGaussian::sto3g_hydrogen_1s([0.0, 0.0, bohr]).unwrap(),
            );
            let (plus, minus) = ((1.0 + s).sqrt().recip(), (1.0 - s).sqrt().recip());
            let (a, b) = ((plus + minus) / 2.0, (plus - minus) / 2.0);
            for (got, want) in m.orbitals.iter().zip([a, b, b, a]) {
                assert_close(*got, want, 1e-12, &format!("R = {r} Å"));
            }
        }
    }

    #[test]
    fn orbitals_are_orthonormal() {
        let systems = [(h3_triangle(), 1, 1), (heh(), 1, 1)];
        for (atoms, charge, multiplicity) in systems.into_iter().chain(symmetric_clusters()) {
            let k = atoms.len();
            let basis: Vec<ContractedGaussian> = atoms
                .iter()
                .map(|atom| {
                    let center = atom.position.map(|x| x / BOHR_RADIUS_ANGSTROM);
                    match atom.element.as_str() {
                        "H" => ContractedGaussian::sto3g_hydrogen_1s(center),
                        _ => ContractedGaussian::sto3g_helium_1s(center),
                    }
                    .unwrap()
                })
                .collect();
            let m = Molecule::new(atoms, charge, multiplicity).unwrap();
            let c = |mu: usize, p: usize| m.orbitals[mu * k + p];
            for p in 0..k {
                for q in 0..k {
                    let mut value = 0.0;
                    for mu in 0..k {
                        for nu in 0..k {
                            value += c(mu, p) * overlap(&basis[mu], &basis[nu]) * c(nu, q);
                        }
                    }
                    let want = if p == q { 1.0 } else { 0.0 };
                    assert_close(value, want, 1e-12, &format!("<{p}|{q}>"));
                }
            }
        }
    }

    /// The overlap matrix of a regular hexagon has two degenerate pairs of
    /// eigenvalues; Jacobi still returns an orthonormal eigenbasis.
    #[test]
    fn jacobi_handles_degenerate_eigenvalues() {
        let k = 6;
        let ring = &symmetric_clusters()[2].0;
        let basis: Vec<ContractedGaussian> = ring
            .iter()
            .map(|atom| {
                ContractedGaussian::sto3g_hydrogen_1s(
                    atom.position.map(|x| x / BOHR_RADIUS_ANGSTROM),
                )
                .unwrap()
            })
            .collect();
        let s: Vec<f64> = (0..k * k)
            .map(|i| overlap(&basis[i / k], &basis[i % k]))
            .collect();
        let (values, v) = symmetric_eigen(&s, k).unwrap();
        for p in 0..k {
            for q in 0..k {
                let vtv: f64 = (0..k).map(|r| v[r * k + p] * v[r * k + q]).sum();
                let want = if p == q { 1.0 } else { 0.0 };
                assert_close(vtv, want, 1e-14, &format!("(VᵀV)[{p}][{q}]"));
                let av: f64 = (0..k).map(|r| s[p * k + r] * v[r * k + q]).sum();
                assert_close(
                    av,
                    v[p * k + q] * values[q],
                    1e-14,
                    &format!("(SV)[{p}][{q}]"),
                );
            }
        }
    }

    #[test]
    fn single_atoms_match_pyscf() {
        // PySCF 2.15.1, STO-3G: RHF of He and ROHF of H (one orbital, so
        // FCI = HF), conv_tol 1e-12.
        let he = Molecule::new(vec![Atom::new("He", [0.0; 3])], 0, 1).unwrap();
        assert_close(
            he.ground_energy().unwrap(),
            -2.807_783_957_539_974,
            1e-10,
            "He",
        );
        let h = Molecule::new(vec![Atom::new("H", [0.0; 3])], 0, 2).unwrap();
        assert_close(
            h.ground_energy().unwrap(),
            -0.466_581_849_557_275,
            1e-10,
            "H",
        );
    }

    #[test]
    fn invalid_input_is_rejected_with_a_clear_error() {
        let h = |z: f64| Atom::new("H", [0.0, 0.0, z]);
        let h2 = || vec![h(0.0), h(0.74)];
        let far_apart: Vec<Atom> = (0..33).map(|i| h(10.0 * f64::from(i))).collect();
        type Check = fn(&PhysicsError) -> bool;
        let invalid_molecule: Check = |e| matches!(e, PhysicsError::InvalidMolecule { .. });
        let invalid_sector: Check = |e| matches!(e, PhysicsError::InvalidSector { .. });
        let unsupported: Check = |e| matches!(e, PhysicsError::UnsupportedOperation { .. });
        let unknown: Check = |e| matches!(e, PhysicsError::UnknownElement { .. });
        let invalid_integrals: Check = |e| matches!(e, PhysicsError::InvalidIntegrals { .. });
        // (atoms, charge, multiplicity, expected error, a fact the message states)
        let cases: Vec<(Vec<Atom>, i32, u32, Check, &str)> = vec![
            (vec![], 0, 1, invalid_molecule, "no atoms"),
            (vec![Atom::new("Xx", [0.0; 3])], 0, 1, unknown, "Xx"),
            (vec![Atom::new("he", [0.0; 3])], 0, 1, unknown, "he"),
            (
                vec![Atom::new("Li", [0.0; 3]), h(1.6)],
                0,
                1,
                unsupported,
                "Li",
            ),
            (
                vec![h(0.0), h(f64::NAN)],
                0,
                1,
                invalid_molecule,
                "not finite",
            ),
            (
                vec![h(0.0), h(f64::INFINITY)],
                0,
                1,
                invalid_molecule,
                "not finite",
            ),
            (
                vec![h(0.7), h(0.7)],
                0,
                1,
                invalid_molecule,
                "same position",
            ),
            (
                vec![h(0.0), h(1e-3)],
                0,
                1,
                unsupported,
                "linearly dependent",
            ),
            (
                vec![h(0.0), h(1e-7)],
                0,
                1,
                unsupported,
                "linearly dependent",
            ),
            // He and H orbitals differ, so only the nuclei tell these apart:
            // the squared distance underflows to 0.
            (
                vec![Atom::new("He", [0.0; 3]), h(1e-200)],
                1,
                1,
                invalid_molecule,
                "nuclear repulsion",
            ),
            // Finite in angstrom, but not in bohr.
            (
                vec![h(1e308)],
                0,
                2,
                invalid_integrals,
                "orbital center is not finite",
            ),
            // Finite in bohr, but the integrals overflow.
            (
                vec![h(1e200), h(1e200 + 0.74e186)],
                0,
                1,
                invalid_integrals,
                "integral is not finite",
            ),
            (far_apart, 1, 1, unsupported, "32"),
            // Negative electron count: two protons, charge +3.
            (h2(), 3, 2, invalid_sector, "-1 electrons"),
            // Wrong parity: 2 electrons cannot be a doublet, 1 a singlet.
            (h2(), 0, 2, invalid_sector, "parity"),
            (h2(), 1, 1, invalid_sector, "parity"),
            (h2(), 0, 0, invalid_sector, "multiplicity"),
            // Spin above N/2: 2 electrons, S = 2.
            (h2(), 0, 5, invalid_sector, "multiplicity 5"),
            // 5 electrons in 2 orbitals: 3 spin-up.
            (h2(), -3, 2, invalid_sector, "do not fit"),
            // 4 electrons as a quintet: (4, 0) in 2 orbitals.
            (h2(), -2, 5, invalid_sector, "do not fit"),
        ];
        for (atoms, charge, multiplicity, check, fact) in cases {
            let what = format!("{atoms:?} charge {charge} multiplicity {multiplicity}");
            let error = Molecule::new(atoms, charge, multiplicity).expect_err(&what);
            assert!(check(&error), "{what}: {error:?}");
            assert!(error.to_string().contains(fact), "{what}: {error}");
        }
    }

    #[test]
    fn orbitals_of_the_wrong_size_are_rejected() {
        let atoms = vec![Atom::new("H", [0.0; 3]), Atom::new("H", [0.0, 0.0, 0.74])];
        let error = Molecule::with_orbitals(atoms, 0, 1, |_, _| Ok(vec![1.0; 3])).unwrap_err();
        assert!(
            matches!(error, PhysicsError::InvalidIntegrals { .. }),
            "{error:?}"
        );
        assert!(
            error.to_string().contains("3 orbital coefficients"),
            "{error}"
        );
    }

    const ROTATION_TO_SIGMA: [f64; 4] = [
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        -std::f64::consts::FRAC_1_SQRT_2,
    ];

    /// `h_pq` and `(pq|rs)` over the orbitals `Σ_a u[a][p] L_a`, by direct
    /// summation.
    fn rotated_integrals(h: &FermionHamiltonian, u: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let k = h.num_spatial_orbitals();
        let u = |a: usize, p: usize| u[a * k + p];
        let mut one = vec![0.0; k * k];
        let mut two = vec![0.0; k * k * k * k];
        for p in 0..k {
            for q in 0..k {
                for a in 0..k {
                    for b in 0..k {
                        one[p * k + q] += u(a, p) * u(b, q) * h.one_body(a, b).unwrap();
                    }
                }
                for r in 0..k {
                    for s in 0..k {
                        let mut v = 0.0;
                        for a in 0..k {
                            for b in 0..k {
                                for c in 0..k {
                                    for d in 0..k {
                                        v += u(a, p)
                                            * u(b, q)
                                            * u(c, r)
                                            * u(d, s)
                                            * h.two_body(a, b, c, d).unwrap();
                                    }
                                }
                            }
                        }
                        two[((p * k + q) * k + r) * k + s] = v;
                    }
                }
            }
        }
        (one, two)
    }

    fn assert_same_spectrum(a: &PauliSum, b: &PauliSum, what: &str) {
        let (a, b) = (a.eigenvalues().unwrap(), b.eigenvalues().unwrap());
        assert_eq!(a.len(), b.len(), "{what}");
        for (x, y) in a.iter().zip(&b) {
            assert_close(*x, *y, 1e-10, what);
        }
    }

    /// Issue #640: H₂ built through `Molecule` equals `H2Molecule` within
    /// 1e-10 (integrals, Hamiltonian and FCI energy) in both encodings. The
    /// Löwdin orbitals `L₁, L₂` and `σ, σ*` span the same space,
    /// `[σ, σ*] = [L₁, L₂] U` with `U = [[1, 1], [1, −1]]/√2`, so the
    /// integrals agree after that rotation and the qubit Hamiltonians are
    /// unitarily equivalent: the same spectrum.
    #[test]
    fn h2_through_molecule_equals_h2_molecule() {
        for r in [0.3, 0.7414, 1.5, 2.5] {
            let m = h2(r, 0, 1).unwrap();
            let jw = H2Molecule::new(r, H2Encoding::JordanWigner).unwrap();
            let tapered = H2Molecule::new(r, H2Encoding::ParityTapered).unwrap();

            let built = jw.fermion_hamiltonian();
            let (one, two) = rotated_integrals(m.fermion_hamiltonian(), &ROTATION_TO_SIGMA);
            assert_close(
                m.fermion_hamiltonian().nuclear_repulsion(),
                built.nuclear_repulsion(),
                1e-12,
                "E_nuc",
            );
            for p in 0..2 {
                for q in 0..2 {
                    let what = format!("R = {r} Å, h[{p}][{q}]");
                    assert_close(one[p * 2 + q], built.one_body(p, q).unwrap(), 1e-10, &what);
                    for (rr, s) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let what = format!("R = {r} Å, ({p}{q}|{rr}{s})");
                        let v = two[((p * 2 + q) * 2 + rr) * 2 + s];
                        assert_close(v, built.two_body(p, q, rr, s).unwrap(), 1e-10, &what);
                    }
                }
            }

            let what = format!("R = {r} Å, Jordan–Wigner");
            let ours = m.qubit_hamiltonian(QubitMapping::JordanWigner).unwrap();
            assert_same_spectrum(&ours, &jw.to_pauli_sum(), &what);
            let what = format!("R = {r} Å, parity tapered");
            let (_, ours) = m.tapered(QubitMapping::Parity).unwrap();
            assert_same_spectrum(&ours, &tapered.to_pauli_sum(), &what);

            let energy = m.ground_energy().unwrap();
            for h in [&jw, &tapered] {
                let want = h.to_pauli_sum().ground_energy().unwrap();
                assert_close(energy, want, 1e-10, &format!("R = {r} Å, FCI"));
            }
        }
    }

    /// At 0.01 Å, `1 − S ≈ 9e-5`, just above the overlap threshold, the two
    /// constructions still give the same FCI energy. Their integrals over
    /// `σ*` agree to about 1e-8 only: its coefficients, `1/√(2(1 − S)) ≈ 74`,
    /// enter a two-electron integral four times and amplify rounding as much.
    #[test]
    fn h2_near_the_overlap_threshold_keeps_its_energy() {
        let r = 0.01;
        let energy = h2(r, 0, 1).unwrap().ground_energy().unwrap();
        for encoding in [H2Encoding::JordanWigner, H2Encoding::ParityTapered] {
            let want = H2Molecule::new(r, encoding)
                .unwrap()
                .to_pauli_sum()
                .ground_energy()
                .unwrap();
            assert_close(energy, want, 1e-10, &format!("{encoding:?}"));
        }
    }

    /// The full-space minimum of an ion's Hamiltonian is another number of
    /// electrons: for H₂⁺ it is neutral H₂.
    #[test]
    fn h2_cation_energy_is_its_sector_not_the_full_space_minimum() {
        let cation = h2(1.0, 1, 2).unwrap();
        let neutral = h2(1.0, 0, 1).unwrap();
        let full = cation
            .qubit_hamiltonian(QubitMapping::JordanWigner)
            .unwrap()
            .ground_energy()
            .unwrap();
        assert_close(full, neutral.ground_energy().unwrap(), 1e-10, "full space");
        let energy = cation.ground_energy().unwrap();
        assert!(energy > full + 0.1, "{energy} vs {full}");
        // PySCF FCI of H₂⁺ at 1.0 Å (reference-data/molecule-sto3g).
        assert_close(energy, -0.581_666_968_964_868_6, 1e-10, "H2+");
    }

    /// Tapering removes the two spin parities with the molecule's values, so
    /// `2K − 2` qubits remain and hold the sector energy. At 12 Å the H₂
    /// hopping terms round away and more Z-type symmetries appear; tapering
    /// them with the values of a reference determinant would drop the ground
    /// state.
    #[test]
    fn tapered_hamiltonian_holds_the_sector_energy() {
        let (equilateral, charge, multiplicity) = symmetric_clusters()[0].clone();
        let systems = [
            (h2(1.0, 1, 2).unwrap(), "H2+"),
            (h2(1.5, 0, 3).unwrap(), "H2 triplet"),
            (h2(0.7414, 0, 1).unwrap(), "H2"),
            (h2(12.0, 0, 1).unwrap(), "H2 at 12 Å"),
            (h2(12.0, 1, 2).unwrap(), "H2+ at 12 Å"),
            (h2(12.0, 0, 3).unwrap(), "H2 triplet at 12 Å"),
            (Molecule::new(heh(), 1, 1).unwrap(), "HeH+"),
            (Molecule::new(h3_triangle(), 1, 1).unwrap(), "H3+"),
            (
                Molecule::new(equilateral, charge, multiplicity).unwrap(),
                "equilateral H3+",
            ),
        ];
        for (m, name) in systems {
            let (n_up, n_down) = m.sector();
            let k = m.fermion_hamiltonian().num_spatial_orbitals();
            for mapping in [QubitMapping::JordanWigner, QubitMapping::Parity] {
                let what = format!("{name}, {mapping:?}");
                let (tapering, tapered) = m.tapered(mapping).unwrap();
                assert_eq!(tapering.num_tapered_qubits(), 2 * k - 2, "{what}");
                assert_eq!(tapered.num_qubits(), 2 * k - 2, "{what}");
                let basis = tapering.sector_basis(mapping, n_up, n_down).unwrap();
                let lowest = tapered.restricted_eigenvalues(&basis).unwrap()[0];
                assert_close(lowest, m.ground_energy().unwrap(), 1e-10, &what);
            }
        }
    }

    /// `R x + t` for a proper rotation `R` about `(1, 2, 3)/√14` by 0.83 rad
    /// and `t = (1.3, −2.1, 0.7)` Å.
    fn moved(atoms: &[Atom]) -> Vec<Atom> {
        let n = [1.0, 2.0, 3.0].map(|x: f64| x / 14f64.sqrt());
        let (s, c) = 0.83f64.sin_cos();
        let t = [1.3, -2.1, 0.7];
        atoms
            .iter()
            .map(|atom| {
                let x = atom.position;
                let dot = n[0] * x[0] + n[1] * x[1] + n[2] * x[2];
                let cross = [
                    n[1] * x[2] - n[2] * x[1],
                    n[2] * x[0] - n[0] * x[2],
                    n[0] * x[1] - n[1] * x[0],
                ];
                // Rodrigues' formula.
                let position =
                    [0, 1, 2].map(|i| x[i] * c + cross[i] * s + n[i] * dot * (1.0 - c) + t[i]);
                Atom::new(&atom.element, position)
            })
            .collect()
    }

    #[test]
    fn energies_are_invariant_under_rigid_motion_and_atom_order() {
        let systems: [(Vec<Atom>, i32, u32); 4] = [
            (h3_triangle(), 1, 1),
            (h3_triangle(), 0, 2),
            (heh(), 1, 1),
            (
                vec![Atom::new("H", [0.0; 3]), Atom::new("H", [0.0, 0.0, 1.5])],
                0,
                3,
            ),
        ];
        for (atoms, charge, multiplicity) in systems.into_iter().chain(symmetric_clusters()) {
            let what = format!("{atoms:?} charge {charge} multiplicity {multiplicity}");
            let energy = |atoms: Vec<Atom>| {
                Molecule::new(atoms, charge, multiplicity)
                    .unwrap()
                    .ground_energy()
                    .unwrap()
            };
            let reference = energy(atoms.clone());
            let mut reversed = atoms.clone();
            reversed.reverse();
            assert_close(energy(moved(&atoms)), reference, 1e-10, &what);
            assert_close(energy(reversed), reference, 1e-10, &what);
        }
    }

    #[test]
    fn positions_are_kept_in_angstrom() {
        let m = h2(0.7414, 0, 1).unwrap();
        assert_eq!(m.atoms()[1].position, [0.0, 0.0, 0.7414]);
        assert_eq!(m.atoms()[1].element, "H");
        // E_nuc = 1/R with R in bohr.
        let want = BOHR_RADIUS_ANGSTROM / 0.7414;
        assert_close(
            m.fermion_hamiltonian().nuclear_repulsion(),
            want,
            1e-14,
            "E_nuc",
        );
    }
}
