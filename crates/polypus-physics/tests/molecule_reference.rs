//! Acceptance tests of issue #640 against the PySCF reference data in
//! `reference-data/molecule-sto3g/` (see its README): the sector energy of
//! `Molecule` for H₂⁺ over a range of bond lengths, the H₂ triplet, HeH⁺,
//! linear and equilateral H₃⁺ and the H and He atoms equals PySCF's FCI, and
//! for H₂⁺ it is not the minimum of the whole Fock space.
//!
//! The file is read at runtime, never embedded: jobs that check the crate
//! without `reference-data/` must still compile it.

use polypus_physics::chemistry::{Atom, Molecule};
use polypus_physics::hamiltonians::QubitMapping;

/// One row of `fci_energies.csv`.
struct Row {
    system: String,
    geometry: String,
    charge: i32,
    multiplicity: u32,
    sector: (usize, usize),
    fci_energy: f64,
}

fn rows() -> Vec<Row> {
    let path = format!(
        "{}/../../reference-data/molecule-sto3g/fci_energies.csv",
        env!("CARGO_MANIFEST_DIR")
    );
    let csv = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    csv.lines()
        .skip(1)
        .filter(|line| !line.is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            Row {
                system: f[0].to_string(),
                geometry: f[1].to_string(),
                charge: f[2].parse().expect("a charge"),
                multiplicity: f[3].parse().expect("a multiplicity"),
                sector: (f[4].parse().expect("n_up"), f[5].parse().expect("n_down")),
                fci_energy: f[6].parse().expect("an energy"),
            }
        })
        .collect()
}

/// The geometries of `generate.py`, in ångström.
fn atoms(system: &str, r: f64) -> Vec<Atom> {
    match system {
        "h" => vec![Atom::new("H", [0.0; 3])],
        "he" => vec![Atom::new("He", [0.0; 3])],
        "h2" => vec![Atom::new("H", [0.0; 3]), Atom::new("H", [0.0, 0.0, r])],
        "heh" => vec![Atom::new("He", [0.0; 3]), Atom::new("H", [0.0, 0.0, r])],
        "h3_linear" => vec![
            Atom::new("H", [0.0, 0.0, -r]),
            Atom::new("H", [0.0; 3]),
            Atom::new("H", [0.0, 0.0, r]),
        ],
        "h3_triangle" => vec![
            Atom::new("H", [0.0; 3]),
            Atom::new("H", [r, 0.0, 0.0]),
            Atom::new("H", [r / 2.0, r * 3f64.sqrt() / 2.0, 0.0]),
        ],
        other => panic!("unknown system {other} in the reference CSV"),
    }
}

fn molecule(row: &Row) -> Molecule {
    let r = row.geometry.parse().expect("a bond length");
    Molecule::new(atoms(&row.system, r), row.charge, row.multiplicity).expect("a valid molecule")
}

/// H₂⁺, the H₂ triplet, HeH⁺, linear and equilateral H₃⁺ and the two atoms:
/// the sector derived from charge and multiplicity is PySCF's, and its energy
/// is PySCF's FCI (the issue asks for 1e-6; the two agree to rounding).
#[test]
fn sector_energies_match_pyscf_fci() {
    let rows = rows();
    let count = |system: &str, charge: i32, multiplicity: u32| {
        rows.iter()
            .filter(|r| r.system == system && r.charge == charge && r.multiplicity == multiplicity)
            .count()
    };
    assert_eq!(count("h2", 1, 2), 6, "H2+ bond lengths");
    assert_eq!(count("h2", 0, 3), 3, "H2 triplet bond lengths");
    assert_eq!(count("heh", 1, 1), 2, "HeH+ bond lengths");
    assert_eq!(count("h3_linear", 1, 1), 2, "linear H3+ bond lengths");
    assert_eq!(
        count("h3_triangle", 1, 1),
        2,
        "equilateral H3+ bond lengths"
    );
    assert_eq!(count("h", 0, 2) + count("he", 0, 1), 2, "H and He atoms");
    for row in &rows {
        let what = format!(
            "{} at {} Å, charge {}, multiplicity {}",
            row.system, row.geometry, row.charge, row.multiplicity
        );
        let m = molecule(row);
        assert_eq!(m.sector(), row.sector, "{what}");
        let energy = m.ground_energy().expect("a sector energy");
        assert!(
            (energy - row.fci_energy).abs() <= 1e-10,
            "{what}: {energy} vs PySCF {}",
            row.fci_energy
        );
    }
}

/// The failure mode the sector solver fixes: the minimum over the whole Fock
/// space of H₂⁺'s Hamiltonian belongs to more electrons and lies far below
/// the cation's energy, which is the one returned.
#[test]
fn h2_cation_returns_the_sector_energy_not_the_full_space_minimum() {
    for row in rows().iter().filter(|r| r.system == "h2" && r.charge == 1) {
        let m = molecule(row);
        let full = m
            .qubit_hamiltonian(QubitMapping::JordanWigner)
            .expect("a qubit Hamiltonian")
            .ground_energy()
            .expect("a dense spectrum");
        let energy = m.ground_energy().expect("a sector energy");
        assert!(
            (energy - row.fci_energy).abs() <= 1e-10,
            "R = {} Å: {energy}",
            row.geometry
        );
        assert!(
            full < row.fci_energy - 0.1,
            "R = {} Å: full-space minimum {full} vs H2+ {}",
            row.geometry,
            row.fci_energy
        );
    }
}
