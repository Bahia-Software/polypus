"""Generate the external STO-3G reference energies of ``chemistry::Molecule``.

Runs PySCF (ROHF, FCI) for small H/He systems with a charge and a spin
multiplicity and writes ``fci_energies.csv`` next to this script: the FCI
energy of the ``(n_up, n_down)`` sector the charge and multiplicity fix
(``n_up - n_down = multiplicity - 1``), in hartree.

Each energy is computed four ways that must agree within 1e-10: PySCF's
Davidson solver and a dense diagonalization of the whole sector (Davidson can
converge to an excited root), each over ROHF orbitals and over Löwdin orbitals
(``lo.orth_ao(mol, "lowdin")``), the basis ``Molecule`` uses. The FCI energy
of a sector does not depend on the orthonormal basis.

Coordinates are converted to bohr with polypus-physics's Bohr radius
(CODATA 2018), so both sides place the nuclei identically.

Usage (pinned versions in ``requirements.txt``):

    python -m venv env
    env/bin/pip install -r requirements.txt
    env/bin/python generate.py
"""

import csv
import math
import pathlib

import numpy as np
from pyscf import ao2mo, fci, gto, lo, scf

# `BOHR_RADIUS_ANGSTROM` in crates/polypus-physics/src/constants.rs.
BOHR_RADIUS_ANGSTROM = 0.529177210903
CONV_TOL = 1e-12
AGREEMENT = 1e-10

HERE = pathlib.Path(__file__).resolve().parent


def h_atom(_r):
    return [("H", (0.0, 0.0, 0.0))]


def he_atom(_r):
    return [("He", (0.0, 0.0, 0.0))]


def h2(r):
    return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r))]


def heh(r):
    return [("He", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r))]


def h3_linear(r):
    """Linear H-H-H with both H-H bonds of length r."""
    return [("H", (0.0, 0.0, -r)), ("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r))]


def h3_triangle(r):
    """Equilateral H3 with sides of length r, in the xy plane."""
    return [
        ("H", (0.0, 0.0, 0.0)),
        ("H", (r, 0.0, 0.0)),
        ("H", (r / 2, r * math.sqrt(3) / 2, 0.0)),
    ]


# (system, builder, geometry in angstrom as written in the CSV, charge,
# multiplicity). A single atom has no geometry; its row says 0.
SYSTEMS = (
    [("h", h_atom, "0", 0, 2), ("he", he_atom, "0", 0, 1)]
    + [("h2", h2, r, 1, 2) for r in ["0.5", "0.75", "1.0", "1.5", "2.0", "3.0"]]
    + [("h2", h2, r, 0, 3) for r in ["0.7414", "1.5", "3.0"]]
    + [("heh", heh, r, 1, 1) for r in ["0.772", "1.5"]]
    + [("h3_linear", h3_linear, r, 1, 1) for r in ["0.8", "1.2"]]
    + [("h3_triangle", h3_triangle, r, 1, 1) for r in ["0.87", "1.2"]]
)


def sector_fci(h1e, h2e, norb, nelec, ecore):
    """Davidson and dense FCI energies of the sector ``nelec``."""
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = CONV_TOL
    davidson, _ = solver.kernel(h1e, h2e, norb, nelec, ecore=ecore)
    n_up, n_down = nelec
    dimension = fci.cistring.num_strings(norb, n_up) * fci.cistring.num_strings(
        norb, n_down
    )
    _, block = fci.direct_spin1.pspace(h1e, h2e, norb, nelec, np=dimension)
    dense = np.linalg.eigvalsh(block)[0] + ecore
    return davidson, dense


def integrals(mol, coefficients):
    """One- and two-electron integrals over the orbitals ``coefficients``."""
    norb = coefficients.shape[1]
    hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    h1e = coefficients.T @ hcore @ coefficients
    h2e = ao2mo.restore(1, ao2mo.kernel(mol, coefficients), norb)
    return h1e, h2e


def energy(build, r, charge, multiplicity):
    atoms = [
        (symbol, tuple(x / BOHR_RADIUS_ANGSTROM for x in xyz))
        for symbol, xyz in build(float(r))
    ]
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis="sto-3g",
        charge=charge,
        spin=multiplicity - 1,
        verbose=0,
    )
    mf = scf.ROHF(mol)
    mf.conv_tol = CONV_TOL
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{atoms}: ROHF did not converge")
    norb = mol.nao_nr()
    ecore = mol.energy_nuc()
    nelec = mol.nelec

    rohf = sector_fci(*integrals(mol, mf.mo_coeff), norb, nelec, ecore)
    lowdin = sector_fci(*integrals(mol, lo.orth_ao(mol, "lowdin")), norb, nelec, ecore)
    values = [*rohf, *lowdin]
    if max(values) - min(values) > AGREEMENT:
        raise RuntimeError(f"{atoms}: FCI energies disagree: {values}")
    return nelec, rohf[1]


def main():
    rows = []
    for system, build, r, charge, multiplicity in SYSTEMS:
        (n_up, n_down), e = energy(build, r, charge, multiplicity)
        rows.append((system, r, charge, multiplicity, n_up, n_down, repr(float(e))))

    with open(HERE / "fci_energies.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "system",
                "geometry_angstrom",
                "charge",
                "multiplicity",
                "n_up",
                "n_down",
                "fci_energy",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
