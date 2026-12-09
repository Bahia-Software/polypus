# Molecule / STO-3G reference data

External reference for `chemistry::Molecule` of `polypus-physics`: FCI
energies of small H/He systems with a charge and a spin multiplicity,
generated outside Polypus with PySCF. The tests in
`crates/polypus-physics/tests/molecule_reference.rs` compare against this
file; nothing in the crate reads it at runtime.

## Files

| File | Content |
|---|---|
| `fci_energies.csv` | `system, geometry_angstrom, charge, multiplicity, n_up, n_down, fci_energy`. |
| `generate.py` | The script that writes it. |
| `requirements.txt` | The exact package versions used (Python 3.11). |

Systems:

- `h`, `he`: a single H atom (doublet) and a single He atom (singlet) at the
  origin; their `geometry_angstrom` is `0`.
- `h2`: `H (0, 0, 0)`, `H (0, 0, R)`. H₂⁺ (charge 1, multiplicity 2) at 0.5,
  0.75, 1.0, 1.5, 2.0 and 3.0 Å; the H₂ triplet (charge 0, multiplicity 3)
  at 0.7414, 1.5 and 3.0 Å.
- `heh`: `He (0, 0, 0)`, `H (0, 0, R)`. HeH⁺ (charge 1, singlet) at 0.772
  and 1.5 Å.
- `h3_linear`: `H (0, 0, −R)`, `H (0, 0, 0)`, `H (0, 0, R)`. Linear H₃⁺
  (charge 1, singlet) at 0.8 and 1.2 Å.
- `h3_triangle`: `H (0, 0, 0)`, `H (R, 0, 0)`, `H (R/2, R√3/2, 0)`.
  Equilateral H₃⁺ (charge 1, singlet) at 0.87 and 1.2 Å; its overlap matrix
  has a degenerate pair of eigenvalues.

## Conventions

- Basis `sto-3g` (PySCF's data for H and He, the same exponents and
  contraction coefficients as `chemistry::sto3g`); all electrons.
- Energies in hartree; geometries in ångström. The coordinates are
  converted to bohr with polypus-physics's Bohr radius
  (`BOHR_RADIUS_ANGSTROM`, CODATA 2018) and passed to PySCF in bohr.
- The sector is `n_up − n_down = multiplicity − 1` (PySCF's `spin`), the
  high-spin component. `fci_energy` is the lowest eigenvalue of that sector:
  a state of total spin `S ≥ (multiplicity − 1)/2`.
- Each energy is computed four ways that must agree within 1e-10:
  `pyscf.fci.direct_spin1` (Davidson) and a dense diagonalization of the
  whole sector (`direct_spin1.pspace`), each over ROHF orbitals and over
  Löwdin orbitals (`pyscf.lo.orth_ao(mol, "lowdin")`), the basis `Molecule`
  uses. The CSV holds the dense one over ROHF orbitals.

## Regenerating

```sh
python -m venv env
env/bin/pip install -r requirements.txt
env/bin/python generate.py
```

The energies are reproducible to within 1e-10.
