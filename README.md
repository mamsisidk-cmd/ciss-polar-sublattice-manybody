# Sublattice-Amplified Spin-Orbit Coupling, Thermal Multiplet Collapse, and First-Principles Bounds on Many-Body CISS

**Author:** Yue Yu (`mamsisidk@gmail.com`)

This repository contains the complete, self-contained reproducibility package (exact diagonalization, exact matrix-exponential KMS Redfield dynamics, all-electron PySCF Breit–Pauli SOC parameter extraction, verified JSON datasets, and figure generation scripts) for:

> Y. Yu, *Sublattice-Amplified Spin-Orbit Coupling, Thermal Multiplet Collapse, and First-Principles Bounds on Many-Body Chirality-Induced Spin Selectivity* (2026).

## Repository Structure

```text
├── README.md
├── LICENSE
├── requirements.txt
├── SHA256_MANIFEST.txt
├── scripts/
│   ├── phase_ab_chiesa_thermal.py                  # Chiesa 2024 T=0 benchmarks & 0-300 K thermal collapse
│   ├── phase_c_state_resolved_and_300K_bound.py    # Exact 16-state decomposition & J / dimerization bounds
│   ├── phase_d1_rigorous_audit.py                  # 4/10 CG quintet blockade, KMS precision, 36-pt (J,Gamma) map
│   ├── phase_d2_break_spectral_locking.py          # Frustration, Holstein/Peierls phonons, polar ionic escape
│   ├── phase_e_polar_critical_ciss.py              # 6-way anti-hallucination stress test & dual-bath curves
│   ├── phase_f1_extended_uv_and_mechanism.py       # Extended U+V+Delta shift (Delta_5* = U-2V) & triplet flip
│   ├── fast_expm_redfield.py                       # Exact C-linear superoperator expm propagator (5e-8% vs RK45)
│   ├── phase_f2_pyscf_ab_initio_molecules.py       # PySCF 6-31G* RHF/PBE0 extraction for 3D chiral pi-stacks
│   ├── phase_f3_universal_scaling_and_real_design.py # Universal scaling collapse (lam=0.40 meV) & SW pole audit
│   ├── phase_f4_halogen_chalcogen_design.py        # All-electron def2-SVP halogen series (F -> Cl -> Br)
│   ├── diag_f4_5brpm.py                            # Exact 3D ab initio SOC tensor L_nn + L_nnn diagnostic
│   ├── phase_g1_pyscf_n_pi_extract.py              # 2-orbital (n+pi) PySCF El-Sayed SOC (Formamide_3: 6.58 meV)
│   ├── phase_g2_two_orbital_manybody_ciss.py       # Full-CI 2-orbital Kanamori-Hubbard solver
│   ├── phase_g2_audited.py                         # Strictly audited 2-orbital 0-300 K CISS (zero <Sz>, R vs L)
│   └── generate_figures.py                         # Reproduces Figs. 1-4 (PNG + vector PDF) from results/*.json
├── results/                                        # All 11 verified JSON output files
└── figures/                                        # Publication-grade Figs. 1-4 (300 DPI PNG + vector PDF)
```

## Environment & Reproduction

Tested with Python 3.12.7 (`OMP_NUM_THREADS=1` recommended on Windows):

```bash
pip install -r requirements.txt
```

All scripts in `scripts/` can be run directly (`PYTHONPATH=scripts python scripts/<script>.py`). All verified datasets used to generate the figures and tables are archived in `results/` with 64-character SHA-256 checksums in `SHA256_MANIFEST.txt`.
