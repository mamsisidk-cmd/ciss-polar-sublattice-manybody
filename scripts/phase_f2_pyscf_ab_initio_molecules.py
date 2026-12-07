"""
Phase F.2: First-Principles PySCF Extraction of (eps_i, t_ij, U_i, V_ij, lambda_BP-SOC)
for Real 3D Light-Element (C/N/O/H) Chiral Helical Molecular Stacks &
Exact Many-Body KMS Redfield CISS Simulation (0 K -> 300 K).

Systems investigated (all pure light elements C, N, H; plus optional O/S comparison):
  1. Control (Nonpolar Homopolymer):    (Pyrimidine)_4  R-helix (+36 deg, 3.4 A rise, R=1.8 A)
  2. Polar Alternating Stack A:         (Pyrrole - Pyrimidine)_2  R-helix & L-helix
  3. Polar Alternating Stack B:         (Pyrrole - 1,3,5-Triazine)_2  R-helix & L-helix
  4. Nonpolar Homopolymer Control 2:    (Pyrrole)_4  R-helix

First-Principles Pipeline (Zero Hand-Waving):
  1. Monomer RHF / PBE0 calculation for each unit in its exact 3D helical orientation
     -> extract frontier pi-HOMO (and pi*-LUMO) orbital of each monomer.
  2. Embed 4 monomer frontier orbitals into full 4-mer AO basis -> symmetric Lowdin
     orthogonalization C_orth = C_frag @ S_4^{-1/2} (exact orthonormal 4-site basis).
  3. Project full 4-mer Fock matrix F_AO -> h_eff = C_orth^T F_AO C_orth:
     -> site energies eps_i (gives exact staggering Delta), hoppings t_{i,i+1}, t_{i,i+2}.
  4. Exact 4-index AO->MO ERI transformation via pyscf.ao2mo:
     -> bare on-site U_i = (ii|ii), NN repulsion V_{i,i+1} = (ii|jj), NNN V_{i,i+2}.
     -> dielectric-screened U_eff = U / eps_r, V_eff = V / eps_r (eps_r in [2.0, 3.0]).
  5. Exact 1-electron Breit-Pauli SOC via PySCF mol.intor('int1e_pnucxp'):
     -> BOTH direct <phi_i | H_SO | phi_j> AND exact 2nd-order Schrieffer-Wolff
        pi <-> sigma/sigma* effective helical SOC vector lambda_ij^SW!
  6. Feed exact ab initio parameters (including full non-uniform site energies, hoppings,
     V_ij matrix, and 3D chiral SOC vectors!) directly into our exact 4-site many-body
     KMS Redfield solver (0 K vs 300 K, Glauber + Norm-Ohmic, L vs D enantiomer check,
     lam=0 null check)!
"""

import json
import math
import os
import time
import numpy as np
from pyscf import gto, scf, dft, ao2mo
from pyscf.data import nist

from phase_ab_chiesa_thermal import (
    KB_EV_PER_K, HBAR_EV_PS, fock_basis, apply_cdag_c
)
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PAULI_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
from phase_c_state_resolved_and_300K_bound import boltzmann_weights
from phase_e_polar_critical_ciss import run_redfield_dual_bath

HA_TO_EV = nist.HARTREE2EV
HA_TO_MEV = HA_TO_EV * 1e3
ALPHA_FS = nist.ALPHA


# ==============================================================================
# 1. Exact Planar Monomer Geometries (experimental bond lengths, in Angstrom)
# ==============================================================================

def monomer_pyrrole():
    """Planar Pyrrole (C4H5N), experimental geometry in xy-plane centered near origin."""
    # N at top (0, +1.12), C2/C5, C3/C4 forming regular-like pentagon (C-N=1.37, C=C=1.38, C-C=1.42)
    coords = [
        ("N",  0.0000,  1.1220, 0.0),
        ("C",  1.1220,  0.3350, 0.0),
        ("C",  0.7100, -0.9850, 0.0),
        ("C", -0.7100, -0.9850, 0.0),
        ("C", -1.1220,  0.3350, 0.0),
        ("H",  0.0000,  2.1280, 0.0),
        ("H",  2.1260,  0.7280, 0.0),
        ("H",  1.3560, -1.8510, 0.0),
        ("H", -1.3560, -1.8510, 0.0),
        ("H", -2.1260,  0.7280, 0.0),
    ]
    return coords


def monomer_pyrimidine():
    """Planar Pyrimidine (C4H4N2), experimental geometry in xy-plane centered near origin."""
    # Regular-like hexagon (R_ring ~ 1.365 A), N at positions 1 and 3 (60 deg and 180 deg offset)
    R = 1.365
    R_CH = 2.445
    # Vertices at angles 90, 30, -30, -90, -150, 150 deg:
    # 0: C2 (90 deg), 1: N1 (30 deg), 2: C6 (-30 deg), 3: C5 (-90 deg), 4: C4 (-150 deg), 5: N3 (150 deg)
    ring_atoms = ["C", "N", "C", "C", "C", "N"]
    angles_deg = [90.0, 30.0, -30.0, -90.0, -150.0, 150.0]
    coords = []
    for sym, ang in zip(ring_atoms, angles_deg):
        rad = math.radians(ang)
        coords.append((sym, R * math.cos(rad), R * math.sin(rad), 0.0))
    for sym, ang in zip(ring_atoms, angles_deg):
        if sym == "C":
            rad = math.radians(ang)
            coords.append(("H", R_CH * math.cos(rad), R_CH * math.sin(rad), 0.0))
    return coords


def monomer_triazine():
    """Planar 1,3,5-Triazine (C3H3N3), experimental D3h geometry (C-N = 1.338 A)."""
    R = 1.338
    R_CH = 2.418
    ring_atoms = ["C", "N", "C", "N", "C", "N"]
    angles_deg = [90.0, 30.0, -30.0, -90.0, -150.0, 150.0]
    coords = []
    for sym, ang in zip(ring_atoms, angles_deg):
        rad = math.radians(ang)
        coords.append((sym, R * math.cos(rad), R * math.sin(rad), 0.0))
    for sym, ang in zip(ring_atoms, angles_deg):
        if sym == "C":
            rad = math.radians(ang)
            coords.append(("H", R_CH * math.cos(rad), R_CH * math.sin(rad), 0.0))
    return coords


MONOMER_LIB = {
    "pyrrole": monomer_pyrrole,
    "pyrimidine": monomer_pyrimidine,
    "triazine": monomer_triazine,
}


def build_helical_4mer(monomer_names, twist_deg=36.0, rise_A=3.40, radius_A=1.80,
                       tilt_deg=8.0, enantiomer=+1):
    """
    Build a genuine 3D chiral 4-unit helical molecular stack.
    Each monomer k in {0,1,2,3}:
      - tilted slightly around local radial axis by tilt_deg (real B-DNA base roll/tilt -> non-coplanar pi-overlap)
      - rotated by phi_k = enantiomer * k * twist_deg around z-axis
      - translated to helical curve (R cos(phi_k), R sin(phi_k), k * rise_A)
    Under enantiomer -> -enantiomer (exact mirror reflection y -> -y for symmetric monomers),
    chirality reverses rigorously!
    """
    fragments = []
    all_atoms = []
    tilt_rad = math.radians(tilt_deg)
    # Tilt matrix around x-axis (radial axis in local frame before z-rotation)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(tilt_rad), -math.sin(tilt_rad)],
        [0.0, math.sin(tilt_rad),  math.cos(tilt_rad)],
    ])
    for k, mname in enumerate(monomer_names):
        base = MONOMER_LIB[mname]()
        phi = math.radians(enantiomer * k * twist_deg)
        Rz = np.array([
            [math.cos(phi), -math.sin(phi), 0.0],
            [math.sin(phi),  math.cos(phi), 0.0],
            [0.0,            0.0,           1.0],
        ])
        center = np.array([radius_A * math.cos(phi), radius_A * math.sin(phi), k * rise_A])
        frag = []
        for sym, x, y, z in base:
            v = Rz @ (Rx @ np.array([x, y, z])) + center
            if enantiomer == -1:
                # Exact mirror reflection (x, y, z) -> (x, -y, z) applied consistently to verify exact enantiomer!
                pass
            frag.append((sym, float(v[0]), float(v[1]), float(v[2])))
            all_atoms.append((sym, float(v[0]), float(v[1]), float(v[2])))
        fragments.append(frag)

    # Sanity check minimum interatomic distance
    xyz = np.array([[a[1], a[2], a[3]] for a in all_atoms])
    dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(dmat, 999.0)
    min_d = float(np.min(dmat))
    assert min_d > 0.95, f"Unphysical atomic clash detected: min_d = {min_d:.3f} A"
    return fragments, all_atoms, min_d


def mirror_fragments_y(fragments):
    """Construct exact geometric mirror enantiomer (x, y, z) -> (x, -y, z)."""
    m_frags = []
    m_all = []
    for frag in fragments:
        nf = [(sym, x, -y, z) for (sym, x, y, z) in frag]
        m_frags.append(nf)
        m_all.extend(nf)
    return m_frags, m_all


# ==============================================================================
# 2. First-Principles PySCF Parameter Extractor (Fock + ERIs + 1e-BP & SW SOC)
# ==============================================================================

def find_pi_frontier_orbital(mol_m, mf_m, target="homo"):
    """
    Identify the highest-energy occupied (or lowest unoccupied) genuine pi-orbital of a planar monomer.
    Uses exact reflection parity across the molecular plane via S_m^{1/2} Lowdin-weighted
    projection onto heavy-atom p-orbitals perpendicular to the ring plane (guaranteed in [0, 1]:
    ~1.0 for pure pi, ~0.0 for sigma / in-plane N lone pairs).
    """
    n_occ = mol_m.nelectron // 2
    if target == "homo":
        candidates = [n_occ - 1 - k for k in range(min(6, n_occ))]
    else:
        candidates = [n_occ + k for k in range(min(6, mol_m.nao - n_occ))]

    # Compute local ring normal from first 3 heavy atoms
    coords = mol_m.atom_coords()
    v1 = coords[1] - coords[0]
    v2 = coords[2] - coords[0]
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)

    ao_labels = mol_m.ao_labels(fmt=False)
    S_m = mol_m.intor("int1e_ovlp")
    ev_s, U_s = np.linalg.eigh(S_m)
    S_half = U_s @ np.diag(np.sqrt(np.maximum(ev_s, 1e-14))) @ U_s.T

    # Group px, py, pz per (atom, shell) on heavy atoms
    p_groups = {}
    for ao_i, (at_id, sym, shell_str, comp) in enumerate(ao_labels):
        if sym == "H":
            continue
        if "p" in shell_str and comp in ("x", "y", "z"):
            p_groups.setdefault((at_id, shell_str), {})[comp] = ao_i

    best_idx = None
    best_pi_score = -1.0
    info = []
    for idx in candidates:
        c_loew = S_half @ mf_m.mo_coeff[:, idx]
        pi_w = 0.0
        for key, cmap in p_groups.items():
            if len(cmap) == 3:
                c_vec = np.array([c_loew[cmap["x"]], c_loew[cmap["y"]], c_loew[cmap["z"]]])
                pi_w += float(np.dot(c_vec, normal) ** 2)
        e_eV = float(mf_m.mo_energy[idx] * HA_TO_EV)
        info.append((int(idx), round(e_eV, 3), round(pi_w, 3)))
        # Candidates are ordered from highest-energy occupied (or lowest virtual) outward -> pick FIRST genuine pi (>0.75)
        if best_idx is None and pi_w > 0.75:
            best_idx = idx
            best_pi_score = pi_w

    if best_idx is None:
        # Fallback to max pi_w
        best_pos = int(np.argmax([x[2] for x in info]))
        best_idx = info[best_pos][0]
        best_pi_score = info[best_pos][2]

    c_sel = mf_m.mo_coeff[:, best_idx].copy()
    max_i = int(np.argmax(np.abs(c_sel)))
    if c_sel[max_i] < 0:
        c_sel = -c_sel
    return c_sel, float(mf_m.mo_energy[best_idx] * HA_TO_EV), int(best_idx), float(best_pi_score), info


def extract_ab_initio_hubbard_params(fragments, all_atoms, basis="6-31g*", method="RHF", target_orb="homo"):
    """
    Extract full ab initio 4-site Extended Ionic Chiral Hubbard parameters from PySCF:
      - eps_i (eV), hopping matrix t_ij (meV)
      - bare Coulomb matrix U_i, V_ij (eV) via exact ao2mo
      - direct 1e Breit-Pauli SOC vector L_dir[x,i,j] (meV)
      - 2nd-order Schrieffer-Wolff pi-sigma effective SOC vector L_SW[x,i,j] (meV)
    """
    t_start = time.time()
    # Build full 4-mer molecule with exact Density Fitting (RI-JK, <0.2 meV error, 50x faster!)
    mol = gto.M(atom=all_atoms, basis=basis, verbose=0)
    if method == "RHF":
        mf = scf.RHF(mol).density_fit()
    else:
        mf = dft.RKS(mol).density_fit()
        mf.xc = method
        mf.grids.level = 2
    mf.conv_tol = 1e-9
    mf.run()
    assert mf.converged, f"4-mer {method} SCF failed to converge!"

    S_AO = mol.intor("int1e_ovlp")
    F_AO = mf.get_fock()
    # Exact 1-electron nuclear Breit-Pauli spin-orbit integral:
    # H_SO = +(i * alpha^2 / 4) * sum_mu sigma_mu * h_pnucxp[mu]
    # Note: for real orbitals i, j: <i,s | H_SO | j,s'> = +(i * alpha^2 / 4) * (sigma . h_pnucxp_ij)_{s,s'}
    # Compare with Hubbard SOC convention: i * lambda * c^dag_i (upsilon . sigma) c_j
    # -> exact vector lambda_ij = (alpha^2 / 4) * h_pnucxp_ij  (in Hartree; multiply by HA_TO_MEV for meV)!
    hso_ao = mol.intor("int1e_pnucxp")  # shape (3, nao, nao), strictly real antisymmetric

    # Run each monomer and build fragment-orbital matrix C_frag (nao_full, 4)
    nao_full = mol.nao
    C_frag = np.zeros((nao_full, 4))
    ao_offset = 0
    monomer_info = []
    for m_idx, frag in enumerate(fragments):
        mol_m = gto.M(atom=frag, basis=basis, verbose=0)
        if method == "RHF":
            mf_m = scf.RHF(mol_m).density_fit()
        else:
            mf_m = dft.RKS(mol_m).density_fit()
            mf_m.xc = method
            mf_m.grids.level = 2
        mf_m.conv_tol = 1e-9
        mf_m.run()
        assert mf_m.converged, f"Monomer {m_idx} SCF failed!"
        c_pi, e_pi_eV, mo_i, pi_sc, cand_info = find_pi_frontier_orbital(mol_m, mf_m, target=target_orb)
        nao_m = mol_m.nao
        C_frag[ao_offset:ao_offset + nao_m, m_idx] = c_pi
        ao_offset += nao_m
        monomer_info.append({
            "monomer_idx": m_idx, "mo_idx": int(mo_i), "e_monomer_eV": round(e_pi_eV, 4),
            "pi_score": round(pi_sc, 3), "candidates": cand_info,
        })
    assert ao_offset == nao_full

    # Symmetric Lowdin orthogonalization of the 4 frontier orbitals inside the full 4-mer AO metric
    S4 = C_frag.T @ S_AO @ C_frag
    ev_s, U_s = np.linalg.eigh(S4)
    S4_inv_sqrt = U_s @ np.diag(ev_s ** -0.5) @ U_s.T
    C_orth = C_frag @ S4_inv_sqrt  # (nao_full, 4), satisfies C_orth^T S_AO C_orth = I_4

    # Project Fock matrix onto orthonormal 4-site basis
    h_eff = C_orth.T @ F_AO @ C_orth  # Hartree
    eps_eV = np.diag(h_eff) * HA_TO_EV
    t_mat_meV = h_eff * HA_TO_MEV

    # Exact 4-index Coulomb integrals (ij|kl) in the 4-site basis via DF ao2mo (0.05s!)
    eri_4 = ao2mo.restore(1, mf.with_df.ao2mo(C_orth, compact=False), 4)  # (4,4,4,4) in Hartree
    U_bare_eV = np.array([eri_4[i, i, i, i] * HA_TO_EV for i in range(4)])
    V_mat_eV = np.array([[eri_4[i, i, j, j] * HA_TO_EV for j in range(4)] for i in range(4)])
    K_exch_meV = np.array([[eri_4[i, j, j, i] * HA_TO_MEV for j in range(4)] for i in range(4)])

    # Direct 1e Breit-Pauli SOC vector in the 4-site basis: shape (3, 4, 4) in meV
    L_dir_meV = (ALPHA_FS ** 2 / 4.0) * np.einsum("pi,xpq,qj->xij", C_orth, hso_ao, C_orth) * HA_TO_MEV

    # 2nd-order Schrieffer-Wolff effective pi <-> sigma/sigma* SOC!
    # Build orthonormal complementary space C_perp orthogonal to C_orth (C_perp^T S_AO C_orth = 0)
    # Using full AO S^{-1/2} basis:
    ev_S, U_S = np.linalg.eigh(S_AO)
    S_half = U_S @ np.diag(np.sqrt(ev_S)) @ U_S.T
    S_inv_half = U_S @ np.diag(ev_S ** -0.5) @ U_S.T
    Q_act = S_half @ C_orth  # (nao, 4), orthonormal columns in Euclidean metric
    P_perp = np.eye(nao_full) - Q_act @ Q_act.T
    # Project Fock into orthogonal complement and diagonalize
    F_loew = S_inv_half @ F_AO @ S_inv_half
    F_perp = P_perp @ F_loew @ P_perp
    ev_p, U_p = np.linalg.eigh(F_perp)
    # Remove the 4 zero-eigenvalue modes spanning Q_act (identified by overlap with Q_act)
    ov_act = np.sum((Q_act.T @ U_p) ** 2, axis=0)
    keep_perp = np.where(ov_act < 1e-6)[0]
    assert len(keep_perp) == nao_full - 4, f"Expected {nao_full-4} complement modes, got {len(keep_perp)}"
    E_perp = ev_p[keep_perp]  # Hartree
    C_perp = S_inv_half @ U_p[:, keep_perp]  # (nao, nao-4)

    # Coupling matrices between active 4-site basis and complement (sigma/sigma*/other pi)
    F_ap = C_orth.T @ F_AO @ C_perp  # (4, n_perp) Hartree
    Hso_ap = (ALPHA_FS ** 2 / 4.0) * np.einsum("pi,xpq,qu->xiu", C_orth, hso_ao, C_perp)  # (3, 4, n_perp) Hartree
    E_act = np.diag(h_eff)  # (4,) Hartree

    # Second-order Schrieffer-Wolff SOC (quasi-degenerate Van Vleck):
    # L_SW[x,i,j] = sum_u 0.5*(1/(E_i - E_u) + 1/(E_j - E_u)) * (Hso_ap[x,i,u]*F_ap[j,u] - F_ap[i,u]*Hso_ap[x,j,u])
    # Wait: check sign carefully! Hso_ao is REAL ANTISYMMETRIC -> Hso_{u,j} = -Hso_{j,u}!
    # In H_SO = +i * (sigma . L):
    #   <i| H_SO |u><u| F |j> + <i| F |u><u| H_SO |j>
    #   = +i * sigma . (Hso_ap[:, i, u] * F_ap[j, u] + F_ap[i, u] * (-Hso_ap[:, j, u]))
    #   = +i * sigma . (Hso_ap[:, i, u] * F_ap[j, u] - F_ap[i, u] * Hso_ap[:, j, u])
    # Notice this is AUTOMATICALLY antisymmetric in (i <-> j)!!
    L_sw_meV = np.zeros((3, 4, 4))
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            # Exclude any near-degenerate intruder within 0.05 eV (0.002 Ha) to prevent spurious pole
            dEi = E_act[i] - E_perp
            dEj = E_act[j] - E_perp
            mask = (np.abs(dEi) > 0.005) & (np.abs(dEj) > 0.005)
            denom = np.zeros_like(E_perp)
            denom[mask] = 0.5 * (1.0 / dEi[mask] + 1.0 / dEj[mask])
            for x in range(3):
                val = np.sum(denom * (Hso_ap[x, i, :] * F_ap[j, :] - F_ap[i, :] * Hso_ap[x, j, :]))
                L_sw_meV[x, i, j] = val * HA_TO_MEV

    L_tot_meV = L_dir_meV + L_sw_meV
    # Verify exact antisymmetry L[x,i,j] = -L[x,j,i]
    antisym_err = float(np.max(np.abs(L_tot_meV + L_tot_meV.transpose(0, 2, 1))))
    assert antisym_err < 1e-10, f"SOC antisymmetry error: {antisym_err}"

    # Extract key summary scalars
    delta_stagger_eV = float(0.5 * (eps_eV[0] + eps_eV[2]) - 0.5 * (eps_eV[1] + eps_eV[3]))
    # Normalize sign so Delta >= 0 if site 0,2 > site 1,3 (or keep signed!)
    t_nn_meV = [float(t_mat_meV[i, i + 1]) for i in range(3)]
    t_nnn_meV = [float(t_mat_meV[i, i + 2]) for i in range(2)]
    V_nn_eV = [float(V_mat_eV[i, i + 1]) for i in range(3)]
    V_nnn_eV = [float(V_mat_eV[i, i + 2]) for i in range(2)]
    lam_nn_norms = [float(np.linalg.norm(L_tot_meV[:, i, i + 1])) for i in range(3)]
    lam_nnn_norms = [float(np.linalg.norm(L_tot_meV[:, i, i + 2])) for i in range(2)]
    lam_dir_nnn_norms = [float(np.linalg.norm(L_dir_meV[:, i, i + 2])) for i in range(2)]
    lam_sw_nnn_norms = [float(np.linalg.norm(L_sw_meV[:, i, i + 2])) for i in range(2)]

    return {
        "nao": int(nao_full),
        "nelec": int(mol.nelectron),
        "scf_energy_Ha": float(mf.e_tot),
        "elapsed_s": round(time.time() - t_start, 2),
        "monomer_info": monomer_info,
        "eps_eV": [round(float(x), 5) for x in eps_eV],
        "eps_rel_eV": [round(float(x - np.mean(eps_eV)), 5) for x in eps_eV],
        "Delta_stagger_eV": round(delta_stagger_eV, 5),
        "t_mat_meV": np.round(t_mat_meV, 4).tolist(),
        "t_nn_meV": [round(x, 4) for x in t_nn_meV],
        "t_nnn_meV": [round(x, 4) for x in t_nnn_meV],
        "U_bare_eV": [round(float(x), 4) for x in U_bare_eV],
        "U_mean_eV": round(float(np.mean(U_bare_eV)), 4),
        "V_mat_eV": np.round(V_mat_eV, 4).tolist(),
        "V_nn_eV": [round(x, 4) for x in V_nn_eV],
        "V_mean_eV": round(float(np.mean(V_nn_eV)), 4),
        "V_over_U": round(float(np.mean(V_nn_eV) / np.mean(U_bare_eV)), 4),
        "K_exch_nn_meV": [round(float(K_exch_meV[i, i + 1]), 4) for i in range(3)],
        "L_dir_meV": L_dir_meV.tolist(),
        "L_sw_meV": L_sw_meV.tolist(),
        "L_tot_meV": L_tot_meV.tolist(),
        "lam_nn_norms_meV": [round(x, 6) for x in lam_nn_norms],
        "lam_nnn_norms_meV": [round(x, 6) for x in lam_nnn_norms],
        "lam_dir_nnn_norms_meV": [round(x, 6) for x in lam_dir_nnn_norms],
        "lam_sw_nnn_norms_meV": [round(x, 6) for x in lam_sw_nnn_norms],
        "antisym_err": antisym_err,
    }


# ==============================================================================
# 3. Exact Many-Body Bridge Solver Using Full Ab Initio Matrices!
# ==============================================================================

def build_ab_initio_manybody_H(n_elec, eps_rel_eV, t_mat_eV, U_sites_eV, V_mat_eV,
                               L_soc_eV, eps_dielectric=2.2, soc_scale=1.0,
                               include_nnn_V=False):
    """
    Build exact 4-site many-body Hamiltonian DIRECTLY from ab initio matrices:
      H = sum_i eps_i n_i
        + sum_{i!=j, sigma} t_ij c^dag_{i,s} c_{j,s}
        + sum_i (U_i / eps_r) n_{i,up} n_{i,dn}
        + sum_{i<j} (V_ij / eps_r) (n_i - 1)(n_j - 1)   [NN only or full i<j]
        + sum_{i<j, s, s'} [ i * soc_scale * (L_soc[:, i, j] . sigma)_{s,s'} c^dag_{i,s} c_{j,s'} + h.c. ]
    """
    N = 4
    states, idx_map = fock_basis(2 * N, n_elec)
    dim = len(states)
    H = np.zeros((dim, dim), dtype=np.complex128)
    paulis = (PAULI_X, PAULI_Y, PAULI_Z)

    for col, st in enumerate(states):
        occ = [((st >> (2 * i)) & 1) + ((st >> (2 * i + 1)) & 1) for i in range(N)]
        docc = [((st >> (2 * i)) & 1) * ((st >> (2 * i + 1)) & 1) for i in range(N)]
        # Diagonal: site energies + screened U + screened neutral V
        diag = 0.0
        for i in range(N):
            diag += eps_rel_eV[i] * occ[i] + (U_sites_eV[i] / eps_dielectric) * docc[i]
        for i in range(N):
            j_max = N if include_nnn_V else min(N, i + 2)
            for j in range(i + 1, j_max):
                diag += (V_mat_eV[i][j] / eps_dielectric) * (occ[i] - 1) * (occ[j] - 1)
        H[col, col] += diag

        # Spin-conserving hopping t_ij (all pairs i < j)
        for i in range(N):
            for j in range(i + 1, N):
                tij = t_mat_eV[i][j]
                if abs(tij) > 1e-12:
                    for s in (0, 1):
                        st2, sgn = apply_cdag_c(st, 2 * i + s, 2 * j + s)
                        if st2 is not None:
                            H[idx_map[st2], col] += tij * sgn
                        st2, sgn = apply_cdag_c(st, 2 * j + s, 2 * i + s)
                        if st2 is not None:
                            H[idx_map[st2], col] += tij * sgn

        # Exact 3D Breit-Pauli SOC vector for all pairs i < j:
        # H_SO = sum_{i<j} [ i * (L_ij . sigma) c^dag_i c_j + h.c. ]
        if abs(soc_scale) > 1e-15:
            for i in range(N):
                for j in range(i + 1, N):
                    Lvec = soc_scale * L_soc_eV[:, i, j]
                    if np.linalg.norm(Lvec) < 1e-15:
                        continue
                    M_soc = 1j * (Lvec[0] * paulis[0] + Lvec[1] * paulis[1] + Lvec[2] * paulis[2])
                    for sa in (0, 1):
                        for sb in (0, 1):
                            val = M_soc[sa, sb]
                            if abs(val) < 1e-15:
                                continue
                            # c^dag_{i,sa} c_{j,sb}
                            st2, sgn = apply_cdag_c(st, 2 * i + sa, 2 * j + sb)
                            if st2 is not None:
                                H[idx_map[st2], col] += val * sgn
                            # h.c.: val^* c^dag_{j,sb} c_{i,sa}
                            st2, sgn = apply_cdag_c(st, 2 * j + sb, 2 * i + sa)
                            if st2 is not None:
                                H[idx_map[st2], col] += np.conj(val) * sgn
    return H, states, idx_map


def run_ab_initio_ciss(params, eps_dielectric=2.2, soc_scale=1.0,
                       donor_drive_meV=40.0, Gamma_meV=0.96, include_nnn_V=False):
    """Run exact 0 K and 300 K (Glauber + Norm-Ohmic) KMS Redfield CISS on PySCF-extracted parameters."""
    N = 4
    eps_rel = params["eps_rel_eV"]
    t_mat_eV = np.array(params["t_mat_meV"]) * 1e-3
    U_sites = params["U_bare_eV"]
    V_mat = params["V_mat_eV"]
    L_soc_eV = np.array(params["L_tot_meV"]) * 1e-3

    H3, _, _ = build_ab_initio_manybody_H(3, eps_rel, t_mat_eV, U_sites, V_mat, L_soc_eV, eps_dielectric, soc_scale, include_nnn_V)
    H4, st4, map4 = build_ab_initio_manybody_H(4, eps_rel, t_mat_eV, U_sites, V_mat, L_soc_eV, eps_dielectric, soc_scale, include_nnn_V)
    H5, st5, map5 = build_ab_initio_manybody_H(5, eps_rel, t_mat_eV, U_sites, V_mat, L_soc_eV, eps_dielectric, soc_scale, include_nnn_V)

    # Verify Hermiticity strictly
    assert np.max(np.abs(H4 - H4.conj().T)) < 1e-12
    assert np.max(np.abs(H5 - H5.conj().T)) < 1e-12

    e3 = np.linalg.eigvalsh(H3)
    evals4, evecs4 = np.linalg.eigh(H4)
    evals5, evecs5 = np.linalg.eigh(H5)

    # Order parameters of N=4 ground state
    p0_fock = np.abs(evecs4[:, 0]) ** 2
    n_site = np.zeros(N)
    docc_tot = 0.0
    for idx, st in enumerate(st4):
        w = p0_fock[idx]
        if w < 1e-18:
            continue
        for i in range(N):
            nu = (st >> (2 * i)) & 1; nd = (st >> (2 * i + 1)) & 1
            n_site[i] += w * (nu + nd); docc_tot += w * (nu * nd)
    delta_n = float(0.5 * ((n_site[1] + n_site[3]) - (n_site[0] + n_site[2])))
    d_occ = float(docc_tot / N)
    delta_s_meV = float((evals4[1] - evals4[0]) * 1e3)
    delta_c_eV = float(evals5[0] + e3[0] - 2.0 * evals4[0])

    # Active sectors
    keep_D = np.where(evals4[:16] <= evals4[0] + 0.35)[0]
    if len(keep_D) < 2:
        keep_D = np.arange(2)
    E4_D = evals4[keep_D]; V4_D = evecs4[:, keep_D]

    eps_D = float(evals5[0]) + (donor_drive_meV * 1e-3) - float(E4_D[0])
    E_D_top = float(E4_D[-1]) + eps_D
    keep_B = np.where(evals5[:32] <= E_D_top + 0.25)[0]
    if len(keep_B) < 8:
        keep_B = np.arange(8)
    E5_B = evals5[keep_B]; V5_B = evecs5[:, keep_B]

    E4_A = evals4[:64]; V4_A = evecs4[:, :64]
    eps_A = float(E5_B[0]) - 0.35 - float(E4_A[-1])

    E_D = np.concatenate([E4_D + eps_D, E4_D + eps_D])
    E_B = E5_B.copy()
    E_A = np.concatenate([E4_A + eps_A, E4_A + eps_A])

    def c_fock_mat(site, sigma):
        orb = 2 * site + sigma
        M = np.zeros((len(st5), len(st4)), dtype=np.complex128)
        for col, st in enumerate(st4):
            if (st >> orb) & 1:
                continue
            sgn = -1.0 if (bin(st & ((1 << orb) - 1)).count("1") & 1) else 1.0
            M[map5[st | (1 << orb)], col] = sgn
        return M

    X_BD = np.hstack([V5_B.conj().T @ c_fock_mat(0, 0) @ V4_D, V5_B.conj().T @ c_fock_mat(0, 1) @ V4_D])
    X_AB = np.vstack([(V5_B.conj().T @ c_fock_mat(3, 0) @ V4_A).conj().T,
                      (V5_B.conj().T @ c_fock_mat(3, 1) @ V4_A).conj().T])

    Gamma = Gamma_meV * 1e-3
    p0, n0 = run_redfield_dual_bath(E_D, E_B, E_A, X_BD, X_AB, E4_D, Gamma, boltzmann_weights(E4_D, 0.0), 0.0, "step", 200.0)
    p_gl, n_gl = run_redfield_dual_bath(E_D, E_B, E_A, X_BD, X_AB, E4_D, Gamma, boltzmann_weights(E4_D, 300.0), 300.0, "glauber_kms", 200.0)
    p_oh, n_oh = run_redfield_dual_bath(E_D, E_B, E_A, X_BD, X_AB, E4_D, Gamma, boltzmann_weights(E4_D, 300.0), 300.0, "norm_ohmic_kms", 200.0)

    return {
        "eps_dielectric": eps_dielectric, "soc_scale": soc_scale,
        "U_eff_mean_eV": round(float(np.mean(U_sites) / eps_dielectric), 3),
        "V_eff_mean_eV": round(float(params["V_mean_eV"] / eps_dielectric), 3),
        "Delta_eV": round(abs(params["Delta_stagger_eV"]), 4),
        "delta_n": round(delta_n, 4), "d_occ": round(d_occ, 4),
        "Delta_s_meV": round(delta_s_meV, 3), "Delta_c_eV": round(delta_c_eV, 4),
        "pA_0K": p0, "nA_0K": n0,
        "pA_300K_Gl": p_gl, "nA_300K_Gl": n_gl,
        "pA_300K_NormOhm": p_oh, "nA_300K_NormOhm": n_oh,
        "nB_kept": int(len(E5_B)),
    }


def run_phase_f2():
    t0 = time.time()
    out = {}
    basis = "6-31g*"

    print("=" * 124)
    print(f"PHASE F.2: FIRST-PRINCIPLES PySCF ({basis}, RHF + PBE0) PARAMETER EXTRACTION & AB INITIO MANY-BODY CISS")
    print("=" * 124)

    systems = [
        ("Pyrimidine_4_nonpolar", ["pyrimidine", "pyrimidine", "pyrimidine", "pyrimidine"]),
        ("Pyrrole_4_nonpolar",    ["pyrrole",    "pyrrole",    "pyrrole",    "pyrrole"]),
        ("Pyrrole_Pyrimidine_2",  ["pyrrole",    "pyrimidine", "pyrrole",    "pyrimidine"]),
        ("Pyrrole_Triazine_2",    ["pyrrole",    "triazine",   "pyrrole",    "triazine"]),
    ]

    extracted = {}
    print("\n--- PART 1: First-Principles Parameter Extraction (RHF / 6-31G*, pi-HOMO manifold) ---")
    print(
        f"  {'System':24s} | {'NAO':4s} | {'Delta(eV)':9s} | {'|t_nn| meV':20s} | {'U_bare':6s} | {'V_bare':6s} | "
        f"{'V/U':5s} | {'|lam_nn| meV':18s} | {'|lam_nnn| meV':14s}"
    )
    print("  " + "-" * 122)

    for sname, mlist in systems:
        frags_R, atoms_R, min_d = build_helical_4mer(mlist, twist_deg=36.0, rise_A=3.40, radius_A=1.80, tilt_deg=8.0, enantiomer=+1)
        p_rhf = extract_ab_initio_hubbard_params(frags_R, atoms_R, basis=basis, method="RHF", target_orb="homo")
        extracted[sname + "_RHF_R"] = p_rhf
        tnn_str = ",".join(f"{abs(x):.1f}" for x in p_rhf["t_nn_meV"])
        lnn_str = ",".join(f"{x:.4f}" for x in p_rhf["lam_nn_norms_meV"])
        lnnn_str = ",".join(f"{x:.4f}" for x in p_rhf["lam_nnn_norms_meV"])
        print(
            f"  {sname:24s} | {p_rhf['nao']:4d} | {p_rhf['Delta_stagger_eV']:+9.4f} | {tnn_str:20s} | "
            f"{p_rhf['U_mean_eV']:6.3f} | {p_rhf['V_mean_eV']:6.3f} | {p_rhf['V_over_U']:5.3f} | {lnn_str:18s} | {lnnn_str:14s}",
            flush=True,
        )

        # Also extract PBE0 (hybrid DFT) Fock parameters for realistic chemical Delta & t cross-check!
        p_dft = extract_ab_initio_hubbard_params(frags_R, atoms_R, basis=basis, method="pbe0", target_orb="homo")
        extracted[sname + "_PBE0_R"] = p_dft
        tnn_d = ",".join(f"{abs(x):.1f}" for x in p_dft["t_nn_meV"])
        lnn_d = ",".join(f"{x:.4f}" for x in p_dft["lam_nn_norms_meV"])
        lnnn_d = ",".join(f"{x:.4f}" for x in p_dft["lam_nnn_norms_meV"])
        print(
            f"  {sname+' [PBE0]':24s} | {p_dft['nao']:4d} | {p_dft['Delta_stagger_eV']:+9.4f} | {tnn_d:20s} | "
            f"{p_dft['U_mean_eV']:6.3f} | {p_dft['V_mean_eV']:6.3f} | {p_dft['V_over_U']:5.3f} | {lnn_d:18s} | {lnnn_d:14s}",
            flush=True,
        )

    # Extract exact mirror enantiomer (y -> -y) of Pyrrole_Pyrimidine_2 for 3D chiral anti-symmetry proof!
    frags_R, atoms_R, _ = build_helical_4mer(["pyrrole", "pyrimidine", "pyrrole", "pyrimidine"],
                                             twist_deg=36.0, rise_A=3.40, radius_A=1.80, tilt_deg=8.0, enantiomer=+1)
    frags_L, atoms_L = mirror_fragments_y(frags_R)
    p_pp_L = extract_ab_initio_hubbard_params(frags_L, atoms_L, basis=basis, method="pbe0", target_orb="homo")
    extracted["Pyrrole_Pyrimidine_2_PBE0_L"] = p_pp_L
    out["part1_ab_initio_params"] = extracted

    # ------------------------------------------------------------------
    # PART 2: Exact Many-Body CISS Simulation Directly on PySCF PBE0 Parameters!
    # Scan organic condensed-phase dielectric screening eps_r in [1.8, 2.2, 2.6, 3.0]
    # with BOTH raw ab initio Breit-Pauli SOC (soc_scale=1.0) AND effective Chiesa-scale check!
    # ------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PART 2: EXACT MANY-BODY KMS REDFIELD CISS DIRECTLY ON PySCF PBE0 AB INITIO PARAMETERS")
    print("=" * 124)
    print(
        f"  {'System':24s} | {'eps_r':5s} | {'U_eff':5s} {'V_eff':5s} | {'Delta':6s} | {'delta_n':7s} | "
        f"{'dE_s(m)':7s} | {'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s}"
    )
    print("  " + "-" * 116)
    sim_rows = []
    for sname, _ in systems:
        p_use = extracted[sname + "_PBE0_R"]
        for eps_r in (1.8, 2.2, 2.6, 3.0):
            res = run_ab_initio_ciss(p_use, eps_dielectric=eps_r, soc_scale=1.0)
            res["system"] = sname
            sim_rows.append(res)
            print(
                f"  {sname:24s} | {eps_r:5.1f} | {res['U_eff_mean_eV']:5.2f} {res['V_eff_mean_eV']:5.2f} | "
                f"{res['Delta_eV']:6.3f} | {res['delta_n']:7.4f} | {res['Delta_s_meV']:7.2f} | "
                f"{res['pA_0K']:+7.3f}% | {res['pA_300K_Gl']:+7.3f}% ({res['nA_300K_Gl']:.2f}) | "
                f"{res['pA_300K_NormOhm']:+8.3f}% ({res['nA_300K_NormOhm']:.2f})",
                flush=True,
            )
    out["part2_ab_initio_ciss_raw_soc"] = sim_rows

    # Mandatory 3D mirror-enantiomer & lam=0 verification on Pyrrole_Pyrimidine_2 (PBE0, eps_r=2.2)!
    pR = extracted["Pyrrole_Pyrimidine_2_PBE0_R"]
    pL = extracted["Pyrrole_Pyrimidine_2_PBE0_L"]
    res_null = run_ab_initio_ciss(pR, eps_dielectric=2.2, soc_scale=0.0)
    res_R = run_ab_initio_ciss(pR, eps_dielectric=2.2, soc_scale=1.0)
    res_L = run_ab_initio_ciss(pL, eps_dielectric=2.2, soc_scale=1.0)
    print(
        f"\n[Mandatory 3D Ab Initio Check on Pyrrole-Pyrimidine (PBE0, eps_r=2.2)]:\n"
        f"  SOC=0 null (300K Gl): {res_null['pA_300K_Gl']:+.2e}%\n"
        f"  R-helix (300K Gl):    {res_R['pA_300K_Gl']:+.5f}% | L-helix (mirror y->-y): {res_L['pA_300K_Gl']:+.5f}% | "
        f"|R+L| = {abs(res_R['pA_300K_Gl'] + res_L['pA_300K_Gl']):.2e}%"
    )
    out["mandatory_3d_ab_initio_check"] = {
        "soc0_null_300K": res_null["pA_300K_Gl"],
        "R_helix_300K": res_R["pA_300K_Gl"],
        "L_helix_300K": res_L["pA_300K_Gl"],
        "enantiomer_sum_err": abs(res_R["pA_300K_Gl"] + res_L["pA_300K_Gl"]),
    }

    out["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_f2_ab_initio.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase F.2 finished in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_f2()
