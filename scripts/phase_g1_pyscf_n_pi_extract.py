"""
Phase G.1: First-Principles PySCF (def2-SVP / PBE0+DF) 2-Orbital (n + pi) Extraction
for Pure Light-Element (C/N/O/H) 3D Chiral Helices — ZERO Schrieffer-Wolff Perturbation!

Directly extracts the exact 6-orbital (3 sites x {n, pi}) ab initio Kanamori-Hubbard +
direct 1-electron Breit-Pauli El-Sayed SOC Hamiltonian for:
  1. (Formamide)_3  [HCONH2, pure C/N/O/H alpha-helical peptide backbone model! O 2p xi ~ 19-28 meV]
  2. (Pyrimidine)_3 [C4H4N2, pure C/N/H B-DNA helical aza-ring model! N 2p xi ~ 9-12 meV]
  3. (Formamide)_3_L [exact 3D mirror y -> -y enantiomer for symmetry proof]
  4. (Pyrimidine)_3_L [exact 3D mirror y -> -y enantiomer]

Outputs:
  - Exact 6x6 Fock matrix h_eff (site energies eps_n, eps_pi, n-pi gap, chiral t_{n,pi}!)
  - Exact DIRECT 1e Breit-Pauli SOC vector L_dir[x, 6, 6] (on-site El-Sayed <n_i|H_SO|pi_i>!)
  - Exact 4-index Coulomb tensor (U_n, U_pi, U'_npi, and ab initio Hund's exchange J_H = (n pi | pi n)!)
"""

import gc
import json
import math
import os
import time
import numpy as np
from pyscf import gto, dft, ao2mo
from pyscf.data import nist

from phase_f2_pyscf_ab_initio_molecules import monomer_pyrimidine, mirror_fragments_y

HA_TO_EV = nist.HARTREE2EV
HA_TO_MEV = HA_TO_EV * 1e3
ALPHA_FS = nist.ALPHA


def monomer_formamide():
    """Planar Formamide (HCONH2, C/N/O/H peptide bond unit) in xy-plane, centered near C."""
    # Experimental microwave geometry: C=O 1.219 A, C-N 1.352 A, C-H 1.098 A, N-H 1.002 A
    return [
        ("C",  0.0000,  0.0000, 0.0),
        ("O",  1.2190,  0.0000, 0.0),
        ("N", -0.6760,  1.1709, 0.0),
        ("H", -0.5490, -0.9509, 0.0),
        ("H", -1.6780,  1.1709, 0.0),
        ("H", -0.1750,  2.0386, 0.0),
    ]


def build_helical_3mer(monomer_fn, twist_deg, rise_A, radius_A, tilt_deg):
    fragments = []
    all_atoms = []
    tilt_rad = math.radians(tilt_deg)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(tilt_rad), -math.sin(tilt_rad)],
        [0.0, math.sin(tilt_rad),  math.cos(tilt_rad)],
    ])
    for k in range(3):
        base = monomer_fn()
        phi = math.radians(k * twist_deg)
        Rz = np.array([
            [math.cos(phi), -math.sin(phi), 0.0],
            [math.sin(phi),  math.cos(phi), 0.0],
            [0.0,            0.0,           1.0],
        ])
        center = np.array([radius_A * math.cos(phi), radius_A * math.sin(phi), k * rise_A])
        frag = []
        for sym, x, y, z in base:
            v = Rz @ (Rx @ np.array([x, y, z])) + center
            frag.append((sym, float(v[0]), float(v[1]), float(v[2])))
            all_atoms.append((sym, float(v[0]), float(v[1]), float(v[2])))
        fragments.append(frag)
    xyz = np.array([[a[1], a[2], a[3]] for a in all_atoms])
    dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(dmat, 999.0)
    min_d = float(np.min(dmat))
    assert min_d > 0.95, f"Atomic clash: min_d = {min_d:.3f} A"
    return fragments, all_atoms, min_d


def find_n_and_pi_orbitals(mol_m, mf_m):
    """
    Identify the highest occupied genuine pi-orbital (pi_w > 0.75) AND the highest occupied
    in-plane lone-pair n-orbital (pi_w < 0.15) of a planar monomer.
    """
    n_occ = mol_m.nelectron // 2
    coords = mol_m.atom_coords()
    v1 = coords[1] - coords[0]
    v2 = coords[2] - coords[0]
    normal = np.cross(v1, v2)
    normal /= np.linalg.norm(normal)

    ao_labels = mol_m.ao_labels(fmt=False)
    S_m = mol_m.intor("int1e_ovlp")
    ev_s, U_s = np.linalg.eigh(S_m)
    S_half = U_s @ np.diag(np.sqrt(np.maximum(ev_s, 1e-14))) @ U_s.T

    p_groups = {}
    for ao_i, (at_id, sym, shell_str, comp) in enumerate(ao_labels):
        if sym == "H":
            continue
        if "p" in shell_str and comp in ("x", "y", "z"):
            p_groups.setdefault((at_id, shell_str), {})[comp] = ao_i

    idx_n = None
    idx_pi = None
    info = []
    for idx in range(n_occ - 1, max(-1, n_occ - 7), -1):
        c_loew = S_half @ mf_m.mo_coeff[:, idx]
        pi_w = 0.0
        for key, cmap in p_groups.items():
            if len(cmap) == 3:
                c_vec = np.array([c_loew[cmap["x"]], c_loew[cmap["y"]], c_loew[cmap["z"]]])
                pi_w += float(np.dot(c_vec, normal) ** 2)
        e_eV = float(mf_m.mo_energy[idx] * HA_TO_EV)
        info.append((int(idx), round(e_eV, 3), round(pi_w, 3)))
        if idx_pi is None and pi_w > 0.75:
            idx_pi = idx
        if idx_n is None and pi_w < 0.15:
            idx_n = idx
    assert idx_n is not None and idx_pi is not None, f"Could not find n & pi in {info}"

    c_n = mf_m.mo_coeff[:, idx_n].copy()
    c_pi = mf_m.mo_coeff[:, idx_pi].copy()
    if c_n[int(np.argmax(np.abs(c_n)))] < 0:
        c_n = -c_n
    if c_pi[int(np.argmax(np.abs(c_pi)))] < 0:
        c_pi = -c_pi
    return c_n, c_pi, float(mf_m.mo_energy[idx_n] * HA_TO_EV), float(mf_m.mo_energy[idx_pi] * HA_TO_EV), info


def extract_6orb_n_pi(fragments, all_atoms, basis="def2-svp", method="pbe0"):
    t_s = time.time()
    mol = gto.M(atom=all_atoms, basis=basis, max_memory=400, verbose=0)
    mf = dft.RKS(mol).density_fit()
    mf.xc = method
    mf.grids.level = 1
    mf.max_memory = 400
    mf.conv_tol = 1e-8
    mf.run()
    assert mf.converged

    S_AO = mol.intor("int1e_ovlp")
    F_AO = mf.get_fock()
    hso_ao = mol.intor("int1e_pnucxp")

    # Basis ordering: [n_0, pi_0, n_1, pi_1, n_2, pi_2] -> 6 orbitals!
    nao_full = mol.nao
    C_frag = np.zeros((nao_full, 6))
    ao_off = 0
    mon_info = []
    for m_idx, frag in enumerate(fragments):
        mol_m = gto.M(atom=frag, basis=basis, max_memory=400, verbose=0)
        mf_m = dft.RKS(mol_m).density_fit()
        mf_m.xc = method
        mf_m.grids.level = 1
        mf_m.max_memory = 400
        mf_m.conv_tol = 1e-8
        mf_m.run()
        assert mf_m.converged
        c_n, c_pi, en, epi, cands = find_n_and_pi_orbitals(mol_m, mf_m)
        nm = mol_m.nao
        C_frag[ao_off:ao_off + nm, 2 * m_idx] = c_n
        C_frag[ao_off:ao_off + nm, 2 * m_idx + 1] = c_pi
        ao_off += nm
        mon_info.append({"m": m_idx, "e_n_eV": round(en, 4), "e_pi_eV": round(epi, 4), "gap_n_pi_eV": round(epi - en, 4), "cands": cands[:4]})

    # Symmetric Lowdin orthogonalization of all 6 orbitals
    S6 = C_frag.T @ S_AO @ C_frag
    ev_s, U_s = np.linalg.eigh(S6)
    C_orth = C_frag @ (U_s @ np.diag(ev_s ** -0.5) @ U_s.T)

    # Exact 6x6 Fock matrix (eV)
    h_eff_eV = (C_orth.T @ F_AO @ C_orth) * HA_TO_EV
    eps_eV = np.diag(h_eff_eV)
    # Shift mean of eps to 0
    h_rel_eV = h_eff_eV.copy()
    np.fill_diagonal(h_rel_eV, eps_eV - np.mean(eps_eV))

    # Exact DIRECT 1-electron Breit-Pauli SOC in the 6-orbital basis (meV) — ZERO perturbation theory!
    L_dir_meV = (ALPHA_FS ** 2 / 4.0) * np.einsum("pi,xpq,qj->xij", C_orth, hso_ao, C_orth) * HA_TO_MEV
    antisym_err = float(np.max(np.abs(L_dir_meV + L_dir_meV.transpose(0, 2, 1))))
    assert antisym_err < 1e-10

    # Exact 4-index Coulomb tensor (6,6,6,6) in eV via DF ao2mo
    eri_6_eV = ao2mo.restore(1, mf.with_df.ao2mo(C_orth, compact=False), 6) * HA_TO_EV

    # Extract key physical quantities:
    onsite_soc_meV = [round(float(np.linalg.norm(L_dir_meV[:, 2 * i, 2 * i + 1])), 4) for i in range(3)]
    onsite_soc_vecs = [np.round(L_dir_meV[:, 2 * i, 2 * i + 1], 4).tolist() for i in range(3)]
    U_n = [round(float(eri_6_eV[2 * i, 2 * i, 2 * i, 2 * i]), 3) for i in range(3)]
    U_pi = [round(float(eri_6_eV[2 * i + 1, 2 * i + 1, 2 * i + 1, 2 * i + 1]), 3) for i in range(3)]
    Up_npi = [round(float(eri_6_eV[2 * i, 2 * i, 2 * i + 1, 2 * i + 1]), 3) for i in range(3)]
    JH_npi = [round(float(eri_6_eV[2 * i, 2 * i + 1, 2 * i + 1, 2 * i]), 3) for i in range(3)]
    V_nn_01 = round(float(eri_6_eV[0, 0, 2, 2]), 3)
    V_pipi_01 = round(float(eri_6_eV[1, 1, 3, 3]), 3)
    # Inter-site hoppings between site 0 and site 1 (in meV)
    t01_block_meV = np.round(h_eff_eV[0:2, 2:4] * 1e3, 2).tolist()
    t12_block_meV = np.round(h_eff_eV[2:4, 4:6] * 1e3, 2).tolist()
    t02_block_meV = np.round(h_eff_eV[0:2, 4:6] * 1e3, 2).tolist()

    return {
        "nao": int(nao_full), "elapsed_s": round(time.time() - t_s, 2),
        "monomer_info": mon_info,
        "eps_rel_eV": np.round(np.diag(h_rel_eV), 4).tolist(),
        "h_rel_eV": h_rel_eV.tolist(),
        "L_dir_meV": L_dir_meV.tolist(),
        "onsite_ElSayed_SOC_meV": onsite_soc_meV,
        "onsite_ElSayed_vecs_meV": onsite_soc_vecs,
        "U_n_eV": U_n, "U_pi_eV": U_pi, "Up_npi_eV": Up_npi, "JH_npi_eV": JH_npi,
        "V_nn_01_eV": V_nn_01, "V_pipi_01_eV": V_pipi_01,
        "t01_block_meV": t01_block_meV, "t12_block_meV": t12_block_meV, "t02_block_meV": t02_block_meV,
        "eri_6_eV": eri_6_eV.tolist(),
    }


def run_phase_g1():
    t0 = time.time()
    out = {}
    print("=" * 116)
    print("PHASE G.1: DIRECT 2-ORBITAL (n + pi) ALL-ELECTRON PySCF (def2-SVP/PBE0) EL-SAYED SOC & HUND J_H EXTRACTION")
    print("=" * 116)

    # 1. Alpha-helical Formamide 3-mer (pure C/N/O/H peptide backbone unit!)
    # Use rise = 3.0 A, twist = 100 deg, radius = 2.0 A, tilt = 25 deg (realistic alpha-helix peptide tilt)
    f_form_R, a_form_R, md1 = build_helical_3mer(monomer_formamide, twist_deg=100.0, rise_A=3.00, radius_A=2.00, tilt_deg=25.0)
    f_form_L, a_form_L = mirror_fragments_y(f_form_R)
    p_form_R = extract_6orb_n_pi(f_form_R, a_form_R)
    p_form_L = extract_6orb_n_pi(f_form_L, a_form_L)
    out["Formamide_3_R"] = p_form_R
    out["Formamide_3_L"] = p_form_L
    gc.collect()

    # 2. B-DNA helical Pyrimidine 3-mer (pure C/N/H!)
    f_pm_R, a_pm_R, md2 = build_helical_3mer(monomer_pyrimidine, twist_deg=36.0, rise_A=3.40, radius_A=1.80, tilt_deg=8.0)
    f_pm_L, a_pm_L = mirror_fragments_y(f_pm_R)
    p_pm_R = extract_6orb_n_pi(f_pm_R, a_pm_R, basis="6-31g")
    gc.collect()
    p_pm_L = extract_6orb_n_pi(f_pm_L, a_pm_L, basis="6-31g")
    out["Pyrimidine_3_R"] = p_pm_R
    out["Pyrimidine_3_L"] = p_pm_L

    for name in ("Formamide_3_R", "Pyrimidine_3_R"):
        p = out[name]
        print(f"\n=== {name} (NAO={p['nao']}, time={p['elapsed_s']}s) ===")
        print(f"  Monomer n-pi gaps (eV):   {[m['gap_n_pi_eV'] for m in p['monomer_info']]}")
        print(f"  eps_rel [n0,p0,n1,p1,n2,p2] (eV): {p['eps_rel_eV']}")
        print(f"  ON-SITE El-Sayed |<n_i|H_SO|pi_i>| (meV): {p['onsite_ElSayed_SOC_meV']}")
        print(f"  On-site SOC vectors (meV): {p['onsite_ElSayed_vecs_meV']}")
        print(f"  U_n (eV): {p['U_n_eV']} | U_pi (eV): {p['U_pi_eV']} | U'_npi (eV): {p['Up_npi_eV']} | Hund J_H (eV): {p['JH_npi_eV']}")
        print(f"  V_nn_01={p['V_nn_01_eV']} eV, V_pipi_01={p['V_pipi_01_eV']} eV")
        print(f"  t_01 (meV) [[nn, npi],[pin, pipi]]: {p['t01_block_meV']}")
        print(f"  t_12 (meV) [[nn, npi],[pin, pipi]]: {p['t12_block_meV']}")

    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_g1_n_pi_ab_initio.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase G.1 finished in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_g1()
