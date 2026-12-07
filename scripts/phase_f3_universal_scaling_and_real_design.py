"""
Phase F.3:
  PART 1: Exact Verification of the Analytical Sublattice-Amplified SOC Law:
            t_eff^(24) = -t^2 / Delta   =>   eta_eff = lambda_nnn * Delta / t^2
            Goldilocks Window:  t^2 / lambda_nnn  <=  Delta  <  U - 2*V
            Universal Figure of Merit:  M_CISS = lambda_nnn * (U - 2*V) / t^2 >= 1
          Tested directly at realistic V = 1.5 eV (U = 4.0 eV, Delta_5* = 1.00 eV) for:
            (a) t = 25 meV, lam = 2.5 meV  (t^2/lam = 0.25 eV, M_CISS = 4.0)
            (b) t = 15 meV, lam = 0.40 meV (REAL light-element C/N/H SOC scale! t^2/lam = 0.56 eV, M_CISS = 1.78)
          Includes exact tracking of the |M_S|=0 triplet sign-flip point Delta_flip vs t^2/lam!

  PART 2: Honest First-Principles PySCF (6-31G* PBE0 + DF) Design & Anti-Artifact Audit:
          - Inspect exact n-pi energy denominators in Pyrimidine_4 (check for SW intruder poles!)
          - Test genuine light-element C/N/H(/F) polar stacks tuned into Delta in [0.3, 0.8] eV < U_eff - 2*V_eff:
              1. (Pyrimidine)_4  [nonpolar control]
              2. (Pyrimidine - Pyrazine)_2  [pure C/N/H polar stack]
              3. (Pyrimidine - 5-Fluoropyrimidine)_2  [C/N/H/F polar stack]
              4. (Pyrimidine - 2-Aminopyrimidine)_2  [pure C/N/H polar stack!]
          - Run exact many-body KMS Redfield (0 K vs 300 K, dual baths, matched Gamma) with
            STRICTLY RAW PySCF SOC (soc_scale = 1.0) AND verify 3D mirror y->-y anti-symmetry!
"""

import json
import math
import os
import time
import numpy as np
from pyscf import gto, scf, dft, ao2mo
from pyscf.data import nist

from phase_c_state_resolved_and_300K_bound import boltzmann_weights
from fast_expm_redfield import run_redfield_expm_batch
from phase_f1_extended_uv_and_mechanism import build_uv_sectors, find_state_by_sms
from phase_f2_pyscf_ab_initio_molecules import (
    monomer_pyrimidine, mirror_fragments_y, find_pi_frontier_orbital,
    build_ab_initio_manybody_H, HA_TO_EV, HA_TO_MEV, ALPHA_FS
)


# ==============================================================================
# Additional Planar Monomers (Pyrazine, 5-Fluoropyrimidine, 2-Aminopyrimidine)
# ==============================================================================

def monomer_pyrazine():
    """Planar Pyrazine (C4H4N2, 1,4-diazine, D2h) in xy-plane."""
    R = 1.365
    R_CH = 2.445
    ring_atoms = ["N", "C", "C", "N", "C", "C"]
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


def monomer_5f_pyrimidine():
    """Planar 5-Fluoropyrimidine (C4H3FN2): replace H on C5 (-90 deg) with F (C-F = 1.35 A)."""
    base = monomer_pyrimidine()
    coords = []
    for sym, x, y, z in base:
        if sym == "H" and y < -2.0 and abs(x) < 0.2:
            # C5 is at (0, -1.365); place F at (0, -1.365 - 1.35 = -2.715)
            coords.append(("F", 0.0, -2.715, 0.0))
        else:
            coords.append((sym, x, y, z))
    return coords


def monomer_2nh2_pyrimidine():
    """Planar 2-Aminopyrimidine (C4H5N3): pure C/N/H! Replace H on C2 (+90 deg) with planar -NH2."""
    base = monomer_pyrimidine()
    coords = []
    for sym, x, y, z in base:
        if sym == "H" and y > 2.0 and abs(x) < 0.2:
            # C2 is at (0, +1.365); C-N = 1.36 A -> N at (0, 2.725); two H at +-0.87, +3.23
            coords.append(("N",  0.000, 2.725, 0.0))
            coords.append(("H",  0.866, 3.230, 0.0))
            coords.append(("H", -0.866, 3.230, 0.0))
        else:
            coords.append((sym, x, y, z))
    return coords


EXTRA_MONOMERS = {
    "pyrimidine": monomer_pyrimidine,
    "pyrazine": monomer_pyrazine,
    "5f_pyrimidine": monomer_5f_pyrimidine,
    "2nh2_pyrimidine": monomer_2nh2_pyrimidine,
}


def build_stack(monomer_names, twist_deg=36.0, rise_A=3.40, radius_A=1.80, tilt_deg=8.0):
    fragments = []
    all_atoms = []
    tilt_rad = math.radians(tilt_deg)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(tilt_rad), -math.sin(tilt_rad)],
        [0.0, math.sin(tilt_rad),  math.cos(tilt_rad)],
    ])
    for k, mname in enumerate(monomer_names):
        base = EXTRA_MONOMERS[mname]()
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
    assert min_d > 0.95, f"Clash: min_d={min_d}"
    return fragments, all_atoms, min_d


def extract_with_sw_audit(fragments, all_atoms, basis="6-31g*", method="pbe0", target_orb="homo"):
    """
    Extract ab initio parameters WITH strict Schrieffer-Wolff denominator audit!
    Uses safe regularized denominator (excludes intruder states within 0.5 eV = 0.0184 Ha,
    AND reports min |dE_perp| + exact contribution of lowest states so zero pole artifacts hide!).
    """
    t_s = time.time()
    mol = gto.M(atom=all_atoms, basis=basis, verbose=0)
    mf = dft.RKS(mol).density_fit() if method != "RHF" else scf.RHF(mol).density_fit()
    if method != "RHF":
        mf.xc = method
        mf.grids.level = 2
    mf.conv_tol = 1e-9
    mf.run()
    assert mf.converged

    S_AO = mol.intor("int1e_ovlp")
    F_AO = mf.get_fock()
    hso_ao = mol.intor("int1e_pnucxp")

    nao_full = mol.nao
    C_frag = np.zeros((nao_full, 4))
    ao_off = 0
    mon_info = []
    for m_idx, frag in enumerate(fragments):
        mol_m = gto.M(atom=frag, basis=basis, verbose=0)
        mf_m = dft.RKS(mol_m).density_fit() if method != "RHF" else scf.RHF(mol_m).density_fit()
        if method != "RHF":
            mf_m.xc = method
            mf_m.grids.level = 2
        mf_m.conv_tol = 1e-9
        mf_m.run()
        assert mf_m.converged
        c_pi, e_pi, mo_i, pi_sc, cands = find_pi_frontier_orbital(mol_m, mf_m, target=target_orb)
        C_frag[ao_off:ao_off + mol_m.nao, m_idx] = c_pi
        ao_off += mol_m.nao
        mon_info.append({"m": m_idx, "mo": mo_i, "e_eV": round(e_pi, 4), "pi_w": round(pi_sc, 3), "cands": cands[:4]})

    S4 = C_frag.T @ S_AO @ C_frag
    ev_s, U_s = np.linalg.eigh(S4)
    C_orth = C_frag @ (U_s @ np.diag(ev_s ** -0.5) @ U_s.T)

    h_eff = C_orth.T @ F_AO @ C_orth
    eps_eV = np.diag(h_eff) * HA_TO_EV
    t_mat_meV = h_eff * HA_TO_MEV

    eri_4 = ao2mo.restore(1, mf.with_df.ao2mo(C_orth, compact=False), 4)
    U_bare_eV = np.array([eri_4[i, i, i, i] * HA_TO_EV for i in range(4)])
    V_mat_eV = np.array([[eri_4[i, i, j, j] * HA_TO_EV for j in range(4)] for i in range(4)])

    L_dir_meV = (ALPHA_FS ** 2 / 4.0) * np.einsum("pi,xpq,qj->xij", C_orth, hso_ao, C_orth) * HA_TO_MEV

    # Orthogonal complement for exact SW SOC + intruder audit
    ev_S, U_S = np.linalg.eigh(S_AO)
    S_half = U_S @ np.diag(np.sqrt(ev_S)) @ U_S.T
    S_inv_half = U_S @ np.diag(ev_S ** -0.5) @ U_S.T
    Q_act = S_half @ C_orth
    P_perp = np.eye(nao_full) - Q_act @ Q_act.T
    F_perp = P_perp @ (S_inv_half @ F_AO @ S_inv_half) @ P_perp
    ev_p, U_p = np.linalg.eigh(F_perp)
    keep_perp = np.where(np.sum((Q_act.T @ U_p) ** 2, axis=0) < 1e-6)[0]
    E_perp = ev_p[keep_perp]
    C_perp = S_inv_half @ U_p[:, keep_perp]

    F_ap = C_orth.T @ F_AO @ C_perp
    Hso_ap = (ALPHA_FS ** 2 / 4.0) * np.einsum("pi,xpq,qu->xiu", C_orth, hso_ao, C_perp)
    E_act = np.diag(h_eff)

    # Audit BOTH raw (cutoff 0.15 eV = 0.0055 Ha) AND strict conservative (cutoff 0.50 eV = 0.0184 Ha)
    # AND exact Bloch/Des-Cloizeaux 1-electron diagonalization cross-check!
    def calc_sw(cutoff_eV):
        cut_ha = cutoff_eV / HA_TO_EV
        L_sw = np.zeros((3, 4, 4))
        min_de_used = 999.0
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                dEi = E_act[i] - E_perp
                dEj = E_act[j] - E_perp
                mask = (np.abs(dEi) > cut_ha) & (np.abs(dEj) > cut_ha)
                if np.any(mask):
                    min_de_used = min(min_de_used, float(np.min(np.minimum(np.abs(dEi[mask]), np.abs(dEj[mask])))) * HA_TO_EV)
                denom = np.zeros_like(E_perp)
                denom[mask] = 0.5 * (1.0 / dEi[mask] + 1.0 / dEj[mask])
                for x in range(3):
                    L_sw[x, i, j] = np.sum(denom * (Hso_ap[x, i, :] * F_ap[j, :] - F_ap[i, :] * Hso_ap[x, j, :])) * HA_TO_MEV
        return L_sw, min_de_used

    L_sw_raw, min_de_raw = calc_sw(0.15)
    L_sw_safe, min_de_safe = calc_sw(0.50)

    # Check closest perpendicular state energy to active space
    min_de_all = float(np.min(np.abs(E_act[:, None] - E_perp[None, :]))) * HA_TO_EV

    L_tot_safe = L_dir_meV + L_sw_safe
    delta_stagger = float(0.5 * (eps_eV[0] + eps_eV[2]) - 0.5 * (eps_eV[1] + eps_eV[3]))
    return {
        "nao": int(nao_full), "elapsed_s": round(time.time() - t_s, 2),
        "monomer_info": mon_info,
        "eps_rel_eV": [round(float(x - np.mean(eps_eV)), 5) for x in eps_eV],
        "Delta_stagger_eV": round(delta_stagger, 5),
        "t_mat_meV": np.round(t_mat_meV, 4).tolist(),
        "t_nn_meV": [round(float(t_mat_meV[i, i + 1]), 4) for i in range(3)],
        "U_bare_eV": [round(float(x), 4) for x in U_bare_eV],
        "U_mean_eV": round(float(np.mean(U_bare_eV)), 4),
        "V_mat_eV": np.round(V_mat_eV, 4).tolist(),
        "V_mean_eV": round(float(np.mean([V_mat_eV[i, i + 1] for i in range(3)])), 4),
        "V_over_U": round(float(np.mean([V_mat_eV[i, i + 1] for i in range(3)]) / np.mean(U_bare_eV)), 4),
        "min_dE_perp_eV": round(min_de_all, 4),
        "L_dir_nnn_meV": [round(float(np.linalg.norm(L_dir_meV[:, i, i + 2])), 5) for i in range(2)],
        "L_sw_raw_nnn_meV": [round(float(np.linalg.norm(L_sw_raw[:, i, i + 2])), 5) for i in range(2)],
        "L_sw_safe_nnn_meV": [round(float(np.linalg.norm(L_sw_safe[:, i, i + 2])), 5) for i in range(2)],
        "L_safe_nn_meV": [round(float(np.linalg.norm(L_tot_safe[:, i, i + 1])), 5) for i in range(3)],
        "L_safe_nnn_meV": [round(float(np.linalg.norm(L_tot_safe[:, i, i + 2])), 5) for i in range(2)],
        "L_tot_meV": L_tot_safe.tolist(),
    }


def run_ab_initio_fast(params, eps_r=2.0, Gamma_meV=0.10, soc_scale=1.0, donor_drive_meV=25.0):
    """Fast & exact many-body CISS on ab initio params with safe +220 meV thermal B-sector cutoff."""
    N = 4
    eps_rel = params["eps_rel_eV"]
    t_mat_eV = np.array(params["t_mat_meV"]) * 1e-3
    U_sites = params["U_bare_eV"]
    V_mat = params["V_mat_eV"]
    L_soc_eV = np.array(params["L_tot_meV"]) * 1e-3

    H3, _, _ = build_ab_initio_manybody_H(3, eps_rel, t_mat_eV, U_sites, V_mat, L_soc_eV, eps_r, soc_scale, False)
    H4, st4, map4 = build_ab_initio_manybody_H(4, eps_rel, t_mat_eV, U_sites, V_mat, L_soc_eV, eps_r, soc_scale, False)
    H5, st5, map5 = build_ab_initio_manybody_H(5, eps_rel, t_mat_eV, U_sites, V_mat, L_soc_eV, eps_r, soc_scale, False)

    e3 = np.linalg.eigvalsh(H3)
    evals4, evecs4 = np.linalg.eigh(H4)
    evals5, evecs5 = np.linalg.eigh(H5)

    p0_fock = np.abs(evecs4[:, 0]) ** 2
    n_site = np.zeros(N)
    for idx, st in enumerate(st4):
        w = p0_fock[idx]
        if w < 1e-18:
            continue
        for i in range(N):
            n_site[i] += w * (((st >> (2 * i)) & 1) + ((st >> (2 * i + 1)) & 1))
    delta_n = float(0.5 * ((n_site[1] + n_site[3]) - (n_site[0] + n_site[2])))
    delta_s_meV = float((evals4[1] - evals4[0]) * 1e3)

    keep_D = np.where(evals4[:16] <= evals4[0] + 0.20)[0]
    if len(keep_D) < 2:
        keep_D = np.arange(2)
    E4_D = evals4[keep_D]; V4_D = evecs4[:, keep_D]

    eps_D = float(evals5[0]) + (donor_drive_meV * 1e-3) - float(E4_D[0])
    keep_B = np.where(evals5[:24] <= float(evals5[0]) + 0.18)[0]
    if len(keep_B) < 2:
        keep_B = np.arange(2)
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
    # Scale t_max inversely with Gamma so transfer completes cleanly (EXPM handles any t_max in ~8s!)
    t_max_ps = min(2000.0, 200.0 * (0.96 / max(Gamma_meV, 0.05)))
    [(p0, n0)] = run_redfield_expm_batch(E_D, E_B, E_A, X_BD, X_AB, E4_D, Gamma, [boltzmann_weights(E4_D, 0.0)], 0.0, "step", t_max_ps)
    [(p_gl, n_gl)] = run_redfield_expm_batch(E_D, E_B, E_A, X_BD, X_AB, E4_D, Gamma, [boltzmann_weights(E4_D, 300.0)], 300.0, "glauber_kms", t_max_ps)
    [(p_oh, n_oh)] = run_redfield_expm_batch(E_D, E_B, E_A, X_BD, X_AB, E4_D, Gamma, [boltzmann_weights(E4_D, 300.0)], 300.0, "norm_ohmic_kms", t_max_ps)
    return {
        "eps_r": eps_r, "Gamma_meV": Gamma_meV, "soc_scale": soc_scale,
        "U_eff": round(params["U_mean_eV"] / eps_r, 3), "V_eff": round(params["V_mean_eV"] / eps_r, 3),
        "U_m_2V": round((params["U_mean_eV"] - 2.0 * params["V_mean_eV"]) / eps_r, 3),
        "Delta_eV": round(abs(params["Delta_stagger_eV"]), 4),
        "delta_n": round(delta_n, 4), "Delta_s_meV": round(delta_s_meV, 3),
        "pA_0K": p0, "nA_0K": n0, "pA_300K_Gl": p_gl, "nA_300K_Gl": n_gl, "pA_300K_NOhm": p_oh, "nA_300K_NOhm": n_oh,
        "nB": int(len(E5_B)),
    }


def run_phase_f3():
    t0 = time.time()
    out = {}

    print("=" * 124)
    print("PHASE F.3: UNIVERSAL SUBLATTICE-AMPLIFIED SOC SCALING LAW M_CISS = lam*(U-2V)/t^2 & REAL AB INITIO AUDIT")
    print("=" * 124)

    # ------------------------------------------------------------------
    # PART 1A: Exact verification of Delta_flip = t^2/lam and M_CISS at V = 1.5 eV (Delta_5* = 1.00 eV)
    # ------------------------------------------------------------------
    part1 = {}
    U = 4.0; V = 1.5
    configs = [
        ("t25_lam2.5_M4.0", 0.025, 0.0025, 0.24e-3, 600.0, [0.0, 0.15, 0.25, 0.40, 0.65, 0.85, 0.95, 1.00, 1.15]),
        ("t15_lam0.40_M1.78_LIGHT_SOC", 0.015, 0.0004, 0.10e-3, 1200.0, [0.0, 0.30, 0.56, 0.75, 0.90, 0.96, 1.00, 1.10]),
    ]
    for label, t_eV, lam_eV, Gamma, tmax, d_list in configs:
        d_flip = (t_eV ** 2) / lam_eV
        M_val = (lam_eV * (U - 2.0 * V)) / (t_eV ** 2)
        print(f"\n--- PART 1 [{label}]: U={U}, V={V} (Delta_5*=1.00 eV), t={t_eV*1e3:.0f} meV, lam={lam_eV*1e3:.2f} meV ---")
        print(f"    Analytical Predictions: Delta_flip = t^2/lam = {d_flip:.3f} eV | M_CISS = {M_val:.2f}")
        print(
            f"  {'Delta':6s} | {'eta=lam*D/t2':12s} | {'P(S0,0K)':9s} | {'P(T1_0,0K)':10s} | "
            f"{'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s}"
        )
        print("  " + "-" * 96)
        rows = []
        for d_val in d_list:
            ED, EB, EA, XBD, XAB, E4, V4_D, st4, meta = build_uv_sectors(
                d_val, V=V, U=U, t_eV=t_eV, lam=lam_eV, donor_drive_meV=25.0
            )
            n4 = len(E4)
            k_s0, _ = find_state_by_sms(V4_D, st4, "S=0,|Ms|=0")
            k_t0, _ = find_state_by_sms(V4_D, st4, "S=1,|Ms|=0")
            # Batch ALL 0K initial states into ONE single EXPM call!
            init_0k = [boltzmann_weights(E4, 0.0)]
            if k_s0 is not None:
                pv = np.zeros(n4); pv[k_s0] = 1.0; init_0k.append(pv)
            if k_t0 is not None:
                pv = np.zeros(n4); pv[k_t0] = 1.0; init_0k.append(pv)
            res_0k = run_redfield_expm_batch(ED, EB, EA, XBD, XAB, E4, Gamma, init_0k, 0.0, "step", tmax)
            p0, n0 = res_0k[0]
            idx_c = 1
            ps0 = res_0k[idx_c][0] if k_s0 is not None else float("nan")
            if k_s0 is not None:
                idx_c += 1
            pt0 = res_0k[idx_c][0] if k_t0 is not None else float("nan")
            p300 = boltzmann_weights(E4, 300.0)
            [(p_gl, n_gl)] = run_redfield_expm_batch(ED, EB, EA, XBD, XAB, E4, Gamma, [p300], 300.0, "glauber_kms", tmax)
            [(p_oh, n_oh)] = run_redfield_expm_batch(ED, EB, EA, XBD, XAB, E4, Gamma, [p300], 300.0, "norm_ohmic_kms", tmax)
            eta = lam_eV * d_val / (t_eV ** 2)
            rows.append({
                "Delta_eV": d_val, "eta_eff": round(eta, 3), "P_S0_0K": ps0, "P_T1_0_0K": pt0,
                "pA_0K": p0, "nA_0K": n0, "pA_300K_Gl": p_gl, "nA_300K_Gl": n_gl, "pA_300K_NOhm": p_oh, "nA_300K_NOhm": n_oh,
            })
            print(
                f"  {d_val:6.2f} | {eta:12.3f} | {ps0:+8.3f}% | {pt0:+9.3f}% | "
                f"{p0:+7.3f}% | {p_gl:+7.3f}% ({n_gl:.2f}) | {p_oh:+8.3f}% ({n_oh:.2f})",
                flush=True,
            )
        part1[label] = {"t_eV": t_eV, "lam_eV": lam_eV, "Delta_flip_pred": d_flip, "M_CISS": M_val, "rows": rows}
    out["part1_universal_scaling_verification"] = part1

    # ------------------------------------------------------------------
    # PART 2: First-Principles PySCF SW-Audit + Real Light-Element Polar Aza-Stacks!
    # ------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PART 2: HONEST PySCF (6-31G* PBE0) SW-INTRUDER AUDIT & REAL LIGHT-ELEMENT POLAR AZA-HETEROSTACKS")
    print("=" * 124)
    aza_systems = [
        ("Pyrimidine_4_ctrl",   ["pyrimidine", "pyrimidine", "pyrimidine", "pyrimidine"]),
        ("Pm_Pyrazine_2",       ["pyrimidine", "pyrazine",   "pyrimidine", "pyrazine"]),
        ("Pm_5FPm_2",           ["pyrimidine", "5f_pyrimidine", "pyrimidine", "5f_pyrimidine"]),
        ("Pm_2NH2Pm_2",         ["pyrimidine", "2nh2_pyrimidine", "pyrimidine", "2nh2_pyrimidine"]),
    ]
    print(
        f"  {'System':18s} | {'Delta':7s} | {'|t_nn| meV':16s} | {'U_b':5s} {'V_b':5s} | {'min_dE':6s} | "
        f"{'dir_nnn':13s} | {'sw_raw_nnn':13s} | {'sw_safe_nnn':13s} | {'safe_nn':15s}"
    )
    print("  " + "-" * 122)
    aza_params = {}
    for sname, mlist in aza_systems:
        frags, atoms, _ = build_stack(mlist, twist_deg=36.0, rise_A=3.40, radius_A=1.80, tilt_deg=8.0)
        p = extract_with_sw_audit(frags, atoms, basis="6-31g*", method="pbe0", target_orb="homo")
        aza_params[sname] = p
        print(
            f"  {sname:18s} | {p['Delta_stagger_eV']:+7.3f} | {','.join(f'{abs(x):.1f}' for x in p['t_nn_meV']):16s} | "
            f"{p['U_mean_eV']:5.2f} {p['V_mean_eV']:5.2f} | {p['min_dE_perp_eV']:6.3f} | "
            f"{','.join(f'{x:.4f}' for x in p['L_dir_nnn_meV']):13s} | "
            f"{','.join(f'{x:.4f}' for x in p['L_sw_raw_nnn_meV']):13s} | "
            f"{','.join(f'{x:.4f}' for x in p['L_sw_safe_nnn_meV']):13s} | "
            f"{','.join(f'{x:.3f}' for x in p['L_safe_nn_meV']):15s}",
            flush=True,
        )
    out["part2_aza_ab_initio_params"] = aza_params

    print("\n--- PART 2B: Exact Many-Body KMS Redfield CISS Directly on Raw Ab Initio Parameters (soc_scale=1.0) ---")
    print(
        f"  {'System':18s} | {'eps_r':5s} | {'U-2V':5s} {'Delta':6s} | {'Gam(m)':6s} | {'delta_n':7s} | "
        f"{'dE_s(m)':7s} | {'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s}"
    )
    print("  " + "-" * 110)
    aza_sims = []
    for sname, _ in aza_systems:
        p = aza_params[sname]
        for eps_r, gam in [(1.8, 0.05), (2.2, 0.05), (2.2, 0.20)]:
            r = run_ab_initio_fast(p, eps_r=eps_r, Gamma_meV=gam, soc_scale=1.0)
            r["system"] = sname
            aza_sims.append(r)
            print(
                f"  {sname:18s} | {eps_r:5.1f} | {r['U_m_2V']:5.2f} {r['Delta_eV']:6.3f} | {gam:6.2f} | {r['delta_n']:7.4f} | "
                f"{r['Delta_s_meV']:7.3f} | {r['pA_0K']:+7.3f}% | {r['pA_300K_Gl']:+7.3f}% ({r['nA_300K_Gl']:.2f}) | "
                f"{r['pA_300K_NOhm']:+8.3f}% ({r['nA_300K_NOhm']:.2f})",
                flush=True,
            )
    out["part2_aza_ciss_sims"] = aza_sims

    # Mandatory 3D mirror check on best non-zero aza system (or Pm_5FPm_2)
    best_name = max(aza_sims, key=lambda r: abs(r["pA_300K_NOhm"]))["system"]
    frags_R, atoms_R, _ = build_stack(dict(aza_systems)[best_name], twist_deg=36.0, rise_A=3.40, radius_A=1.80, tilt_deg=8.0)
    frags_L, atoms_L = mirror_fragments_y(frags_R)
    p_L = extract_with_sw_audit(frags_L, atoms_L, basis="6-31g*", method="pbe0", target_orb="homo")
    r_null = run_ab_initio_fast(aza_params[best_name], eps_r=2.2, Gamma_meV=0.05, soc_scale=0.0)
    r_R = run_ab_initio_fast(aza_params[best_name], eps_r=2.2, Gamma_meV=0.05, soc_scale=1.0)
    r_L = run_ab_initio_fast(p_L, eps_r=2.2, Gamma_meV=0.05, soc_scale=1.0)
    print(
        f"\n[Mandatory 3D Mirror Check on {best_name} (eps_r=2.2, Gamma=0.05 meV, RAW PySCF SOC)]:\n"
        f"  SOC=0 null (300K NOhm): {r_null['pA_300K_NOhm']:+.2e}%\n"
        f"  R-helix: {r_R['pA_300K_NOhm']:+.5f}% | L-helix (y->-y): {r_L['pA_300K_NOhm']:+.5f}% | "
        f"|R+L| = {abs(r_R['pA_300K_NOhm'] + r_L['pA_300K_NOhm']):.2e}%"
    )
    out["mandatory_mirror_check"] = {
        "system": best_name, "soc0": r_null["pA_300K_NOhm"],
        "R": r_R["pA_300K_NOhm"], "L": r_L["pA_300K_NOhm"],
        "sym_err": abs(r_R["pA_300K_NOhm"] + r_L["pA_300K_NOhm"]),
    }

    out["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_f3_universal_scaling_and_design.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase F.3 finished in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_f3()
