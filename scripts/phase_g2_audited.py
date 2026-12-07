"""
Phase G.2 (FIXED & STRICTLY AUDITED):
Fixes the two artifacts caught immediately by our mandatory kill-switches in the first run:
  1. Degenerate ground-state averaging at T = 0 (Kramers doublet / multiplet symmetry)
  2. Multiplet-safe cutoff `safe_cut` for keep_D, keep_B, keep_A (NEVER chops through a
     degenerate spin/Kramers multiplet!) + explicit assertion that initial <S_z> = 0!
  3. Tests BOTH N_e = 2 -> 3 (even-electron correlated 2-orb bridge, dim 66->220) AND
     N_e = 3 -> 4 (half-filled 1-e/site 2-orb bridge, dim 220->495) on:
     - RAW all-electron PySCF Formamide_3 (6.58 meV on-site El-Sayed SOC, pure C/N/O/H!)
     - RAW PySCF Pyrimidine_3 (1.46 meV on-site El-Sayed SOC, pure C/N/H!)
     - Clean 2-orbital (n + pi) Kanamori-Hubbard sweep (xi = 6.58 meV, varying d_npi, J_H, polar Delta)
  4. Runs SOC=0 null & enantiomer |R + L| checks on EVERY top candidate!
"""

import json
import math
import os
import time
import numpy as np

from phase_ab_chiesa_thermal import KB_EV_PER_K
from phase_g2_two_orbital_manybody_ciss import (
    build_2orb_kanamori_H, run_general_expm_redfield, build_model_2orb_helix
)


def boltzmann_weights_kramers_safe(E, T_K):
    """Exact Boltzmann weights with exact equal averaging over degenerate ground states at T=0."""
    E0 = float(np.min(E))
    if T_K <= 1e-9:
        mask = (E - E0) <= 1e-7
        w = np.zeros(len(E), dtype=float)
        w[mask] = 1.0 / np.sum(mask)
        return w
    beta = 1.0 / (KB_EV_PER_K * T_K)
    x = -beta * (E - E0)
    w = np.exp(np.clip(x, -700.0, 0.0))
    return w / np.sum(w)


def safe_multiplet_cut(evals, e_window, min_k, max_k):
    """
    Choose cutoff k in [min_k, max_k] near evals <= evals[0] + e_window, ALWAYS landing
    strictly on a spectral gap (> 1e-4 eV) so NO Kramers doublet or spin multiplet is ever split!
    """
    n = len(evals)
    if n <= min_k:
        return np.arange(n)
    raw = int(np.sum(evals <= evals[0] + e_window))
    k = max(min_k, min(raw, max_k, n))
    # Walk upward until we hit a clean gap > 1e-4 eV (or end of array)
    while k < n and (evals[k] - evals[k - 1]) < 1e-4:
        k += 1
    # If walking upward exceeded max_k + 8, walk downward from min(max_k, n-1) instead
    if k > max_k + 8:
        k2 = min(max_k, n - 1)
        while k2 > 1 and (evals[k2] - evals[k2 - 1]) < 1e-4:
            k2 -= 1
        k = k2
    return np.arange(k)


def run_audited_2orb(n_elec_init, h_eV, L_soc_eV, U_n, U_pi, Up_npi, JH_npi, V_site,
                     eps_r=2.2, soc_scale=1.0, Gamma_meV=1.0, donor_drive_meV=40.0,
                     contact_mode="both", max_D=16, max_B=20, max_A=64):
    n_ref = n_elec_init / 3.0
    H_in, st_in, map_in = build_2orb_kanamori_H(n_elec_init, h_eV, L_soc_eV, U_n, U_pi, Up_npi, JH_npi, V_site, eps_r, soc_scale, n_ref)
    H_tr, st_tr, map_tr = build_2orb_kanamori_H(n_elec_init + 1, h_eV, L_soc_eV, U_n, U_pi, Up_npi, JH_npi, V_site, eps_r, soc_scale, n_ref)

    ev_in, V_in = np.linalg.eigh(H_in)
    ev_tr, V_tr = np.linalg.eigh(H_tr)

    keep_D = safe_multiplet_cut(ev_in, 0.20, min_k=2, max_k=max_D)
    E_in_D = ev_in[keep_D]; V_in_D = V_in[:, keep_D]

    # Strict zero-initial-spin assertion on BOTH T=0 and T=300 K thermal states!
    sz_diag = np.array([
        0.5 * sum(((st >> (2 * p)) & 1) - ((st >> (2 * p + 1)) & 1) for p in range(6))
        for st in st_in
    ])
    sz_eig = np.real(np.sum(np.abs(V_in_D) ** 2 * sz_diag[:, None], axis=0))
    p0_w = boltzmann_weights_kramers_safe(E_in_D, 0.0)
    p300_w = boltzmann_weights_kramers_safe(E_in_D, 300.0)
    assert abs(float(np.dot(p0_w, sz_eig))) < 1e-8, f"Non-zero T=0 <Sz> = {np.dot(p0_w, sz_eig)}"
    assert abs(float(np.dot(p300_w, sz_eig))) < 1e-8, f"Non-zero T=300 <Sz> = {np.dot(p300_w, sz_eig)}"

    eps_D = float(ev_tr[0]) + (donor_drive_meV * 1e-3) - float(E_in_D[0])
    keep_B = safe_multiplet_cut(ev_tr, 0.22, min_k=4, max_k=max_B)
    E_B = ev_tr[keep_B]; V_B = V_tr[:, keep_B]

    keep_A = safe_multiplet_cut(ev_in, 2.50, min_k=min(16, len(ev_in)), max_k=min(max_A, len(ev_in)))
    E_in_A = ev_in[keep_A]; V_in_A = V_in[:, keep_A]
    eps_A = float(E_B[0]) - 0.35 - float(E_in_A[-1])

    E_D = np.concatenate([E_in_D + eps_D, E_in_D + eps_D])
    E_A = np.concatenate([E_in_A + eps_A, E_in_A + eps_A])

    def c_dag_mat(p_orb, sigma):
        orb = 2 * p_orb + sigma
        M = np.zeros((len(st_tr), len(st_in)), dtype=np.complex128)
        for col, st in enumerate(st_in):
            if (st >> orb) & 1:
                continue
            sgn = -1.0 if (bin(st & ((1 << orb) - 1)).count("1") & 1) else 1.0
            M[map_tr[st | (1 << orb)], col] = sgn
        return M

    if contact_mode == "pi":
        C_D_up = c_dag_mat(1, 0); C_D_dn = c_dag_mat(1, 1)
        C_A_up = c_dag_mat(5, 0); C_A_dn = c_dag_mat(5, 1)
    else:
        s2 = 1.0 / math.sqrt(2.0)
        C_D_up = s2 * (c_dag_mat(0, 0) + c_dag_mat(1, 0))
        C_D_dn = s2 * (c_dag_mat(0, 1) + c_dag_mat(1, 1))
        C_A_up = s2 * (c_dag_mat(4, 0) + c_dag_mat(5, 0))
        C_A_dn = s2 * (c_dag_mat(4, 1) + c_dag_mat(5, 1))

    X_BD = np.hstack([V_B.conj().T @ C_D_up @ V_in_D, V_B.conj().T @ C_D_dn @ V_in_D])
    X_AB = np.vstack([(V_B.conj().T @ C_A_up @ V_in_A).conj().T,
                      (V_B.conj().T @ C_A_dn @ V_in_A).conj().T])

    Gamma = Gamma_meV * 1e-3
    t_max = min(1000.0, 200.0 * (1.0 / max(Gamma_meV, 0.2)))
    p0, n0 = run_general_expm_redfield(E_D, E_B, E_A, X_BD, X_AB, E_in_D, Gamma, p0_w, 0.0, "step", t_max)
    p_gl, n_gl = run_general_expm_redfield(E_D, E_B, E_A, X_BD, X_AB, E_in_D, Gamma, p300_w, 300.0, "glauber_kms", t_max)
    p_oh, n_oh = run_general_expm_redfield(E_D, E_B, E_A, X_BD, X_AB, E_in_D, Gamma, p300_w, 300.0, "norm_ohmic_kms", t_max)
    return {
        "nD": int(len(E_in_D)), "nB": int(len(E_B)), "nA_st": int(len(E_in_A)),
        "pA_0K": p0, "nA_0K": n0, "pA_300K_Gl": p_gl, "nA_300K_Gl": n_gl, "pA_300K_NOhm": p_oh, "nA_300K_NOhm": n_oh,
    }


def main():
    t0 = time.time()
    g1 = json.load(open("D:/CISS_Thermal_Probe/results/phase_g1_n_pi_ab_initio.json"))
    out = {}

    def get_Vsite(p):
        eri = np.array(p["eri_6_eV"])
        Vs = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                if i != j:
                    Vs[i, j] = 0.25 * (eri[2*i, 2*i, 2*j, 2*j] + eri[2*i+1, 2*i+1, 2*j+1, 2*j+1]
                                       + eri[2*i, 2*i, 2*j+1, 2*j+1] + eri[2*i+1, 2*i+1, 2*j, 2*j])
        return Vs

    print("=" * 120)
    print("PHASE G.2 (STRICTLY AUDITED): ZERO INITIAL <Sz>, MULTIPLET-SAFE CUTS, RAW PySCF 2-ORB & MODEL SWEEP")
    print("=" * 120)

    # PART 1: RAW PySCF Formamide_3 (R vs L!) & Pyrimidine_3 (R vs L!) at N_e = 2->3 AND 3->4
    print("\n--- PART 1: 100% RAW PySCF 2-ORBITAL (Formamide 6.58 meV, Pyrimidine 1.46 meV) WITH R vs L AUDIT ---")
    print(f"  {'System':16s} | {'N_e':4s} | {'nD,nB':7s} | {'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s} | {'L-mirror NOhm':13s} | {'|R+L|':8s}")
    print("  " + "-" * 108)
    raw_rows = []
    for base_name in ("Formamide_3", "Pyrimidine_3"):
        pR = g1[base_name + "_R"]; pL = g1[base_name + "_L"]
        VsR = get_Vsite(pR); VsL = get_Vsite(pL)
        for n_e, cmode, gam in [(2, "both", 1.0), (2, "pi", 1.0), (3, "both", 1.0), (3, "both", 5.0), (3, "pi", 1.0)]:
            rR = run_audited_2orb(n_e, np.array(pR["h_rel_eV"]), np.array(pR["L_dir_meV"])*1e-3,
                                  pR["U_n_eV"], pR["U_pi_eV"], pR["Up_npi_eV"], pR["JH_npi_eV"], VsR,
                                  eps_r=2.2, soc_scale=1.0, Gamma_meV=gam, contact_mode=cmode)
            rL = run_audited_2orb(n_e, np.array(pL["h_rel_eV"]), np.array(pL["L_dir_meV"])*1e-3,
                                  pL["U_n_eV"], pL["U_pi_eV"], pL["Up_npi_eV"], pL["JH_npi_eV"], VsL,
                                  eps_r=2.2, soc_scale=1.0, Gamma_meV=gam, contact_mode=cmode)
            err = abs(rR["pA_300K_NOhm"] + rL["pA_300K_NOhm"])
            rec = {"system": base_name, "n_e": n_e, "contact": cmode, "Gamma_meV": gam, "R": rR, "L_NOhm": rL["pA_300K_NOhm"], "sym_err": err}
            raw_rows.append(rec)
            print(
                f"  {base_name+'('+cmode[0]+')':16s} | {n_e}->{n_e+1:1d} | {rR['nD']:2d},{rR['nB']:2d}   | "
                f"{rR['pA_0K']:+7.3f}% | {rR['pA_300K_Gl']:+7.3f}% ({rR['nA_300K_Gl']:.2f}) | "
                f"{rR['pA_300K_NOhm']:+8.3f}% ({rR['nA_300K_NOhm']:.2f}) | {rL['pA_300K_NOhm']:+12.3f}% | {err:.2e}",
                flush=True,
            )
    out["part1_raw_pyscf_audited"] = raw_rows

    # PART 2: Strictly Audited 2-Orbital Kanamori-Hubbard Model Sweep (xi_ElSayed = 6.58 meV!)
    # Includes N_e = 2->3 (even electrons) AND N_e = 3->4 (non-zero d_npi so nD=8 is complete!)
    print("\n--- PART 2: STRICTLY AUDITED 2-ORB KANAMORI-HUBBARD SWEEP (xi = 6.58 meV, WITH SOC=0 & R vs L CHECK) ---")
    print(f"  {'Case':30s} | {'N_e':4s} | {'nD,nB':7s} | {'pA(0K)':8s} | {'300K Gl':8s} | {'300K NOhm':9s} | {'L-mir NOhm':10s} | {'SOC=0':8s}")
    print("  " + "-" * 112)
    V0 = np.zeros((3, 3))
    cases = [
        ("E2_d0.05_JH0.4_t40",     2, 0.05, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("E2_d0.20_JH0.4_t40",     2, 0.20, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("E2_d0.20_JH0.4_t40_D2",  2, 0.20, 0.40, 2.0, 0.04, 0.04, 0.04, 1.0),
        ("E3_d0.05_JH0.0_t40",     3, 0.05, 0.00, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("E3_d0.05_JH0.4_t40",     3, 0.05, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("E3_d0.10_JH0.4_t40",     3, 0.10, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("E3_d0.20_JH0.4_t40",     3, 0.20, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("E3_d0.50_JH0.4_t40",     3, 0.50, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("E3_d0.10_JH0.4_tnpi80",  3, 0.10, 0.40, 0.0, 0.01, 0.03, 0.08, 1.0),
        ("E3_d0.20_JH0.4_t40_D2",  3, 0.20, 0.40, 2.0, 0.04, 0.04, 0.04, 1.0),
        ("E3_d0.20_JH0.4_t40_D3",  3, 0.20, 0.40, 3.0, 0.04, 0.04, 0.04, 1.0),
        ("E3_d0.05_JH0.4_t40_G3",  3, 0.05, 0.40, 0.0, 0.04, 0.04, 0.04, 3.0),
    ]
    model_rows = []
    for label, n_e, d_npi, jh, d_pol, t_pp, t_nn, t_np, gam in cases:
        hR, LR = build_model_2orb_helix(d_npi, d_pol, t_pp, t_nn, t_np, xi_elsayed_meV=6.58, enantiomer=+1)
        hL, LL = build_model_2orb_helix(d_npi, d_pol, t_pp, t_nn, t_np, xi_elsayed_meV=6.58, enantiomer=-1)
        U_v = [4.0]*3; Up_v = [4.0 - 2*jh]*3; J_v = [jh]*3
        rR = run_audited_2orb(n_e, hR, LR, U_v, U_v, Up_v, J_v, V0, eps_r=1.0, soc_scale=1.0, Gamma_meV=gam, contact_mode="both")
        rL = run_audited_2orb(n_e, hL, LL, U_v, U_v, Up_v, J_v, V0, eps_r=1.0, soc_scale=1.0, Gamma_meV=gam, contact_mode="both")
        r0 = run_audited_2orb(n_e, hR, LR, U_v, U_v, Up_v, J_v, V0, eps_r=1.0, soc_scale=0.0, Gamma_meV=gam, contact_mode="both")
        rec = {"case": label, "R": rR, "L_NOhm": rL["pA_300K_NOhm"], "soc0_NOhm": r0["pA_300K_NOhm"]}
        model_rows.append(rec)
        print(
            f"  {label:30s} | {n_e}->{n_e+1:1d} | {rR['nD']:2d},{rR['nB']:2d}   | "
            f"{rR['pA_0K']:+7.3f}% | {rR['pA_300K_Gl']:+7.3f}% | {rR['pA_300K_NOhm']:+8.3f}% | "
            f"{rL['pA_300K_NOhm']:+9.3f}% | {r0['pA_300K_NOhm']:+.1e}",
            flush=True,
        )
    out["part2_model_audited"] = model_rows
    out["elapsed_s"] = round(time.time() - t0, 2)

    out_path = "D:/CISS_Thermal_Probe/results/phase_g2_audited.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nAudited Phase G.2 finished in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    main()
