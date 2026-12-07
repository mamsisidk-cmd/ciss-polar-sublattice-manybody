"""
Phase F.1: Extended Ionic Chiral Hubbard Model (U + V + Delta) & Microscopic Mechanism of
Triplet Sign Flip (from -14.9% destructive to +23.9% constructive!)

Physical Motivation:
- In Phase E (V = 0), thermally activated CISS occurred near Delta_c ~ U = 4.0 eV.
- Real organic molecules ALWAYS have strong nearest-neighbor Coulomb repulsion V (~ 0.3U - 0.5U).
- In the extended ionic Hubbard model:
      H_ext = H_chi + V * sum_{i=1}^{N-1} n_i n_{i+1} + sum_i eps_i n_i
  comparing Mott (1,1,1,1 -> E = 3V) vs Band Insulator (0,2,0,2 -> E = 2U - 2*Delta) predicts
  the Mott-to-Band-Insulator critical point shifts down to:
      Delta_c = U - (3/2) * V   (e.g., for U=4 eV, V=1.5-2.0 eV -> Delta_c = 1.0 - 1.75 eV,
                                 DEAD-CENTER in real polar peptide / nucleobase Delta = 0.8-1.8 eV!!)
- This script tests:
  1. Exact Delta scans at V = 0.0, 1.0, 1.5, 2.0 eV (U = 4.0 eV, t = 50 meV, lam = 2.5 meV):
     Does the thermally activated CISS window shift rigorously along Delta_c = U - 1.5*V into
     chemically realistic Delta ~ 1.0 - 1.8 eV, in BOTH Glauber and Norm-Ohmic KMS baths?
  2. Exact microscopic origin of the |M_S|=0 triplet sign reversal:
     Track P_{k=0}(Delta) (singlet) and P_{k=3}(Delta) (Triplet #1, |M_S|=0) continuously from
     Delta = 0.0 -> 4.0 eV (at V=0) AND from Delta = 0.0 -> 2.0 eV (at V=1.5 eV), alongside
     the site-resolved charge distribution <n_i> and Block-1 multiplet structure!
  3. Mandatory anti-artifact checks on the realistic V=1.5 eV peak: lam=0 null test & |pL + pD|!
"""

import json
import os
import time
import numpy as np

from phase_ab_chiesa_thermal import (
    KB_EV_PER_K, HBAR_EV_PS, build_helix_upsilon
)
from phase_c_state_resolved_and_300K_bound import (
    compute_s2_expectation, boltzmann_weights
)
from phase_d2_break_spectral_locking import build_bridge_extended
from phase_e_polar_critical_ciss import run_redfield_dual_bath, compute_exact_s_ms_weights


def build_extended_uv_hamiltonian(N, n_elec, t_eV, U, V, delta_eV, lam, ups):
    """
    Charge-neutral Extended Ionic Chiral Hubbard Hamiltonian:
        H_ext = H_chi + V * sum_{i=1}^{N-1} (n_i - 1)(n_{i+1} - 1) + sum_i eps_i n_i
    Using (n_i - 1)(n_{i+1} - 1) accounts for positive core background charge (+1 per neutral
    molecular unit) so open boundaries have zero spurious -V end-site well.
    Analytical neutral-ionic crossings:
      - N=5 ionic polaron (1,2,0,2) vs Mott (1,2,1,1)/(1,1,1,2): Delta_5* = U - 2*V
      - N=4 Band Insulator (0,2,0,2) vs Mott (1,1,1,1):          Delta_4* = U - 1.5*V
    """
    eps = [0.5 * delta_eV, -0.5 * delta_eV, 0.5 * delta_eV, -0.5 * delta_eV]
    H, states, idx_map = build_bridge_extended(N, n_elec, [t_eV] * (N - 1), U, lam, ups, eps_sites=eps)
    if abs(V) > 1e-15:
        for col, st in enumerate(states):
            nn_rep = 0
            for i in range(N - 1):
                ni = ((st >> (2 * i)) & 1) + ((st >> (2 * i + 1)) & 1) - 1
                nj = ((st >> (2 * (i + 1))) & 1) + ((st >> (2 * (i + 1) + 1)) & 1) - 1
                nn_rep += ni * nj
            H[col, col] += V * nn_rep
    return H, states, idx_map


def build_uv_sectors(delta_eV, V=1.5, U=4.0, t_eV=0.05, lam=0.0025, enantiomer=+1,
                     donor_drive_meV=40.0, eps_A_below_B1_eV=0.35):
    """
    Build exact D/B/A sectors with a strictly constant physical Donor driving force:
        E_D(gs) = E5[0] + donor_drive_meV
    completely free of heuristic state-index placement!
    """
    N = 4
    ups = build_helix_upsilon(N=N, a=1.0, c=1.0, enantiomer=enantiomer)
    H3, _, _ = build_extended_uv_hamiltonian(N, 3, t_eV, U, V, delta_eV, lam, ups)
    H4, st4, map4 = build_extended_uv_hamiltonian(N, 4, t_eV, U, V, delta_eV, lam, ups)
    H5, st5, map5 = build_extended_uv_hamiltonian(N, 5, t_eV, U, V, delta_eV, lam, ups)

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
            nu = (st >> (2 * i)) & 1
            nd = (st >> (2 * i + 1)) & 1
            n_site[i] += w * (nu + nd)
            docc_tot += w * (nu * nd)
    delta_n = float(0.5 * ((n_site[1] + n_site[3]) - (n_site[0] + n_site[2])))
    d_occ = float(docc_tot / N)
    delta_s_meV = float((evals4[1] - evals4[0]) * 1e3)
    delta_c_eV = float(evals5[0] + e3[0] - 2.0 * evals4[0])

    # Active N=4 Donor manifold: states within +0.20 eV of E4[0] (Boltzmann weight > 4e-4 at 300K)
    keep_D = np.where(evals4[:16] <= evals4[0] + 0.20)[0]
    if len(keep_D) < 2:
        keep_D = np.arange(2)
    E4_D = evals4[keep_D]; V4_D = evecs4[:, keep_D]

    # Constant physical Donor driving force above exact N=5 ground state
    eps_D = float(evals5[0]) + (donor_drive_meV * 1e-3) - float(E4_D[0])

    # Keep all N=5 states within +0.22 eV of E5[0] (+180 meV = 7 k_B T above Donor gs; capped at 24)
    # Do NOT force high-energy states > +220 meV above E5[0] (zero thermal population, slows RK45 50x!)
    keep_B = np.where(evals5[:24] <= float(evals5[0]) + 0.22)[0]
    if len(keep_B) < 2:
        keep_B = np.arange(2)
    E5_B = evals5[keep_B]; V5_B = evecs5[:, keep_B]

    # Acceptor: ALL 64 lowest N=4 states placed eps_A_below_B1_eV below E5_B[0]
    E4_A = evals4[:64]; V4_A = evecs4[:, :64]
    eps_A = float(E5_B[0]) - eps_A_below_B1_eV - float(E4_A[-1])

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

    # Site charges of N=5 Block-1 ground state (to see where the extra electron sits!)
    p5_0 = np.abs(evecs5[:, 0]) ** 2
    n5_site = np.zeros(N)
    for idx, st in enumerate(st5):
        w = p5_0[idx]
        if w < 1e-18:
            continue
        for i in range(N):
            n5_site[i] += w * (((st >> (2 * i)) & 1) + ((st >> (2 * i + 1)) & 1))

    meta = {
        "V_eV": V, "Delta_eV": delta_eV,
        "Delta_5_star_eV": U - 2.0 * V, "Delta_4_star_eV": U - 1.5 * V,
        "delta_n": delta_n, "d_occ": d_occ, "Delta_s_meV": delta_s_meV, "Delta_c_eV": delta_c_eV,
        "n5_site_B1_gs": [round(float(x), 3) for x in n5_site],
        "E5_low12_rel_meV": [round(float((e - evals5[0]) * 1e3), 2) for e in evals5[:12]],
        "nD_kept": int(len(E4_D)), "nB_kept": int(len(E5_B)),
    }
    return E_D, E_B, E_A, X_BD, X_AB, E4_D, V4_D, st4, meta


def find_state_by_sms(evecs4_D, st4, target_label):
    """Find first eigenstate index whose dominant (S, |Ms|) label matches target_label."""
    weights = compute_exact_s_ms_weights(evecs4_D, st4, N=4)
    for k, wdict in enumerate(weights):
        if not wdict:
            continue
        dom = max(wdict.items(), key=lambda kv: kv[1])
        if dom[0] == target_label:
            return k, dom[1]
    return None, 0.0


def run_phase_f1():
    t0 = time.time()
    out = {}
    U = 4.0; t_eV = 0.05; lam = 0.0025; Gamma = 2.4e-4 * U

    print("=" * 124)
    print("PHASE F.1: CHARGE-NEUTRAL EXTENDED IONIC HUBBARD (U + V(n-1)(n-1) + Delta) & TRIPLET SIGN-FLIP ORIGIN")
    print("=" * 124)

    # ------------------------------------------------------------------
    # PART 1: Scan Delta across BOTH transitions (Delta_5* = U-2V and Delta_4* = U-1.5V)
    # for V = 0.5, 1.0, 1.5 eV with fixed physical Donor drive = +40 meV above E5[0]!
    # ------------------------------------------------------------------
    uv_scans = {}
    for V_val, d_list in [
        (0.5, [0.0, 0.5, 1.5, 2.5, 2.9, 3.00, 3.15, 3.25, 3.40]),
        (1.0, [0.0, 0.5, 1.0, 1.5, 1.9, 2.00, 2.25, 2.50, 2.75]),
        (1.5, [0.0, 0.3, 0.6, 0.85, 0.95, 1.00, 1.15, 1.50, 1.75, 2.00]),
    ]:
        d5_s = U - 2.0 * V_val
        d4_s = U - 1.5 * V_val
        print(f"\n--- Neutral Extended Coulomb V = {V_val:.1f} eV (Delta_5* = {d5_s:.2f} eV, Delta_4* = {d4_s:.2f} eV) ---")
        print(
            f"  {'Delta':6s} | {'delta_n':7s} | {'dE_s(meV)':9s} | {'dE_c(eV)':8s} | "
            f"{'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s} | {'n5(B1_0) sites':24s} | {'E5[2],E5[8] meV':15s}"
        )
        print("  " + "-" * 122)
        rows = []
        for d_val in d_list:
            ED, EB, EA, XBD, XAB, E4, _, _, meta = build_uv_sectors(d_val, V=V_val, U=U, t_eV=t_eV, lam=lam)
            p0, n0 = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 0.0), 0.0, "step", 200.0)
            p_gl, n_gl = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "glauber_kms", 200.0)
            p_oh, n_oh = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "norm_ohmic_kms", 200.0)
            rec = {**meta, "pA_0K": p0, "nA_0K": n0, "pA_300K_Gl": p_gl, "nA_300K_Gl": n_gl, "pA_300K_NormOhm": p_oh, "nA_300K_NormOhm": n_oh}
            rows.append(rec)
            e5_28 = f"{meta['E5_low12_rel_meV'][2]:.1f}, {meta['E5_low12_rel_meV'][8]:.1f}"
            print(
                f"  {d_val:6.2f} | {meta['delta_n']:7.4f} | {meta['Delta_s_meV']:9.3f} | {meta['Delta_c_eV']:8.4f} | "
                f"{p0:+7.3f}% | {p_gl:+7.3f}% ({n_gl:.2f}) | {p_oh:+8.3f}% ({n_oh:.2f}) | {str(meta['n5_site_B1_gs']):24s} | {e5_28:15s}",
                flush=True,
            )
        uv_scans[f"V_{V_val}"] = rows
    out["part1_extended_uv_scans"] = uv_scans

    # ------------------------------------------------------------------
    # PART 2: Microscopic Origin of the Triplet Sign Flip!
    # Track EXACT (S=0), (S=1,|Ms|=0), and (S=1,|Ms|=1) channels from Delta = 0 -> 3.8 eV at V=0
    # AND from Delta = 0 -> 0.95 eV at V=1.5 eV!
    # ------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PART 2: EXACT MICROSCOPIC TRACKING OF SINGLET (S=0) vs EQUATORIAL TRIPLET (S=1,|Ms|=0) SIGN FLIP")
    print("=" * 124)
    part2_res = {}
    for V_val, d_track in [
        (0.0, [0.0, 0.05, 0.15, 0.30, 0.60, 1.00, 1.50, 2.50, 3.50, 3.80]),
        (1.5, [0.0, 0.05, 0.15, 0.30, 0.60, 0.85, 0.95]),
    ]:
        print(f"\n  [Tracking at V = {V_val:.1f} eV]")
        print(
            f"  {'Delta':6s} | {'n5(B1_0) [1,2,3,4]':24s} | {'P(S=0,0K)':10s} | {'P(S=0,300)':10s} | "
            f"{'P(T1_0,0K)':10s} | {'P(T1_0,300)':11s} | {'P(T1_1,300)':11s} | {'nA(T1_0)':8s} | {'E5[8]-E5[0]':11s}"
        )
        print("  " + "-" * 116)
        rows_t = []
        for d_val in d_track:
            ED, EB, EA, XBD, XAB, E4, V4_D, st4, meta = build_uv_sectors(d_val, V=V_val, U=U, t_eV=t_eV, lam=lam)
            n4 = len(E4)
            k_s0, w_s0 = find_state_by_sms(V4_D, st4, "S=0,|Ms|=0")
            k_t0, w_t0 = find_state_by_sms(V4_D, st4, "S=1,|Ms|=0")
            k_t1, w_t1 = find_state_by_sms(V4_D, st4, "S=1,|Ms|=1")
            def run_k(k_idx, T, bm):
                if k_idx is None:
                    return float("nan"), float("nan")
                pv = np.zeros(n4); pv[k_idx] = 1.0
                return run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, pv, T, bm, 200.0)
            ps0_0, _ = run_k(k_s0, 0.0, "step")
            ps0_3, _ = run_k(k_s0, 300.0, "glauber_kms")
            pt0_0, _ = run_k(k_t0, 0.0, "step")
            pt0_3, nt0_3 = run_k(k_t0, 300.0, "glauber_kms")
            pt1_3, _ = run_k(k_t1, 300.0, "glauber_kms")
            rec = {
                "Delta_eV": d_val, "n5_sites": meta["n5_site_B1_gs"],
                "k_s0": k_s0, "w_s0": w_s0, "k_t0": k_t0, "w_t0": w_t0, "k_t1": k_t1, "w_t1": w_t1,
                "P_S0_0K": ps0_0, "P_S0_300K": ps0_3,
                "P_T1_0_0K": pt0_0, "P_T1_0_300K": pt0_3, "nA_T1_0_300K": nt0_3,
                "P_T1_1_300K": pt1_3, "E5_8_rel_meV": meta["E5_low12_rel_meV"][8],
            }
            rows_t.append(rec)
            print(
                f"  {d_val:6.2f} | {str(meta['n5_site_B1_gs']):24s} | {ps0_0:+9.3f}% | {ps0_3:+9.3f}% | "
                f"{pt0_0:+9.3f}% | {pt0_3:+10.3f}% | {pt1_3:+10.3f}% | {nt0_3:8.3f} | {meta['E5_low12_rel_meV'][8]:9.2f} m",
                flush=True,
            )
        part2_res[f"V_{V_val}"] = rows_t
    out["part2_triplet_sign_flip_tracking"] = part2_res

    # Mandatory lam=0 & enantiomer verification at V=1.5 eV, Delta=0.85 eV
    ED0, EB0, EA0, XBD0, XAB0, E40, _, _, _ = build_uv_sectors(0.85, V=1.5, U=U, t_eV=t_eV, lam=0.0)
    p_null, _ = run_redfield_dual_bath(ED0, EB0, EA0, XBD0, XAB0, E40, Gamma, boltzmann_weights(E40, 300.0), 300.0, "glauber_kms", 200.0)
    EDL, EBL, EAL, XBDL, XABL, E4L, _, _, _ = build_uv_sectors(0.85, V=1.5, U=U, t_eV=t_eV, lam=lam, enantiomer=+1)
    EDD, EBD, EAD, XBDD, XABD, E4D, _, _, _ = build_uv_sectors(0.85, V=1.5, U=U, t_eV=t_eV, lam=lam, enantiomer=-1)
    pL, _ = run_redfield_dual_bath(EDL, EBL, EAL, XBDL, XABL, E4L, Gamma, boltzmann_weights(E4L, 300.0), 300.0, "glauber_kms", 200.0)
    pD, _ = run_redfield_dual_bath(EDD, EBD, EAD, XBDD, XABD, E4D, Gamma, boltzmann_weights(E4D, 300.0), 300.0, "glauber_kms", 200.0)
    print(f"\n[Mandatory Check at V=1.5, Delta=0.85 eV]: lam=0 -> {p_null:+.2e}% | L={pL:+.4f}%, D={pD:+.4f}%, |L+D|={abs(pL+pD):.2e}%")
    out["mandatory_check_V1.5_D0.85"] = {"lam0_null": p_null, "pL": pL, "pD": pD, "sym_err": abs(pL + pD)}
    out["elapsed_s"] = time.time() - t0

    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_f1_extended_uv.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase F.1 finished in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_f1()
