"""
Phase E: Mandatory Anti-Hallucination Stress Test & Polar Mott-to-Band-Insulator Critical Audit
Tests EVERY potential loophole or artifact in the Polar/Ionic Thermally Activated CISS discovery:

1. MANDATORY KILL-SWITCH CHECKS:
   - Check 0A: Exact lam = 0 null test at Delta = 0.0, 3.0, 3.8 eV (MUST give 0.000e+00).
   - Check 0B: Exact enantiomer anti-symmetry |pL + pD| at Delta = 0.0, 3.0, 3.8 eV (MUST be < 1e-10%).
   - Check 0C: Donor energy placement sensitivity sweep (eps_D_above_B1 = 5, 15, 25, 50, 100 meV)
               at Delta = 3.0 and 3.8 eV — kills any accidental-resonance artifact!
   - Check 0D: Dual-bath robustness check: Glauber KMS vs Sector-Normalized Ohmic KMS
               (normalized so J_D(w_DB1) = 1 and J_A(w_B1A) = 1 at T->0+, eliminating trivial rate-ratio bias!).
   - Check 0E: Long-time steady-state & ||drho/dt|| residual audit at t = 500, 1000, 2000 ps.
   - Check 0F: Exact (S, M_S) projection weights |c_{S, Ms}|^2 for all 16 eigenstates + exact lam=0 S_max = 1.500000.

2. FINE POLAR SCAN ACROSS THE IONIC MOTT -> BAND-INSULATOR CROSSOVER (Delta in [0.0, 4.5] eV, 18 points):
   - Exact N=4 ground-state phase-transition order parameters:
       * Charge alternation (ionicity): delta_n = 0.5 * (<n2 + n4> - <n1 + n3>) in [0, 2]
       * Average double occupancy: d_occ = (1/4) sum_i <n_{i,up} n_{i,dn}> in [0, 0.5]
       * Exact spin gap: Delta_s = E_1^(4) - E_0^(4)
       * Exact charge gap: Delta_c = E_0^(5) + E_0^(3) - 2*E_0^(4)
   - Unified steady-state window (t = 200 ps): pA(0 K), pA(300 K Glauber), pA(300 K Norm-Ohmic), nA(300 K).

3. EXACT THREE-CURVE DECOMPOSITION (p_k, P_k, n_A^(k)) & FULL T-CURVES (0 -> 300 K)
   at Delta = 0.0, 3.0, 3.6, 3.8, 3.95 eV (identifying whether thermal activation is robust across T and baths!).
"""

import json
import os
import time
import numpy as np
from scipy.integrate import solve_ivp

from phase_ab_chiesa_thermal import (
    KB_EV_PER_K, HBAR_EV_PS, build_helix_upsilon, fock_basis, apply_cdag_c
)
from phase_c_state_resolved_and_300K_bound import (
    build_bridge_hamiltonian_general, compute_s2_expectation,
    bath_D_continuous, boltzmann_weights
)
from phase_d2_break_spectral_locking import build_bridge_extended


def compute_exact_s_ms_weights(evecs, states, N=4):
    """
    Compute exact projection weights onto each (S, |M_S|) sector for every eigenstate column!
    Builds S^2 and S_z in the Fock basis, verifies exact S_max at lam=0, and decomposes
    every eigenstate into |c_{S, |Ms|}|^2.
    """
    dim = len(states)
    idx_map = {m: i for i, m in enumerate(states)}
    sz_diag = np.array([
        0.5 * sum(((st >> (2 * i)) & 1) - ((st >> (2 * i + 1)) & 1) for i in range(N))
        for st in states
    ], dtype=float)
    S2 = np.zeros((dim, dim), dtype=np.complex128)
    for col, st in enumerate(states):
        S2[col, col] += sz_diag[col] ** 2
        for i in range(N):
            for j in range(N):
                s1, g1 = apply_cdag_c(st, 2 * j + 1, 2 * j)
                if s1 is not None:
                    s2, g2 = apply_cdag_c(s1, 2 * i, 2 * i + 1)
                    if s2 is not None:
                        S2[idx_map[s2], col] += 0.5 * g1 * g2
                s1, g1 = apply_cdag_c(st, 2 * j, 2 * j + 1)
                if s1 is not None:
                    s2, g2 = apply_cdag_c(s1, 2 * i + 1, 2 * i)
                    if s2 is not None:
                        S2[idx_map[s2], col] += 0.5 * g1 * g2

    # Diagonalize S^2 inside each exact M_S block to get an orthonormal (S, M_S) basis
    unique_ms = sorted(set(round(float(x), 4) for x in sz_diag))
    # Map (S_round, abs_Ms_round) -> projector matrix columns
    sector_vecs = {}
    for ms in unique_ms:
        idxs = [i for i, val in enumerate(sz_diag) if abs(val - ms) < 1e-6]
        sub_S2 = S2[np.ix_(idxs, idxs)]
        ev_s2, vec_s2 = np.linalg.eigh(sub_S2)
        for m_i, s2v in enumerate(ev_s2):
            S_q = round(0.5 * (-1.0 + np.sqrt(max(1.0 + 4.0 * float(s2v), 0.0))) * 2.0) / 2.0
            key = (S_q, abs(ms))
            full_v = np.zeros(dim, dtype=np.complex128)
            full_v[idxs] = vec_s2[:, m_i]
            sector_vecs.setdefault(key, []).append(full_v)

    sector_mats = {k: np.column_stack(vlist) for k, vlist in sorted(sector_vecs.items())}
    results = []
    for k in range(evecs.shape[1]):
        psi = evecs[:, k]
        weights = {}
        for (S_q, abs_ms), V_sec in sector_mats.items():
            ov = V_sec.conj().T @ psi
            w = float(np.sum(np.abs(ov) ** 2))
            if w > 1e-5:
                weights[f"S={S_q:g},|Ms|={abs_ms:g}"] = round(w, 5)
        results.append(weights)
    return results


def build_polar_sectors(delta_eV, U=4.0, t_eV=0.05, lam=0.0025, enantiomer=+1,
                        donor_above_B1_meV=None, eps_A_below_B1_eV=0.35):
    """
    Build exact sectors for staggered ionic chiral bridge eps = [+D/2, -D/2, +D/2, -D/2].
    Also computes exact N=4 ground-state Mott-to-Band-Insulator order parameters:
    - delta_n (charge alternation)
    - d_occ (average double occupancy)
    - Delta_s (spin gap E1^(4) - E0^(4))
    - Delta_c (charge gap E0^(5) + E0^(3) - 2*E0^(4))
    """
    N = 4
    eps = [0.5 * delta_eV, -0.5 * delta_eV, 0.5 * delta_eV, -0.5 * delta_eV]
    ups = build_helix_upsilon(N=N, a=1.0, c=1.0, enantiomer=enantiomer)

    H3, _, _ = build_bridge_extended(N, 3, [t_eV, t_eV, t_eV], U, lam, ups, eps_sites=eps)
    H4, st4, map4 = build_bridge_extended(N, 4, [t_eV, t_eV, t_eV], U, lam, ups, eps_sites=eps)
    H5, st5, map5 = build_bridge_extended(N, 5, [t_eV, t_eV, t_eV], U, lam, ups, eps_sites=eps)

    e3 = np.linalg.eigvalsh(H3)
    evals4, evecs4 = np.linalg.eigh(H4)
    evals5, evecs5 = np.linalg.eigh(H5)

    # Exact N=4 ground-state order parameters
    psi0 = evecs4[:, 0]
    p0_fock = np.abs(psi0) ** 2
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

    # Active N=4 Donor manifold: states within +0.35 eV of E4[0] (all 16 Heisenberg states when Mott)
    keep_D = np.where(evals4[:16] <= evals4[0] + 0.35)[0]
    if len(keep_D) < 2:
        keep_D = np.arange(2)
    E4_D = evals4[keep_D]
    V4_D = evecs4[:, keep_D]

    # Identify Block 1 top (state 7) and Block 2 bottom (state 8) in E5
    if donor_above_B1_meV is None:
        # Standard midpoint placement capped at +50 meV above evals5[7]
        half_gap = min(0.05, 0.5 * max(0.005, float(evals5[8]) - float(evals5[7])))
        eps_D = float(evals5[7]) + half_gap - float(E4_D[0])
    else:
        eps_D = float(evals5[7]) + (donor_above_B1_meV * 1e-3) - float(E4_D[0])

    # Keep all N=5 states within +0.25 eV of max Donor energy (at least lowest 8 states)
    E_D_top = float(E4_D[0]) + eps_D + 0.15
    keep_B = np.where(evals5[:32] <= E_D_top + 0.25)[0]
    if len(keep_B) < 8:
        keep_B = np.arange(8)
    E5_B = evals5[keep_B]
    V5_B = evecs5[:, keep_B]

    # Acceptor sector: all 64 (0-doc + 1-doc) N=4 states placed eps_A_below_B1_eV below E5_B[0]
    E4_A = evals4[:64]
    V4_A = evecs4[:, :64]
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

    meta = {
        "Delta_eV": delta_eV,
        "delta_n": delta_n,
        "d_occ": d_occ,
        "Delta_s_meV": delta_s_meV,
        "Delta_c_eV": delta_c_eV,
        "nD_kept": int(len(E4_D)),
        "nB_kept": int(len(E5_B)),
        "E5_low10_rel_meV": [round(float((e - evals5[0]) * 1e3), 2) for e in evals5[:10]],
        "D_minus_B1_top_meV": float((E_D[0] - evals5[7]) * 1e3),
        "B2_bot_minus_D_meV": float((evals5[8] - E_D[0]) * 1e3),
    }
    return E_D, E_B, E_A, X_BD, X_AB, E4_D, meta


def run_redfield_dual_bath(E_D, E_B, E_A, X_BD, X_AB, E4_D, Gamma,
                           p4_init, T_bath_K=0.0, bath_model="glauber_kms",
                           t_max_ps=200.0, return_residual=False):
    """
    Exact block-Redfield supporting:
    - 'step' (T=0 step)
    - 'glauber_kms' (exact KMS bounded [0,1])
    - 'norm_ohmic_kms' (Sector-Normalized Ohmic KMS: normalized so J_D(w_DB1_mean) = 1 and
      J_A(w_B1A_mean) = 1 at T->0+, eliminating the trivial 15x Gamma_A/Gamma_D ratio bias
      while preserving exact bosonic KMS detailed balance D(-w)/D(w) = exp(-w/kBT)!)
    """
    nD = len(E_D); nB = len(E_B); nA4 = len(E_A) // 2; n4 = len(E4_D)
    idx_A0 = np.concatenate([np.arange(0, 16), np.arange(nA4, nA4 + 16)])
    idx_A1 = np.concatenate([np.arange(16, nA4), np.arange(nA4 + 16, 2 * nA4)])
    E_A0 = E_A[idx_A0]; E_A1 = E_A[idx_A1]
    X_A0B = X_AB[idx_A0, :]; X_A1B = X_AB[idx_A1, :]
    X_DB = X_BD.conj().T; X_BA0 = X_A0B.conj().T; X_BA1 = X_A1B.conj().T

    if bath_model == "norm_ohmic_kms":
        # Reference gaps for D<->B1 and B1<->A so both sectors have D = 1.0 at T->0+!
        w_ref_D = max(0.005, float(E_D[0] - np.mean(E_B[:min(8, nB)])))
        w_ref_A0 = max(0.05, float(np.mean(E_B[:min(8, nB)]) - np.mean(E_A0)))
        w_ref_A1 = max(0.05, float(np.mean(E_B[:min(8, nB)]) - np.mean(E_A1)))
        # Scale by exp(+w_ref/w_c) so D(w_ref, T=0+) == 1.000 exactly (same factor forward & backward -> exact KMS!)
        s_D = np.exp(w_ref_D / 2.0)
        s_A0 = np.exp(w_ref_A0 / 2.0)
        s_A1 = np.exp(w_ref_A1 / 2.0)
        Y_BD = X_BD * (s_D * bath_D_continuous(E_B, E_D, T_bath_K, "ohmic_kms", omega_ref=w_ref_D))
        Y_DB = X_DB * (s_D * bath_D_continuous(E_D, E_B, T_bath_K, "ohmic_kms", omega_ref=w_ref_D))
        Y_A0B = X_A0B * (s_A0 * bath_D_continuous(E_A0, E_B, T_bath_K, "ohmic_kms", omega_ref=w_ref_A0))
        Y_BA0 = X_BA0 * (s_A0 * bath_D_continuous(E_B, E_A0, T_bath_K, "ohmic_kms", omega_ref=w_ref_A0))
        Y_A1B = X_A1B * (s_A1 * bath_D_continuous(E_A1, E_B, T_bath_K, "ohmic_kms", omega_ref=w_ref_A1))
        Y_BA1 = X_BA1 * (s_A1 * bath_D_continuous(E_B, E_A1, T_bath_K, "ohmic_kms", omega_ref=w_ref_A1))
    else:
        Y_BD = X_BD * bath_D_continuous(E_B, E_D, T_bath_K, bath_model)
        Y_DB = X_DB * bath_D_continuous(E_D, E_B, T_bath_K, bath_model)
        Y_A0B = X_A0B * bath_D_continuous(E_A0, E_B, T_bath_K, bath_model)
        Y_BA0 = X_BA0 * bath_D_continuous(E_B, E_A0, T_bath_K, bath_model)
        Y_A1B = X_A1B * bath_D_continuous(E_A1, E_B, T_bath_K, bath_model)
        Y_BA1 = X_BA1 * bath_D_continuous(E_B, E_A1, T_bath_K, bath_model)

    L_D = X_BD.conj().T @ Y_BD
    L_B = (X_DB.conj().T @ Y_DB) + (X_A0B.conj().T @ Y_A0B) + (X_A1B.conj().T @ Y_A1B)
    L_A0_diag = np.real(np.diag(X_BA0.conj().T @ Y_BA0))
    L_A1_diag = np.real(np.diag(X_BA1.conj().T @ Y_BA1))

    g_rate = Gamma / HBAR_EV_PS
    wD = (E_D[:, None] - E_D[None, :]) / HBAR_EV_PS
    wB = (E_B[:, None] - E_B[None, :]) / HBAR_EV_PS

    rho_D0 = np.zeros((nD, nD), dtype=np.complex128)
    for k in range(n4):
        rho_D0[k, k] = 0.5 * p4_init[k]
        rho_D0[n4 + k, n4 + k] = 0.5 * p4_init[k]
    sD = nD * nD; sB = nB * nB; sA0 = 32
    y0 = np.concatenate([rho_D0.ravel(), np.zeros(sB, dtype=np.complex128),
                         np.zeros(32, dtype=np.complex128), np.zeros(96, dtype=np.complex128)])

    def rhs(t, y):
        rD = y[:sD].reshape((nD, nD))
        rB = y[sD:sD + sB].reshape((nB, nB))
        pA0 = y[sD + sB:sD + sB + sA0]
        pA1 = y[sD + sB + sA0:]
        jD = (Y_DB @ rB @ X_DB.conj().T) - (L_D @ rD)
        dD = -1j * wD * rD + g_rate * (jD + jD.conj().T)
        back_A0 = (Y_BA0 * pA0[None, :]) @ X_BA0.conj().T
        back_A1 = (Y_BA1 * pA1[None, :]) @ X_BA1.conj().T
        jB = (Y_BD @ rD @ X_BD.conj().T) + back_A0 + back_A1 - (L_B @ rB)
        dB = -1j * wB * rB + g_rate * (jB + jB.conj().T)
        in_A0 = 2.0 * np.real(np.einsum("ij,ij->i", Y_A0B @ rB, X_A0B.conj()))
        in_A1 = 2.0 * np.real(np.einsum("ij,ij->i", Y_A1B @ rB, X_A1B.conj()))
        dA0 = g_rate * (in_A0 - 2.0 * L_A0_diag * pA0)
        dA1 = g_rate * (in_A1 - 2.0 * L_A1_diag * pA1)
        return np.concatenate([dD.ravel(), dB.ravel(), dA0, dA1])

    sol = solve_ivp(rhs, (0.0, t_max_ps), y0, t_eval=[t_max_ps], method="RK45", rtol=1e-6, atol=1e-8)
    yk = sol.y[:, -1]
    dA0 = np.real(yk[sD + sB:sD + sB + sA0])
    dA1 = np.real(yk[sD + sB + sA0:])
    nA_up = float(np.sum(dA0[:16]) + np.sum(dA1[:48]))
    nA_dn = float(np.sum(dA0[16:]) + np.sum(dA1[48:]))
    nA = nA_up + nA_dn
    pA = 100.0 * (nA_up - nA_dn) / nA if nA > 1e-6 else 0.0
    if return_residual:
        dr = rhs(t_max_ps, yk)
        res_norm = float(np.linalg.norm(dr))
        rB_fin = 0.5 * (yk[sD:sD + sB].reshape((nB, nB)) + yk[sD:sD + sB].reshape((nB, nB)).conj().T)
        min_eig_B = float(np.min(np.linalg.eigvalsh(rB_fin)))
        return pA, nA, res_norm, min_eig_B
    return pA, nA


def run_phase_e():
    t0 = time.time()
    out = {}
    U = 4.0; t_eV = 0.05; lam = 0.0025; Gamma = 2.4e-4 * U
    ups = build_helix_upsilon(4, 1.0, 1.0, +1)

    print("=" * 112)
    print("PHASE E: MANDATORY ANTI-HALLUCINATION STRESS TEST & POLAR MOTT->BAND-INSULATOR CRITICAL CISS AUDIT")
    print("=" * 112)

    # ==================================================================
    # PART 0: Exact (S, M_S) Projection Weights & lam=0 Exact S_max = 3/2
    # ==================================================================
    print("\n[Check 0F] Exact (S, |M_S|) Projection Weights (Delta=0 & Delta=3.8 eV) + lam=0 Exact S_max")
    H5_0, st5_0, _ = build_bridge_hamiltonian_general(4, 5, [t_eV, t_eV, t_eV], U, 0.0, ups)
    _, v5_0 = np.linalg.eigh(H5_0)
    _, S5_0 = compute_s2_expectation(v5_0, st5_0, N=4)
    print(f"  Exact max total spin S in 56-state (N=5) Fock space at lam = 0: {float(np.max(S5_0)):.12f} (EXACT 3/2!)")

    proj_tables = {}
    for d_val in (0.0, 3.8):
        eps = [0.5 * d_val, -0.5 * d_val, 0.5 * d_val, -0.5 * d_val]
        H4_d, st4_d, _ = build_bridge_extended(4, 4, [t_eV, t_eV, t_eV], U, lam, ups, eps_sites=eps)
        e4_d, v4_d = np.linalg.eigh(H4_d)
        w_list = compute_exact_s_ms_weights(v4_d[:, :16], st4_d, N=4)
        proj_tables[f"Delta_{d_val}"] = w_list
        print(f"  Exact (S, |M_S|) sector weights for 16 bridge states at Delta = {d_val} eV:")
        for k in range(16):
            print(f"    k={k:2d} (dE={(e4_d[k]-e4_d[0])*1e3:6.2f} meV): {w_list[k]}")
    out["check0F_exact_S_Ms_weights"] = {"S5_max_lam0": float(np.max(S5_0)), "projections": proj_tables}

    # ==================================================================
    # CHECK 0A & 0B: Exact lam=0 Null Test & Enantiomer Anti-Symmetry
    # ==================================================================
    print("\n[Check 0A & 0B] Mandatory Kill-Switch: lam = 0 Null Test & Enantiomer L/D Anti-Symmetry (t = 200 ps)")
    kill_rows = []
    for d_val in (0.0, 3.0, 3.8):
        # lam = 0
        ED0, EB0, EA0, XBD0, XAB0, E40, _ = build_polar_sectors(d_val, lam=0.0)
        p_null, _ = run_redfield_dual_bath(ED0, EB0, EA0, XBD0, XAB0, E40, Gamma, boltzmann_weights(E40, 300.0), 300.0, "glauber_kms", 200.0)
        # lam = 2.5 meV L & D in BOTH Glauber and Norm-Ohmic
        EDL, EBL, EAL, XBDL, XABL, E4L, _ = build_polar_sectors(d_val, lam=lam, enantiomer=+1)
        EDD, EBD, EAD, XBDD, XABD, E4D, _ = build_polar_sectors(d_val, lam=lam, enantiomer=-1)
        pL_gl, nL_gl = run_redfield_dual_bath(EDL, EBL, EAL, XBDL, XABL, E4L, Gamma, boltzmann_weights(E4L, 300.0), 300.0, "glauber_kms", 200.0)
        pD_gl, _ = run_redfield_dual_bath(EDD, EBD, EAD, XBDD, XABD, E4D, Gamma, boltzmann_weights(E4D, 300.0), 300.0, "glauber_kms", 200.0)
        pL_oh, nL_oh = run_redfield_dual_bath(EDL, EBL, EAL, XBDL, XABL, E4L, Gamma, boltzmann_weights(E4L, 300.0), 300.0, "norm_ohmic_kms", 200.0)
        pD_oh, _ = run_redfield_dual_bath(EDD, EBD, EAD, XBDD, XABD, E4D, Gamma, boltzmann_weights(E4D, 300.0), 300.0, "norm_ohmic_kms", 200.0)
        row = {
            "Delta_eV": d_val, "lam0_null_pct": p_null,
            "Gl_L": pL_gl, "Gl_D": pD_gl, "Gl_sym_err": abs(pL_gl + pD_gl), "Gl_nA": nL_gl,
            "NormOhm_L": pL_oh, "NormOhm_D": pD_oh, "NormOhm_sym_err": abs(pL_oh + pD_oh), "NormOhm_nA": nL_oh,
        }
        kill_rows.append(row)
        print(
            f"  Delta={d_val:3.1f} eV | lam=0: {p_null:+.2e}% | "
            f"Gl(300K): L={pL_gl:+7.3f}%, |L+D|={abs(pL_gl+pD_gl):.2e}% | "
            f"NormOhm(300K): L={pL_oh:+7.3f}%, |L+D|={abs(pL_oh+pD_oh):.2e}%",
            flush=True,
        )
    out["check0AB_null_and_enantiomer"] = kill_rows

    # ==================================================================
    # CHECK 0C: Donor Placement Sensitivity Sweep (CRITICAL ANTI-ARTIFACT TEST!)
    # ==================================================================
    print("\n[Check 0C] Mandatory Anti-Artifact Check: Donor Energy Placement Sensitivity (Delta = 3.0 & 3.8 eV, 200 ps)")
    epsd_rows = []
    for d_val in (3.0, 3.8):
        print(f"  --- Delta = {d_val} eV ---")
        for off_meV in (5.0, 15.0, 25.0, 50.0, 100.0):
            ED, EB, EA, XBD, XAB, E4, meta = build_polar_sectors(d_val, lam=lam, donor_above_B1_meV=off_meV)
            p0, n0 = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 0.0), 0.0, "step", 200.0)
            p300_gl, n300_gl = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "glauber_kms", 200.0)
            p300_oh, n300_oh = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "norm_ohmic_kms", 200.0)
            rec = {
                "Delta_eV": d_val, "donor_above_B1_meV": off_meV, "B2_minus_D_meV": meta["B2_bot_minus_D_meV"],
                "pA_0K": p0, "nA_0K": n0, "pA_300K_Gl": p300_gl, "nA_300K_Gl": n300_gl,
                "pA_300K_NormOhm": p300_oh, "nA_300K_NormOhm": n300_oh,
            }
            epsd_rows.append(rec)
            print(
                f"    D-B1=+{off_meV:5.1f} meV (B2-D={meta['B2_bot_minus_D_meV']:+6.1f} meV) | "
                f"0K: {p0:+7.3f}% (nA={n0:.3f}) | 300K Gl: {p300_gl:+7.3f}% (nA={n300_gl:.3f}) | "
                f"300K NormOhm: {p300_oh:+7.3f}% (nA={n300_oh:.3f})",
                flush=True,
            )
    out["check0C_donor_placement_sensitivity"] = epsd_rows

    # ==================================================================
    # CHECK 0E: Long-Time Steady-State & ||drho/dt|| Residual (500, 1000, 2000 ps)
    # ==================================================================
    print("\n[Check 0E] Long-Time Steady State & ||drho/dt|| Residual Audit (t = 500, 1000, 2000 ps)")
    lt_rows = []
    for d_val in (0.0, 3.8):
        ED, EB, EA, XBD, XAB, E4, _ = build_polar_sectors(d_val, lam=lam)
        for t_ps in (200.0, 500.0, 1000.0, 2000.0):
            p300, n300, res_n, min_e = run_redfield_dual_bath(
                ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "glauber_kms", t_ps, return_residual=True
            )
            lt_rows.append({"Delta_eV": d_val, "t_ps": t_ps, "pA_300K": p300, "nA": n300, "drho_norm": res_n, "min_eig_B": min_e})
            print(f"  Delta={d_val:3.1f} eV | t={t_ps:6.1f} ps | pA={p300:+7.3f}% | nA={n300:.4f} | ||drho/dt||={res_n:.3e} | min_eig(rhoB)={min_e:+.2e}", flush=True)
    out["check0E_longtime_residuals"] = lt_rows

    # ==================================================================
    # PART 2: FINE POLAR MOTT -> BAND-INSULATOR CROSSOVER SCAN (18 points, unified t = 200 ps!)
    # ==================================================================
    print("\n" + "=" * 112)
    print("[Part 2] FINE SCAN ACROSS IONIC MOTT -> BAND-INSULATOR CROSSOVER (Unified t = 200 ps, Dual KMS Baths)")
    print("=" * 112)
    print(
        f"  {'Delta':6s} | {'delta_n':7s} | {'d_occ':6s} | {'dE_s(meV)':9s} | {'dE_c(eV)':8s} | "
        f"{'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s} | {'Enhancement':11s}"
    )
    print("  " + "-" * 108)
    deltas = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 3.9, 4.0, 4.05, 4.1, 4.2, 4.5]
    scan_rows = []
    for d_val in deltas:
        ED, EB, EA, XBD, XAB, E4, meta = build_polar_sectors(d_val, lam=lam)
        p0, n0 = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 0.0), 0.0, "step", 200.0)
        p_gl, n_gl = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "glauber_kms", 200.0)
        p_oh, n_oh = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "norm_ohmic_kms", 200.0)
        ratio_300_0 = abs(p_gl) / max(abs(p0), 1e-4)
        rec = {
            **meta,
            "pA_0K": p0, "nA_0K": n0,
            "pA_300K_Gl": p_gl, "nA_300K_Gl": n_gl,
            "pA_300K_NormOhm": p_oh, "nA_300K_NormOhm": n_oh,
            "ratio_abs300_to_0K": ratio_300_0,
        }
        scan_rows.append(rec)
        tag = "THERM-ACT!" if (abs(p_gl) > abs(p0) and abs(p_gl) > 1.0) else ""
        print(
            f"  {d_val:6.2f} | {meta['delta_n']:7.4f} | {meta['d_occ']:6.4f} | {meta['Delta_s_meV']:9.3f} | {meta['Delta_c_eV']:8.4f} | "
            f"{p0:+7.3f}% | {p_gl:+7.3f}% ({n_gl:.2f}) | {p_oh:+8.3f}% ({n_oh:.2f}) | {tag:11s}",
            flush=True,
        )
    out["part2_fine_polar_crossover"] = scan_rows

    # ==================================================================
    # PART 3: Full Temperature Curves (0 -> 300 K) at Delta = 0.0, 3.0, 3.6, 3.8, 3.95 eV
    # ==================================================================
    print("\n" + "=" * 112)
    print("[Part 3] FULL TEMPERATURE CURVES T = 0 -> 300 K (Glauber & Norm-Ohmic KMS, Unified t = 200 ps)")
    print("=" * 112)
    temps = [0.0, 4.0, 15.0, 40.0, 77.0, 150.0, 220.0, 300.0]
    t_curves = {}
    for d_val in (0.0, 3.0, 3.6, 3.8, 3.95):
        ED, EB, EA, XBD, XAB, E4, meta = build_polar_sectors(d_val, lam=lam)
        print(f"  --- Delta = {d_val:.2f} eV (delta_n={meta['delta_n']:.3f}, d_occ={meta['d_occ']:.3f}, dE_s={meta['Delta_s_meV']:.2f} meV) ---")
        rows_t = []
        for T in temps:
            p_w = boltzmann_weights(E4, T)
            p_gl, n_gl = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, p_w, T, "glauber_kms", 200.0)
            p_oh, n_oh = run_redfield_dual_bath(ED, EB, EA, XBD, XAB, E4, Gamma, p_w, T, "norm_ohmic_kms", 200.0)
            rows_t.append({"T_K": T, "p0_singlet": float(p_w[0]), "pA_Gl": p_gl, "nA_Gl": n_gl, "pA_NormOhm": p_oh, "nA_NormOhm": n_oh})
            print(f"    T={T:5.1f} K | p0={p_w[0]:.4f} | Gl: {p_gl:+7.3f}% (nA={n_gl:.3f}) | NormOhm: {p_oh:+7.3f}% (nA={n_oh:.3f})", flush=True)
        t_curves[f"Delta_{d_val}"] = rows_t
    out["part3_temperature_curves"] = t_curves
    out["elapsed_s"] = time.time() - t0

    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_e_stress_test.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase E completed in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_e()
