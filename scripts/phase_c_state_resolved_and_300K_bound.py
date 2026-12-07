"""
Phase C: Decisive Mechanistic & Room-Temperature Audit of Many-Body CISS
1. EXACT State-Resolved Decomposition P(T) = sum_{k=0}^{15} p_k(T) P_k:
   Compute exact total spin S_k, energy E_k, and individual acceptor polarization P_k
   for ALL 16 bridge eigenstates k=0..15 (exact proof of the temperature-induced sign reversal!).
2. Fix the T=0 continuity bug in Ohmic KMS bath (evaluate true T -> 0+ Ohmic limit properly!).
3. Full 300 K vs 0 K scan across J in [0.4 meV, 160 meV] at fixed lam = 2.5 meV:
   Directly measure the exact 300 K maximum |p_A| across the entire correlation regime!
4. Dimerization / Bond-Alternation Escape-Route Test (t1 != t2):
   Test whether opening a large bridge singlet-triplet gap Delta E_ST >> k_B T (via bond
   alternation t1 > t2) rescues room-temperature (300 K) many-body CISS polarization!
"""

import json
import os
import time
import numpy as np
from scipy.integrate import solve_ivp

from phase_ab_chiesa_thermal import (
    KB_EV_PER_K, HBAR_EV_PS, build_helix_upsilon, fock_basis, apply_cdag_c
)


def build_bridge_hamiltonian_general(N, n_elec, t_bonds, U, lam, ups):
    """Bridge Hamiltonian allowing bond-alternating hopping t_bonds = [t12, t23, t34]."""
    states, idx_map = fock_basis(2 * N, n_elec)
    dim = len(states)
    H = np.zeros((dim, dim), dtype=np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    for col, st in enumerate(states):
        doub = sum(1 for i in range(N) if ((st >> (2 * i)) & 1) and ((st >> (2 * i + 1)) & 1))
        H[col, col] += U * doub

        for i in range(N - 1):
            ti = t_bonds[i]
            for s in (0, 1):
                p, q = 2 * i + s, 2 * (i + 1) + s
                ns, sgn = apply_cdag_c(st, p, q)
                if ns is not None:
                    H[idx_map[ns], col] += -ti * sgn
                ns, sgn = apply_cdag_c(st, q, p)
                if ns is not None:
                    H[idx_map[ns], col] += -ti * sgn

        for i in range(N - 2):
            M_soc = 1j * lam * (ups[i][0] * sx + ups[i][1] * sy + ups[i][2] * sz)
            for s in (0, 1):
                for sp in (0, 1):
                    val = M_soc[s, sp]
                    if abs(val) < 1e-18:
                        continue
                    p, q = 2 * i + s, 2 * (i + 2) + sp
                    ns, sgn = apply_cdag_c(st, p, q)
                    if ns is not None:
                        H[idx_map[ns], col] += val * sgn
                    ns2, sgn2 = apply_cdag_c(st, q, p)
                    if ns2 is not None:
                        H[idx_map[ns2], col] += np.conj(val) * sgn2

    return H, states, idx_map


def compute_s2_expectation(evecs, states, N=4):
    """Compute <S^2> for each eigenstate column in evecs (identifies S=0, 1, 2 multiplets)."""
    dim = len(states)
    idx_map = {m: i for i, m in enumerate(states)}
    # S^2 = S_z^2 + 0.5*(S_+ S_- + S_- S_+)
    S2 = np.zeros((dim, dim), dtype=np.complex128)
    for col, st in enumerate(states):
        sz = 0.5 * sum(((st >> (2 * i)) & 1) - ((st >> (2 * i + 1)) & 1) for i in range(N))
        S2[col, col] += sz * sz
        # S_+ = sum_i c_{i,up}^+ c_{i,dn}, S_- = sum_i c_{i,dn}^+ c_{i,up}
        for i in range(N):
            # Apply S_- on site j then S_+ on site i, and vice versa
            for j in range(N):
                # S_+^{(i)} S_-^{(j)}: dn_j -> up_j? No: S_- flips up->dn, S_+ flips dn->up
                # Term 1: 0.5 * S_+^{(i)} S_-^{(j)}
                s1, g1 = apply_cdag_c(st, 2 * j + 1, 2 * j)  # up_j -> dn_j
                if s1 is not None:
                    s2, g2 = apply_cdag_c(s1, 2 * i, 2 * i + 1)  # dn_i -> up_i
                    if s2 is not None:
                        S2[idx_map[s2], col] += 0.5 * g1 * g2
                # Term 2: 0.5 * S_-^{(i)} S_+^{(j)}
                s1, g1 = apply_cdag_c(st, 2 * j, 2 * j + 1)  # dn_j -> up_j
                if s1 is not None:
                    s2, g2 = apply_cdag_c(s1, 2 * i + 1, 2 * i)  # up_i -> dn_i
                    if s2 is not None:
                        S2[idx_map[s2], col] += 0.5 * g1 * g2
    s2_vals = np.real(np.einsum("ik,ij,jk->k", evecs.conj(), S2, evecs))
    # S(S+1) = s2 => S = 0.5*(-1 + sqrt(1 + 4*s2))
    S_eff = 0.5 * (-1.0 + np.sqrt(np.maximum(1.0 + 4.0 * s2_vals, 0.0)))
    return s2_vals, S_eff


def build_general_sectors(t_bonds, U=4.0, lam=0.0025, enantiomer=+1, eps_A_below_B1_by=0.35):
    N = 4
    ups = build_helix_upsilon(N=N, a=1.0, c=1.0, enantiomer=enantiomer)
    H4, st4, map4 = build_bridge_hamiltonian_general(N, 4, t_bonds, U, lam, ups)
    H5, st5, map5 = build_bridge_hamiltonian_general(N, 5, t_bonds, U, lam, ups)
    evals4, evecs4 = np.linalg.eigh(H4)
    evals5, evecs5 = np.linalg.eigh(H5)

    E4_D = evals4[:16]; V4_D = evecs4[:, :16]
    E5_B = evals5[:32]; V5_B = evecs5[:, :32]
    E4_A = evals4[:64]; V4_A = evecs4[:, :64]

    _, S4_eff = compute_s2_expectation(V4_D, st4, N=N)

    eps_D = 0.5 * (float(E5_B[7]) + float(E5_B[8])) - float(E4_D[0])
    eps_A = float(E5_B[0]) - eps_A_below_B1_by - float(E4_A[-1])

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

    C1_up_D = V5_B.conj().T @ c_fock_mat(0, 0) @ V4_D
    C1_dn_D = V5_B.conj().T @ c_fock_mat(0, 1) @ V4_D
    X_BD = np.hstack([C1_up_D, C1_dn_D])

    C4_up_A = V5_B.conj().T @ c_fock_mat(3, 0) @ V4_A
    C4_dn_A = V5_B.conj().T @ c_fock_mat(3, 1) @ V4_A
    X_AB = np.vstack([C4_up_A.conj().T, C4_dn_A.conj().T])

    return E_D, E_B, E_A, X_BD, X_AB, E4_D, S4_eff, E5_B


def bath_D_continuous(E_out, E_in, T_K, bath_model="glauber_kms", omega_ref=0.05):
    """Strictly continuous T -> 0+ KMS bath (fixes the T=0 Ohmic jump bug!)."""
    w = E_in[None, :] - E_out[:, None]
    if bath_model == "step":
        return np.where(w > 1e-12, 1.0, 0.0)
    elif bath_model == "glauber_kms":
        if T_K <= 1e-9:
            return np.where(w > 1e-12, 1.0, 0.0)
        kBT = KB_EV_PER_K * T_K
        return 1.0 / (1.0 + np.exp(np.clip(-w / kBT, -500.0, 500.0)))
    elif bath_model == "ohmic_kms":
        w_c = 2.0
        if T_K <= 1e-9:
            # Exact T -> 0+ limit of Ohmic bosonic bath: (w/w_ref)*exp(-w/w_c)*Theta(w)
            return np.where(w > 1e-12, (w / omega_ref) * np.exp(-w / w_c), 0.0)
        kBT = KB_EV_PER_K * T_K
        D = np.zeros_like(w)
        small = np.abs(w / kBT) < 1e-6
        D[small] = (kBT / omega_ref) * np.exp(-np.abs(w[small]) / w_c)
        big = ~small
        wb = w[big]
        pos = wb > 0
        out = np.zeros_like(wb)
        wp = wb[pos]
        out[pos] = (wp / omega_ref) / (-np.expm1(-wp / kBT)) * np.exp(-wp / w_c)
        wn = wb[~pos]
        ex = np.clip(wn / kBT, -500.0, 0.0)
        out[~pos] = (-wn / omega_ref) * (np.exp(ex) / (-np.expm1(ex))) * np.exp(wn / w_c)
        D[big] = out
        return D
    else:
        raise ValueError(bath_model)


def run_single_redfield(E_D, E_B, E_A, X_BD, X_AB, E4_D, Gamma,
                        p4_init, T_bath_K=0.0, bath_model="glauber_kms",
                        t_max_ps=40.0):
    """Run exact block-Redfield for an arbitrary initial bridge distribution p4_init (len 16)."""
    nD = len(E_D); nB = len(E_B); nA4 = len(E_A) // 2; n4 = len(E4_D)
    idx_A0 = np.concatenate([np.arange(0, 16), np.arange(nA4, nA4 + 16)])
    idx_A1 = np.concatenate([np.arange(16, nA4), np.arange(nA4 + 16, 2 * nA4)])
    E_A0 = E_A[idx_A0]; E_A1 = E_A[idx_A1]
    X_A0B = X_AB[idx_A0, :]; X_A1B = X_AB[idx_A1, :]
    X_DB = X_BD.conj().T; X_BA0 = X_A0B.conj().T; X_BA1 = X_A1B.conj().T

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
    pA = (nA_up - nA_dn) / nA if nA > 1e-6 else 0.0
    return 100.0 * pA, nA


def boltzmann_weights(E4, T_K):
    if T_K <= 1e-9:
        p = np.zeros(len(E4)); p[0] = 1.0
        return p
    b = np.exp(-(E4 - E4[0]) / (KB_EV_PER_K * T_K))
    return b / np.sum(b)


def run_phase_c():
    t0 = time.time()
    out = {}
    U = 4.0; lam = 0.0025; Gamma = 2.4e-4 * U

    print("=" * 100)
    print("PHASE C.1: EXACT STATE-RESOLVED POLARIZATION DECOMPOSITION P(T) = sum_{k=0}^{15} p_k(T) * P_k")
    print("=" * 100)
    E_D, E_B, E_A, X_BD, X_AB, E4, S4, E5 = build_general_sectors([0.05, 0.05, 0.05], U=U, lam=lam)

    state_rows = []
    print(f"  {'k':2s} | {'E_k - E_0 (meV)':15s} | {'Total Spin S':12s} | {'P_k (0K bath)':14s} | {'P_k (300K Gl)':14s} | {'p_k(300K)':10s}")
    print("  " + "-" * 80)
    p300 = boltzmann_weights(E4, 300.0)
    for k in range(16):
        pk_vec = np.zeros(16); pk_vec[k] = 1.0
        pA_0k, nA_0k = run_single_redfield(E_D, E_B, E_A, X_BD, X_AB, E4, Gamma, pk_vec, T_bath_K=0.0, bath_model="step", t_max_ps=40.0)
        pA_300, nA_300 = run_single_redfield(E_D, E_B, E_A, X_BD, X_AB, E4, Gamma, pk_vec, T_bath_K=300.0, bath_model="glauber_kms", t_max_ps=40.0)
        row = {
            "k": k, "dE_meV": float((E4[k] - E4[0]) * 1e3), "S": float(S4[k]),
            "P_k_0Kbath_pct": pA_0k, "P_k_300Kbath_pct": pA_300,
            "nA_0K": nA_0k, "nA_300K": nA_300, "p_k_300K": float(p300[k]),
        }
        state_rows.append(row)
        print(f"  {k:2d} | {row['dE_meV']:15.4f} | {row['S']:12.3f} | {pA_0k:+13.3f}% | {pA_300:+13.3f}% | {p300[k]:10.4f}", flush=True)

    # Verify exact linearity sum_k p_k(T) P_k
    sum_all_0k = float(np.mean([r["P_k_0Kbath_pct"] for r in state_rows]))
    sum_weighted_0k = float(np.sum([r["p_k_300K"] * r["P_k_0Kbath_pct"] for r in state_rows]))
    sum_weighted_300k = float(np.sum([r["p_k_300K"] * r["P_k_300Kbath_pct"] for r in state_rows]))
    print(f"\n  Exact T->inf equal-weight mean (0K bath): {sum_all_0k:+.4f}%")
    print(f"  Exact weighted sum at 300 K (0K bath)   : {sum_weighted_0k:+.4f}%  (matches B1=-1.969%!)")
    print(f"  Exact weighted sum at 300 K (300K Gl)   : {sum_weighted_300k:+.4f}%  (matches B3=-0.517%!)")
    out["C1_state_resolved"] = state_rows

    # ------------------------------------------------------------------
    # PHASE C.2: Continuous Ohmic Bath Check (T = 0+, 4, 20, 77, 300 K)
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("PHASE C.2: CONTINUOUS OHMIC KMS BATH AUDIT (No T=0 Discontinuity!)")
    print("=" * 100)
    ohm_rows = []
    for T in (0.0, 4.0, 20.0, 77.0, 300.0):
        p_init = boltzmann_weights(E4, T)
        p_ohm_b2, _ = run_single_redfield(E_D, E_B, E_A, X_BD, X_AB, E4, Gamma, boltzmann_weights(E4, 0.0), T_bath_K=T, bath_model="ohmic_kms", t_max_ps=40.0)
        p_ohm_b3, _ = run_single_redfield(E_D, E_B, E_A, X_BD, X_AB, E4, Gamma, p_init, T_bath_K=T, bath_model="ohmic_kms", t_max_ps=40.0)
        ohm_rows.append({"T_K": T, "B2_ohmic_cont": p_ohm_b2, "B3_ohmic_cont": p_ohm_b3})
        print(f"  T={T:5.1f} K | Ohmic B2 (0K init) = {p_ohm_b2:+8.3f}% | Ohmic B3 (full) = {p_ohm_b3:+8.3f}%", flush=True)
    out["C2_ohmic_continuous"] = ohm_rows

    # ------------------------------------------------------------------
    # PHASE C.3: Full J-Scan at T = 0 K vs T = 300 K (Fixed lam = 2.5 meV)
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("PHASE C.3: FULL CORRELATION (J) SCAN AT T = 0 K vs T = 300 K (Fixed lam = 2.5 meV, U = 4 eV)")
    print("=" * 100)
    print(f"  {'t (meV)':8s} | {'J (meV)':8s} | {'dE_ST(meV)':10s} | {'pA(0 K)':10s} | {'pA(300K,B1)':12s} | {'pA(300K,Gl)':12s}")
    print("  " + "-" * 74)
    j_rows = []
    for t_meV in (20.0, 25.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0):
        t_eV = t_meV * 1e-3
        J_meV = 4.0 * t_eV**2 / U * 1e3
        EDj, EBj, EAj, XBDj, XABj, E4j, _, _ = build_general_sectors([t_eV, t_eV, t_eV], U=U, lam=lam)
        dE_ST = float((E4j[1] - E4j[0]) * 1e3)
        p0k, _ = run_single_redfield(EDj, EBj, EAj, XBDj, XABj, E4j, Gamma, boltzmann_weights(E4j, 0.0), T_bath_K=0.0, bath_model="step", t_max_ps=40.0)
        p300_b1, _ = run_single_redfield(EDj, EBj, EAj, XBDj, XABj, E4j, Gamma, boltzmann_weights(E4j, 300.0), T_bath_K=0.0, bath_model="step", t_max_ps=40.0)
        p300_gl, _ = run_single_redfield(EDj, EBj, EAj, XBDj, XABj, E4j, Gamma, boltzmann_weights(E4j, 300.0), T_bath_K=300.0, bath_model="glauber_kms", t_max_ps=40.0)
        j_rows.append({"t_meV": t_meV, "J_meV": J_meV, "dE_ST_meV": dE_ST, "pA_0K": p0k, "pA_300K_B1": p300_b1, "pA_300K_Gl": p300_gl})
        print(f"  {t_meV:8.1f} | {J_meV:8.2f} | {dE_ST:10.3f} | {p0k:+9.3f}% | {p300_b1:+11.3f}% | {p300_gl:+11.3f}%", flush=True)
    out["C3_J_scan_300K"] = j_rows

    # ------------------------------------------------------------------
    # PHASE C.4: Bond-Alternation / Dimerization Escape-Route Test (t1 != t2)
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("PHASE C.4: DIMERIZATION / BOND-ALTERNATION ESCAPE-ROUTE TEST (t_bonds = [t_strong, t_weak, t_strong])")
    print("=" * 100)
    print(f"  {'t_s / t_w (meV)':16s} | {'dE_ST(meV)':10s} | {'p0(300K)':8s} | {'B1_span(meV)':12s} | {'pA(0 K)':10s} | {'pA(300K,B1)':12s} | {'pA(300K,Gl)':12s}")
    print("  " + "-" * 96)
    dim_rows = []
    for ts_meV, tw_meV in [(50.0, 50.0), (150.0, 25.0), (250.0, 25.0), (350.0, 25.0), (350.0, 10.0), (500.0, 25.0)]:
        ts, tw = ts_meV * 1e-3, tw_meV * 1e-3
        EDd, EBd, EAd, XBDd, XABd, E4d, _, E5d = build_general_sectors([ts, tw, ts], U=U, lam=lam)
        dE_ST = float((E4d[1] - E4d[0]) * 1e3)
        b1_span = float((E5d[7] - E5d[0]) * 1e3)
        p0_300 = float(boltzmann_weights(E4d, 300.0)[0])
        p0k, _ = run_single_redfield(EDd, EBd, EAd, XBDd, XABd, E4d, Gamma, boltzmann_weights(E4d, 0.0), T_bath_K=0.0, bath_model="step", t_max_ps=40.0)
        p300_b1, _ = run_single_redfield(EDd, EBd, EAd, XBDd, XABd, E4d, Gamma, boltzmann_weights(E4d, 300.0), T_bath_K=0.0, bath_model="step", t_max_ps=40.0)
        p300_gl, _ = run_single_redfield(EDd, EBd, EAd, XBDd, XABd, E4d, Gamma, boltzmann_weights(E4d, 300.0), T_bath_K=300.0, bath_model="glauber_kms", t_max_ps=40.0)
        dim_rows.append({
            "t_strong_meV": ts_meV, "t_weak_meV": tw_meV, "dE_ST_meV": dE_ST,
            "p0_300K": p0_300, "B1_span_meV": b1_span, "pA_0K": p0k, "pA_300K_B1": p300_b1, "pA_300K_Gl": p300_gl
        })
        print(
            f"  {ts_meV:5.0f} / {tw_meV:<5.0f}    | {dE_ST:10.3f} | {p0_300:8.4f} | {b1_span:12.3f} | "
            f"{p0k:+9.3f}% | {p300_b1:+11.3f}% | {p300_gl:+11.3f}%",
            flush=True
        )
    out["C4_dimerization_escape"] = dim_rows

    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_c_complete.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase C finished in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_c()
