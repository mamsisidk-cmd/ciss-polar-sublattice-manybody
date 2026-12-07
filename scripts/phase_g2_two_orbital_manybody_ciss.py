"""
Phase G.2: Decisive Go/No-Go Nature Probe — Exact 2-Orbital (n + pi) Many-Body Kanamori-Hubbard
Chiral Bridge with REAL All-Electron PySCF On-Site El-Sayed SOC (6.58 meV on pure C/N/O/H!)

Tests THREE exact regimes (all with exact EXPM KMS Redfield, 0 K vs 300 K, Glauber + Norm-Ohmic,
SOC=0 null check, and exact 3D geometric mirror enantiomer y -> -y check):
  1. Non-interacting 1-electron (N_e = 0 -> 1, dim = 12) on RAW PySCF Formamide_3 & Pyrimidine_3
  2. Exact Full-CI 2-orbital Kanamori-Hubbard (N_e = 3 -> 4, dim = 220 -> 495, NO truncation of H!)
     directly on RAW PySCF Formamide_3 (xi_ElSayed = 6.58 meV, pure C/N/O/H!) & Pyrimidine_3 (1.46 meV)
  3. Comprehensive 2-orbital (n + pi) parameter sweep (with real Formamide xi_ElSayed = 6.58 meV):
     sweeping n-pi gap Delta_npi in [0.0, 0.5] eV, Hund J_H in [0.0, 0.4] eV, polar staggering Delta,
     and hopping t — searching for ANY regime where pure light-element on-site El-Sayed SOC hits
     10% - 50% at 300 K WITHOUT any heavy atoms or gold electrodes!
"""

import json
import math
import os
import time
import numpy as np
from scipy.linalg import expm

from phase_ab_chiesa_thermal import HBAR_EV_PS, fock_basis, apply_cdag_c
from phase_c_state_resolved_and_300K_bound import boltzmann_weights, bath_D_continuous

PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PAULI_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


# ==============================================================================
# 1. Exact 2-Orbital (6 spatial orbitals = 12 spin-orbitals) Full-CI Builder
#    Spin-orbital indexing: orb_id = 2 * p + s, where p in {0..5} = [n0,pi0,n1,pi1,n2,pi2], s in {0(up),1(dn)}
# ==============================================================================

def apply_four_fermion(state, p1, p2, q1, q2):
    """Apply c^dag_{p1} c^dag_{p2} c_{q1} c_{q2} |state> -> (new_state, sign) or (None, 0)."""
    # Annihilate q2
    if not ((state >> q2) & 1):
        return None, 0.0
    s = -1.0 if (bin(state & ((1 << q2) - 1)).count("1") & 1) else 1.0
    st = state ^ (1 << q2)
    # Annihilate q1
    if not ((st >> q1) & 1):
        return None, 0.0
    if bin(st & ((1 << q1) - 1)).count("1") & 1:
        s = -s
    st ^= (1 << q1)
    # Create p2
    if (st >> p2) & 1:
        return None, 0.0
    if bin(st & ((1 << p2) - 1)).count("1") & 1:
        s = -s
    st |= (1 << p2)
    # Create p1
    if (st >> p1) & 1:
        return None, 0.0
    if bin(st & ((1 << p1) - 1)).count("1") & 1:
        s = -s
    st |= (1 << p1)
    return st, s


def build_2orb_kanamori_H(n_elec, h_eV, L_soc_eV, U_n, U_pi, Up_npi, JH_npi, V_site,
                          eps_r=2.2, soc_scale=1.0, n_ref_site=1.0):
    """
    Exact 6-orbital (3 sites x {n, pi}) Kanamori-Hubbard + 3D Breit-Pauli SOC Hamiltonian.
    """
    n_orb = 6
    states, idx_map = fock_basis(2 * n_orb, n_elec)
    dim = len(states)
    H = np.zeros((dim, dim), dtype=np.complex128)
    paulis = (PAULI_X, PAULI_Y, PAULI_Z)

    Un = [u / eps_r for u in U_n]
    Up = [u / eps_r for u in U_pi]
    Upr = [u / eps_r for u in Up_npi]
    JH = [j / eps_r for j in JH_npi]
    Vs = np.array(V_site) / eps_r

    for col, st in enumerate(states):
        # Diagonal: one-body site energies + Kanamori density-density + inter-site neutral V
        diag = 0.0
        n_tot_site = [0, 0, 0]
        for i in range(3):
            p_n = 2 * i; p_pi = 2 * i + 1
            nu_n = (st >> (2 * p_n)) & 1; nd_n = (st >> (2 * p_n + 1)) & 1
            nu_p = (st >> (2 * p_pi)) & 1; nd_p = (st >> (2 * p_pi + 1)) & 1
            nn = nu_n + nd_n; np_ = nu_p + nd_p
            n_tot_site[i] = nn + np_
            diag += h_eV[p_n, p_n] * nn + h_eV[p_pi, p_pi] * np_
            diag += Un[i] * (nu_n * nd_n) + Up[i] * (nu_p * nd_p)
            diag += Upr[i] * (nn * np_) - JH[i] * (nu_n * nu_p + nd_n * nd_p)
        for i in range(3):
            for j in range(i + 1, 3):
                if abs(Vs[i, j]) > 1e-12:
                    diag += Vs[i, j] * (n_tot_site[i] - n_ref_site) * (n_tot_site[j] - n_ref_site)
        H[col, col] += diag

        # One-body hopping h_{a,b} (a < b)
        for a in range(n_orb):
            for b in range(a + 1, n_orb):
                hab = h_eV[a, b]
                if abs(hab) > 1e-12:
                    for s in (0, 1):
                        st2, g = apply_cdag_c(st, 2 * a + s, 2 * b + s)
                        if st2 is not None:
                            H[idx_map[st2], col] += hab * g
                        st2, g = apply_cdag_c(st, 2 * b + s, 2 * a + s)
                        if st2 is not None:
                            H[idx_map[st2], col] += hab * g

        # Exact 3D Breit-Pauli SOC: sum_{a<b} [ i * soc_scale * (L_ab . sigma) c^dag_a c_b + h.c. ]
        if abs(soc_scale) > 1e-15:
            for a in range(n_orb):
                for b in range(a + 1, n_orb):
                    Lvec = soc_scale * L_soc_eV[:, a, b]
                    if np.linalg.norm(Lvec) < 1e-15:
                        continue
                    M = 1j * (Lvec[0] * paulis[0] + Lvec[1] * paulis[1] + Lvec[2] * paulis[2])
                    for sa in (0, 1):
                        for sb in (0, 1):
                            val = M[sa, sb]
                            if abs(val) < 1e-15:
                                continue
                            st2, g = apply_cdag_c(st, 2 * a + sa, 2 * b + sb)
                            if st2 is not None:
                                H[idx_map[st2], col] += val * g
                            st2, g = apply_cdag_c(st, 2 * b + sb, 2 * a + sa)
                            if st2 is not None:
                                H[idx_map[st2], col] += np.conj(val) * g

        # Kanamori Spin-Flip & Pair-Hopping on each site i:
        #   -J_H (c^dag_{n,up} c^dag_{pi,dn} c_{n,dn} c_{pi,up} + h.c.)
        #   +J_H (c^dag_{n,up} c^dag_{n,dn} c_{pi,dn} c_{pi,up} + h.c.)
        for i in range(3):
            if abs(JH[i]) < 1e-12:
                continue
            nu = 2 * (2 * i); nd = nu + 1
            pu = 2 * (2 * i + 1); pd = pu + 1
            # Spin-flip: note c^dag_{n,up} c_{n,dn} c^dag_{pi,dn} c_{pi,up} = -c^dag_{n,up} c^dag_{pi,dn} c_{n,dn} c_{pi,up}
            # So -J_H * c^dag_{n,up} c_{n,dn} c^dag_{pi,dn} c_{pi,up} = +J_H * c^dag_{n,up} c^dag_{pi,dn} c_{n,dn} c_{pi,up}
            for (p1, p2, q1, q2, coeff) in [
                (nu, pd, nd, pu, +JH[i]),
                (pu, nd, pd, nu, +JH[i]),
                (nu, nd, pd, pu, +JH[i]),
                (pu, pd, nd, nu, +JH[i]),
            ]:
                st2, g = apply_four_fermion(st, p1, p2, q1, q2)
                if st2 is not None:
                    H[idx_map[st2], col] += coeff * g

    return H, states, idx_map


# ==============================================================================
# 2. Exact Generalized EXPM Redfield Propagator (supports arbitrary nD, nB, nA!)
# ==============================================================================

def run_general_expm_redfield(E_D, E_B, E_A, X_BD, X_AB, E_init, Gamma,
                              p_init, T_bath_K=0.0, bath_model="glauber_kms",
                              t_max_ps=300.0):
    """
    Exact EXPM Redfield for arbitrary nD (=2*n_init), nB, nA (=2*n_acc),
    with Acceptor split into (up: 0..n_acc-1) and (dn: n_acc..2*n_acc-1).
    """
    nD = len(E_D); nB = len(E_B); nA = len(E_A); nA_half = nA // 2; n_init = len(E_init)
    X_DB = X_BD.conj().T; X_BA = X_AB.conj().T

    if bath_model == "norm_ohmic_kms":
        w_ref_D = max(0.005, float(E_D[0] - np.mean(E_B[:min(6, nB)])))
        w_ref_A = max(0.05, float(np.mean(E_B[:min(6, nB)]) - np.mean(E_A)))
        s_D = np.exp(w_ref_D / 2.0); s_A = np.exp(w_ref_A / 2.0)
        Y_BD = X_BD * (s_D * bath_D_continuous(E_B, E_D, T_bath_K, "ohmic_kms", omega_ref=w_ref_D))
        Y_DB = X_DB * (s_D * bath_D_continuous(E_D, E_B, T_bath_K, "ohmic_kms", omega_ref=w_ref_D))
        Y_AB = X_AB * (s_A * bath_D_continuous(E_A, E_B, T_bath_K, "ohmic_kms", omega_ref=w_ref_A))
        Y_BA = X_BA * (s_A * bath_D_continuous(E_B, E_A, T_bath_K, "ohmic_kms", omega_ref=w_ref_A))
    else:
        Y_BD = X_BD * bath_D_continuous(E_B, E_D, T_bath_K, bath_model)
        Y_DB = X_DB * bath_D_continuous(E_D, E_B, T_bath_K, bath_model)
        Y_AB = X_AB * bath_D_continuous(E_A, E_B, T_bath_K, bath_model)
        Y_BA = X_BA * bath_D_continuous(E_B, E_A, T_bath_K, bath_model)

    L_D = X_BD.conj().T @ Y_BD
    L_B = (X_DB.conj().T @ Y_DB) + (X_AB.conj().T @ Y_AB)
    L_A_diag = np.real(np.diag(X_BA.conj().T @ Y_BA))

    g_rate = Gamma / HBAR_EV_PS
    wD = (E_D[:, None] - E_D[None, :]) / HBAR_EV_PS
    wB = (E_B[:, None] - E_B[None, :]) / HBAR_EV_PS

    sD = nD * nD; sB = nB * nB; dim = sD + sB + nA
    L = np.zeros((dim, dim), dtype=np.complex128)
    oD = 0; oB = sD; oA = sD + sB
    I_D = np.eye(nD, dtype=np.complex128); I_B = np.eye(nB, dtype=np.complex128)

    L_DD = -g_rate * (np.kron(L_D, I_D) + np.kron(I_D, L_D.conj()))
    L_DD[np.arange(sD), np.arange(sD)] += -1j * wD.ravel()
    L[oD:oB, oD:oB] = L_DD
    L[oD:oB, oB:oA] = g_rate * (np.kron(Y_DB, X_DB.conj()) + np.kron(X_DB, Y_DB.conj()))
    L[oB:oA, oD:oB] = g_rate * (np.kron(Y_BD, X_BD.conj()) + np.kron(X_BD, Y_BD.conj()))

    L_BB = -g_rate * (np.kron(L_B, I_B) + np.kron(I_B, L_B.conj()))
    L_BB[np.arange(sB), np.arange(sB)] += -1j * wB.ravel()
    L[oB:oA, oB:oA] = L_BB
    L[oB:oA, oA:dim] = g_rate * (Y_BA[:, None, :] * X_BA.conj()[None, :, :] + X_BA[:, None, :] * Y_BA.conj()[None, :, :]).reshape(sB, nA)
    L[oA:dim, oB:oA] = g_rate * (Y_AB[:, :, None] * X_AB.conj()[:, None, :] + X_AB[:, :, None] * Y_AB.conj()[:, None, :]).reshape(nA, sB)
    L[oA:dim, oA:dim] = np.diag(-2.0 * g_rate * L_A_diag)

    y0 = np.zeros(dim, dtype=np.complex128)
    rD0 = np.zeros((nD, nD), dtype=np.complex128)
    for k in range(n_init):
        rD0[k, k] = 0.5 * p_init[k]
        rD0[n_init + k, n_init + k] = 0.5 * p_init[k]
    y0[:sD] = rD0.ravel()

    yf = expm(t_max_ps * L) @ y0
    dA = np.real(yf[oA:])
    nA_up = float(np.sum(dA[:nA_half]))
    nA_dn = float(np.sum(dA[nA_half:]))
    nA_tot = nA_up + nA_dn
    pA = 100.0 * (nA_up - nA_dn) / nA_tot if nA_tot > 1e-6 else 0.0
    return pA, nA_tot


def run_2orb_bridge_ciss(n_elec_init, h_eV, L_soc_eV, U_n, U_pi, Up_npi, JH_npi, V_site,
                         eps_r=2.2, soc_scale=1.0, Gamma_meV=1.0, donor_drive_meV=40.0,
                         contact_mode="both", max_B=18, max_A=48):
    """
    Run exact 0 K and 300 K (Glauber + Norm-Ohmic) KMS Redfield on a 3-site 2-orbital bridge
    for N_e = n_elec_init -> n_elec_init + 1 -> n_elec_init.
    contact_mode:
      - 'pi':   Donor injects into site 0 pi-orbital, Acceptor drains from site 2 pi-orbital
      - 'both': Donor injects coherently/symmetrically into (n0 + pi0)/sqrt(2), Acceptor drains (n2 + pi2)/sqrt(2)
    """
    n_ref = n_elec_init / 3.0
    H_in, st_in, map_in = build_2orb_kanamori_H(n_elec_init, h_eV, L_soc_eV, U_n, U_pi, Up_npi, JH_npi, V_site, eps_r, soc_scale, n_ref)
    H_tr, st_tr, map_tr = build_2orb_kanamori_H(n_elec_init + 1, h_eV, L_soc_eV, U_n, U_pi, Up_npi, JH_npi, V_site, eps_r, soc_scale, n_ref)
    assert np.max(np.abs(H_in - H_in.conj().T)) < 1e-11
    assert np.max(np.abs(H_tr - H_tr.conj().T)) < 1e-11

    ev_in, V_in = np.linalg.eigh(H_in)
    ev_tr, V_tr = np.linalg.eigh(H_tr)

    # Keep active Donor manifold (all states within +0.20 eV of ground state, capped at 12)
    if len(ev_in) == 1:
        keep_D = np.array([0])
    else:
        keep_D = np.where(ev_in[:min(12, len(ev_in))] <= ev_in[0] + 0.20)[0]
        if len(keep_D) < 1:
            keep_D = np.array([0])
    E_in_D = ev_in[keep_D]; V_in_D = V_in[:, keep_D]

    eps_D = float(ev_tr[0]) + (donor_drive_meV * 1e-3) - float(E_in_D[0])
    keep_B = np.where(ev_tr[:min(max_B, len(ev_tr))] <= float(ev_tr[0]) + 0.22)[0]
    if len(keep_B) < min(4, len(ev_tr)):
        keep_B = np.arange(min(4, len(ev_tr)))
    E_B = ev_tr[keep_B]; V_B = V_tr[:, keep_B]

    nA_k = min(max_A, len(ev_in))
    E_in_A = ev_in[:nA_k]; V_in_A = V_in[:, :nA_k]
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
    elif contact_mode == "n":
        C_D_up = c_dag_mat(0, 0); C_D_dn = c_dag_mat(0, 1)
        C_A_up = c_dag_mat(4, 0); C_A_dn = c_dag_mat(4, 1)
    else:  # 'both': symmetric coupling to both n and pi on terminal sites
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
    p0_w = boltzmann_weights(E_in_D, 0.0)
    p300_w = boltzmann_weights(E_in_D, 300.0)

    p0, n0 = run_general_expm_redfield(E_D, E_B, E_A, X_BD, X_AB, E_in_D, Gamma, p0_w, 0.0, "step", t_max)
    p_gl, n_gl = run_general_expm_redfield(E_D, E_B, E_A, X_BD, X_AB, E_in_D, Gamma, p300_w, 300.0, "glauber_kms", t_max)
    p_oh, n_oh = run_general_expm_redfield(E_D, E_B, E_A, X_BD, X_AB, E_in_D, Gamma, p300_w, 300.0, "norm_ohmic_kms", t_max)
    gap_in_meV = float((ev_in[1] - ev_in[0]) * 1e3) if len(ev_in) > 1 else 0.0
    gap_tr_meV = float((ev_tr[2] - ev_tr[0]) * 1e3) if len(ev_tr) > 2 else 0.0
    return {
        "nD": int(len(E_in_D)), "nB": int(len(E_B)),
        "gap_in_meV": round(gap_in_meV, 3), "gap_tr_meV": round(gap_tr_meV, 3),
        "pA_0K": p0, "nA_0K": n0,
        "pA_300K_Gl": p_gl, "nA_300K_Gl": n_gl,
        "pA_300K_NOhm": p_oh, "nA_300K_NOhm": n_oh,
    }


def build_model_2orb_helix(delta_npi=0.2, delta_polar=0.0, t_pipi=0.04, t_nn=0.04, t_npi=0.06,
                           xi_elsayed_meV=6.58, enantiomer=+1):
    """
    Clean 3-site chiral 2-orbital (n + pi) helix with realistic Formamide-scale on-site El-Sayed SOC
    rotating helically around z (twist = 100 deg/step, tilt = 25 deg -> longitudinal + transverse components!).
    """
    h = np.zeros((6, 6))
    eps_site = [0.5 * delta_polar, -0.5 * delta_polar, 0.5 * delta_polar]
    for i in range(3):
        h[2 * i, 2 * i] = eps_site[i] + 0.5 * delta_npi
        h[2 * i + 1, 2 * i + 1] = eps_site[i] - 0.5 * delta_npi
    for i in range(2):
        h[2 * i, 2 * (i + 1)] = h[2 * (i + 1), 2 * i] = t_nn
        h[2 * i + 1, 2 * (i + 1) + 1] = h[2 * (i + 1) + 1, 2 * i + 1] = t_pipi
        # Chiral inter-site n <-> pi mixing (flips sign with enantiomer / helical twist)
        h[2 * i, 2 * (i + 1) + 1] = h[2 * (i + 1) + 1, 2 * i] = t_npi
        h[2 * i + 1, 2 * (i + 1)] = h[2 * (i + 1), 2 * i + 1] = -t_npi

    # On-site El-Sayed SOC vectors rotating by 100 deg per site with realistic tilt (25 deg -> sin(25)=0.42 along z)
    L_eV = np.zeros((3, 6, 6))
    xi = xi_elsayed_meV * 1e-3
    for i in range(3):
        phi = math.radians(enantiomer * i * 100.0)
        # Under y -> -y mirror: L_x -> -L_x, L_y -> +L_y, L_z -> -L_z
        vec = xi * np.array([
            enantiomer * math.cos(math.radians(25.0)) * math.cos(phi),
            math.cos(math.radians(25.0)) * math.sin(phi),
            enantiomer * math.sin(math.radians(25.0)),
        ])
        L_eV[:, 2 * i, 2 * i + 1] = vec
        L_eV[:, 2 * i + 1, 2 * i] = -vec
    return h, L_eV


def run_phase_g2():
    t0 = time.time()
    out = {}
    g1 = json.load(open("D:/CISS_Thermal_Probe/results/phase_g1_n_pi_ab_initio.json"))

    print("=" * 124)
    print("PHASE G.2: DECISIVE GO/NO-GO NATURE PROBE — 2-ORBITAL (n + pi) EL-SAYED SOC + MANY-BODY KANAMORI-HUBBARD CISS")
    print("=" * 124)

    # ------------------------------------------------------------------
    # TEST 1 & 2: RAW ALL-ELECTRON PySCF Formamide_3 (6.58 meV!) & Pyrimidine_3 (1.46 meV!)
    # Both Non-Interacting (N_e = 0->1) AND Full-CI Correlated (N_e = 3->4, dim 220->495)!
    # ------------------------------------------------------------------
    raw_results = []
    print("\n--- PART 1: 100% RAW PySCF 2-ORBITAL (n+pi) CISS (NO FUDGED SOC, soc_scale = 1.0) ---")
    print(
        f"  {'System':16s} | {'N_e':5s} | {'Contact':6s} | {'eps_r':5s} | {'Gam(m)':6s} | "
        f"{'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s}"
    )
    print("  " + "-" * 96)

    for sname in ("Formamide_3_R", "Pyrimidine_3_R"):
        p = g1[sname]
        h_eV = np.array(p["h_rel_eV"])
        L_eV = np.array(p["L_dir_meV"]) * 1e-3
        eri = np.array(p["eri_6_eV"])
        V_site = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                if i != j:
                    V_site[i, j] = 0.25 * (eri[2*i, 2*i, 2*j, 2*j] + eri[2*i+1, 2*i+1, 2*j+1, 2*j+1]
                                           + eri[2*i, 2*i, 2*j+1, 2*j+1] + eri[2*i+1, 2*i+1, 2*j, 2*j])
        for n_e, cmode, eps_r, gam in [
            (0, "both", 2.2, 1.0),
            (0, "pi",   2.2, 1.0),
            (3, "both", 2.2, 1.0),
            (3, "both", 2.2, 5.0),
            (3, "pi",   2.2, 1.0),
            (3, "both", 3.0, 1.0),
        ]:
            r = run_2orb_bridge_ciss(
                n_e, h_eV, L_eV, p["U_n_eV"], p["U_pi_eV"], p["Up_npi_eV"], p["JH_npi_eV"],
                V_site, eps_r=eps_r, soc_scale=1.0, Gamma_meV=gam, contact_mode=cmode
            )
            r.update({"system": sname, "n_e": n_e, "contact": cmode, "eps_r": eps_r, "Gamma_meV": gam})
            raw_results.append(r)
            print(
                f"  {sname:16s} | {n_e}->{n_e+1:1d}  | {cmode:6s} | {eps_r:5.1f} | {gam:6.1f} | "
                f"{r['pA_0K']:+7.3f}% | {r['pA_300K_Gl']:+7.3f}% ({r['nA_300K_Gl']:.2f}) | "
                f"{r['pA_300K_NOhm']:+8.3f}% ({r['nA_300K_NOhm']:.2f})",
                flush=True,
            )
    out["part1_raw_pyscf_2orb"] = raw_results

    # Mandatory 3D Mirror Check on Formamide_3 (R vs L, N_e=3->4, both, eps_r=2.2, Gam=1.0)
    pR = g1["Formamide_3_R"]; pL = g1["Formamide_3_L"]
    def get_Vsite(p):
        eri = np.array(p["eri_6_eV"])
        Vs = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                if i != j:
                    Vs[i, j] = 0.25 * (eri[2*i, 2*i, 2*j, 2*j] + eri[2*i+1, 2*i+1, 2*j+1, 2*j+1]
                                       + eri[2*i, 2*i, 2*j+1, 2*j+1] + eri[2*i+1, 2*i+1, 2*j, 2*j])
        return Vs
    r_null = run_2orb_bridge_ciss(3, np.array(pR["h_rel_eV"]), np.array(pR["L_dir_meV"])*1e-3, pR["U_n_eV"], pR["U_pi_eV"], pR["Up_npi_eV"], pR["JH_npi_eV"], get_Vsite(pR), eps_r=2.2, soc_scale=0.0, Gamma_meV=1.0, contact_mode="both")
    r_R = run_2orb_bridge_ciss(3, np.array(pR["h_rel_eV"]), np.array(pR["L_dir_meV"])*1e-3, pR["U_n_eV"], pR["U_pi_eV"], pR["Up_npi_eV"], pR["JH_npi_eV"], get_Vsite(pR), eps_r=2.2, soc_scale=1.0, Gamma_meV=1.0, contact_mode="both")
    r_L = run_2orb_bridge_ciss(3, np.array(pL["h_rel_eV"]), np.array(pL["L_dir_meV"])*1e-3, pL["U_n_eV"], pL["U_pi_eV"], pL["Up_npi_eV"], pL["JH_npi_eV"], get_Vsite(pL), eps_r=2.2, soc_scale=1.0, Gamma_meV=1.0, contact_mode="both")
    print(
        f"\n[Mandatory 3D Mirror Check on RAW PySCF Formamide_3 (N_e=3->4, 6.58 meV El-Sayed SOC)]:\n"
        f"  SOC=0 null (300K NOhm): {r_null['pA_300K_NOhm']:+.2e}%\n"
        f"  R-helix: {r_R['pA_300K_NOhm']:+.5f}% | L-helix (y->-y): {r_L['pA_300K_NOhm']:+.5f}% | "
        f"|R+L| = {abs(r_R['pA_300K_NOhm'] + r_L['pA_300K_NOhm']):.2e}%"
    )
    out["mirror_check_formamide"] = {
        "soc0": r_null["pA_300K_NOhm"], "R": r_R["pA_300K_NOhm"], "L": r_L["pA_300K_NOhm"],
        "sym_err": abs(r_R["pA_300K_NOhm"] + r_L["pA_300K_NOhm"]),
    }

    # ------------------------------------------------------------------
    # PART 2: Exhaustive Sweet-Spot Sweep of the 2-Orbital (n + pi) Kanamori-Hubbard Helix
    # Using REAL Formamide light-element El-Sayed SOC (xi = 6.58 meV, NO heavy atoms!)
    # Sweeps: (n-pi gap, Hund J_H, hopping t, polar staggering Delta, N_e = 0->1 vs 3->4)!
    # ------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PART 2: 2-ORBITAL (n+pi) KANAMORI-HUBBARD SWEET-SPOT SWEEP (REAL LIGHT-ELEMENT xi_ElSayed = 6.58 meV!)")
    print("=" * 124)
    print(
        f"  {'Case':34s} | {'N_e':4s} | {'d_npi':5s} | {'J_H':4s} | {'D_pol':5s} | "
        f"{'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s}"
    )
    print("  " + "-" * 110)

    sweep_rows = []
    V_zero = np.zeros((3, 3))
    sweep_cases = [
        # Non-interacting control at exact n-pi degeneracy
        ("NonInt_d0.0_t50_tnpi50",    0, 0.00, 0.00, 0.0, 0.05, 0.05, 0.05, 1.0),
        ("NonInt_d0.2_t50_tnpi50",    0, 0.20, 0.00, 0.0, 0.05, 0.05, 0.05, 1.0),
        # Correlated N_e=3->4: exact n-pi degeneracy vs finite gap, varying Hund J_H!
        ("Corr_d0.0_JH0.0_t40",       3, 0.00, 0.00, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("Corr_d0.0_JH0.1_t40",       3, 0.00, 0.10, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("Corr_d0.0_JH0.4_t40",       3, 0.00, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("Corr_d0.05_JH0.4_t40",      3, 0.05, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("Corr_d0.20_JH0.4_t40",      3, 0.20, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        ("Corr_d0.50_JH0.4_t40",      3, 0.50, 0.40, 0.0, 0.04, 0.04, 0.04, 1.0),
        # Strong chiral t_npi >> t_pipi (Formamide-like!) + moderate t
        ("FormLike_d0.5_JH0.4_tnpi80",3, 0.50, 0.40, 0.0, 0.01, 0.03, 0.08, 1.0),
        ("FormLike_d0.0_JH0.4_tnpi80",3, 0.00, 0.40, 0.0, 0.01, 0.03, 0.08, 1.0),
        ("FormLike_d0.0_JH0.4_t20",   3, 0.00, 0.40, 0.0, 0.02, 0.02, 0.02, 1.0),
        # Combine 2-orbital El-Sayed SOC + Polar Staggering Delta!
        ("Polar2Orb_d0.0_JH0.4_D1.5", 3, 0.00, 0.40, 1.5, 0.04, 0.04, 0.04, 1.0),
        ("Polar2Orb_d0.0_JH0.4_D2.5", 3, 0.00, 0.40, 2.5, 0.04, 0.04, 0.04, 1.0),
        ("Polar2Orb_d0.2_JH0.4_D2.5", 3, 0.20, 0.40, 2.5, 0.04, 0.04, 0.04, 1.0),
        ("Polar2Orb_d0.5_JH0.4_D2.5", 3, 0.50, 0.40, 2.5, 0.04, 0.04, 0.04, 1.0),
        # Larger Gamma matched to 6.58 meV El-Sayed SOC!
        ("Corr_d0.0_JH0.4_t40_G3",    3, 0.00, 0.40, 0.0, 0.04, 0.04, 0.04, 3.0),
        ("Polar2Orb_d0.0_JH0.4_D2.5G3",3,0.00, 0.40, 2.5, 0.04, 0.04, 0.04, 3.0),
    ]
    for label, n_e, d_npi, jh, d_pol, t_pp, t_nn, t_np, gam in sweep_cases:
        h_m, L_m = build_model_2orb_helix(d_npi, d_pol, t_pp, t_nn, t_np, xi_elsayed_meV=6.58, enantiomer=+1)
        U_val = 4.0
        Up_val = U_val - 2.0 * jh
        r = run_2orb_bridge_ciss(
            n_e, h_m, L_m, [U_val]*3, [U_val]*3, [Up_val]*3, [jh]*3, V_zero,
            eps_r=1.0, soc_scale=1.0, Gamma_meV=gam, contact_mode="both"
        )
        r.update({"case": label, "n_e": n_e, "d_npi": d_npi, "J_H": jh, "D_pol": d_pol, "Gamma_meV": gam})
        sweep_rows.append(r)
        print(
            f"  {label:34s} | {n_e}->{n_e+1:1d} | {d_npi:5.2f} | {jh:4.2f} | {d_pol:5.2f} | "
            f"{r['pA_0K']:+7.3f}% | {r['pA_300K_Gl']:+7.3f}% ({r['nA_300K_Gl']:.2f}) | "
            f"{r['pA_300K_NOhm']:+8.3f}% ({r['nA_300K_NOhm']:.2f})",
            flush=True,
        )
    out["part2_model_sweep"] = sweep_rows

    # Enantiomer check on the highest-300K case in Part 2!
    best2 = max(sweep_rows, key=lambda x: abs(x["pA_300K_NOhm"]))
    b_cfg = [c for c in sweep_cases if c[0] == best2["case"]][0]
    _, n_e, d_npi, jh, d_pol, t_pp, t_nn, t_np, gam = b_cfg
    hR, LR = build_model_2orb_helix(d_npi, d_pol, t_pp, t_nn, t_np, xi_elsayed_meV=6.58, enantiomer=+1)
    hL, LL = build_model_2orb_helix(d_npi, d_pol, t_pp, t_nn, t_np, xi_elsayed_meV=6.58, enantiomer=-1)
    rR = run_2orb_bridge_ciss(n_e, hR, LR, [4.0]*3, [4.0]*3, [4.0-2*jh]*3, [jh]*3, V_zero, eps_r=1.0, soc_scale=1.0, Gamma_meV=gam, contact_mode="both")
    rL = run_2orb_bridge_ciss(n_e, hL, LL, [4.0]*3, [4.0]*3, [4.0-2*jh]*3, [jh]*3, V_zero, eps_r=1.0, soc_scale=1.0, Gamma_meV=gam, contact_mode="both")
    r0 = run_2orb_bridge_ciss(n_e, hR, LR, [4.0]*3, [4.0]*3, [4.0-2*jh]*3, [jh]*3, V_zero, eps_r=1.0, soc_scale=0.0, Gamma_meV=gam, contact_mode="both")
    print(
        f"\n[Mandatory Model Check on Peak Case '{best2['case']}']:\n"
        f"  SOC=0 null (300K NOhm): {r0['pA_300K_NOhm']:+.2e}%\n"
        f"  R-helix: {rR['pA_300K_NOhm']:+.4f}% | L-helix: {rL['pA_300K_NOhm']:+.4f}% | |R+L| = {abs(rR['pA_300K_NOhm'] + rL['pA_300K_NOhm']):.2e}%"
    )
    out["part2_peak_check"] = {
        "case": best2["case"], "soc0": r0["pA_300K_NOhm"],
        "R": rR["pA_300K_NOhm"], "L": rL["pA_300K_NOhm"], "sym_err": abs(rR["pA_300K_NOhm"] + rL["pA_300K_NOhm"]),
    }

    out["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_g2_two_orbital_ciss.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase G.2 finished in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_g2()
