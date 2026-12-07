"""
Phase D.2: Can Physical Mechanisms Break Spectral Locking and Rescue Room-Temperature (300 K)
Many-Body CISS with Realistic Light-Element SOC (lam = 2.5 meV)?

Tests FOUR strictly time-reversal-invariant, zero-cheating physical mechanisms at T = 300 K
(full thermal bridge+vibration initial state + strict 300 K KMS detailed-balance bath,
verified for exact enantiomer anti-symmetry P_L = -P_D and <S_z>_eq = 0):

1. Escape Test A: Chiral Ionic / Staggered-Potential Hubbard Bridge (eps_i = [+D/2, -D/2, +D/2, -D/2])
   Sweeps staggered potential Delta across the Mott -> Band-Insulator crossover (0 to 5 eV).
2. Escape Test B: Geometric Spin Frustration (Next-Nearest-Neighbor Hopping t2 != 0, J1-J2 chiral chain)
   Sweeps t2/t1 around the Majumdar-Ghosh frustrated point.
3. Escape Test C: VIBRONIC SPECTRAL-LOCKING DECOUPLING (Holstein Local Phonon Coupling)
   Large-gap dimerized chiral bridge (t_s = 350 meV, t_w = 25 meV => dE_ST(N=4) = 119 meV >> k_B T,
   locking 300 K bridge ground state to 94% pure singlet!) coupled to a realistic organic
   vibrational mode hbar*w_0 ~ 100-130 meV (~800-1050 cm^-1, ALSO >> k_B T => 99% v=0 at 300 K!):
       H_ph = hbar*w_0 b^+ b + g_H * (n_2 - n_3) * (b + b^+)   [and site-localized n_1]
   Sweeps hbar*w_0 across the exact vibronic crossing |D1, v=1> <-> |Q, v=0> inside the (N+1)=5 sector!
4. Escape Test D: VIBRONIC SPECTRAL-LOCKING DECOUPLING (Peierls / Bond-Stretching Phonon Coupling)
   Same large-gap dimerized bridge (dE_ST = 119 meV >> k_B T) coupled to a bond-stretching
   mode modulating hopping:
       H_ph = hbar*w_0 b^+ b + g_P * (b + b^+) * sum_s (c_{1s}^+ c_{2s} - c_{3s}^+ c_{4s} + h.c.)
   (plus symmetric bond stretching and chiral NNN modulation), sweeping hbar*w_0 across resonance!
   Includes n_vib = 3 vs n_vib = 4 convergence check and exact L vs D enantiomer check!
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
    bath_D_continuous, run_single_redfield, boltzmann_weights
)


def build_bridge_extended(N, n_elec, t_bonds, U, lam, ups, eps_sites=None, t2=0.0):
    """Bridge Hamiltonian with site potentials eps_sites and NNN hopping t2."""
    H, states, idx_map = build_bridge_hamiltonian_general(N, n_elec, t_bonds, U, lam, ups)
    if eps_sites is not None:
        for col, st in enumerate(states):
            for i in range(N):
                occ = ((st >> (2 * i)) & 1) + ((st >> (2 * i + 1)) & 1)
                H[col, col] += eps_sites[i] * occ
    if abs(t2) > 1e-15:
        for col, st in enumerate(states):
            for i in range(N - 2):
                for s in (0, 1):
                    p, q = 2 * i + s, 2 * (i + 2) + s
                    ns, sgn = apply_cdag_c(st, p, q)
                    if ns is not None:
                        H[idx_map[ns], col] += -t2 * sgn
                    ns, sgn = apply_cdag_c(st, q, p)
                    if ns is not None:
                        H[idx_map[ns], col] += -t2 * sgn
    return H, states, idx_map


def build_extended_sectors(t_bonds, U=4.0, lam=0.0025, enantiomer=+1,
                           eps_sites=None, t2=0.0, eps_A_below_B1_by=0.35):
    N = 4
    ups = build_helix_upsilon(N=N, a=1.0, c=1.0, enantiomer=enantiomer)
    H4, st4, map4 = build_bridge_extended(N, 4, t_bonds, U, lam, ups, eps_sites=eps_sites, t2=t2)
    H5, st5, map5 = build_bridge_extended(N, 5, t_bonds, U, lam, ups, eps_sites=eps_sites, t2=t2)
    evals4, evecs4 = np.linalg.eigh(H4)
    evals5, evecs5 = np.linalg.eigh(H5)

    keep_D = np.where(evals4[:16] <= evals4[0] + 0.40)[0]
    if len(keep_D) < 2:
        keep_D = np.arange(2)
    E4_D = evals4[keep_D]; V4_D = evecs4[:, keep_D]
    # Place Donor cleanly above Block 1 (midpoint to Block 2, capped at +0.05 eV above Block 1 top)
    half_gap = min(0.05, 0.5 * max(0.005, float(evals5[8]) - float(evals5[7])))
    eps_D_tmp = float(evals5[7]) + half_gap - float(E4_D[0])
    E_D_max = float(E4_D[0]) + eps_D_tmp + 0.15
    keep_B = np.where(evals5[:32] <= E_D_max + 0.25)[0]
    if len(keep_B) < 8:
        keep_B = np.arange(8)
    E5_B = evals5[keep_B]; V5_B = evecs5[:, keep_B]
    E4_A = evals4[:64]; V4_A = evecs4[:, :64]

    eps_D = eps_D_tmp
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

    X_BD = np.hstack([V5_B.conj().T @ c_fock_mat(0, 0) @ V4_D, V5_B.conj().T @ c_fock_mat(0, 1) @ V4_D])
    X_AB = np.vstack([(V5_B.conj().T @ c_fock_mat(3, 0) @ V4_A).conj().T,
                      (V5_B.conj().T @ c_fock_mat(3, 1) @ V4_A).conj().T])
    return E_D, E_B, E_A, X_BD, X_AB, E4_D, E5_B


# ==============================================================================
# VIBRONIC (ELECTRON + PHONON) EXACT DIAGONALIZATION + STRICT 300 K REDFIELD
# ==============================================================================
def build_phonon_ops(n_vib):
    b = np.zeros((n_vib, n_vib), dtype=np.complex128)
    for v in range(1, n_vib):
        b[v - 1, v] = np.sqrt(v)
    bdag = b.conj().T
    n_op = bdag @ b
    x_op = b + bdag
    return n_op, x_op


def build_el_coupling_op(states, idx_map, N, mode="holstein_asym"):
    """
    Build purely electronic Hermitian operator O_el coupled to phonon displacement (b + b^+):
    - holstein_asym: n_1 + n_2 - n_3 - n_4 (antisymmetric dipole / dimer-charge vibration)
    - holstein_site2: n_2 (single-site Holstein polaron, as in Chiesa Fig. 4!)
    - peierls_asym: sum_s (c_{1s}^+ c_{2s} - c_{3s}^+ c_{4s} + h.c.) (antisymmetric bond stretch!)
    - peierls_center: sum_s (c_{2s}^+ c_{3s} + h.c.) (central weak-bond stretch!)
    - peierls_all: sum_{i=1}^3 sum_s (c_{i,s}^+ c_{i+1,s} + h.c.)
    """
    dim = len(states)
    O = np.zeros((dim, dim), dtype=np.complex128)
    if mode == "holstein_asym":
        weights = [1.0, 1.0, -1.0, -1.0]
        for col, st in enumerate(states):
            val = 0.0
            for i in range(N):
                occ = ((st >> (2 * i)) & 1) + ((st >> (2 * i + 1)) & 1)
                val += weights[i] * (occ - 1.0)
            O[col, col] = val
    elif mode == "holstein_site2":
        for col, st in enumerate(states):
            occ = ((st >> 2) & 1) + ((st >> 3) & 1)
            O[col, col] = occ - 1.0
    elif mode in ("peierls_asym", "peierls_center", "peierls_all"):
        if mode == "peierls_asym":
            bond_w = [1.0, 0.0, -1.0]
        elif mode == "peierls_center":
            bond_w = [0.0, 1.0, 0.0]
        else:
            bond_w = [1.0, 1.0, 1.0]
        for col, st in enumerate(states):
            for i, bw in enumerate(bond_w):
                if abs(bw) < 1e-15:
                    continue
                for s in (0, 1):
                    p, q = 2 * i + s, 2 * (i + 1) + s
                    ns, sgn = apply_cdag_c(st, p, q)
                    if ns is not None:
                        O[idx_map[ns], col] += bw * sgn
                    ns, sgn = apply_cdag_c(st, q, p)
                    if ns is not None:
                        O[idx_map[ns], col] += bw * sgn
    else:
        raise ValueError(mode)
    assert np.max(np.abs(O - O.conj().T)) < 1e-13
    return O


def simulate_vibronic_ciss(t_bonds, U, lam, Gamma, hw0_meV, g_meV,
                           coupling_mode="peierls_asym", n_vib=3,
                           enantiomer=+1, T_K=300.0, bath_model="glauber_kms",
                           donor_window_mode="vibronic_resonance", t_max_ps=40.0):
    """
    Exact Vibronic (Electron x Phonon) Diagonalization + Strict KMS Redfield at T_K!
    Hilbert space:
    - Electronic low-energy subspaces:
        N=4 bridge (Donor): 16 spin states (exact Heisenberg manifold) x n_vib -> 16*n_vib states
        N=5 bridge (Block 1 + Block 2..4): we project onto the 8 Block-1 + 8 Block-2 = 16 states
            (actually let's keep ALL 32 single-double-occ electronic states in H5_el, diagonalize
             H5_el (x) I + I (x) hw0*n + g * O5 (x) (b+b^+) in the 16-el x n_vib or 32-el x n_vib
             space, then keep the lowest nB_vib vibronic eigenstates!).
            Wait: for dimerized bridge (t_s=350, t_w=25), Block 1 (8 states) is separated from
            Block 2 (8 states) by ~600 meV! Keeping the lowest 16 electronic states of N=5 (x) n_vib
            = 48 vibronic states (for n_vib=3) is BOTH 100% exact for all energies within 500 meV
            AND super fast!
        N=4 bridge (Acceptor): 64 electronic states (0-doc + 1-doc) x n_vib -> exact diagonal A tracking!
    """
    N = 4
    hw0 = hw0_meV * 1e-3
    g = g_meV * 1e-3
    ups = build_helix_upsilon(N=N, a=1.0, c=1.0, enantiomer=enantiomer)

    H4_el, st4, map4 = build_bridge_hamiltonian_general(N, 4, t_bonds, U, lam, ups)
    H5_el, st5, map5 = build_bridge_hamiltonian_general(N, 5, t_bonds, U, lam, ups)
    O4_el = build_el_coupling_op(st4, map4, N, mode=coupling_mode)
    O5_el = build_el_coupling_op(st5, map5, N, mode=coupling_mode)

    e4_el, v4_el = np.linalg.eigh(H4_el)
    e5_el, v5_el = np.linalg.eigh(H5_el)

    # Project onto active electronic subspaces BEFORE tensor product with phonons:
    # For N=4 Donor: 16 Heisenberg states; for N=5 Bridge: 16 lowest states (Block 1 + Block 2);
    # Wait: for Peierls coupling, O4_el connects 0-doc (16) to 1-doc (48) at +4 eV (off-resonant by 4 eV),
    # whereas inside N=5, O5_el has STRONG matrix elements WITHIN the 32 single-double-occ states!
    # So we keep ALL 32 single-double-occ states of N=5 for building the vibronic Hamiltonian!
    n4_D = 16
    n5_el = 32
    n4_A = 64

    V4D = v4_el[:, :n4_D]
    V5B = v5_el[:, :n5_el]
    V4A = v4_el[:, :n4_A]

    H4D_sub = np.diag(e4_el[:n4_D])
    O4D_sub = V4D.conj().T @ O4_el @ V4D

    H5B_sub = np.diag(e5_el[:n5_el])
    O5B_sub = V5B.conj().T @ O5_el @ V5B

    H4A_sub = np.diag(e4_el[:n4_A])
    O4A_sub = V4A.conj().T @ O4_el @ V4A

    n_op, x_op = build_phonon_ops(n_vib)
    I_v = np.eye(n_vib)

    # Full vibronic Hamiltonians (kron(el, vib))
    H4D_vib = np.kron(H4D_sub, I_v) + np.kron(np.eye(n4_D), hw0 * n_op) + g * np.kron(O4D_sub, x_op)
    H5B_vib = np.kron(H5B_sub, I_v) + np.kron(np.eye(n5_el), hw0 * n_op) + g * np.kron(O5B_sub, x_op)
    H4A_vib = np.kron(H4A_sub, I_v) + np.kron(np.eye(n4_A), hw0 * n_op) + g * np.kron(O4A_sub, x_op)

    E4D_v, U4D_v = np.linalg.eigh(H4D_vib)
    E5B_v, U5B_v = np.linalg.eigh(H5B_vib)
    E4A_v, U4A_v = np.linalg.eigh(H4A_vib)

    # Keep active vibronic states in B: lowest nB_keep states (covers all Block-1 x {v=0,1,2} = 24 states + margin)
    nD_v = min(len(E4D_v), 16 * min(n_vib, 2))  # 32 vibronic bridge states on D (covers 0..250 meV!)
    nB_v = min(len(E5B_v), 24)                   # lowest 24 vibronic states of N=5 (all Block 1 x v=0,1,2!)
    nA_v = len(E4A_v)                            # ALL 64*n_vib acceptor vibronic states!

    E4D_k = E4D_v[:nD_v]; U4D_k = U4D_v[:, :nD_v]
    E5B_k = E5B_v[:nB_v]; U5B_k = U5B_v[:, :nB_v]
    E4A_k = E4A_v;        U4A_k = U4A_v

    # Donor energy placement:
    # Place Donor right above the vibronic resonance window (so |D1, v=1> and |Q, v=0> BOTH lie
    # inside the ET window, while |D1, v=2> and higher blocks stay ABOVE Donor!):
    # In dimerized 350/25: Block 1 has 4 low doublet states (~E5[0..3]) and 4 high quartet/doublet states (~E5[4..7] at +116 meV).
    # With hw0 ~ 116 meV, the vibronic states are:
    #   - lowest 4 states: |D1, v=0> (~E5[0])
    #   - next 8-12 states: |D1, v=1> & |Q/D2, v=0> (~E5[0] + 116 meV)  <-- RESONANT MIXED MANIFOLD!!
    #   - next states: |D1, v=2> & |Q/D2, v=1> (~E5[0] + 232 meV)
    # Place Donor at E5B_k[0] + 1.45 * hw0 (cleanly above the resonant v=1/Q band, cleanly below v=2 band!)
    if donor_window_mode == "vibronic_resonance":
        eps_D = float(E5B_k[0]) + 1.45 * hw0 - float(E4D_k[0])
    else:
        eps_D = float(E5B_k[7]) + 0.025 - float(E4D_k[0])

    # Place Acceptor 0.35 eV below E5B_k[0] for ALL acceptor states
    eps_A = float(E5B_k[0]) - 0.35 - float(E4A_k[-1])

    # Electronic creation operators c_{1,s}^+ and c_{4,s}^+ in truncated electronic eigenbases
    def c_fock_mat(site, sigma):
        orb = 2 * site + sigma
        M = np.zeros((len(st5), len(st4)), dtype=np.complex128)
        for col, st in enumerate(st4):
            if (st >> orb) & 1:
                continue
            sgn = -1.0 if (bin(st & ((1 << orb) - 1)).count("1") & 1) else 1.0
            M[map5[st | (1 << orb)], col] = sgn
        return M

    C1u_el = V5B.conj().T @ c_fock_mat(0, 0) @ V4D  # (n5_el, n4_D)
    C1d_el = V5B.conj().T @ c_fock_mat(0, 1) @ V4D
    C4u_el = V5B.conj().T @ c_fock_mat(3, 0) @ V4A  # (n5_el, n4_A)
    C4d_el = V5B.conj().T @ c_fock_mat(3, 1) @ V4A

    # Lift to vibronic eigenbases (X_D and X_A act as identity on bare phonon Fock space -> exact Franck-Condon!)
    C1u_vib = U5B_k.conj().T @ np.kron(C1u_el, I_v) @ U4D_k  # (nB_v, nD_v)
    C1d_vib = U5B_k.conj().T @ np.kron(C1d_el, I_v) @ U4D_k
    C4u_vib = U5B_k.conj().T @ np.kron(C4u_el, I_v) @ U4A_k  # (nB_v, nA_v)
    C4d_vib = U5B_k.conj().T @ np.kron(C4d_el, I_v) @ U4A_k

    E_D = np.concatenate([E4D_k + eps_D, E4D_k + eps_D])  # (2*nD_v,)
    E_B = E5B_k.copy()                                    # (nB_v,)
    E_A = np.concatenate([E4A_k + eps_A, E4A_k + eps_A])  # (2*nA_v,)

    X_BD = np.hstack([C1u_vib, C1d_vib])                  # (nB_v, 2*nD_v)
    X_AB = np.vstack([C4u_vib.conj().T, C4d_vib.conj().T])  # (2*nA_v, nB_v)
    X_DB = X_BD.conj().T
    X_BA = X_AB.conj().T

    Y_BD = X_BD * bath_D_continuous(E_B, E_D, T_K, bath_model)
    Y_DB = X_DB * bath_D_continuous(E_D, E_B, T_K, bath_model)
    Y_AB = X_AB * bath_D_continuous(E_A, E_B, T_K, bath_model)
    Y_BA = X_BA * bath_D_continuous(E_B, E_A, T_K, bath_model)

    L_D = X_BD.conj().T @ Y_BD
    L_B = (X_DB.conj().T @ Y_DB) + (X_AB.conj().T @ Y_AB)
    L_A_diag = np.real(np.diag(X_BA.conj().T @ Y_BA))

    # Thermal initial state for BOTH bridge spins AND phonon mode at T_K!
    p_init = boltzmann_weights(E4D_k, T_K)
    nD = len(E_D); nB = len(E_B); nA = len(E_A)
    rho_D0 = np.zeros((nD, nD), dtype=np.complex128)
    for k in range(nD_v):
        rho_D0[k, k] = 0.5 * p_init[k]
        rho_D0[nD_v + k, nD_v + k] = 0.5 * p_init[k]

    g_rate = Gamma / HBAR_EV_PS
    wD = (E_D[:, None] - E_D[None, :]) / HBAR_EV_PS
    wB = (E_B[:, None] - E_B[None, :]) / HBAR_EV_PS

    sD = nD * nD; sB = nB * nB
    y0 = np.concatenate([rho_D0.ravel(), np.zeros(sB, dtype=np.complex128), np.zeros(nA, dtype=np.complex128)])

    def rhs(t, y):
        rD = y[:sD].reshape((nD, nD))
        rB = y[sD:sD + sB].reshape((nB, nB))
        pA = y[sD + sB:]
        jD = (Y_DB @ rB @ X_DB.conj().T) - (L_D @ rD)
        dD = -1j * wD * rD + g_rate * (jD + jD.conj().T)
        back_A = (Y_BA * pA[None, :]) @ X_BA.conj().T
        jB = (Y_BD @ rD @ X_BD.conj().T) + back_A - (L_B @ rB)
        dB = -1j * wB * rB + g_rate * (jB + jB.conj().T)
        in_A = 2.0 * np.real(np.einsum("ij,ij->i", Y_AB @ rB, X_AB.conj()))
        dA = g_rate * (in_A - 2.0 * L_A_diag * pA)
        return np.concatenate([dD.ravel(), dB.ravel(), dA])

    sol = solve_ivp(rhs, (0.0, t_max_ps), y0, method="RK45", rtol=1e-6, atol=1e-8)
    yk = sol.y[:, -1]
    pA_fin = np.real(yk[sD + sB:])
    nA_up = float(np.sum(pA_fin[:nA_v]))
    nA_dn = float(np.sum(pA_fin[nA_v:]))
    nA_tot = nA_up + nA_dn
    pA_pct = 100.0 * (nA_up - nA_dn) / nA_tot if nA_tot > 1e-6 else 0.0
    return {
        "pA_pct": pA_pct,
        "nA": nA_tot,
        "p0_init": float(p_init[0]),
        "dE_bridge_gap_meV": float((E4D_k[1] - E4D_k[0]) * 1e3),
        "E5_vib_low12_meV": [round(float((e - E5B_k[0]) * 1e3), 2) for e in E5B_k[:12]],
    }


def run_phase_d2():
    t0 = time.time()
    out = {}
    U = 4.0; lam = 0.0025; Gamma = 2.4e-4 * U  # 0.96 meV

    print("=" * 106)
    print("PHASE D.2: TESTING FOUR PHYSICAL MECHANISMS TO BREAK SPECTRAL LOCKING AT T = 300 K (lam = 2.5 meV)")
    print("=" * 106)

    # ------------------------------------------------------------------
    # ESCAPE TEST A: Chiral Ionic / Staggered-Potential Hubbard Bridge
    # ------------------------------------------------------------------
    print("\n[Escape Test A] Chiral Ionic Hubbard Bridge: eps_i = [+D/2, -D/2, +D/2, -D/2] (t=50 meV, U=4 eV)")
    print(f"  {'Delta (eV)':10s} | {'dE_ST(meV)':10s} | {'p0(300K)':8s} | {'pA(0 K)':10s} | {'pA(300K Gl)':11s}")
    print("  " + "-" * 62)
    rows_a = []
    for delta in (0.0, 0.5, 1.5, 3.0, 3.8, 4.0, 4.2, 5.0):
        eps = [0.5 * delta, -0.5 * delta, 0.5 * delta, -0.5 * delta]
        ED, EB, EA, XBD, XAB, E4, E5 = build_extended_sectors([0.05, 0.05, 0.05], U=U, lam=lam, eps_sites=eps)
        dE_ST = float((E4[1] - E4[0]) * 1e3)
        p0_300 = float(boltzmann_weights(E4, 300.0)[0])
        p0k, _ = run_single_redfield(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 0.0), 0.0, "step", 40.0)
        p300, _ = run_single_redfield(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "glauber_kms", 40.0)
        rows_a.append({"Delta_eV": delta, "dE_ST_meV": dE_ST, "p0_300K": p0_300, "pA_0K": p0k, "pA_300K": p300})
        print(f"  {delta:10.2f} | {dE_ST:10.3f} | {p0_300:8.4f} | {p0k:+9.3f}% | {p300:+10.3f}%", flush=True)
    out["escape_A_ionic"] = rows_a

    # ------------------------------------------------------------------
    # ESCAPE TEST B: Geometric Spin Frustration (J1-J2 Chiral Chain, t2 != 0)
    # ------------------------------------------------------------------
    print("\n[Escape Test B] Geometric Spin Frustration: NNN hopping t2 != 0 (t1=50 meV, U=4 eV)")
    print(f"  {'t2 (meV)':10s} | {'dE_ST(meV)':10s} | {'p0(300K)':8s} | {'pA(0 K)':10s} | {'pA(300K Gl)':11s}")
    print("  " + "-" * 62)
    rows_b = []
    for t2_meV in (0.0, 15.0, 25.0, 35.0, 50.0, -35.0, -50.0):
        ED, EB, EA, XBD, XAB, E4, E5 = build_extended_sectors([0.05, 0.05, 0.05], U=U, lam=lam, t2=t2_meV * 1e-3)
        dE_ST = float((E4[1] - E4[0]) * 1e3)
        p0_300 = float(boltzmann_weights(E4, 300.0)[0])
        p0k, _ = run_single_redfield(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 0.0), 0.0, "step", 40.0)
        p300, _ = run_single_redfield(ED, EB, EA, XBD, XAB, E4, Gamma, boltzmann_weights(E4, 300.0), 300.0, "glauber_kms", 40.0)
        rows_b.append({"t2_meV": t2_meV, "dE_ST_meV": dE_ST, "p0_300K": p0_300, "pA_0K": p0k, "pA_300K": p300})
        print(f"  {t2_meV:10.1f} | {dE_ST:10.3f} | {p0_300:8.4f} | {p0k:+9.3f}% | {p300:+10.3f}%", flush=True)
    out["escape_B_frustration"] = rows_b

    # ------------------------------------------------------------------
    # ESCAPE TEST C & D: VIBRONIC SPECTRAL-LOCKING DECOUPLING AT 300 K!!
    # Large-gap dimerized bridge: t_s = 350 meV, t_w = 25 meV
    # (bare dE_ST(N=4) = 118.8 meV >> kBT = 25.85 meV, p0(300K) = 0.942,
    #  bare N=5 splitting = 115.9 meV, bare pA(300K) = +0.152%!)
    # Sweep vibrational frequency hw0 right across the 116 meV resonance!
    # ------------------------------------------------------------------
    t_dim = [0.35, 0.025, 0.35]
    print("\n[Escape Test C & D] VIBRONIC SPECTRAL-LOCKING DECOUPLING AT 300 K (Bare dimerized 350/25 -> +0.152%)")
    print("  Bridge gap dE_ST(N=4) = 118.8 meV (4.6 kBT), bare N=5 multiplet gap = 115.9 meV, lam = 2.5 meV")

    vib_results = {}
    for cmode, g_list in [
        ("holstein_asym", [20.0, 50.0, 80.0]),
        ("holstein_site2", [30.0, 60.0]),
        ("peierls_asym", [15.0, 30.0, 50.0]),
        ("peierls_center", [15.0, 30.0, 50.0]),
    ]:
        print(f"\n  --- Coupling mode: {cmode} (n_vib = 3, T = 300 K FULL KMS) ---")
        print(f"  {'g (meV)':8s} | {'hw0 (meV)':9s} | {'p0(300K)':8s} | {'pA(0 K)':9s} | {'pA(300K Gl)':11s} | {'nA(300K)':8s}")
        print("  " + "-" * 68)
        mode_rows = []
        for g_meV in g_list:
            for hw0_meV in (80.0, 105.0, 112.0, 116.0, 120.0, 128.0, 150.0):
                r0 = simulate_vibronic_ciss(t_dim, U, lam, Gamma, hw0_meV, g_meV,
                                            coupling_mode=cmode, n_vib=3, enantiomer=+1, T_K=0.0, bath_model="step")
                r300 = simulate_vibronic_ciss(t_dim, U, lam, Gamma, hw0_meV, g_meV,
                                              coupling_mode=cmode, n_vib=3, enantiomer=+1, T_K=300.0, bath_model="glauber_kms")
                row = {
                    "g_meV": g_meV, "hw0_meV": hw0_meV,
                    "p0_300K": r300["p0_init"], "dE_gap_meV": r300["dE_bridge_gap_meV"],
                    "pA_0K": r0["pA_pct"], "pA_300K": r300["pA_pct"], "nA_300K": r300["nA"],
                }
                mode_rows.append(row)
                print(
                    f"  {g_meV:8.1f} | {hw0_meV:9.1f} | {row['p0_300K']:8.4f} | "
                    f"{row['pA_0K']:+8.3f}% | {row['pA_300K']:+10.3f}% | {row['nA_300K']:8.4f}",
                    flush=True
                )
        vib_results[cmode] = mode_rows

    # Find best vibronic point and run strict enantiomer L vs D & n_vib=4 convergence check!
    best_vib = None
    best_abs = -1.0
    for cmode, rows in vib_results.items():
        for r in rows:
            if abs(r["pA_300K"]) > best_abs:
                best_abs = abs(r["pA_300K"])
                best_vib = (cmode, r)

    print(f"\n  [BEST VIBRONIC 300 K POINT]: mode={best_vib[0]}, g={best_vib[1]['g_meV']} meV, "
          f"hw0={best_vib[1]['hw0_meV']} meV -> pA(300 K) = {best_vib[1]['pA_300K']:+.3f}%")
    r_D_check = simulate_vibronic_ciss(t_dim, U, lam, Gamma, best_vib[1]["hw0_meV"], best_vib[1]["g_meV"],
                                       coupling_mode=best_vib[0], n_vib=3, enantiomer=-1, T_K=300.0, bath_model="glauber_kms")
    r_nv4_check = simulate_vibronic_ciss(t_dim, U, lam, Gamma, best_vib[1]["hw0_meV"], best_vib[1]["g_meV"],
                                         coupling_mode=best_vib[0], n_vib=4, enantiomer=+1, T_K=300.0, bath_model="glauber_kms")
    print(f"    Enantiomer D check (n_vib=3): pA(300 K) = {r_D_check['pA_pct']:+.3f}% (|pL+pD| = {abs(best_vib[1]['pA_300K']+r_D_check['pA_pct']):.2e}%)")
    print(f"    Convergence check (n_vib=4):  pA(300 K) = {r_nv4_check['pA_pct']:+.3f}% (vs n_vib=3: {best_vib[1]['pA_300K']:+.3f}%)")

    out["escape_CD_vibronic"] = vib_results
    out["best_vibronic_verification"] = {
        "mode": best_vib[0], "params": best_vib[1],
        "enantiomer_D": r_D_check, "nvib4_check": r_nv4_check,
    }
    out["elapsed_s"] = time.time() - t0

    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_d2_break_locking.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase D.2 completed in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_d2()
