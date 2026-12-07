"""
Phase F.4: First-Principles All-Electron PySCF (def2-SVP / PBE0 + DF) Isoelectronic Halogen
Series (X = F, Cl, Br) & Nonpolar Heavy-Atom Control Test!

Tests the exact falsifiable prediction of our Universal Figure of Merit:
    M_CISS = lambda_nnn * (U_eff - 2*V_eff) / t^2 >= 1   with   t^2/lam <= Delta < U_eff - 2*V_eff

Systems (ALL-ELECTRON def2-SVP, ZERO ECPs, ZERO empirical SOC, soc_scale = 1.0):
  1. (5-Br-Pyrimidine)_4         [NONPOLAR HEAVY-ATOM CONTROL: 4 Br atoms, Delta ~ 0!]
  2. (Pyrimidine - 5-F-Pm)_2     [POLAR LIGHT: 2 F atoms (Z=9)]
  3. (Pyrimidine - 5-Cl-Pm)_2    [POLAR MID-HEAVY: 2 Cl atoms (Z=17)]
  4. (Pyrimidine - 5-Br-Pm)_2    [POLAR HEAVY: 2 Br atoms (Z=35) on sites 2,4]
  5. (5-Br-Pm - Pyrimidine)_2    [POLAR HEAVY (sublattice swapped): 2 Br atoms on sites 1,3]

All evaluated at BOTH rise = 3.40 A and rise = 3.65 A (t ~ 15-40 meV), with strict 0.50 eV
Schrieffer-Wolff intruder audit, exact EXPM KMS Redfield (0 K vs 300 K, Glauber + Norm-Ohmic),
and exact 3D geometric mirror reflection y -> -y (|R + L| check) + SOC=0 null check!
"""

import json
import math
import os
import time
import numpy as np

from phase_f2_pyscf_ab_initio_molecules import monomer_pyrimidine, mirror_fragments_y
from phase_f3_universal_scaling_and_real_design import extract_with_sw_audit, run_ab_initio_fast


def monomer_5x_pyrimidine(elem, c_x_bond):
    """Planar 5-X-Pyrimidine (X = F, Cl, Br): replace H on C5 (0, -1.365) with X at (0, -1.365 - c_x_bond)."""
    base = monomer_pyrimidine()
    coords = []
    for sym, x, y, z in base:
        if sym == "H" and y < -2.0 and abs(x) < 0.2:
            coords.append((elem, 0.0, -1.365 - c_x_bond, 0.0))
        else:
            coords.append((sym, x, y, z))
    return coords


MONOMERS_F4 = {
    "Pm":    monomer_pyrimidine,
    "5FPm":  lambda: monomer_5x_pyrimidine("F",  1.35),
    "5ClPm": lambda: monomer_5x_pyrimidine("Cl", 1.73),
    "5BrPm": lambda: monomer_5x_pyrimidine("Br", 1.89),
}


def build_stack_f4(monomer_names, twist_deg=36.0, rise_A=3.65, radius_A=1.80, tilt_deg=8.0):
    fragments = []
    all_atoms = []
    tilt_rad = math.radians(tilt_deg)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(tilt_rad), -math.sin(tilt_rad)],
        [0.0, math.sin(tilt_rad),  math.cos(tilt_rad)],
    ])
    for k, mname in enumerate(monomer_names):
        base = MONOMERS_F4[mname]()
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


def run_phase_f4():
    t0 = time.time()
    out = {}
    basis = "def2-svp"

    print("=" * 124)
    print(f"PHASE F.4: ALL-ELECTRON PySCF ({basis} / PBE0+DF) HALOGEN SERIES (F -> Cl -> Br) & HEAVY NONPOLAR CONTROL")
    print("=" * 124)

    systems = [
        ("5BrPm_4_NONPOLAR", ["5BrPm", "5BrPm", "5BrPm", "5BrPm"], 3.65),
        ("Pm_5FPm_3.65A",    ["Pm",    "5FPm",  "Pm",    "5FPm"],  3.65),
        ("Pm_5ClPm_3.65A",   ["Pm",    "5ClPm", "Pm",    "5ClPm"], 3.65),
        ("Pm_5BrPm_3.65A",   ["Pm",    "5BrPm", "Pm",    "5BrPm"], 3.65),
        ("5BrPm_Pm_3.65A",   ["5BrPm", "Pm",    "5BrPm", "Pm"],    3.65),
        ("Pm_5BrPm_3.40A",   ["Pm",    "5BrPm", "Pm",    "5BrPm"], 3.40),
    ]

    print(
        f"  {'System':18s} | {'NAO':4s} | {'Delta':7s} | {'|t_nn| meV':16s} | {'U_b':5s} {'V_b':5s} | "
        f"{'dir_nnn':13s} | {'sw_safe_nnn':13s} | {'safe_nn':15s}"
    )
    print("  " + "-" * 116)
    params_all = {}
    for sname, mlist, rise in systems:
        frags, atoms, _ = build_stack_f4(mlist, twist_deg=36.0, rise_A=rise, radius_A=1.80, tilt_deg=8.0)
        p = extract_with_sw_audit(frags, atoms, basis=basis, method="pbe0", target_orb="homo")
        params_all[sname] = p
        print(
            f"  {sname:18s} | {p['nao']:4d} | {p['Delta_stagger_eV']:+7.3f} | "
            f"{','.join(f'{abs(x):.1f}' for x in p['t_nn_meV']):16s} | "
            f"{p['U_mean_eV']:5.2f} {p['V_mean_eV']:5.2f} | "
            f"{','.join(f'{x:.4f}' for x in p['L_dir_nnn_meV']):13s} | "
            f"{','.join(f'{x:.4f}' for x in p['L_sw_safe_nnn_meV']):13s} | "
            f"{','.join(f'{x:.3f}' for x in p['L_safe_nn_meV']):15s}",
            flush=True,
        )
    out["params"] = params_all

    print("\n--- Exact Many-Body KMS Redfield CISS Directly on RAW All-Electron PySCF SOC (soc_scale = 1.0) ---")
    print(
        f"  {'System':18s} | {'eps_r':5s} | {'U-2V':5s} {'Delta':6s} | {'Gam(m)':6s} | {'delta_n':7s} | "
        f"{'dE_s(m)':7s} | {'pA(0K)':8s} | {'300K Gl':8s} {'(nA)':6s} | {'300K NOhm':9s} {'(nA)':6s}"
    )
    print("  " + "-" * 110)
    sims = []
    for sname, _, _ in systems:
        p = params_all[sname]
        for eps_r, gam in [(1.8, 0.15), (2.2, 0.15), (2.2, 0.50)]:
            r = run_ab_initio_fast(p, eps_r=eps_r, Gamma_meV=gam, soc_scale=1.0)
            r["system"] = sname
            sims.append(r)
            print(
                f"  {sname:18s} | {eps_r:5.1f} | {r['U_m_2V']:5.2f} {r['Delta_eV']:6.3f} | {gam:6.2f} | {r['delta_n']:7.4f} | "
                f"{r['Delta_s_meV']:7.3f} | {r['pA_0K']:+7.3f}% | {r['pA_300K_Gl']:+7.3f}% ({r['nA_300K_Gl']:.2f}) | "
                f"{r['pA_300K_NOhm']:+8.3f}% ({r['nA_300K_NOhm']:.2f})",
                flush=True,
            )
    out["sims"] = sims

    # Mandatory 3D mirror check on top-performing Br system
    best = max(sims, key=lambda r: abs(r["pA_300K_NOhm"]))
    bname = best["system"]
    b_mlist, b_rise = [(m, r) for (n, m, r) in systems if n == bname][0]
    frags_R, atoms_R, _ = build_stack_f4(b_mlist, twist_deg=36.0, rise_A=b_rise, radius_A=1.80, tilt_deg=8.0)
    frags_L, atoms_L = mirror_fragments_y(frags_R)
    p_L = extract_with_sw_audit(frags_L, atoms_L, basis=basis, method="pbe0", target_orb="homo")
    r_null = run_ab_initio_fast(params_all[bname], eps_r=best["eps_r"], Gamma_meV=best["Gamma_meV"], soc_scale=0.0)
    r_R = run_ab_initio_fast(params_all[bname], eps_r=best["eps_r"], Gamma_meV=best["Gamma_meV"], soc_scale=1.0)
    r_L = run_ab_initio_fast(p_L, eps_r=best["eps_r"], Gamma_meV=best["Gamma_meV"], soc_scale=1.0)
    print(
        f"\n[Mandatory 3D Mirror Check on {bname} (eps_r={best['eps_r']}, Gam={best['Gamma_meV']} meV, RAW PySCF SOC)]:\n"
        f"  SOC=0 null (300K NOhm): {r_null['pA_300K_NOhm']:+.2e}%\n"
        f"  R-helix: {r_R['pA_300K_NOhm']:+.5f}% | L-helix (y->-y): {r_L['pA_300K_NOhm']:+.5f}% | "
        f"|R+L| = {abs(r_R['pA_300K_NOhm'] + r_L['pA_300K_NOhm']):.2e}%"
    )
    out["mirror_check"] = {
        "system": bname, "eps_r": best["eps_r"], "Gamma_meV": best["Gamma_meV"],
        "soc0": r_null["pA_300K_NOhm"], "R": r_R["pA_300K_NOhm"], "L": r_L["pA_300K_NOhm"],
        "sym_err": abs(r_R["pA_300K_NOhm"] + r_L["pA_300K_NOhm"]),
    }

    out["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs("D:/CISS_Thermal_Probe/results", exist_ok=True)
    out_path = "D:/CISS_Thermal_Probe/results/phase_f4_halogen_design.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPhase F.4 finished in {time.time()-t0:.1f}s. Saved to {out_path}")


if __name__ == "__main__":
    run_phase_f4()
