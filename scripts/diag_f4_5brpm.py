import copy
import json
import numpy as np
from phase_f3_universal_scaling_and_real_design import run_ab_initio_fast

d = json.load(open("D:/CISS_Thermal_Probe/results/phase_f4_halogen_design.json"))
p0 = d["params"]["5BrPm_4_NONPOLAR"]

print("--- Diagnostic on EXACT ab initio 5BrPm_4_NONPOLAR (eps_r=2.2 -> U=3.60, V=1.50, U-2V=0.60 eV) ---")
r1 = run_ab_initio_fast(p0, eps_r=2.2, Gamma_meV=0.50, soc_scale=1.0)
print(f"1. Raw 5BrPm_4 (t=104, L_nn+L_nnn):       0K={r1['pA_0K']:+.4f}% | 300K Gl={r1['pA_300K_Gl']:+.4f}% | NOhm={r1['pA_300K_NOhm']:+.4f}%")

p_nnn = copy.deepcopy(p0)
L = np.array(p_nnn["L_tot_meV"])
for i in range(3):
    L[:, i, i + 1] = 0.0
    L[:, i + 1, i] = 0.0
p_nnn["L_tot_meV"] = L.tolist()
r2 = run_ab_initio_fast(p_nnn, eps_r=2.2, Gamma_meV=0.50, soc_scale=1.0)
print(f"2. Only ab-initio L_nnn (t=104):          0K={r2['pA_0K']:+.4f}% | 300K Gl={r2['pA_300K_Gl']:+.4f}% | NOhm={r2['pA_300K_NOhm']:+.4f}%")

for label, p_src in [("L_tot(nn+nnn)", p0), ("L_nnn_only", p_nnn)]:
    for t_fac, d_add, gam in [(0.25, 0.0, 0.20), (0.25, 0.50, 0.20), (0.25, 0.58, 0.20), (0.15, 0.50, 0.10)]:
        p_mod = copy.deepcopy(p_src)
        tmat = np.array(p_mod["t_mat_meV"]) * t_fac
        p_mod["t_mat_meV"] = tmat.tolist()
        p_mod["eps_rel_eV"] = [0.5 * d_add, -0.5 * d_add, 0.5 * d_add, -0.5 * d_add]
        p_mod["Delta_stagger_eV"] = d_add
        r = run_ab_initio_fast(p_mod, eps_r=2.2, Gamma_meV=gam, soc_scale=1.0)
        print(
            f"3. [{label:13s}] t={104*t_fac:4.1f}meV, D={d_add:.2f}eV: "
            f"0K={r['pA_0K']:+.4f}% | 300K Gl={r['pA_300K_Gl']:+.4f}% ({r['nA_300K_Gl']:.2f}) | "
            f"NOhm={r['pA_300K_NOhm']:+.4f}% ({r['nA_300K_NOhm']:.2f})",
            flush=True,
        )
