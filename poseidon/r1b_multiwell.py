"""R1b: repeat-pass validation extended to three wells (Poseidon-1, Poseidon-2, Kronos-1).

Every well has three wireline runs with the same gamma-ray sensor (GR_EDTC) over a
common open-hole interval, so each well gives three independent inter-run pairs.
The R1 protocol is applied unchanged (dynamic warping, symmetric error against the
other pass, parameters chosen leaving one pair out of the nine, moving-block
bootstrap with 5-m blocks).  Results are reported per well and pooled, overall and
by quintile of the local log gradient (the misalignment test of R7).

Output: results/R1b_multiwell.json
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
import pdata as P
import r1_repeat as R1
from r7_misalign import grad_proxy, quintile_diff

W = P.W
K1 = f"{W}/Kronos-1/logs"; P2 = f"{W}/Poseidon-2/logs"
GR = ("GR_EDTC", (0, 300))
k1 = ["Run 1 CMR-LDS-CNT-GR Main Pass _268PUC.las", "Run 2 OBMI-SS-PPC-GR Main Pass 112PUC.las", "Run 3 AIT-ECS-HNGS-GR Main Pass 096PUC.las"]
p2 = ["ConocoPhillips_Poseidon-2_Suite2_Run5_OBMI-HNGS-SS_ML.las", "ConocoPhillips_Poseidon-2_Suite2_Run6_LDS-CNL-GR_Merged_ML.las",
      "ConocoPhillips_Poseidon-2_Suite2_Run7_AIT-ECS-LDL-CNL-GR_Merged_ML.las"]
p1 = [P.INTER_RUN[0][1], P.INTER_RUN[0][2], P.INTER_RUN[1][2]]   # S2R1, S2R2, S2R3 main logs
RUNS = {"Poseidon-1": (P.P1, p1, ["S2R1", "S2R2", "S2R3"]),
        "Poseidon-2": (P2, p2, ["S2R5", "S2R6", "S2R7"]),
        "Kronos-1": (K1, k1, ["R1", "R2", "R3"])}
METHODS = {m: R1.METHODS[m] for m in ["Media móvil", "Gaussiano", "Mediana", "SG N=2", "SG N=4", "SG N=6", "SG ponderado N=4", "Mediana(5)+SG N=4"]}
EN = {"Media móvil": "Moving average", "Gaussiano": "Gaussian", "Mediana": "Median", "SG N=2": "SG N=2", "SG N=4": "SG N=4",
      "SG N=6": "SG N=6", "SG ponderado N=4": "Weighted SG N=4", "Mediana(5)+SG N=4": "Median(5)+SG N=4"}


def load_all():
    U = []
    for well, (folder, files, tags) in RUNS.items():
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            d = P.load_pair_warped(files[i], files[j], *GR, folder=folder)
            U.append(dict(well=well, label=f"{well} {tags[i]}/{tags[j]}", a=d["a"], b=d["b"], z=d["z"],
                          r=float(np.corrcoef(d["a"], d["b"])[0, 1]), length_m=float(d["a"].size * P.DZ),
                          lag_range_m=[float(d["lag"].min() * P.DZ), float(d["lag"].max() * P.DZ)]))
    return U


def run():
    U = load_all(); nu = len(U)
    rawsum = np.array([np.sum((u["a"] - u["b"]) ** 2) for u in U])
    per, chosen = {}, {}
    for m, (fn, grid) in METHODS.items():
        cur = np.array([[np.sum(R1.sq_err(fn, p, u["a"], u["b"])) for p in grid] for u in U])
        es, ch = [], []
        for i in range(nu):
            tr = [j for j in range(nu) if j != i]
            p = grid[int(np.argmin(cur[tr].sum(0) / rawsum[tr].sum()))]; ch.append(float(p))
            es.append(R1.sq_err(fn, p, U[i]["a"], U[i]["b"]))
        per[m] = es; chosen[m] = ch
    out = {"pairs": [{k: v for k, v in u.items() if k not in ("a", "b", "z")} for u in U], "params": {EN[m]: chosen[m] for m in METHODS}, "summary": {}}
    for scope in ["Poseidon-1", "Poseidon-2", "Kronos-1", "pooled"]:
        idx = [i for i, u in enumerate(U) if scope == "pooled" or u["well"] == scope]
        raw = np.concatenate([(U[i]["a"] - U[i]["b"]) ** 2 for i in idx])
        g = np.concatenate([grad_proxy(U[i]["a"], U[i]["b"]) for i in idx])
        e = {m: np.concatenate([per[m][i] for i in idx]) for m in METHODS}
        s = dict(length_m=float(sum(U[i]["length_m"] for i in idx)), n=int(raw.size))
        for m in METHODS:
            s[EN[m]] = dict(rel_error=R1.block_boot_ratio(e[m], raw),
                            diff_vs_SG4=R1.block_boot_ratio(e[m] - e["SG N=4"], raw, seed=1),
                            diff_vs_Gauss=R1.block_boot_ratio(e[m] - e["Gaussiano"], raw, seed=4))
        s["dG_SG4_quintiles"] = quintile_diff(e["Gaussiano"], e["SG N=4"], raw, g, boot=R1.block_boot_ratio)
        s["dSG2_SG4_quintiles"] = quintile_diff(e["SG N=2"], e["SG N=4"], raw, g, boot=R1.block_boot_ratio)
        out["summary"][scope] = s
    return out


if __name__ == "__main__":
    out = run()
    json.dump(out, open("results/R1b_multiwell.json", "w"), indent=1)
    for p in out["pairs"]:
        print(f"{p['label']:22s} L={p['length_m']:6.1f} m r={p['r']:.3f} warp {np.round(p['lag_range_m'],2)}")
    for sc, s in out["summary"].items():
        print(f"\n== {sc}: {s['length_m']:.0f} m")
        for m in EN.values():
            r = s[m]; print(f"  {m:18s} rel {np.round(r['rel_error'],3).tolist()}  vs SG4 {np.round(100*np.array(r['diff_vs_SG4']),2).tolist()}  vs G {np.round(100*np.array(r['diff_vs_Gauss']),2).tolist()}")
        print("  quintiles G-SG4:", [np.round(100 * np.array(q[:3]), 2).tolist() for q in s["dG_SG4_quintiles"]])
    print(out["params"])
