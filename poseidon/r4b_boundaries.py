"""R4b: bed-boundary reproducibility between independent passes, three wells, paired CIs.

Same protocol as R4 (K largest |d/dz| peaks per pass at a common density of four
picks per 10 m; a pick is reproduced if the other pass has one within 0.45 m; width
of each derivative chosen leaving one pair out), extended to the nine inter-run GR
pairs of Poseidon-1, Poseidon-2 and Kronos-1, and with paired confidence intervals:
the depth axis of every pair is cut into 5-m blocks, blocks are resampled with
replacement (2000 replicates), and the reproducibility of every method is recomputed
on the same resampled blocks, so that differences between methods are paired.
Output: results/R4b_boundaries.json
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
import pdata as P
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks
from sgfilter import sg_filter

TOL = 0.45
DER = {   # identical to r4_boundaries.py
    "Diferencia finita": (lambda x, p: np.gradient(x, P.DZ), [0]),
    "Media móvil + DF": (lambda x, p: np.gradient(uniform_filter1d(x, p, mode="nearest"), P.DZ), list(range(3, 32, 2))),
    "Derivada de gaussiana": (lambda x, p: gaussian_filter1d(x, p, order=1, mode="nearest") / P.DZ, list(np.arange(0.5, 6.01, 0.25))),
    "SG d/dz N=2": (lambda x, p: sg_filter(x, p, 2, deriv=1, delta=P.DZ, mode="nearest"), list(range(5, 42, 2))),
    "SG d/dz N=4": (lambda x, p: sg_filter(x, p, 4, deriv=1, delta=P.DZ, mode="nearest"), list(range(7, 62, 2))),
}


def picks(d, K):
    pk, pr = find_peaks(np.abs(d), distance=3)
    if pk.size == 0: return pk
    return np.sort(pk[np.argsort(np.abs(d)[pk])[::-1][:K]])
from r1b_multiwell import RUNS, GR

DZ = P.DZ; BLOCK_M = 5.0; DENS = 4
EN = {"Diferencia finita": "Finite difference", "Media móvil + DF": "Moving average + FD", "Derivada de gaussiana": "Derivative of Gaussian",
      "SG d/dz N=2": "SG derivative N=2", "SG d/dz N=4": "SG derivative N=4"}


def load_sets():
    sets = {"GR inter-run (3 wells)": [], "Sonic DTCO+DTSM ML/RL (Poseidon-1)": [], "Density ML/RL (Poseidon-1)": []}
    for well, (folder, files, tags) in RUNS.items():
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            d = P.load_pair_warped(files[i], files[j], *GR, folder=folder); sets["GR inter-run (3 wells)"].append((f"{well} {tags[i]}/{tags[j]}", d["a"], d["b"]))
    for lab, fa, fb, c, r in P.PAIRS:
        if c in ("DTCO", "DTSM"):
            d = P.load_pair_warped(fa, fb, c, r); sets["Sonic DTCO+DTSM ML/RL (Poseidon-1)"].append((lab, d["a"], d["b"]))
        if c == "HROM":
            d = P.load_pair_warped(fa, fb, c, r); sets["Density ML/RL (Poseidon-1)"].append((lab, d["a"], d["b"]))
    return sets


def hits_by_pick(pa, pb):
    """For every pick of A and of B: its position and whether it is reproduced."""
    if pa.size == 0 or pb.size == 0: return np.r_[pa, pb], np.zeros(pa.size + pb.size, bool)
    ha = np.min(np.abs(pa[:, None] - pb[None, :]), 1) * DZ <= TOL
    hb = np.min(np.abs(pb[:, None] - pa[None, :]), 1) * DZ <= TOL
    return np.r_[pa, pb], np.r_[ha, hb]


def run():
    sets = load_sets(); out = {}
    for sname, units in sets.items():
        nu = len(units); per = {}
        for m, (fn, grid) in DER.items():
            H = np.zeros((nu, len(grid))); Nn = np.zeros_like(H); store = {}
            for i, (lab, a, b) in enumerate(units):
                K = max(1, int(round(DENS * a.size * DZ / 10)))
                for j, p in enumerate(grid):
                    pos, hit = hits_by_pick(picks(fn(a, p), K), picks(fn(b, p), K))
                    H[i, j] = hit.sum(); Nn[i, j] = hit.size; store[(i, j)] = (pos, hit)
            chosen = []
            for i in range(nu):
                tr = [k for k in range(nu) if k != i] or [i]
                j = int(np.argmax(H[tr].sum(0) / Nn[tr].sum(0))); chosen.append(j)
            per[m] = dict(params=[float(grid[j]) for j in chosen], picks=[store[(i, chosen[i])] for i in range(nu)])
        # paired block bootstrap
        L = int(round(BLOCK_M / DZ)); rng = np.random.default_rng(0); R = 2000
        nblk = [int(np.ceil(units[i][1].size / L)) for i in range(nu)]
        draws = [rng.integers(0, nb, (R, nb)) for nb in nblk]
        def tallies(m):
            # per pair: hits and picks per block, then resampled totals
            th = np.zeros(R); tn = np.zeros(R); h0 = 0; n0 = 0
            for i in range(nu):
                pos, hit = per[m]["picks"][i]; blk = (pos // L).astype(int)
                hb = np.bincount(blk, weights=hit.astype(float), minlength=nblk[i]); nb_ = np.bincount(blk, minlength=nblk[i]).astype(float)
                th += hb[draws[i]].sum(1); tn += nb_[draws[i]].sum(1); h0 += hb.sum(); n0 += nb_.sum()
            return h0 / n0, th / tn
        res = {}; boot = {}
        for m in DER:
            r0, rb = tallies(m); boot[m] = rb
            res[EN[m]] = dict(repro=float(r0), ci=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))], params=per[m]["params"])
        for a_, b_ in [("SG d/dz N=4", "Derivada de gaussiana"), ("SG d/dz N=2", "Derivada de gaussiana"),
                       ("SG d/dz N=4", "Diferencia finita"), ("Derivada de gaussiana", "Diferencia finita"), ("SG d/dz N=2", "Diferencia finita")]:
            d0 = res[EN[a_]]["repro"] - res[EN[b_]]["repro"]; db = boot[a_] - boot[b_]
            res[f"{EN[a_]} minus {EN[b_]}"] = [float(d0), float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]
        res["_units"] = [u[0] for u in units]; res["_length_m"] = float(sum(u[1].size for u in units) * DZ)
        out[sname] = res
    return out


if __name__ == "__main__":
    out = run()
    json.dump(out, open("results/R4b_boundaries.json", "w"), indent=1)
    for s, r in out.items():
        print(f"\n== {s}  ({r['_length_m']:.0f} m, {len(r['_units'])} pairs)")
        for k, v in r.items():
            if k.startswith("_"): continue
            if isinstance(v, dict): print(f"   {k:26s} {v['repro']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]  width {v['params']}")
            else: print(f"   {k:55s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
