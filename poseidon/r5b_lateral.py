"""R5b: is the gain of structure-oriented lateral filtering due to the SG kernel or to dip steering?

Left-out-trace prediction along the crossline of the four 61 x 61 subvolumes
(full stack AGC, 2.0-3.4 s, six inlines per subvolume, 24 lines).  Each trace i is
predicted from its 2M neighbours, without using it, by four kernels:
  mean            equal weights (SG of degree 0),
  Gaussian        weights exp(-n^2 / 2 s^2), s in {0.75, 1, 1.5, 2, 3} traces,
  SG N=2, SG N=4  least-squares polynomial prediction of the centre sample,
each (i) at constant time and (ii) along the local dip.  To avoid leakage, the dip
used to predict a trace of a given parity is estimated only from the traces of the
other parity (cross-fitting).  E||x_hat(-i) - x_i||^2 = E||x_hat(-i) - s_i||^2 + sigma^2,
so prediction error ranks the methods without knowing the signal.

For each method the half-width M (and s) is chosen on the other wells (leave-one-
well-out); paired differences between methods use a cluster bootstrap over lines.
Output: results/R5b_lateral.json
"""
import sys, json, time
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
import pdata as P
from r5_seismic import local_dip, WELLS, T0, T1

LINES = range(5, 56, 10)
MS = (1, 2, 3, 4, 6)
SIG = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def kernels():
    K = {}
    for M in MS:
        n = np.r_[np.arange(-M, 0), np.arange(1, M + 1)].astype(float)
        K[("mean", M)] = (n, np.full(n.size, 1 / n.size))
        for N in (2, 4):
            if N + 1 <= n.size - 1:
                A = np.vander(n, N + 1, increasing=True); K[(f"SG N={N}", M)] = (n, np.linalg.pinv(A)[0])
    for s in SIG:
        M = int(np.ceil(3 * s)); M = min(M, 6)
        n = np.r_[np.arange(-M, 0), np.arange(1, M + 1)].astype(float)
        w = np.exp(-0.5 * (n / s) ** 2); K[("Gaussian", s)] = (n, w / w.sum())
    return K


def crossfit_dip(X):
    """dip[p] = dip field (samples/trace, all positions) estimated from traces of parity 1-p."""
    nx, nt = X.shape; out = {}
    for p in (0, 1):
        idx = np.arange(1 - p, nx, 2)
        d2 = local_dip(X[idx], maxlag=8) / 2.0                   # dip between traces two apart, per trace
        mids = idx.astype(float)                                 # local_dip returns one value per input trace
        full = np.empty((nx, nt))
        for j in range(nt):
            full[:, j] = np.interp(np.arange(nx), mids, d2[:, j])
        out[p] = full
    return out


def predict(X, i, n, h, dip=None):
    nx, nt = X.shape; tt = np.arange(nt); pred = np.zeros(nt)
    for nk, hk in zip(n.astype(int), h):
        if dip is None:
            pred += hk * X[i + nk]
        else:
            sh = dip[i:i + nk].sum(0) if nk > 0 else -dip[i + nk:i].sum(0)
            pred += hk * map_coordinates(X[i + nk], [tt + sh], order=3, mode="nearest")
    return pred


def run():
    K = kernels(); Mmax = 6
    rec = []                                                     # (well, line, method, mode, i) -> nmse
    E = {}
    for w in WELLS:
        cube, t = P.seismic(w); a, b = np.searchsorted(t, [T0, T1])
        for il in LINES:
            X = cube[il, :, a - 20:b + 20]; nx = X.shape[0]
            dips = crossfit_dip(X)
            for i in range(Mmax, nx - Mmax):
                xi = X[i, 20:-20]; den = np.sum(xi ** 2)
                for key, (n, h) in K.items():
                    for mode in ("constant time", "dip-steered"):
                        pr = predict(X, i, n, h, None if mode == "constant time" else dips[i % 2])
                        E.setdefault((key, mode), []).append((w, il, np.sum((pr[20:-20] - xi) ** 2) / den))
    return E


def summarize(E):
    fam = {}
    for (key, mode), v in E.items():
        fam.setdefault((key[0], mode), []).append((key[1], v))
    res = {"per_well": {}, "pooled": {}, "paired": {}, "by_width": {}}
    for (key, mode), v in E.items():
        res["by_width"].setdefault(f"{key[0]} | {mode}", {})[str(key[1])] = float(-10 * np.log10(np.mean([e for _, _, e in v])))
    # leave-one-well-out choice of the width for each family
    chosen = {}
    for (f, mode), lst in fam.items():
        per_trace = {}
        for w in WELLS:
            best = None
            for par, v in lst:
                m = np.mean([e for ww, il, e in v if ww != w])
                if best is None or m < best[0]: best = (m, par, v)
            per_trace[w] = [(ww, il, e) for ww, il, e in best[2] if ww == w]
            chosen.setdefault(f"{f} | {mode}", {})[w] = best[1]
        allv = sum(per_trace.values(), [])
        res["pooled"][f"{f} | {mode}"] = float(-10 * np.log10(np.mean([e for _, _, e in allv])))
        for w in WELLS:
            res["per_well"].setdefault(w, {})[f"{f} | {mode}"] = float(-10 * np.log10(np.mean([e for _, _, e in per_trace[w]])))
        fam[(f, mode)] = allv
    res["chosen_width"] = chosen
    # paired comparisons (cluster bootstrap over the 24 lines), in dB of prediction SNR
    lines = sorted({(w, il) for (w, il, _) in fam[("mean", "dip-steered")]})
    def by_line(v):
        d = {}
        for w, il, e in v: d.setdefault((w, il), []).append(e)
        return np.array([[np.sum(d[l]), len(d[l])] for l in lines])
    rng = np.random.default_rng(0); B = rng.integers(0, len(lines), (2000, len(lines)))
    def db(v, idx=None):
        x = v if idx is None else v[idx]
        return -10 * np.log10(x[..., 0].sum(-1) / x[..., 1].sum(-1))
    comps = [("SG N=2 | dip-steered", "Gaussian | dip-steered"), ("SG N=2 | dip-steered", "mean | dip-steered"),
             ("SG N=4 | dip-steered", "Gaussian | dip-steered"), ("Gaussian | dip-steered", "Gaussian | constant time"),
             ("SG N=2 | dip-steered", "SG N=2 | constant time"), ("mean | dip-steered", "mean | constant time")]
    L = {f"{f} | {m}": by_line(v) for (f, m), v in fam.items()}
    for a_, b_ in comps:
        d0 = db(L[a_]) - db(L[b_]); bs = db(L[a_], B) - db(L[b_], B)
        res["paired"][f"{a_} minus {b_}"] = [float(d0), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return res


if __name__ == "__main__":
    t0 = time.time()
    E = run()
    res = summarize(E); res["seconds"] = time.time() - t0
    json.dump(res, open("results/R5b_lateral.json", "w"), indent=1)
    for k, v in sorted(res["pooled"].items()): print(f"{k:32s} {v:6.2f} dB")
    for w, d in res["per_well"].items(): print(w, {k: round(v, 2) for k, v in sorted(d.items())})
    for k, v in res["paired"].items(): print(f"{k:60s} {np.round(v, 2).tolist()}")
    print(res["chosen_width"]); print("s", res["seconds"])
