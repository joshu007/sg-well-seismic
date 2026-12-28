"""E8c: lateral filtering of noisy sections - does the SG kernel matter once the filter follows dip?

40 random 2-D sections (120 traces, 300 samples, dt = 2 ms, 30-Hz Ricker), each
with six events: three planar (dip 0-2 ms/trace) and three curved (parabolic, with
a lateral amplitude trend), plus white noise at an input SNR of 1 (RMS ratio).
Four lateral kernels, each applied (i) at constant time and (ii) along the local
dip: mean (box), Gaussian, SG N=2 and SG N=4.  The dip field is either the true one
or estimated from the noisy section (normalized cross-correlation, as in R5).
Width chosen on sections 0-9, evaluation on 10-39; output SNR against the clean
section; paired 95% CIs over sections.
Output: results/E8c_dip.json
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "poseidon")
import numpy as np
from scipy.ndimage import map_coordinates
import synth as S
from sgfilter import sg_coeffs
from r5_seismic import local_dip

DT = 0.002; NX, NT = 120, 300
_, W = S.ricker(30.0, DT)


def section(seed):
    rng = np.random.default_rng(seed)
    x = np.arange(NX); sec = np.zeros((NT, NX)); dipf = np.zeros((NT, NX)); tk = []
    t0s = np.sort(rng.uniform(0.06, 0.52, 6)); kinds = rng.permutation(["planar"] * 3 + ["curved"] * 3)
    for t0, kd in zip(t0s, kinds):
        amp = rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
        if kd == "planar":
            p = rng.uniform(0, 2.0) * rng.choice([-1, 1]) * 1e-3
            tt = t0 + p * (x - NX / 2); dp = np.full(NX, p)
            av = np.full(NX, amp)
        else:
            c = rng.uniform(0.5, 2.0) * 1e-3 / NX * rng.choice([-1, 1])   # curvature
            x0 = rng.uniform(0, NX)
            tt = t0 + c * (x - x0) ** 2; dp = 2 * c * (x - x0)
            av = amp * (1 + rng.uniform(-0.5, 0.5) * (x - NX / 2) / NX)
        tk.append((tt, dp))
        for ix in range(NX):
            k = tt[ix] / DT
            if 0 <= k < NT - 1:
                i0 = int(k); w1 = k - i0
                sec[i0, ix] += av[ix] * (1 - w1); sec[i0 + 1, ix] += av[ix] * w1
    sec = np.apply_along_axis(lambda c: np.convolve(c, W, "same"), 0, sec)
    # true dip field (samples/trace): dip of the nearest event in time at each trace
    T = np.arange(NT) * DT
    for ix in range(NX):
        times = np.array([e[0][ix] for e in tk]); dps = np.array([e[1][ix] for e in tk])
        j = np.argmin(np.abs(T[:, None] - times[None]), 1); dipf[:, ix] = dps[j] / DT
    noisy = sec + rng.normal(0, np.sqrt(np.mean(sec ** 2)), sec.shape)
    return sec, noisy, dipf


def kernel(fam, w):
    if fam == "mean":
        M = w; return np.arange(-M, M + 1), np.full(2 * M + 1, 1 / (2 * M + 1))
    if fam == "Gaussian":
        M = int(np.ceil(3 * w)); n = np.arange(-M, M + 1); h = np.exp(-0.5 * (n / w) ** 2); return n, h / h.sum()
    N = int(fam[-1]); M = w; return np.arange(-M, M + 1), sg_coeffs(2 * M + 1, N)


GRID = {"mean": [1, 2, 3, 4, 6, 8, 10, 13, 16], "Gaussian": [0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6.5, 8],
        "SG N=2": [2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 21, 25], "SG N=4": [3, 4, 5, 6, 7, 9, 11, 14, 17, 21, 25, 30]}


def lateral(d, n, h, dip=None):
    nt, nx = d.shape; T, X = np.meshgrid(np.arange(nt), np.arange(nx), indexing="ij"); out = np.zeros_like(d)
    if dip is not None:
        cum = np.concatenate([np.zeros((nt, 1)), np.cumsum(dip, 1)], 1)   # cumulative time shift along x
    for nk, hk in zip(n, h):
        xs = np.clip(X + nk, 0, nx - 1)
        if dip is None:
            out += hk * d[:, xs[0]]
        else:
            sh = np.take_along_axis(cum, xs, 1) - np.take_along_axis(cum, X, 1)
            out += hk * map_coordinates(d, [T + sh, xs], order=3, mode="nearest")
    return out


def snr(s, y):
    return 10 * np.log10(np.sum(s ** 2) / np.sum((y - s) ** 2))


if __name__ == "__main__":
    data = [section(1000 + k) for k in range(40)]
    est_dip = []
    for sec, noisy, dipf in data:
        dd = local_dip(noisy.T, maxlag=4).T                                # (nt, nx), samples/trace
        est_dip.append(dd)
    res = {"input_snr_db": float(np.mean([snr(s, y) for s, y, _ in data[10:]]))}
    per = {}
    for fam, grid in GRID.items():
        for mode in ("constant time", "true dip", "estimated dip"):
            sc = []
            for w in grid:
                n, h = kernel(fam, w)
                sc.append(np.mean([snr(s, lateral(y, n, h, None if mode == "constant time" else (df if mode == "true dip" else est_dip[k])))
                                   for k, (s, y, df) in enumerate(data[:10])]))
            wb = grid[int(np.argmax(sc))]; n, h = kernel(fam, wb)
            v = np.array([snr(s, lateral(y, n, h, None if mode == "constant time" else (df if mode == "true dip" else est_dip[k + 10])))
                          for k, (s, y, df) in enumerate(data[10:])])
            per[f"{fam} | {mode}"] = v
            res[f"{fam} | {mode}"] = dict(width=float(wb), snr_db=float(v.mean()))
            print(f"{fam:9s} {mode:14s} width={wb:5} SNR={v.mean():6.2f} dB", flush=True)
    rng = np.random.default_rng(0); B = rng.integers(0, 30, (2000, 30)); res["paired"] = {}
    for a, b in [("SG N=2 | true dip", "Gaussian | true dip"), ("SG N=2 | true dip", "mean | true dip"), ("SG N=4 | true dip", "Gaussian | true dip"),
                 ("SG N=2 | estimated dip", "Gaussian | estimated dip"), ("SG N=4 | estimated dip", "Gaussian | estimated dip"),
                 ("Gaussian | estimated dip", "Gaussian | constant time"), ("SG N=2 | estimated dip", "SG N=2 | constant time"),
                 ("SG N=2 | constant time", "Gaussian | constant time")]:
        d = per[a] - per[b]; bs = d[B].mean(1)
        res["paired"][f"{a} minus {b}"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        print(f"{a} - {b}: {d.mean():+.2f} [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}]")
    json.dump(res, open("results/E8c_dip.json", "w"), indent=1)
