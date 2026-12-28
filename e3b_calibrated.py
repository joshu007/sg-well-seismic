"""E3b: synthetic GR benchmark with noise calibrated to the real Poseidon spectra.

E3 used white noise, and the SG filter won; on real repeat passes (R1, R1b) the
Gaussian filter won.  The real noise spectrum between passes is flat up to about
1 cycle/m and then falls steeply (Fig. 9b): delivered GR logs have already been
low-pass filtered during acquisition.  Here the synthetic logs are rebuilt as

    measured = h_acq * (tool log + white statistical noise),   truth = h_acq * tool log,

with a Gaussian acquisition filter h_acq whose width is fitted to the roll-off of
the real noise spectrum, and a noise scale chosen so that the synthetic
signal-to-noise crossover matches the real one.  If this calibrated benchmark
reproduces the real ranking, the reversal is explained by the noise spectrum and
not by an artefact of the real-data estimator.  The repeat-pass estimator is also
applied to two synthetic passes to check that it recovers the true ranking.
Output: results/E3b_calibrated.json
"""
import sys, json, os
sys.path.insert(0, "."); sys.path.insert(0, "poseidon")
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, median_filter
from scipy.signal import welch, csd
import synth as S
from sgfilter import sg_filter
import pdata as P
from r1b_multiwell import RUNS, GR

DZ = S.DZ
R_TRAIN, R_TEST = range(0, 20), range(20, 60)
odd = lambda a, b, s=2: list(range(a, b + 1, s))
METHODS = {
    "Moving average": (lambda x, p: uniform_filter1d(x, p, mode="nearest"), odd(3, 31)),
    "Gaussian": (lambda x, p: gaussian_filter1d(x, p, mode="nearest"), list(np.round(np.arange(0.25, 8.01, 0.25), 2))),
    "Median": (lambda x, p: median_filter(x, p, mode="nearest"), odd(3, 31)),
    "SG N=2": (lambda x, p: sg_filter(x, p, 2), odd(5, 61)),
    "SG N=4": (lambda x, p: sg_filter(x, p, 4), odd(7, 91)),
    "SG N=6": (lambda x, p: sg_filter(x, p, 6), odd(9, 121)),
    "Weighted SG N=4": (lambda x, p: sg_filter(x, p, 4, weighted=True), odd(9, 121)),
}
NPER = 256


def real_spectra():
    out = []
    for well, (folder, files, tags) in RUNS.items():
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            d = P.load_pair_warped(files[i], files[j], *GR, folder=folder); a, b = d["a"], d["b"]
            f, pab = csd(a - a.mean(), b - b.mean(), nperseg=NPER); _, paa = welch(a - a.mean(), nperseg=NPER); _, pbb = welch(b - b.mean(), nperseg=NPER)
            Sx = np.real(pab); Nx = 0.5 * (paa + pbb) - Sx; out.append((Sx, Nx, a.size))
    w = np.array([o[2] for o in out], float)
    Sm = np.average([o[0] for o in out], axis=0, weights=w); Nm = np.average([o[1] for o in out], axis=0, weights=w)
    return f, Sm, Nm


def crossover(f, Sx, Nx):
    k = f / DZ; r = gaussian_filter1d(Sx, 1.5) / np.maximum(gaussian_filter1d(Nx, 1.5), 1e-12)
    m = (k > 0.1) & (k < 2.5); kk, rr = k[m], r[m]
    j = np.flatnonzero(rr < 1)
    return float(kk[j[0]]) if j.size else float(kk[-1])


def fit_acq(f, Nx):
    """Gaussian acquisition filter sigma (samples) from the roll-off of the noise PSD."""
    k = f / DZ; base = np.median(Nx[(k > 0.3) & (k < 0.9)])
    m = (k > 0.9) & (k < 2.3) & (Nx > 0)
    grid = np.linspace(0.3, 2.5, 221)
    err = [np.sum((np.log(Nx[m] / base) - (-4 * np.pi ** 2 * s ** 2 * f[m] ** 2)) ** 2) for s in grid]
    return float(grid[int(np.argmin(err))]), float(base)


SIG_TOOL = [None]
TEXTURE = [0.0]          # sd (API) of intra-bed texture (Brownian-like, PSD ~ 1/(k^2 + k0^2))


def texture(n, sd, rng):
    if sd <= 0: return np.zeros(n)
    x = np.cumsum(rng.normal(size=n)); x = x - gaussian_filter1d(x, 1.0 / (2 * np.pi * 0.05 * DZ))   # high-pass at k0 = 0.05 cyc/m
    return x / x.std() * sd


def make(r, sig_acq, scale, seed_off=0):
    em = S.earth_model(r)
    rng = np.random.default_rng(50_000 + r + seed_off)
    g = em["gr"] + texture(em["gr"].size, TEXTURE[0], np.random.default_rng(90_000 + r))
    tool = gaussian_filter1d(g, SIG_TOOL[0], mode="nearest") if SIG_TOOL[0] > 0 else g.astype(float)
    n = rng.normal(0, 0.6 * np.sqrt(np.maximum(tool, 1)), tool.size) * scale
    truth = gaussian_filter1d(tool, sig_acq, mode="nearest"); meas = gaussian_filter1d(tool + n, sig_acq, mode="nearest")
    return truth, meas


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))


def boot(v, seed=0):
    v = np.asarray(v); rng = np.random.default_rng(seed); m = rng.choice(v, (2000, v.size)).mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


if __name__ == "__main__":
    f, Sr, Nr = real_spectra()
    sig_acq, base = fit_acq(f, Nr)
    k_real = crossover(f, Sr, Nr)
    # total signal smoothing (tool * acquisition) fitted to the shape of the real signal PSD
    kk = f / DZ; msk = (kk > 0.1) & (kk < 1.5) & (Sr > 0)
    em0 = [S.earth_model(r)["gr"] for r in R_TRAIN]
    def s_shape(sig, tx):
        P_ = np.mean([welch(gaussian_filter1d(g + texture(g.size, tx, np.random.default_rng(90_000 + r)), sig, mode="nearest") - g.mean(), nperseg=NPER)[1]
                      for r, g in zip(R_TRAIN, em0)], 0); return P_
    best = None
    for tx in [0, 2, 4, 6, 8, 11, 15, 20]:
        for sig in np.arange(1.2, 4.01, 0.2):
            Ps = s_shape(sig, tx); off = np.median(np.log(Sr[msk]) - np.log(Ps[msk]))
            e = np.sum((np.log(Sr[msk]) - np.log(Ps[msk]) - off) ** 2)
            if best is None or e < best[0]: best = (e, sig, tx)
    sig_tot = float(best[1]); TEXTURE[0] = float(best[2]); SIG_TOOL[0] = float(np.sqrt(max(sig_tot ** 2 - sig_acq ** 2, 0)))
    print("texture sd", TEXTURE[0], "fit err", best[0])
    print(f"total signal smoothing sigma {sig_tot:.2f} samples -> tool sigma {SIG_TOOL[0]:.2f} samples (FWHM {2.355*SIG_TOOL[0]*DZ:.2f} m)")
    # noise scale: match the synthetic S/N crossover to the real one
    def syn_spec(scale):
        Ss, Ns = [], []
        for r in R_TRAIN:
            tr, me = make(r, sig_acq, scale); _, ps = welch(tr - tr.mean(), nperseg=NPER); _, pn = welch(me - tr, nperseg=NPER)
            Ss.append(ps); Ns.append(pn)
        return np.mean(Ss, 0), np.mean(Ns, 0)
    scales = np.round(np.exp(np.linspace(np.log(0.25), np.log(20), 40)), 3); ks = []
    mid = (kk > 0.3) & (kk < 1.0)
    target = np.median(np.log(Nr[mid] / Sr[mid]))
    errs = []
    for sc in scales:
        Ss, Ns = syn_spec(sc); ks.append(crossover(f, Ss, Ns)); errs.append(abs(np.median(np.log(Ns[mid] / Ss[mid])) - target))
    scale = float(scales[int(np.argmin(errs))])
    print(f"acquisition sigma = {sig_acq:.2f} samples ({sig_acq*DZ:.3f} m); real crossover {k_real:.2f} cyc/m; noise scale {scale} (synthetic crossover {ks[list(scales).index(scale)]:.2f})")
    res = dict(texture_sd_api=TEXTURE[0], sigma_tool_samples=SIG_TOOL[0], sigma_total_samples=sig_tot, sigma_acq_samples=sig_acq, real_crossover_cyc_m=k_real, noise_scale=scale,
               scan=dict(scales=scales.tolist(), crossover=ks), levels={})
    for lev in (0.5, 1.0, 2.0):
        sc = scale * lev
        data = {r: make(r, sig_acq, sc) for r in list(R_TRAIN) + list(R_TEST)}
        best = {}
        for m, (fn, grid) in METHODS.items():
            score = [np.mean([rmse(fn(data[r][1], p), data[r][0]) for r in R_TRAIN]) for p in grid]
            best[m] = grid[int(np.argmin(score))]
        vals = {m: np.array([rmse(fn(data[r][1], best[m]), data[r][0]) for r in R_TEST]) for m, (fn, _) in METHODS.items()}
        raw = np.array([rmse(data[r][1], data[r][0]) for r in R_TEST])
        out = {"Unfiltered": dict(rmse=boot(raw))}
        for m in METHODS:
            out[m] = dict(param=float(best[m]), rmse=boot(vals[m]), ratio_to_raw=float(np.mean(vals[m] ** 2) / np.mean(raw ** 2)))
        out["paired_G_minus_SG4"] = boot(vals["Gaussian"] - vals["SG N=4"])
        out["paired_SG2_minus_SG4"] = boot(vals["SG N=2"] - vals["SG N=4"])
        # repeat-pass estimator on two independent synthetic passes (no misalignment)
        est = {}
        for m, (fn, grid) in METHODS.items():
            e = []
            for r in R_TEST:
                truth, a = data[r]; _, b = make(r, sig_acq, sc, seed_off=777)
                e.append(0.5 * (np.mean((fn(a, best[m]) - b) ** 2) + np.mean((fn(b, best[m]) - a) ** 2)) / np.mean((a - b) ** 2))
            est[m] = np.array(e)
        out["repeat_estimator_rel_error"] = {m: boot(v) for m, v in est.items()}
        out["repeat_estimator_G_minus_SG4"] = boot(est["Gaussian"] - est["SG N=4"])
        res["levels"][str(lev)] = out
        print(f"\nnoise x{lev}: raw {raw.mean():.2f} API")
        for m in METHODS: print(f"  {m:16s} p={best[m]:6} RMSE {vals[m].mean():.3f}  MSE ratio {out[m]['ratio_to_raw']:.3f}  repeat-est {est[m].mean():.3f}")
        print("  G-SG4 RMSE:", np.round(out["paired_G_minus_SG4"], 4), " repeat-est:", np.round(np.array(out["repeat_estimator_G_minus_SG4"]) * 100, 2))
    res["real_psd"] = dict(k=(f / DZ).tolist(), S=Sr.tolist(), N=Nr.tolist())
    json.dump(res, open("results/E3b_calibrated.json", "w"), indent=1)
