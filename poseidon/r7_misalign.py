"""R7: Does residual depth misalignment between passes bias the repeat-pass estimator (R1)?

Three parts.

(a) Residual misalignment of the real pass pairs after dynamic warping, measured
    with a local cross-correlation lag estimator (4-m windows, 1-m step).

(b) Pipeline twin.  For each real GR pair, two synthetic passes are built with
    the *measured* signal and noise spectra of that pair (Gaussian processes; for
    linear filters the MSE depends only on second-order statistics), the *real*
    large-scale depth mismatch (the warp function found on the real pair) and an
    additional small-scale residual misalignment r(z) of RMS sigma_r and
    correlation length ell.  The twin goes through exactly the same pipeline as
    the real data (bulk alignment, dynamic warping, cubic resampling, trimming,
    symmetric repeat-pass estimator).  Because the twin signal is known, the
    estimated difference between filters can be compared with the true one.
    The noise spectrum is corrected for the coherence loss caused by the assumed
    misalignment, N_true = N_meas - S [1 - exp(-(2 pi k sigma_r)^2 / 2)], so that
    every twin reproduces the measured spectra.

(c) Calibration.  The lag estimator of (a) is applied to the twins; the value of
    sigma_r whose measured lag spread matches the real one is the plausible
    residual misalignment, and the estimator bias at that value is reported.

Output: results/R7_misalign.json
"""
import sys, json, time, zlib
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import csd, welch
from scipy.interpolate import CubicSpline
import pdata as P
from sgfilter import sg_filter

DZ = P.DZ
odd = lambda a, b, s=2: list(range(a, b + 1, s))
METHODS = {
    "Gaussian": (lambda x, p: gaussian_filter1d(x, p, mode="nearest"), list(np.round(np.arange(0.5, 4.01, 0.25), 2))),
    "SG N=2": (lambda x, p: sg_filter(x, p, 2), odd(5, 41)),
    "SG N=4": (lambda x, p: sg_filter(x, p, 4), odd(7, 51)),
}
GR_PAIRS = [p for p in P.PAIRS if p[3] == "GR_EDTC"] + P.INTER_RUN
WIN_M, STEP_M, MAXLAG = 4.0, 1.0, 8


# ----------------------------------------------------------------------------- (a)
def local_lags(a, b, win_m=WIN_M, step_m=STEP_M, maxlag=MAXLAG, cmin=0.6):
    """Local lag (samples) that best aligns b to a in sliding windows.

    Both series are differentiated after light smoothing (sigma = 1 sample) so that
    the correlation is driven by bed contrasts, and each window is standardized.
    Sub-sample precision by parabolic interpolation; windows whose peak normalized
    correlation is below cmin are rejected (no texture)."""
    da = np.gradient(gaussian_filter1d(a, 1.0)); db = np.gradient(gaussian_filter1d(b, 1.0))
    L = int(round(win_m / DZ)); st = int(round(step_m / DZ)); out = []
    for c in range(maxlag + L // 2, a.size - maxlag - L // 2, st):
        x = da[c - L // 2:c + L // 2]
        if x.std() == 0: continue
        x = (x - x.mean()) / x.std()
        cc = []
        for k in range(-maxlag, maxlag + 1):
            y = db[c - L // 2 + k:c + L // 2 + k]
            cc.append(np.mean(x * (y - y.mean())) / (y.std() + 1e-12))
        cc = np.array(cc); j = int(np.argmax(cc))
        if cc[j] < cmin or j in (0, cc.size - 1): continue
        y0, y1, y2 = cc[j - 1], cc[j], cc[j + 1]
        out.append(j - maxlag + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2))
    return np.array(out)


def robust_sd(v):
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


# ----------------------------------------------------------------------------- spectra and twin
NPER = 256


def spectra(a, b):
    f, pab = csd(a - a.mean(), b - b.mean(), nperseg=NPER)
    _, paa = welch(a - a.mean(), nperseg=NPER); _, pbb = welch(b - b.mean(), nperseg=NPER)
    S = np.real(pab); N = 0.5 * (paa + pbb) - S
    return f, S, N


def smooth_psd(f, P_, floor):
    """Positive, log-smoothed PSD (5-bin running mean in log)."""
    v = np.log(np.maximum(P_, floor))
    k = 5; v = np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    return np.exp(v)


def gp(n, f, psd, rng, over=1):
    """Gaussian process with one-sided PSD psd(f) (f in cycles/sample of the native grid),
    sampled on a grid `over` times finer; zero power above the native Nyquist."""
    m = n * over
    fr = np.fft.rfftfreq(m, d=1.0 / over)                    # cycles per native sample
    amp = np.sqrt(np.interp(fr, f, psd, right=0.0))
    amp[fr > 0.5] = 0.0
    z = rng.normal(size=fr.size) + 1j * rng.normal(size=fr.size)
    x = np.fft.irfft(z * amp, m)
    # scale to the variance implied by the PSD (one-sided, fs = 1)
    var = np.trapezoid(np.interp(np.linspace(0, 0.5, 2001), f, psd), np.linspace(0, 0.5, 2001))
    return x / x.std() * np.sqrt(var)


def residual_shift(n, sigma_r, ell_m, rng):
    if sigma_r <= 0: return np.zeros(n)
    r = gaussian_filter1d(rng.normal(size=n), max(ell_m / DZ, 0.5), mode="wrap")
    return r / r.std() * sigma_r / DZ                         # samples


def pipeline(a, b, trim_m=5.0):
    """Same steps as pdata.load_pair + load_pair_warped, starting from regridded series."""
    s = P.align(a, b); b1 = P.shift(b, s)
    ok = np.isfinite(a) & np.isfinite(b1); idx = np.flatnonzero(ok)
    segs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1); seg = max(segs, key=len)
    sl = slice(seg[0], seg[-1] + 1)
    a2, b2 = a[sl], b1[sl]
    u = P.dynamic_warp(a2, b2); bw = P.warp(b2, u)
    k = int(round(trim_m / DZ)); sl2 = slice(k, a2.size - k)
    keep = np.isfinite(bw[sl2])
    return sl, sl2, keep, a2[sl2][keep], bw[sl2][keep], s, u


def make_twin(n, f, S, Nt, u_real, s0, sigma_r, ell_m, rng, over=8):
    """Synthetic pair with the given spectra and depth mismatch.

    B is sampled at i + d(i), with d = -u_real - s0 + r, so that the pipeline has to
    recover the real large-scale mismatch plus the residual r."""
    sig = gp(n + 400, f, S, rng, over=over)                    # fine grid, padded
    zf = np.arange(sig.size) / over - 200                       # native-sample coordinate
    cs = CubicSpline(zf, sig)
    i = np.arange(n, dtype=float)
    d = -np.interp(i, np.arange(u_real.size), u_real) - s0 + residual_shift(n, sigma_r, ell_m, rng)
    sA, sB = cs(i), cs(i + d)
    nA = gp(n, f, Nt, rng); nB = gp(n, f, Nt, rng)
    return sA + nA, sB + nB, sA, sB, nA, nB


def evaluate(a, b, sA, sB, nA, nB, sl, sl2, keep, aw, bw):
    """Estimator (symmetric error against the other pass, warped) and truth (error against
    the signal of each pass in its own coordinates), per method and parameter."""
    rawsum = np.sum((aw - bw) ** 2)
    est, tru = {}, {}
    A, B = a[sl], b[sl]                                          # raw coordinates after bulk crop
    # truth uses the raw (unwarped) B and its own signal, cropped to the same samples
    SA, SB = sA[sl], sB[sl]
    for m, (fn, grid) in METHODS.items():
        e_est, e_tru = [], []
        for p in grid:
            fa, fb = fn(aw, p), fn(bw, p)
            e_est.append(0.5 * np.sum((fa - bw) ** 2 + (fb - aw) ** 2) / rawsum)
            ta = fn(A, p)[sl2][keep] - SA[sl2][keep]
            tb = fn(B, p)[sl2][keep] - SB[sl2][keep]
            e_tru.append(0.5 * (np.mean(ta ** 2) + np.mean(tb ** 2)))
        est[m] = np.array(e_est); tru[m] = np.array(e_tru)
    noise_pow = np.mean(nA[sl][sl2][keep] ** 2) + np.mean(nB[sl][sl2][keep] ** 2)
    raw_true = 0.5 * (np.mean((A[sl2][keep] - SA[sl2][keep]) ** 2) + np.mean((B[sl2][keep] - SB[sl2][keep]) ** 2))
    for m in tru: tru[m] = tru[m] / noise_pow                    # same normalization as the estimator
    return est, tru, raw_true / noise_pow


def summarize(runs):
    """runs: list of (est, tru). Parameters chosen by the estimator on the *other* half of the
    realizations (mimics leave-one-out); truth reported at those parameters and at the oracle."""
    R = len(runs); h = R // 2
    out = {}
    for m in METHODS:
        E = np.array([r[0][m] for r in runs]); T = np.array([r[1][m] for r in runs])
        pe = np.empty(R, int); pe[:h] = np.argmin(E[h:].mean(0)); pe[h:] = np.argmin(E[:h].mean(0))
        pt = int(np.argmin(T.mean(0)))
        out[m] = dict(est=E[np.arange(R), pe], tru_at_est=T[np.arange(R), pe], tru_oracle=T[:, pt],
                      p_est=[METHODS[m][1][pe[0]], METHODS[m][1][pe[-1]]], p_oracle=METHODS[m][1][pt])
    return out


def ci(v):
    v = np.asarray(v); rng = np.random.default_rng(0)
    bs = rng.choice(v, (2000, v.size)).mean(1)
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]



# ----------------------------------------------------------------------------- gradient stratification
def grad_proxy(a, b):
    return np.abs(np.gradient(gaussian_filter1d(0.5 * (a + b), 2.0), DZ))


def quintile_diff(eG, eS, raw, g, q=5, boot=None):
    edges = np.quantile(g, np.linspace(0, 1, q + 1)); out = []
    for k in range(q):
        m = (g >= edges[k]) & (g <= edges[k + 1])
        if boot is None:
            out.append(float(np.sum((eG - eS)[m]) / np.sum(raw[m])))
        else:
            out.append(boot((eG - eS)[m], raw[m]) + [float(edges[k]), float(edges[k + 1])])
    return out


def delta_from_spectra(f, S, N, kmin=0.2, kmax=1.0):
    """Residual misalignment (m) that would explain the measured noise spectrum entirely as
    coherence loss: N/S = 1 - exp(-(2 pi k sigma)^2/2), least squares over kmin..kmax cycles/m."""
    k = f / DZ; m = (k >= kmin) & (k <= kmax) & (S > 0)
    grid = np.linspace(0.0, 0.6, 601)
    err = [np.sum((np.log(np.maximum(N[m] / S[m], 1e-6)) - np.log(np.maximum(1 - np.exp(-0.5 * (2 * np.pi * k[m] * sg) ** 2), 1e-6))) ** 2) for sg in grid]
    return float(grid[int(np.argmin(err))])


def decile_profile(raw, g):
    b = np.quantile(g, np.linspace(0, 1, 11)); xs, ys = [], []
    for k in range(10):
        m = (g >= b[k]) & (g <= b[k + 1]); xs.append(float(np.mean(g[m] ** 2))); ys.append(float(np.mean(raw[m]) / 2))
    A = np.c_[np.ones(10), xs]; c = np.linalg.lstsq(A, np.array(ys), rcond=None)[0]
    return dict(var=ys, grad2=xs, noise_var=float(c[0]), sigma_delta_m=float(np.sqrt(max(2 * c[1], 0))))


if __name__ == "__main__":
    import r1_repeat as R1
    t0 = time.time()
    res = {"real": {}, "real_strata": {}, "twin": {}, "settings": dict(win_m=WIN_M, step_m=STEP_M, nperseg=NPER)}
    real = {}
    for lab, fa, fb, c, r in GR_PAIRS:
        d = P.load_pair(fa, fb, c, r)
        dw = P.load_pair_warped(fa, fb, c, r)
        lg = local_lags(dw["a"], dw["b"])
        f, S, N = spectra(dw["a"], dw["b"])
        u = P.dynamic_warp(d["a"], d["b"])
        real[lab] = dict(a=d["a"], b=d["b"], u=u, s0=d["shift_samples"], f=f, S=S, N=N, aw=dw["a"], bw=dw["b"])
        res["real"][lab] = dict(length_m=float(dw["a"].size * DZ), lag_robust_sd_m=robust_sd(lg) * DZ,
                                sigma_delta_if_all_noise_were_misalignment_m=delta_from_spectra(f, smooth_psd(f, S, 1e-3), smooth_psd(f, N, 1e-3)),
                                decile=decile_profile((dw["a"] - dw["b"]) ** 2, grad_proxy(dw["a"], dw["b"])))
        print(f"{lab:16s} L={dw['a'].size*DZ:6.1f} lag sd {res['real'][lab]['lag_robust_sd_m']*100:5.1f} cm  sigma_delta(all-misalign) {res['real'][lab]['sigma_delta_if_all_noise_were_misalignment_m']*100:5.1f} cm  decile-fit {res['real'][lab]['decile']['sigma_delta_m']*100:5.1f} cm")

    # real stratified analysis with the R1 protocol (leave-one-pair-out parameters)
    for g, labs in [("GR inter-run", [p[0] for p in P.INTER_RUN]), ("GR ML/RL", [p[0] for p in P.PAIRS if p[3] == "GR_EDTC"])]:
        U = [(real[l]["aw"], real[l]["bw"]) for l in labs]; nu = len(U); ps = {}
        for m in ["Gaussiano", "SG N=2", "SG N=4"]:
            fn, grid = R1.METHODS[m]
            cur = np.array([[np.sum(R1.sq_err(fn, p, a, b)) for p in grid] for a, b in U]); raws = np.array([np.sum((a - b) ** 2) for a, b in U])
            es = []
            for i in range(nu):
                tr = [j for j in range(nu) if j != i]; p = grid[int(np.argmin(cur[tr].sum(0) / raws[tr].sum()))]
                a, b = U[i]; es.append(R1.sq_err(fn, p, a, b))
            ps[m] = np.concatenate(es)
        raw = np.concatenate([(a - b) ** 2 for a, b in U]); gg = np.concatenate([grad_proxy(a, b) for a, b in U])
        res["real_strata"][g] = dict(
            dG_SG4=R1.block_boot_ratio(ps["Gaussiano"] - ps["SG N=4"], raw),
            dG_SG4_quintiles=quintile_diff(ps["Gaussiano"], ps["SG N=4"], raw, gg, boot=R1.block_boot_ratio),
            dSG2_SG4_quintiles=quintile_diff(ps["SG N=2"], ps["SG N=4"], raw, gg, boot=R1.block_boot_ratio),
            decile=decile_profile(raw, gg))
        print(g, "quintiles dG-SG4 (%):", [np.round(100 * np.array(x[:3]), 2).tolist() for x in res["real_strata"][g]["dG_SG4_quintiles"]])

    # ---------------- twins under two hypotheses (+ an intermediate one)
    NREP = 40; ELL = 1.0
    for lab in ["GR S2R1/S2R2", "GR S2R1/S2R3", "GR S2R2/S2R3", "GR S2R3 ML/RL", "GR S2R1 ML/RL"]:
        R_ = real[lab]; n = R_["a"].size; f = R_["f"]
        Sm = smooth_psd(f, R_["S"], 1e-3); Nm = smooth_psd(f, R_["N"], 1e-3)
        sd_all = delta_from_spectra(f, Sm, Nm)
        res["twin"][lab] = {}
        for hyp, sr in [("noise", 0.0), ("intermediate", 0.5 * sd_all), ("misalignment", sd_all)]:
            leak = Sm * (1 - np.exp(-0.5 * (2 * np.pi * f * sr / DZ) ** 2))
            floor = np.median(Nm[(f / DZ) > 2.0]) if np.any((f / DZ) > 2.0) else Nm.min()
            Nt = np.maximum(Nm - leak, np.minimum(Nm, floor))
            rng = np.random.default_rng(zlib.crc32(f"{lab}|{hyp}".encode()))
            E = {m: [] for m in METHODS}; T = {m: [] for m in METHODS}; Q = []; lagsd = []; Np = []; dec = []
            runs = []
            for k in range(NREP):
                a, b, sA, sB, nA, nB = make_twin(n, f, Sm, Nt, R_["u"], R_["s0"], sr, ELL, rng)
                sl, sl2, keep, aw, bw, s0, u = pipeline(a, b)
                est, tru, _ = evaluate(a, b, sA, sB, nA, nB, sl, sl2, keep, aw, bw)
                runs.append((est, tru, aw, bw))
                _, S2, N2 = spectra(aw, bw); Np.append(np.sum(N2[(f / DZ) < 1.5]) / np.sum(R_["N"][(f / DZ) < 1.5]))
                lagsd.append(robust_sd(local_lags(aw, bw)) * DZ)
                dec.append(decile_profile((aw - bw) ** 2, grad_proxy(aw, bw))["sigma_delta_m"])
            sm = summarize([(r[0], r[1]) for r in runs])
            # quintile profile of the estimator at the estimator-chosen parameters
            for i, (est, tru, aw, bw) in enumerate(runs):
                pG = METHODS["Gaussian"][1].index(sm["Gaussian"]["p_est"][0 if i < NREP // 2 else 1])
                pS = METHODS["SG N=4"][1].index(sm["SG N=4"]["p_est"][0 if i < NREP // 2 else 1])
                fG, fS = METHODS["Gaussian"][0], METHODS["SG N=4"][0]
                gp_ = METHODS["Gaussian"][1][pG]; sp_ = METHODS["SG N=4"][1][pS]
                eG = 0.5 * ((fG(aw, gp_) - bw) ** 2 + (fG(bw, gp_) - aw) ** 2)
                eS = 0.5 * ((fS(aw, sp_) - bw) ** 2 + (fS(bw, sp_) - aw) ** 2)
                Q.append(quintile_diff(eG, eS, (aw - bw) ** 2, grad_proxy(aw, bw)))
            d_est = sm["Gaussian"]["est"] - sm["SG N=4"]["est"]; d_tru = sm["Gaussian"]["tru_at_est"] - sm["SG N=4"]["tru_at_est"]
            d_or = sm["Gaussian"]["tru_oracle"] - sm["SG N=4"]["tru_oracle"]
            Q = np.array(Q)
            res["twin"][lab][hyp] = dict(sigma_r_m=sr, noise_power_ratio=ci(Np), lag_robust_sd_m=ci(lagsd), decile_sigma_delta_m=ci(dec),
                                         dG_SG4_est=ci(d_est), dG_SG4_true=ci(d_tru), dG_SG4_true_oracle=ci(d_or), bias=ci(d_est - d_tru),
                                         dG_SG4_est_quintiles=[ci(Q[:, j]) for j in range(5)],
                                         params={m: dict(est=sm[m]["p_est"], oracle=sm[m]["p_oracle"]) for m in METHODS})
            print(f"{lab:14s} {hyp:12s} sr={sr*100:4.1f}cm Npow {np.mean(Np):.2f} decileδ {np.mean(dec)*100:4.1f}cm | est {100*d_est.mean():+5.2f} true {100*d_tru.mean():+5.2f} oracle {100*d_or.mean():+5.2f} | q: " + " ".join(f"{100*Q[:,j].mean():+5.2f}" for j in range(5)), flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open("results/R7_misalign.json", "w"), indent=1)
    print("done", res["seconds"])
