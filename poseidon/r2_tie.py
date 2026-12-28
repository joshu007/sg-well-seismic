"""R2: efecto del procesamiento de perfiles en el amarre con la sísmica real.

Pozos Poseidon-2 y Kronos-1 (perfiles calibrados con VSP; TWT = 2·ADJS).
Sintético a 1 ms (impedancia promediada en celdas de 1 ms; ver nota sobre 4 ms),
reflectividad de incidencia normal, convolución con ondícula LS de 31 coeficientes
a 4 ms estimada en el OTRO pozo con el mismo procesamiento (validación ciega),
desplazamiento libre ±12 ms. Traza = promedio 3×3 del full stack AGC en el pozo.
Control nulo: la misma ondícula contra 8 trazas a 560–800 m.
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from scipy.linalg import solve
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.signal import resample_poly
import pdata as P
from sgfilter import sg_filter, sg_cutoff, max_window_for_band

WELLS = ["Poseidon-2", "Kronos-1"]
WINS = {"objetivo 2.95–3.40 s": (2.95, 3.40), "2.55–2.95 s": (2.55, 2.95), "2.15–2.55 s": (2.15, 2.55)}
NW = 31; HW = NW // 2


def despike(x, w=15, k=3.5):
    y = x.copy(); ok = np.isfinite(x)
    m = median_filter(np.where(ok, x, np.nanmedian(x)), w); r = x - m
    s = 1.4826 * np.nanmedian(np.abs(r[ok])); bad = ok & (np.abs(r) > k * s); y[bad] = m[bad]
    return y


def fill(x):
    ok = np.isfinite(x); n = np.arange(x.size)
    return np.interp(n, n[ok], x[ok]) if ok.any() else x


def segments_apply(x, fn):
    """Aplica fn a cada tramo continuo (sin NaN) de x."""
    y = np.full_like(x, np.nan); ok = np.isfinite(x)
    idx = np.flatnonzero(ok)
    if idx.size == 0: return y
    for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if seg.size >= 9:
            y[seg] = fn(x[seg])
        else:
            y[seg] = x[seg]
    return y


def rc_time(twt, dt_us, rho, t1ms):
    """Reflectividad a 1 ms: impedancia media (ponderada por tiempo) en cada celda."""
    ok = np.isfinite(twt) & np.isfinite(dt_us) & np.isfinite(rho)
    tw, ai = twt[ok], (P.FT * 1e6 / dt_us[ok]) * rho[ok] / 1000.0
    o = np.argsort(tw); tw, ai = tw[o], ai[o]
    cum = np.concatenate([[0], np.cumsum(0.5 * (ai[1:] + ai[:-1]) * np.diff(tw))])
    e = np.concatenate([t1ms - 0.0005, [t1ms[-1] + 0.0005]])
    inside = (e[:-1] >= tw[0]) & (e[1:] <= tw[-1])
    ce = np.interp(np.clip(e, tw[0], tw[-1]), tw, cum)
    a = np.where(inside, np.diff(ce) / 0.001, np.nan)
    r = np.zeros(a.size); r[1:] = (a[1:] - a[:-1]) / (a[1:] + a[:-1])
    valid = np.isfinite(r); r[~valid] = 0.0
    return r, inside


def to4ms(r1, t1, t4):
    """Reflectividad a 4 ms con antialias (FIR polifásico) — preserva la banda < 125 Hz."""
    r4 = resample_poly(r1, 1, 4)
    return np.interp(t4, t1[::4][: r4.size], r4)


def design(rcs, a, b):
    return np.stack([rcs[a - (j - HW): b - (j - HW)] for j in range(NW)], 1)


def wavelet(rc, tr, a, b, eps=0.1):
    M = design(rc, a, b); y = tr[a:b] / np.std(tr[a:b])
    A = M.T @ M; lam = eps * np.trace(A) / NW; tap = np.hanning(NW + 2)[1:-1]
    return solve(A + lam * np.diag(1 / tap ** 2), M.T @ y)


def best_corr(rc, w, tr, a, b, maxk=3):
    syn = np.convolve(rc, w, "same"); best = (-2, 0, 0)
    for k in range(-maxk, maxk + 1):
        s = np.roll(syn, k)[a:b]; x = tr[a:b]
        c = np.corrcoef(s, x)[0, 1]
        if c > best[0]:
            g = np.dot(s, x) / np.dot(s, s)
            nr = 200 * np.sqrt(np.mean((g * s - x) ** 2)) / (np.sqrt(np.mean((g * s) ** 2)) + np.sqrt(np.mean(x ** 2)))
            best = (c, k * 4, nr)
    return best


def variants():
    V = {"Sin edición": lambda x: x, "Despike (mediana 15, 3.5 MAD)": despike}
    for w in [15, 31, 61, 101, 151, 201, 301, 401, 601]:
        V[f"Despike + SG N=4, {w}"] = (lambda w: lambda x: segments_apply(despike(x), lambda s: sg_filter(s, min(w, s.size - (1 - s.size % 2)), 4, mode="nearest")))(w)
    for w in [31, 101, 201, 401]:
        sig = np.sqrt(np.log(10 ** (3 / 20)) / (2 * np.pi ** 2)) / sg_cutoff(w, 4)     # gaussiano de igual corte −3 dB
        V[f"Despike + gaussiano ≡ SG {w}"] = (lambda s_: lambda x: segments_apply(despike(x), lambda s: gaussian_filter1d(s, s_, mode="nearest")))(sig)
    V["SG N=4, 101 sin despike"] = lambda x: segments_apply(x, lambda s: sg_filter(s, 101, 4, mode="nearest"))
    V["Mediana 9"] = lambda x: segments_apply(x, lambda s: median_filter(s, 9, mode="nearest"))
    return V


def main():
    logs = {w: P.calibrated_logs(w) for w in WELLS}
    seis = {}
    for w in WELLS:
        c, t4 = P.seismic(w); seis[w] = (c[29:32, 29:32].mean((0, 1)), c, t4)
    t4 = seis[WELLS[0]][2]; t1 = np.arange(t4[0], t4[-1] + 1e-9, 0.001)
    # --- espectro sísmico en la ventana objetivo y regla de ventana máxima
    spec = {}
    for w in WELLS:
        tr, c, _ = seis[w]; a, b = np.searchsorted(t4, [2.95, 3.40])
        seg = c[25:36, 25:36, a:b].reshape(-1, b - a); seg = seg * np.hanning(b - a)
        F = np.abs(np.fft.rfft(seg, 512, axis=1)).mean(0); f = np.fft.rfftfreq(512, 0.004)
        Fd = 20 * np.log10(F / F.max()); fpk = f[np.argmax(F)]
        f20 = f[np.flatnonzero((Fd > -20) & (f > fpk))[-1]]
        L = logs[w]; sel = (L["twt"] >= 2.95) & (L["twt"] <= 3.40)
        vmin = P.FT * 1e6 / np.nanpercentile(L["dt"][sel], 99)
        spec[w] = dict(f_peak=float(fpk), f_max_20dB=float(f20), v_min=float(vmin),
                       window_rule_N4=int(max_window_for_band(2 * f20 / vmin * P.DZ, 4)),
                       window_rule_N2=int(max_window_for_band(2 * f20 / vmin * P.DZ, 2)),
                       f=f.tolist(), amp_db=Fd.tolist())
        spec[w]["window_rule_N4_m"] = spec[w]["window_rule_N4"] * P.DZ
    print({w: {k: v for k, v in d.items() if k not in ("f", "amp_db")} for w, d in spec.items()})
    # --- variantes
    res = {}
    V = variants()
    rcs = {}
    for name, fn in V.items():
        rcs[name] = {}
        for w in WELLS:
            L = logs[w]
            dt = segments_apply(L["dt"], fn) if name != "Sin edición" else L["dt"]
            rho = segments_apply(L["rho"], fn) if name != "Sin edición" else L["rho"]
            r1, inside = rc_time(L["twt"], dt, rho, t1)
            rcs[name][w] = (to4ms(r1, t1, t4), np.interp(t4, t1, inside.astype(float)) > 0.99)
    for wname, (T0, T1) in WINS.items():
        res[wname] = {}
        for name in V:
            out = {}
            for i, w in enumerate(WELLS):
                other = WELLS[1 - i]
                rc_o, val_o = rcs[name][other]; rc_w, val_w = rcs[name][w]
                a0, b0 = np.searchsorted(t4, [T0, T1])
                def clip(val):
                    idx = np.flatnonzero(val[a0:b0]) + a0
                    return (idx[0] + 3, idx[-1] - 3) if idx.size > 40 else (None, None)
                a_o, b_o = clip(val_o); a_w, b_w = clip(val_w)
                if a_o is None or a_w is None:
                    continue
                wl = wavelet(rc_o, seis[other][0], a_o, b_o)
                c, k, nr = best_corr(rc_w, wl, seis[w][0], a_w, b_w)
                cube = seis[w][1]
                nul = [best_corr(rc_w, wl, cube[i_, j_], a_w, b_w)[0] for i_, j_ in [(0, 0), (0, 60), (60, 0), (60, 60), (0, 30), (60, 30), (30, 0), (30, 60)]]
                out[w] = dict(window_s=[float(t4[a_w]), float(t4[b_w])], r=float(c), shift_ms=int(k), nrms=float(nr), null_mean=float(np.mean(nul)), null_p90=float(np.percentile(nul, 90)))
            res[wname][name] = out
    json.dump(dict(spectrum=spec, tie=res), open("results/R2_tie.json", "w"), indent=1, ensure_ascii=False)
    for wname, d in res.items():
        print(f"\n== {wname}")
        for name, o in d.items():
            print(f"{name:34s}", "  ".join(f"{w}: r={v['r']:.3f} nrms={v['nrms']:.0f}% sh={v['shift_ms']:+d} nulo={v['null_mean']:.2f}/{v['null_p90']:.2f}" for w, v in o.items()))


if __name__ == "__main__":
    main()
