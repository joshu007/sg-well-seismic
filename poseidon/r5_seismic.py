"""R5: SG sobre la sísmica real del Poseidon 3D (full stack AGC, 61×61 trazas por pozo).

(a) Temporal. Espectros de señal S(f) y ruido N(f) estimados con el espectro
    cruzado de trazas adyacentes (12.5 m en crossline, 18.8 m en inline):
    S = Re{Pxy}, N = (Pxx+Pyy)/2 − S. Para un filtro de fase cero H(f):
        MSE(H) = Σ |1−H|² S + |H|² N ,  ganancia = 10 log10(ΣN / MSE).
    Cada filtro se optimiza en su parámetro; el Wiener S/(S+N) es la cota.
(b) Lateral. Predicción dejando la traza fuera: la traza i se predice con un
    ajuste SG sobre las trazas i±1..±M (sin la i) a lo largo del crossline,
    (i) a tiempo constante y (ii) siguiendo el buzamiento local estimado.
    E||x̂_{−i} − x_i||² = E||x̂_{−i} − s_i||² + σ²: el error de predicción ordena
    los métodos sin conocer la señal.
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from scipy.signal import csd, welch, butter, sosfreqz
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, map_coordinates
import pdata as P
from sgfilter import sg_coeffs, sg_freq_response

WELLS = ["Poseidon-1", "Poseidon-2", "Kronos-1", "Boreas-1"]
T0, T1 = 2.0, 3.4
DT = 0.004; NPER = 64


def spectra(cube, a, b):
    X = cube[:, :, a:b]; X = X - X.mean(-1, keepdims=True)
    pairs = [(X[:, :-1].reshape(-1, b - a), X[:, 1:].reshape(-1, b - a)),     # crossline
             (X[:-1].reshape(-1, b - a), X[1:].reshape(-1, b - a))]          # inline
    out = []
    for A, B in pairs:
        f, pab = csd(A, B, fs=1 / DT, nperseg=NPER, axis=-1)
        _, paa = welch(A, fs=1 / DT, nperseg=NPER, axis=-1); _, pbb = welch(B, fs=1 / DT, nperseg=NPER, axis=-1)
        S = np.maximum(np.real(pab).mean(0), 0); N = np.maximum(0.5 * (paa + pbb).mean(0) - S, 1e-30)
        out.append((S, N))
    return f, out


def H_of(kind, p, f):
    fn = f * DT                                      # ciclos/muestra
    if kind == "Butterworth fase cero":
        sos = butter(4, p, fs=1 / DT, output="sos"); _, h = sosfreqz(sos, worN=f, fs=1 / DT); return np.abs(h) ** 2
    if kind == "Gaussiano":
        return np.exp(-2 * np.pi ** 2 * p ** 2 * fn ** 2)
    if kind == "Media móvil":
        with np.errstate(invalid="ignore", divide="ignore"):
            h = np.where(fn == 0, 1.0, np.sin(np.pi * fn * p) / (p * np.sin(np.pi * fn)))
        return h
    N = {"SG N=2": 2, "SG N=4": 4, "SG N=6": 6}[kind]
    h = sg_coeffs(p, N); M = p // 2; n = np.arange(-M, M + 1)
    return np.real(np.exp(2j * np.pi * np.outer(fn, n)) @ h)


GRIDS = {"Media móvil": list(range(3, 16, 2)), "Gaussiano": list(np.arange(0.4, 4.01, 0.05)),
         "Butterworth fase cero": list(np.arange(15, 120.1, 2.5)), "SG N=2": list(range(5, 42, 2)),
         "SG N=4": list(range(7, 62, 2)), "SG N=6": list(range(9, 82, 2))}


def temporal():
    res = {}
    for w in WELLS:
        cube, t = P.seismic(w); a, b = np.searchsorted(t, [T0, T1])
        f, sp = spectra(cube, a, b)
        res[w] = {}
        for dname, (S, N) in zip(["crossline (12.5 m)", "inline (18.8 m)"], sp):
            r = {"snr_in_db": float(10 * np.log10(S.sum() / N.sum()))}
            r["Wiener (cota)"] = dict(gain_db=float(10 * np.log10(N.sum() / np.sum(S * N / (S + N)))))
            for k, grid in GRIDS.items():
                g = []
                for p in grid:
                    H = H_of(k, p, f); g.append(10 * np.log10(N.sum() / np.sum((1 - H) ** 2 * S + H ** 2 * N)))
                j = int(np.argmax(g)); r[k] = dict(gain_db=float(g[j]), param=float(grid[j]))
            if dname.startswith("crossline"):
                r["_S"] = S.tolist(); r["_N"] = N.tolist(); r["_f"] = f.tolist()
            res[w][dname] = r
    return res


def local_dip(X, win=25, maxlag=4, up=4, sx=6, st=10):
    """Buzamiento local (muestras/traza) entre trazas adyacentes: máximo de la
    correlación NORMALIZADA en ventanas de `win` muestras sobre desplazamientos
    con paso 1/up de muestra (interpolación cúbica), suavizado (σ = sx trazas, st muestras)."""
    nx, nt = X.shape; tt = np.arange(nt)
    lags = np.arange(-maxlag * up, maxlag * up + 1) / up
    out = np.zeros((nx - 1, nt))
    for i in range(nx - 1):
        A = X[i]; Bs = [map_coordinates(X[i + 1], [tt + l], order=3, mode="nearest") for l in lags]
        num = np.stack([uniform_filter1d(A * B, win) for B in Bs])
        den = np.sqrt(uniform_filter1d(A * A, win)[None] * np.stack([uniform_filter1d(B * B, win) for B in Bs])) + 1e-12
        out[i] = lags[np.argmax(num / den, 0)]
    out = np.vstack([out, out[-1:]])
    return gaussian_filter1d(gaussian_filter1d(out, sx, axis=0), st, axis=1)


def loo_weights(M, N):
    """Coeficientes SG que predicen la muestra central a partir de las 2M vecinas (sin ella)."""
    n = np.r_[np.arange(-M, 0), np.arange(1, M + 1)].astype(float)
    A = np.vander(n, N + 1, increasing=True)
    return n, np.linalg.pinv(A)[0]


def lateral():
    res = {}
    for w in WELLS:
        cube, t = P.seismic(w); a, b = np.searchsorted(t, [T0, T1])
        out = {}
        errs = {}
        for il in range(5, 56, 10):                                  # 6 líneas por subvolumen
            X = cube[il, :, a - 20:b + 20]
            dip = local_dip(X)
            nx, nt = X.shape; tt = np.arange(nt)
            res.setdefault("_dip_pct", {})[w] = np.percentile(np.abs(dip), [50, 90, 99]).tolist()
            for M in (2, 4, 6):
                for Nn in (0, 2):
                    if Nn >= 2 * M: continue
                    n, h = loo_weights(M, Nn)
                    for mode in ("tiempo constante", "orientado a la estructura"):
                        key = f"{mode}, M={M}, N={Nn}"
                        e = []
                        for i in range(M, nx - M):
                            pred = np.zeros(nt)
                            for nk, hk in zip(n.astype(int), h):
                                if mode == "tiempo constante":
                                    pred += hk * X[i + nk]
                                else:
                                    # desplazamiento acumulado siguiendo el buzamiento local
                                    if nk > 0: sh = dip[i:i + nk].sum(0)
                                    else: sh = -dip[i + nk:i].sum(0)
                                    pred += hk * map_coordinates(X[i + nk], [tt + sh], order=3, mode="nearest")
                            e.append(np.sum((pred[20:-20] - X[i, 20:-20]) ** 2) / np.sum(X[i, 20:-20] ** 2))
                        errs.setdefault(key, []).extend(e)
        for k, v in errs.items():
            v = np.array(v); out[k] = dict(nmse=float(v.mean()), pred_snr_db=float(-10 * np.log10(v.mean())))
        res[w] = out
    return res


if __name__ == "__main__":
    tem = temporal()
    for w, d in tem.items():
        for dn, r in d.items():
            print(w, dn, f"SNRin={r['snr_in_db']:.1f} dB", {k: (round(v['gain_db'], 2), v.get('param')) for k, v in r.items() if not k.startswith(('_', 'snr'))})
    lat = lateral()
    for w, d in lat.items():
        if w.startswith("_"):
            print("dip |muestras/traza| p50/p90/p99:", d); continue
        print("\n", w)
        for k, v in sorted(d.items()): print(f"   {k:40s} NMSE={v['nmse']:.3f}  SNRpred={v['pred_snr_db']:.2f} dB")
    json.dump(dict(temporal=tem, lateral=lat, window_s=[T0, T1]), open("results/R5_seismic.json", "w"), indent=1, ensure_ascii=False)
