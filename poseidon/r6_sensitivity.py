"""R6: sensibilidad de la regla de ventana máxima (Ec. 6) a sus dos umbrales.

Factores: tolerancia de ganancia en la banda (0.5, 1, 3 %), umbral espectral que
define f_max (−15, −20, −30 dB respecto del pico), grado N (2, 4). Se mantiene
V_min = velocidad del percentil 99 del DT en la ventana objetivo; como control se
repite con el percentil 95 y el máximo de DT. Para cada ventana resultante se
mide el cambio del r ciego (despike + SG frente a solo despike), con el mismo
protocolo de R2.
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
import pdata as P
from sgfilter import sg_filter, max_window_for_band
from r2_tie import despike, segments_apply, rc_time, to4ms, wavelet, best_corr

WELLS = ["Poseidon-2", "Kronos-1"]
TOLS = [0.005, 0.01, 0.03]; DBS = [-15, -20, -30]; NS = [2, 4]; VPCT = [95, 99, 100]

logs = {w: P.calibrated_logs(w) for w in WELLS}
seis = {}
for w in WELLS:
    c, t4 = P.seismic(w); seis[w] = (c[29:32, 29:32].mean((0, 1)), c, t4)
t4 = seis[WELLS[0]][2]; t1 = np.arange(t4[0], t4[-1] + 1e-9, 0.001)
spec = {}
for w in WELLS:
    tr, c, _ = seis[w]; a, b = np.searchsorted(t4, [2.95, 3.40])
    seg = c[25:36, 25:36, a:b].reshape(-1, b - a) * np.hanning(b - a)
    F = np.abs(np.fft.rfft(seg, 512, axis=1)).mean(0); f = np.fft.rfftfreq(512, 0.004)
    Fd = 20 * np.log10(F / F.max()); fpk = f[np.argmax(F)]
    L = logs[w]; sel = (L["twt"] >= 2.95) & (L["twt"] <= 3.40)
    spec[w] = dict(fmax={db: float(f[np.flatnonzero((Fd > db) & (f > fpk))[-1]]) for db in DBS},
                   vmin={p: float(P.FT * 1e6 / np.nanpercentile(L["dt"][sel], p)) for p in VPCT})

# ventanas de la regla
rows = []
for w in WELLS:
    for N in NS:
        for db in DBS:
            for tol in TOLS:
                for p in VPCT:
                    if p != 99 and not (db == -20 and tol == 0.01):
                        continue
                    fn = 2 * spec[w]["fmax"][db] / spec[w]["vmin"][p] * P.DZ
                    win = int(max_window_for_band(fn, N, tol=tol))
                    rows.append(dict(well=w, N=N, db=db, tol=tol, vpct=p, fmax=spec[w]["fmax"][db], vmin=spec[w]["vmin"][p],
                                     window=win, window_m=win * P.DZ))

# amarre ciego para cada ventana distinta (N=4 y N=2)
cache = {}
def rc_for(w, N, win):
    key = (w, N, win)
    if key not in cache:
        L = logs[w]
        fn = (lambda x: despike(x)) if win == 0 else (lambda x: segments_apply(despike(x), lambda s: sg_filter(s, min(win, s.size - 1 - (s.size % 2 == 0)), N, mode="nearest")))
        r1, ins = rc_time(L["twt"], segments_apply(L["dt"], fn), segments_apply(L["rho"], fn), t1)
        cache[key] = (to4ms(r1, t1, t4), np.interp(t4, t1, ins.astype(float)) > 0.99)
    return cache[key]

R2 = json.load(open("results/R2_tie.json"))["tie"]["objetivo 2.95–3.40 s"]["Despike (mediana 15, 3.5 MAD)"]
def blind_r(w, N, win):
    other = WELLS[1 - WELLS.index(w)]
    a_w, b_w = np.searchsorted(t4, R2[w]["window_s"]); a_o, b_o = np.searchsorted(t4, R2[other]["window_s"])
    # ventana SG fija en ambos pozos para la estimación de la ondícula (la del pozo evaluado)
    rco, _ = rc_for(other, N, win); rcw, _ = rc_for(w, N, win)
    wl = wavelet(rco, seis[other][0], a_o, b_o)
    return best_corr(rcw, wl, seis[w][0], a_w, b_w)[0]

base = {w: blind_r(w, 4, 0) for w in WELLS}
for r in rows:
    r["delta_r"] = float(blind_r(r["well"], r["N"], r["window"]) - base[r["well"]])
out = dict(spectrum=spec, base_r=base, rows=rows)
json.dump(out, open("results/R6_sensitivity.json", "w"), indent=1)
for r in rows:
    print(f"{r['well']:10s} N={r['N']} {r['db']:+d} dB tol={100*r['tol']:.1f}% Vp{r['vpct']:3d} fmax={r['fmax']:.1f} Vmin={r['vmin']:.0f}  ventana={r['window']:4d} ({r['window_m']:5.1f} m)  Δr={r['delta_r']:+.4f}")
