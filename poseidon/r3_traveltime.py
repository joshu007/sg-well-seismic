"""R3: ¿suavizar Vp o la lentitud? Sesgo de tiempo de tránsito con perfiles reales.

Referencia exacta: tiempo doble integrando el DT editado (despike) muestra a muestra.
Se compara con: SG sobre Vp, SG sobre DT, media móvil sobre Vp y promedio de
Backus (Vp efectiva con RHOB), para longitudes de 1 a 40 m, en el tramo continuo
más largo de DT y RHOB de cada pozo. La escala de comparación es la corrección
de deriva que la calibración con VSP aplicó al sónico (ADJS − ∫DT de entrada).
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from scipy.ndimage import uniform_filter1d
import pdata as P
from sgfilter import sg_filter
from synth import backus_vp
from r2_tie import despike

LS = [1, 2, 5, 10, 20, 40]


def longest(mask):
    idx = np.flatnonzero(mask); segs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    s = max(segs, key=len); return slice(s[0], s[-1] + 1)


def twt_int(dt_us, dz):
    slow = dt_us * 1e-6 / P.FT
    return 2 * np.sum(0.5 * (slow[1:] + slow[:-1]) * dz)


out = {}
for w in ["Poseidon-2", "Kronos-1"]:
    L = P.calibrated_logs(w)
    sl = longest(np.isfinite(L["dt"]) & np.isfinite(L["rho"]) & np.isfinite(L["twt"]))
    z = L["z"][sl]; dz = float(np.median(np.diff(z)))
    dt = despike(L["dt"][sl]); rho = despike(L["rho"][sl]); vp = P.FT * 1e6 / dt
    T = twt_int(dt, dz)
    drift = 1000 * ((L["twt"][sl][-1] - L["twt"][sl][0]) - T)
    rec = dict(z0=float(z[0]), z1=float(z[-1]), length_m=float(z[-1] - z[0]), twt_ms=1000 * T, vsp_drift_ms=float(drift),
               cv_vp=float(np.std(vp) / np.mean(vp)), err_ms={})
    for name in ["SG N=2 sobre Vp", "SG N=2 sobre DT", "Media móvil sobre Vp", "Backus (Vp efectiva)"]:
        e = []
        for Lm in LS:
            n = int(round(Lm / dz)) | 1; n = max(n, 3)
            if name == "SG N=2 sobre Vp": d2 = P.FT * 1e6 / sg_filter(vp, max(n, 5), 2, mode="nearest")
            elif name == "SG N=2 sobre DT": d2 = sg_filter(dt, max(n, 5), 2, mode="nearest")
            elif name == "Media móvil sobre Vp": d2 = P.FT * 1e6 / uniform_filter1d(vp, n, mode="nearest")
            else: d2 = P.FT * 1e6 / backus_vp(vp, rho, Lm, dz)
            e.append(1000 * (twt_int(d2, dz) - T))
        rec["err_ms"][name] = e
    out[w] = rec
    print(w, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k != "err_ms"})
    for k, v in rec["err_ms"].items(): print("   ", f"{k:24s}", np.round(v, 2))
out["L_m"] = LS
json.dump(out, open("results/R3_traveltime.json", "w"), indent=1, ensure_ascii=False)
