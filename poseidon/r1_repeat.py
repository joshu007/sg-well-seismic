"""R1: atenuación de ruido en perfiles reales con pasadas repetidas (Poseidon-1).

Estimador sin verdad conocida: para pasadas A y B con ruido independiente,
  E||f(A) − B||² = E||f(A) − s||² + σ_B²  (+ desalineo residual, igual para todos).
Por tanto las diferencias entre filtros del error contra la pasada repetida son
estimadores insesgados de sus diferencias de error frente a la señal. Se usa la
forma simétrica (f(A) vs B y f(B) vs A).

Parámetros: validación cruzada de 2 bloques (mitad superior / inferior) — el
parámetro se elige en una mitad y se evalúa en la otra.
IC 95 %: bootstrap de bloques móviles (bloques de 5 m, 2000 réplicas) sobre la
diferencia por muestra entre cada filtro y SG N=4.
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from scipy.ndimage import uniform_filter1d, gaussian_filter1d, median_filter
from scipy.signal import csd, welch
import pdata as P
from sgfilter import sg_filter, select_window, sg_cutoff

odd = lambda a, b, s=2: list(range(a, b + 1, s))
METHODS = {
    "Media móvil": (lambda x, p: uniform_filter1d(x, p, mode="nearest"), odd(3, 41)),
    "Gaussiano": (lambda x, p: gaussian_filter1d(x, p, mode="nearest"), list(np.round(np.arange(0.5, 8.01, 0.25), 2))),
    "Mediana": (lambda x, p: median_filter(x, p, mode="nearest"), odd(3, 41)),
    "SG N=2": (lambda x, p: sg_filter(x, p, 2), odd(5, 61)),
    "SG N=4": (lambda x, p: sg_filter(x, p, 4), odd(7, 81)),
    "SG N=6": (lambda x, p: sg_filter(x, p, 6), odd(9, 101)),
    "SG ponderado N=4": (lambda x, p: sg_filter(x, p, 4, weighted=True), odd(9, 101)),
    "Mediana(5)+SG N=4": (lambda x, p: sg_filter(median_filter(x, 5, mode="nearest"), p, 4), odd(7, 81)),
}
GROUPS = {
    "GR": ["GR S2R1 ML/RL", "GR S2R2 ML/RL", "GR S2R3 ML/RL", "GR S1R1 ML/RL", "HSGR S2R2 ML/RL"],
    "RHOB": ["RHOB S2R1 ML/RL", "RHOB S1R1 ML/RL"],
    "DTCO": ["DTCO S2R3 ML/RL"],
    "DTSM": ["DTSM S2R3 ML/RL"],
    "GR entre corridas": ["GR S2R1/S2R2", "GR S2R1/S2R3", "GR S2R2/S2R3"],
    "GR mejor alineados (control)": ["GR S2R3 ML/RL", "GR S1R1 ML/RL"],
}
BLOCK = int(round(5.0 / P.DZ))


def sq_err(fn, p, a, b):
    """Error cuadrático por muestra, forma simétrica."""
    return 0.5 * ((fn(a, p) - b) ** 2 + (fn(b, p) - a) ** 2)


def block_boot(v, nrep=2000, block=BLOCK, seed=0):
    rng = np.random.default_rng(seed); n = v.size
    nb = int(np.ceil(n / block)); starts = rng.integers(0, n - block + 1, (nrep, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(nrep, -1)[:, :n]
    m = v[idx].mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def block_boot_ratio(num, den, nrep=2000, block=BLOCK, seed=0):
    """IC del cociente sum(num)/sum(den) con los mismos bloques para ambos."""
    rng = np.random.default_rng(seed); n = num.size
    nb = int(np.ceil(n / block)); starts = rng.integers(0, n - block + 1, (nrep, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(nrep, -1)[:, :n]
    r = num[idx].sum(1) / den[idx].sum(1)
    return [float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def edge_mask(a, b, frac=0.15):
    g = np.abs(np.gradient(gaussian_filter1d(0.5 * (a + b), 2.0)))
    return g >= np.quantile(g, 1 - frac)


def coherence_snr(a, b, nper=128):
    f, pab = csd(a - a.mean(), b - b.mean(), nperseg=nper)
    _, paa = welch(a - a.mean(), nperseg=nper); _, pbb = welch(b - b.mean(), nperseg=nper)
    S = np.maximum(np.real(pab), 1e-30)
    N = np.maximum(0.5 * (paa + pbb) - S, 1e-30)
    return f, S, N


def units_for(labs, pairs):
    """Unidades de validación: cada par; si el grupo tiene un solo par, sus dos mitades."""
    U = []
    for lab in labs:
        a, b = pairs[lab]["a"], pairs[lab]["b"]; em = edge_mask(a, b)
        if len(labs) == 1:
            h = a.size // 2
            U += [(a[:h], b[:h], em[:h]), (a[h:], b[h:], em[h:])]
        else:
            U.append((a, b, em))
    return U


def run():
    pairs = {lab: P.load_pair_warped(fa, fb, c, r) for lab, fa, fb, c, r in P.PAIRS + P.INTER_RUN}
    out = {"pairs": {}, "groups": {}, "spectra": {}}
    for lab, d in pairs.items():
        a, b = d["a"], d["b"]
        f, S, N = coherence_snr(a, b)
        k1 = f[np.argmax(S / N < 1)] if np.any(S / N < 1) else 0.5
        out["pairs"][lab] = dict(n=int(a.size), length_m=round(a.size * P.DZ, 1), z0=float(d["z"][0]), z1=float(d["z"][-1]),
                                 r_raw=float(np.corrcoef(a, b)[0, 1]),
                                 diff_sd=float(np.std(a - b) / np.sqrt(2)),
                                 noise_sd_spectral=float(np.sqrt(np.sum(N) * (f[1] - f[0]) * 2)),
                                 snr_unity_cyc_per_m=float(k1 / P.DZ),
                                 warp_lag_range_m=[float(d["lag"].min() * P.DZ), float(d["lag"].max() * P.DZ)])
        out["spectra"][lab] = dict(k_cyc_per_m=(f / P.DZ).tolist(), S=S.tolist(), N=N.tolist())
    for g, labs in GROUPS.items():
        U = units_for(labs, pairs); nu = len(U)
        # curvas de error relativo por unidad y método
        cur = {m: np.array([[np.sum(sq_err(fn, p, a, b)) for p in grid] for a, b, _ in U]) for m, (fn, grid) in METHODS.items()}
        rawsum = np.array([np.sum((a - b) ** 2) for a, b, _ in U])
        res = {}
        per_sample = {}
        for m, (fn, grid) in METHODS.items():
            chosen = []; es = []
            for i in range(nu):           # dejar una unidad fuera
                tr = [j for j in range(nu) if j != i]
                ratio = cur[m][tr].sum(0) / rawsum[tr].sum()
                p = grid[int(np.argmin(ratio))]; chosen.append(p)
                a, b, _ = U[i]; es.append(sq_err(fn, p, a, b))
            per_sample[m] = np.concatenate(es)
            res[m] = dict(param_chosen=[float(x) for x in chosen])
        es = []; ws = []
        for a, b, _ in U:
            w1, _ = select_window(a, 4, odd(7, 81, 2), "gcv"); w2, _ = select_window(b, 4, odd(7, 81, 2), "gcv"); ws += [w1, w2]
            es.append(0.5 * ((sg_filter(a, w1, 4) - b) ** 2 + (sg_filter(b, w2, 4) - a) ** 2))
        per_sample["SG N=4 (GCV)"] = np.concatenate(es); res["SG N=4 (GCV)"] = dict(param_chosen=[float(x) for x in ws])
        raw = np.concatenate([(a - b) ** 2 for a, b, _ in U]); edge = np.concatenate([e for _, _, e in U])
        for m, e in per_sample.items():
            rel = e / raw.mean()
            res[m].update(rel_error=block_boot_ratio(e, raw), rel_error_edges=block_boot_ratio(e[edge], raw[edge], seed=2),
                          rel_error_flat=block_boot_ratio(e[~edge], raw[~edge], seed=3),
                          diff_vs_SG4=block_boot_ratio(e - per_sample["SG N=4"], raw, seed=1),
                          diff_vs_Gauss=block_boot_ratio(e - per_sample["Gaussiano"], raw, seed=4))
        res["_n"] = int(raw.size); res["_units"] = nu
        res["_curves"] = {m: dict(grid=[float(x) for x in METHODS[m][1]], rel=(cur[m].sum(0) / rawsum.sum()).tolist()) for m in METHODS}
        out["groups"][g] = res
    return out, pairs


if __name__ == "__main__":
    out, pairs = run()
    json.dump(out, open("results/R1_repeat.json", "w"), indent=1, ensure_ascii=False)
    for lab, d in out["pairs"].items():
        print(f"{lab:18s} L={d['length_m']:6.1f} r={d['r_raw']:.3f} σdiff={d['diff_sd']:.3f} σspec={d['noise_sd_spectral']:.3f} SNR=1 at {d['snr_unity_cyc_per_m']:.2f} cyc/m warp {np.round(d['warp_lag_range_m'],2)}")
    for g, res in out["groups"].items():
        print(f"\n== {g}  n={res['_n']} unidades={res['_units']}")
        for m, r in res.items():
            if m.startswith("_"): continue
            print(f"{m:20s} p={r['param_chosen']} rel={np.round(r['rel_error'],3).tolist()} edge={np.round(r['rel_error_edges'],3).tolist()} flat={np.round(r['rel_error_flat'],3).tolist()} Δ={np.round(r['diff_vs_SG4'],4).tolist()}")
