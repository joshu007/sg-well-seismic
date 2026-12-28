"""R4: detección de límites con derivadas — reproducibilidad entre pasadas independientes.

Sin topes a resolución de perfil, se usa la reproducibilidad: un límite real
aparece en ambas pasadas; un pico inducido por ruido no. En cada pasada se toman
los K máximos de |d/dz| (separación ≥ 3 muestras) con K fijado por una densidad de
picks común a todos los métodos (2, 4 y 6 por 10 m). Un pico es reproducido si la
otra pasada tiene uno a ≤ 0.45 m. Ancho de cada derivada elegido dejando un par
fuera. IC 95 %: bootstrap de pares × bloques.
"""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks
import pdata as P
from sgfilter import sg_filter

DZ = P.DZ; TOL = 0.45
DER = {
    "Diferencia finita": (lambda x, p: np.gradient(x, DZ), [0]),
    "Media móvil + DF": (lambda x, p: np.gradient(uniform_filter1d(x, p, mode="nearest"), DZ), list(range(3, 32, 2))),
    "Derivada de gaussiana": (lambda x, p: gaussian_filter1d(x, p, order=1, mode="nearest") / DZ, list(np.arange(0.5, 6.01, 0.25))),
    "SG d/dz N=2": (lambda x, p: sg_filter(x, p, 2, deriv=1, delta=DZ, mode="nearest"), list(range(5, 42, 2))),
    "SG d/dz N=4": (lambda x, p: sg_filter(x, p, 4, deriv=1, delta=DZ, mode="nearest"), list(range(7, 62, 2))),
}
DENS = [2, 4, 6]
SETS = {"GR (5 pares ML/RL + 3 entre corridas)": ["GR S2R1 ML/RL", "GR S2R2 ML/RL", "GR S2R3 ML/RL", "GR S1R1 ML/RL", "HSGR S2R2 ML/RL",
                                                   "GR S2R1/S2R2", "GR S2R1/S2R3", "GR S2R2/S2R3"],
        "DTCO y DTSM (ML/RL)": ["DTCO S2R3 ML/RL", "DTSM S2R3 ML/RL"],
        "RHOB (ML/RL)": ["RHOB S2R1 ML/RL", "RHOB S1R1 ML/RL"]}


def picks(d, K):
    pk, pr = find_peaks(np.abs(d), distance=3)
    if pk.size == 0: return pk
    return np.sort(pk[np.argsort(np.abs(d)[pk])[::-1][:K]])


def repro(pa, pb):
    """Fracción de picks de A con pareja en B (y viceversa), promedio simétrico."""
    if pa.size == 0 or pb.size == 0: return 0.0, 0, 0
    da = np.min(np.abs(pa[:, None] - pb[None, :]), 1) * DZ <= TOL
    db = np.min(np.abs(pb[:, None] - pa[None, :]), 1) * DZ <= TOL
    return 0.5 * (da.mean() + db.mean()), int(da.sum() + db.sum()), int(pa.size + pb.size)


pairs = {lab: P.load_pair_warped(fa, fb, c, r) for lab, fa, fb, c, r in P.PAIRS + P.INTER_RUN}
out = {}
for sname, labs in SETS.items():
    out[sname] = {}
    for D in DENS:
        res = {}
        for m, (fn, grid) in DER.items():
            # matriz unidad × parámetro
            M = np.zeros((len(labs), len(grid))); H = np.zeros_like(M); Nn = np.zeros_like(M)
            for i, lab in enumerate(labs):
                a, b = pairs[lab]["a"], pairs[lab]["b"]; K = max(1, int(round(D * a.size * DZ / 10)))
                for j, p in enumerate(grid):
                    r, h, n = repro(picks(fn(a, p), K), picks(fn(b, p), K)); M[i, j] = r; H[i, j] = h; Nn[i, j] = n
            hits = []; tot = []; chosen = []
            for i in range(len(labs)):
                tr = [k for k in range(len(labs)) if k != i]
                j = int(np.argmax(H[tr].sum(0) / Nn[tr].sum(0))); chosen.append(grid[j])
                hits.append(H[i, j]); tot.append(Nn[i, j])
            hits, tot = np.array(hits), np.array(tot)
            rng = np.random.default_rng(0)
            bs = [hits[s].sum() / tot[s].sum() for s in rng.integers(0, len(labs), (2000, len(labs)))]
            res[m] = dict(repro=float(hits.sum() / tot.sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          params=[float(c) for c in chosen], per_pair=(H / np.maximum(Nn, 1)).max(1).tolist())
        out[sname][f"{D} por 10 m"] = res
        print(f"\n== {sname}, {D} picks/10 m")
        for m, r in res.items():
            print(f"   {m:24s} reproducibilidad={r['repro']:.3f} IC[{r['ci'][0]:.3f},{r['ci'][1]:.3f}] ancho={r['params']}")
json.dump(out, open("results/R4_boundaries.json", "w"), indent=1, ensure_ascii=False)
