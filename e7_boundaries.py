"""E7: Detección de límites de capa con derivadas SG (perfil GR).

Límite verdadero = límite del modelo de tierra con salto |ΔGR| >= 20 API entre
las capas adyacentes (ambas >= 0.5 m).  Detector: máximos locales de |dGR/dz|
por encima de k·σ_robusta(d), separación mínima 0.45 m.  Acierto si el
máximo cae a <= 0.45 m (~3 muestras) del límite.  Parámetros (ancho y k)
ajustados por F1 en pozos 0-19; evaluación en pozos 20-59.
"""
import json, numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks
import synth as S
from sgfilter import sg_filter
from style import plt, C, INK2, panel

DZ = S.DZ; TOL = 0.45; MINSEP = 3
R_TRAIN, R_TEST = range(0, 20), range(20, 60)
KS = np.arange(1.0, 12.01, 0.5)
DER = {
    "Diferencia finita (sin filtrar)": (lambda x, p: np.gradient(x, DZ), [0]),
    "Media móvil + dif. finita": (lambda x, p: np.gradient(uniform_filter1d(x, p, mode="nearest"), DZ), list(range(3, 42, 2))),
    "Derivada de gaussiana": (lambda x, p: gaussian_filter1d(x, p, order=1, mode="nearest") / DZ, list(np.arange(0.5, 8.01, 0.25))),
    "SG d/dz N=2": (lambda x, p: sg_filter(x, p, 2, deriv=1, delta=DZ), list(range(5, 62, 2))),
    "SG d/dz N=4": (lambda x, p: sg_filter(x, p, 4, deriv=1, delta=DZ), list(range(7, 82, 2))),
    "SG d/dz N=6": (lambda x, p: sg_filter(x, p, 6, deriv=1, delta=DZ), list(range(9, 102, 2))),
}


def true_bounds(em):
    tops = em["tops"]; z = em["z"]
    thk = np.diff(np.append(tops, z[-1]))
    grb = np.array([em["gr"][np.searchsorted(z, t + th / 2)] if np.searchsorted(z, t + th / 2) < z.size else np.nan
                    for t, th in zip(tops, thk)])
    out = []
    for k in range(1, len(tops)):
        if thk[k - 1] >= 0.5 and thk[k] >= 0.5 and abs(grb[k] - grb[k - 1]) >= 20:
            out.append(tops[k])
    return np.array(out)


def detect(d, k):
    sig = 1.4826 * np.median(np.abs(d - np.median(d)))
    pk, _ = find_peaks(np.abs(d), height=k * sig, distance=MINSEP)
    return pk


def score(z, pk, tb):
    zp = z[pk]; used = np.zeros(zp.size, bool); tp = 0; errs = []
    for b in tb:
        if zp.size == 0:
            break
        j = np.argmin(np.abs(zp - b) + used * 1e9)
        if not used[j] and abs(zp[j] - b) <= TOL:
            used[j] = True; tp += 1; errs.append(abs(zp[j] - b))
    # solo cuentan como falsos positivos los picos lejos de cualquier límite del modelo
    fp = zp.size - tp
    prec = tp / max(1, tp + fp); rec = tp / max(1, len(tb))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return prec, rec, f1, errs


def boot_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(v, float)
    m = rng.choice(v, (n, v.size)).mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


data = {}
for r in list(R_TRAIN) + list(R_TEST):
    em = S.earth_model(r); t, o, _ = S.logs(em, r)
    # límites "visibles": todos los límites del modelo cuentan para no penalizar picos en capas delgadas
    data[r] = (em, o["gr"], true_bounds(em), em["bounds"])

res = {}
best = {}
for name, (fn, grid) in DER.items():
    bestf = -1
    for p in grid:
        ds = {r: fn(data[r][1], p) for r in R_TRAIN}
        for k in KS:
            f1 = np.mean([score(data[r][0]["z"], detect(ds[r], k), data[r][2])[2] for r in R_TRAIN])
            if f1 > bestf:
                bestf, best[name] = f1, (p, k)
    p, k = best[name]
    P, Rr, F, E = [], [], [], []
    for r in R_TEST:
        pr, rc, f1, errs = score(data[r][0]["z"], detect(fn(data[r][1], p), k), data[r][2])
        P.append(pr); Rr.append(rc); F.append(f1); E += errs
    res[name] = dict(param=float(p), param_m=float(p * DZ) if name.startswith(("SG", "Media")) else float(p * DZ),
                     k_sigma=float(k), precision=boot_ci(P), recall=boot_ci(Rr), f1=boot_ci(F),
                     loc_err_cm_median=float(100 * np.median(E)), f1_raw=F)
# diferencia pareada SG N=4 vs gaussiana
a = np.array(res["SG d/dz N=4"]["f1_raw"]); b = np.array(res["Derivada de gaussiana"]["f1_raw"])
summary = {k: {kk: vv for kk, vv in v.items() if kk != "f1_raw"} for k, v in res.items()}
summary["paired_F1_SG4_minus_Gauss"] = boot_ci(a - b)
a2 = np.array(res["SG d/dz N=2"]["f1_raw"]); summary["paired_F1_SG2_minus_Gauss"] = boot_ci(a2 - b)
json.dump(summary, open("results/E7_boundaries.json", "w"), indent=1, ensure_ascii=False)
for k, v in summary.items():
    print(k, v if isinstance(v, list) else {kk: (np.round(vv, 3) if isinstance(vv, (list, float)) else vv) for kk, vv in v.items()})

# Figura 6
r = 21; em, gr, tb, _ = data[r]; z = em["z"]; sel = (z > 2200) & (z < 2240)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 5.4), sharey=True, gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
a = ax[0]; a.plot(gr[sel], z[sel], color="#b9b8b2", lw=0.7, label="GR medido")
a.plot(em["gr"][sel], z[sel], color="k", lw=1.0, drawstyle="steps-pre", label="Modelo de tierra")
for b in tb[(tb > 2200) & (tb < 2240)]:
    a.axhline(b, color=C[3], lw=0.8, ls="--")
a.invert_yaxis(); a.set_xlabel("GR (API)"); a.set_ylabel("Profundidad (m, MD)"); a.set_title("GR y límites"); panel(a, "a"); a.legend(fontsize=6.3, loc="lower left")
a = ax[1]
for i, nm in enumerate(["Diferencia finita (sin filtrar)", "Derivada de gaussiana", "SG d/dz N=4"]):
    fn, _ = DER[nm]; p, k = best[nm]; d = fn(gr, p)
    sc = np.max(np.abs(d[sel]))
    a.plot(d[sel] / sc + 2.2 * i, z[sel], color=[INK2, C[1], C[0]][i], lw=0.9)
    pk = detect(d, k); pk = pk[sel[pk]]
    a.plot(d[pk] / sc + 2.2 * i, z[pk], "o", ms=3, color=[INK2, C[1], C[0]][i])
for b in tb[(tb > 2200) & (tb < 2240)]:
    a.axhline(b, color=C[3], lw=0.8, ls="--")
a.set_xticks([0, 2.2, 4.4]); a.set_xticklabels(["DF", "Gauss", "SG N=4"]); a.set_xlabel("dGR/dz (normalizada)"); a.set_title("Derivadas y picos"); panel(a, "b")
a = ax[2]; a.remove()
a = fig.add_subplot(1, 3, 3)
names = list(DER)
for i, nm in enumerate(names):
    for j, (met, mk) in enumerate([("precision", "s"), ("recall", "^"), ("f1", "o")]):
        m, lo, hi = summary[nm][met]
        a.errorbar(m, i + (j - 1) * 0.22, xerr=[[m - lo], [hi - m]], fmt=mk, ms=3.5, capsize=1.5, color=C[j], label=["Precisión", "Exhaustividad", "F1"][j] if i == 0 else None)
a.set_yticks(range(len(names))); a.set_yticklabels([n.replace(" (sin filtrar)", "").replace(" + dif. finita", "\n+ dif. finita") for n in names], fontsize=6.8)
a.invert_yaxis(); a.set_xlabel("Puntaje (pozos de prueba, IC 95 %)"); a.set_title("Desempeño"); a.legend(fontsize=6.3, loc="lower left"); panel(a, "c")
a.grid(True)
fig.tight_layout(); fig.savefig("figs/fig06_limites.png")
