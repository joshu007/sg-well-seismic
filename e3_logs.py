"""E3: Atenuación de ruido en perfiles de pozo (GR y DT) — Monte Carlo.

Diseño: 60 pozos sintéticos independientes (geología y ruido distintos).
Pozos 0-19 = entrenamiento (se elige el parámetro de cada filtro que minimiza
el RMSE medio frente al perfil de herramienta sin ruido); pozos 20-59 = prueba.
IC 95 % por bootstrap percentil (2000 réplicas) sobre los pozos de prueba.
"""
import json, numpy as np
from scipy.ndimage import uniform_filter1d, gaussian_filter1d, median_filter
import synth as S
from sgfilter import sg_filter, select_window
from style import plt, C, INK2, panel

R_TRAIN, R_TEST = range(0, 20), range(20, 60)
odd = lambda a, b, s=2: list(range(a, b + 1, s))
METHODS = {
    "Media móvil":      (lambda x, p: uniform_filter1d(x, p, mode="nearest"), odd(3, 61)),
    "Gaussiano":        (lambda x, p: gaussian_filter1d(x, p, mode="nearest"), list(np.round(np.arange(0.5, 15.01, 0.25), 2))),
    "Mediana":          (lambda x, p: median_filter(x, p, mode="nearest"), odd(3, 61)),
    "SG N=2":           (lambda x, p: sg_filter(x, p, 2), odd(5, 101)),
    "SG N=4":           (lambda x, p: sg_filter(x, p, 4), odd(7, 151)),
    "SG N=6":           (lambda x, p: sg_filter(x, p, 6), odd(9, 201)),
    "SG ponderado N=4": (lambda x, p: sg_filter(x, p, 4, weighted=True), odd(9, 201)),
    "Mediana(5)+SG N=4": (lambda x, p: sg_filter(median_filter(x, 5, mode="nearest"), p, 4), odd(7, 151)),
}
SURE_WIN = odd(7, 151, 4)
THR = {"gr": 10.0, "dt": 5.0}     # contraste mínimo para métricas de capa delgada / borde


def bed_metrics(em, true, y, key):
    z, tops = em["z"], em["tops"]
    thk = np.diff(np.append(tops, z[-1]))
    centers = np.searchsorted(z, tops + thk / 2)
    ret = []
    for k in range(1, len(tops) - 1):
        if thk[k] < 1.0:
            c, cl, cr = centers[k], centers[k - 1], centers[k + 1]
            ct = true[c] - 0.5 * (true[cl] + true[cr])
            if abs(ct) > THR[key]:
                ret.append((y[c] - 0.5 * (y[cl] + y[cr])) / ct)
    # muestras a ±0.6 m de límites con contraste significativo
    edge = np.zeros(z.size, bool)
    for b in em["bounds"]:
        i = np.searchsorted(z, b)
        if 5 < i < z.size - 5 and abs(true[i + 4] - true[i - 4]) > THR[key]:
            edge[max(0, i - 4):i + 5] = True
    return np.median(ret) if ret else np.nan, np.sqrt(np.mean((y[edge] - true[edge]) ** 2))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def boot_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(v)
    m = rng.choice(v, (n, v.size)).mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def run():
    data = {}
    for r in list(R_TRAIN) + list(R_TEST):
        em = S.earth_model(r); t, o, spk = S.logs(em, r)
        data[r] = (em, t, o)
    out = {}
    for key in ("gr", "dt"):
        res = {}
        # entrenamiento: parámetro óptimo
        best = {}
        for name, (fn, grid) in METHODS.items():
            score = [np.mean([rmse(fn(data[r][2][key], p), data[r][1][key]) for r in R_TRAIN]) for p in grid]
            best[name] = grid[int(np.argmin(score))]
        # prueba
        raw = [rmse(data[r][2][key], data[r][1][key]) for r in R_TEST]
        res["Sin filtrar"] = dict(param=None, rmse=boot_ci(raw), rmse_raw=raw)
        for name, (fn, grid) in list(METHODS.items()) + [("SG N=4 (SURE)", (None, None))]:
            vals, rets, edges, wins = [], [], [], []
            for r in R_TEST:
                em, t, o = data[r]
                if name == "SG N=4 (SURE)":
                    w, _ = select_window(o[key], 4, SURE_WIN, "sure"); wins.append(w)
                    y = sg_filter(o[key], w, 4)
                else:
                    y = fn(o[key], best[name])
                vals.append(rmse(y, t[key]))
                ret, er = bed_metrics(em, t[key], y, key); rets.append(ret); edges.append(er)
            res[name] = dict(param=best[name] if name in best else f"mediana {int(np.median(wins))}",
                             rmse=boot_ci(vals), rmse_edge=boot_ci(edges),
                             thin_retention=boot_ci([v for v in rets if np.isfinite(v)]),
                             reduction_pct=float(100 * (1 - np.mean(vals) / np.mean(raw))),
                             rmse_raw=vals)
        out[key] = res
    return out, data


if __name__ == "__main__":
    out, data = run()
    slim = {k: {m: {kk: vv for kk, vv in d.items() if kk != "rmse_raw"} for m, d in v.items()} for k, v in out.items()}
    # diferencias pareadas clave
    for key in ("gr", "dt"):
        a = np.array(out[key]["SG N=4"]["rmse_raw"]); b = np.array(out[key]["Gaussiano"]["rmse_raw"])
        slim[key]["paired_SG4_minus_Gauss"] = boot_ci(a - b)
        a2 = np.array(out[key]["Mediana(5)+SG N=4"]["rmse_raw"])
        slim[key]["paired_MedSG4_minus_SG4"] = boot_ci(a2 - a)
    json.dump(slim, open("results/E3_logs.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(slim, indent=1, ensure_ascii=False))

    # ---------- Figura 3: ejemplo en profundidad
    r = 20; em, t, o = data[r]
    p = {k: slim["gr"][k]["param"] for k in METHODS}; pd = {k: slim["dt"][k]["param"] for k in METHODS}
    z = em["z"]; sel = (z > 2270) & (z < 2305)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 6.0), sharey=True)
    a = ax[0]
    a.plot(o["gr"][sel], z[sel], color="#b9b8b2", lw=0.7, label="Medido (ruidoso)")
    a.plot(em["gr"][sel], z[sel], color=INK2, lw=0.9, ls="--", drawstyle="steps-pre", label="Modelo de tierra")
    a.plot(t["gr"][sel], z[sel], color="k", lw=1.2, label="Herramienta sin ruido")
    a.plot(gaussian_filter1d(o["gr"], p["Gaussiano"])[sel], z[sel], color=C[1], lw=1.1, label="Gaussiano óptimo")
    a.plot(sg_filter(o["gr"], p["SG N=4"], 4)[sel], z[sel], color=C[0], lw=1.1, label="SG N=4 óptimo")
    a.set_xlabel("GR (API)"); a.set_ylabel("Profundidad (m, MD)"); a.invert_yaxis(); a.set_title("GR"); panel(a, "a")
    a.legend(loc="lower left", fontsize=6.3)
    a = ax[1]
    a.plot(o["dt"][sel], z[sel], color="#b9b8b2", lw=0.7, label="Medido (con cycle skips)")
    a.plot(t["dt"][sel], z[sel], color="k", lw=1.2, label="Herramienta sin ruido")
    a.plot(sg_filter(o["dt"], pd["SG N=4"], 4)[sel], z[sel], color=C[0], lw=1.1, label="SG N=4")
    a.plot(sg_filter(median_filter(o["dt"], 5, mode="nearest"), pd["Mediana(5)+SG N=4"], 4)[sel], z[sel], color=C[2], lw=1.1, label="Mediana(5)+SG N=4")
    a.set_xlabel("DT (µs/ft)"); a.set_title("Sónico"); panel(a, "b"); a.legend(loc="lower right", fontsize=6.3)
    a = ax[2]
    for i, (lab, y) in enumerate([("Gaussiano", gaussian_filter1d(o["gr"], p["Gaussiano"])),
                                  ("SG N=4", sg_filter(o["gr"], p["SG N=4"], 4))]):
        a.plot((y - t["gr"])[sel], z[sel], color=[C[1], C[0]][i], lw=1.0, label=lab)
    a.axvline(0, color=INK2, lw=0.8); a.set_xlabel("Error GR (API)"); a.set_title("Residuo"); panel(a, "c"); a.legend(fontsize=6.3)
    fig.tight_layout(); fig.savefig("figs/fig03_ejemplo_perfiles.png")

    # ---------- Figura 4: RMSE con IC 95 % y retención en capas delgadas
    names = ["Sin filtrar"] + list(METHODS) + ["SG N=4 (SURE)"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    for j, (key, lab) in enumerate([("gr", "RMSE GR (API)"), ("dt", "RMSE DT (µs/ft)")]):
        a = ax[j]
        for i, nme in enumerate(names):
            m, lo, hi = slim[key][nme]["rmse"]
            col = C[0] if nme.startswith("SG") else (C[2] if "Mediana(5)" in nme else INK2)
            a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=4, capsize=2)
        a.set_xlabel(lab); a.set_title(["GR (ruido estadístico)", "DT (ruido + espurios)"][j]); panel(a, "ab"[j])
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names); ax[0].invert_yaxis()
    a = ax[2]
    for i, nme in enumerate(names[1:], start=1):
        m, lo, hi = slim["gr"][nme]["thin_retention"]
        a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="s", color=C[0] if nme.startswith("SG") else (C[2] if "Mediana(5)" in nme else INK2), ms=4, capsize=2)
    a.axvline(1, color=INK2, lw=0.8, ls=":"); a.set_xlabel("Retención de contraste\nen capas < 1 m (GR)"); a.set_title("Capas delgadas"); panel(a, "c")
    fig.tight_layout(); fig.savefig("figs/fig04_rmse_perfiles.png")
