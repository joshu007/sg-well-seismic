"""E5/E6: SG en la amarración sísmica-pozo (well tie).

E5a  Regla de diseño: mayor ventana SG que no altera la banda sísmica
     (|H| >= 0.99 para k <= 2 f_max / V_min) — tabla.
E5b  Barrido de ventana con perfiles sin ruido (solo sesgo) y con ruido:
     correlación y NRMS del sintético frente al sintético de referencia.
E5c  Comparación de filtros con perfiles ruidosos + espurios: deriva de tiempo
     en el fondo del intervalo, correlación y NRMS.
E6   Qué suavizar: Vp vs. lentitud (DT) vs. promedio de Backus — error de
     tiempo de tránsito acumulado (desigualdad de Jensen).
"""
import json, numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
import synth as S
from sgfilter import sg_filter, max_window_for_band
from style import plt, C, INK2, panel

DZ = S.DZ
R_TRAIN, R_TEST = range(0, 20), range(20, 60)
F_MAX, V_MIN = 70.0, 2500.0          # Ricker 30 Hz: −20 dB en ~66 Hz; Vp mínima del modelo ~2500 m/s


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def nrms(a, b):
    return float(200 * np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(a ** 2)) + np.sqrt(np.mean(b ** 2))))


def boot_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(v, float)
    m = rng.choice(v, (n, v.size)).mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def odd(n):
    n = int(round(n)); return n if n % 2 else n + 1


res = {}
# ---------------- E5a: tabla de diseño
table = []
for N in (2, 4, 6):
    for fmax in (60, 80, 100):
        for V in (2000, 2500, 3000, 4000):
            fn = 2 * fmax / V * DZ
            w = max_window_for_band(fn, N, tol=0.01)
            table.append(dict(N=N, f_max_Hz=fmax, V_mps=V, window_samples=w, window_m=round(w * DZ, 2)))
res["design_table"] = table
W_RULE = {N: max_window_for_band(2 * F_MAX / V_MIN * DZ, N, tol=0.01) for N in (2, 4)}
res["rule_for_experiment"] = dict(f_max=F_MAX, v_min=V_MIN, windows=W_RULE,
                                  windows_m={k: v * DZ for k, v in W_RULE.items()})
print("regla", res["rule_for_experiment"])

data = {r: (lambda em: (em, *S.logs(em, r)[:2]))(S.earth_model(r)) for r in list(R_TRAIN) + list(R_TEST)}
ref = {}
for r in R_TEST:
    em, t, o = data[r]
    ta, tr, _, _ = S.synthetic(t["dt"], t["rho"])
    ref[r] = (ta, tr)

# ---------------- E5b: barrido de ventana
wins = [5, 9, 15, 21, 31, 41, 61, 81, 121, 161, 241, 321, 481, 641]
sweep = {}
for N in (2, 4):
    for noisy in (False, True):
        cc, nr = [], []
        for w in wins:
            c1, n1 = [], []
            for r in R_TEST:
                em, t, o = data[r]; src = o if noisy else t
                dt_f = sg_filter(src["dt"] if not noisy else median_filter(src["dt"], 5, mode="nearest"), w, N)
                rh_f = sg_filter(src["rho"] if not noisy else median_filter(src["rho"], 5, mode="nearest"), w, N)
                _, tr, _, _ = S.synthetic(dt_f, rh_f, t_axis=ref[r][0])
                c1.append(corr(tr, ref[r][1])); n1.append(nrms(tr, ref[r][1]))
            cc.append(boot_ci(c1)); nr.append(boot_ci(n1))
        sweep[f"N{N}_{'ruido' if noisy else 'limpio'}"] = dict(windows=wins, corr=cc, nrms=nr)
res["window_sweep"] = sweep

# ---------------- E5c: comparación de filtros con ruido + espurios
def tune(fn, grid, key):
    sc = [np.mean([np.sqrt(np.mean((fn(data[r][2][key], p) - data[r][1][key]) ** 2)) for r in R_TRAIN]) for p in grid]
    return grid[int(np.argmin(sc))]
odds = list(range(3, 62, 2))
METH = {
    "Sin filtrar": (lambda x, p: x, [0]),
    "Gaussiano": (lambda x, p: gaussian_filter1d(x, p, mode="nearest"), list(np.arange(0.5, 15.01, 0.25))),
    "Mediana": (lambda x, p: median_filter(x, p, mode="nearest"), odds),
    "SG N=4": (lambda x, p: sg_filter(x, p, 4), list(range(7, 152, 2))),
    "Mediana(5)+SG N=4": (lambda x, p: sg_filter(median_filter(x, 5, mode="nearest"), p, 4), list(range(7, 152, 2))),
}
comp = {}
for name, (fn, grid) in METH.items():
    pdt, prh = tune(fn, grid, "dt"), tune(fn, grid, "rho")
    drift, cc, nr = [], [], []
    for r in R_TEST:
        em, t, o = data[r]
        dtf, rhf = fn(o["dt"], pdt), fn(o["rho"], prh)
        t_true = S.twt_from_dt(t["dt"])[-1]; t_f = S.twt_from_dt(dtf)[-1]
        drift.append(1000 * (t_f - t_true))
        _, tr, _, _ = S.synthetic(dtf, rhf, t_axis=ref[r][0])
        cc.append(corr(tr, ref[r][1])); nr.append(nrms(tr, ref[r][1]))
    comp[name] = dict(param_dt=float(pdt), param_rho=float(prh), drift_ms=boot_ci(drift),
                      corr=boot_ci(cc), nrms=boot_ci(nr))
# SG con ventana excesiva (≈ 3 × la regla)
w_big = odd(3 * W_RULE[4])
drift, cc, nr = [], [], []
for r in R_TEST:
    em, t, o = data[r]
    dtf = sg_filter(median_filter(o["dt"], 5, mode="nearest"), w_big, 4)
    rhf = sg_filter(median_filter(o["rho"], 5, mode="nearest"), w_big, 4)
    drift.append(1000 * (S.twt_from_dt(dtf)[-1] - S.twt_from_dt(t["dt"])[-1]))
    _, tr, _, _ = S.synthetic(dtf, rhf, t_axis=ref[r][0]); cc.append(corr(tr, ref[r][1])); nr.append(nrms(tr, ref[r][1]))
comp[f"Mediana(5)+SG N=4, ventana {w_big} ({w_big*DZ:.1f} m)"] = dict(param_dt=w_big, drift_ms=boot_ci(drift), corr=boot_ci(cc), nrms=boot_ci(nr))
res["filter_comparison"] = comp

# ---------------- E6: qué variable suavizar
Ls = [1, 2, 5, 10, 20, 40]
e6 = {k: [] for k in ("SG sobre Vp", "SG sobre DT", "Backus (Vp efectiva)", "Media móvil sobre Vp")}
for L in Ls:
    acc = {k: [] for k in e6}
    w = odd(L / DZ)
    for r in R_TEST:
        em = data[r][0]
        vp, rho = em["vp"], em["rho"]
        dt_true = 1e6 * S.FT / vp
        t_true = S.twt_from_dt(dt_true)[-1]
        vps = sg_filter(vp, w, 2, mode="nearest")
        acc["SG sobre Vp"].append(1000 * (S.twt_from_dt(1e6 * S.FT / vps)[-1] - t_true))
        acc["SG sobre DT"].append(1000 * (S.twt_from_dt(sg_filter(dt_true, w, 2, mode="nearest"))[-1] - t_true))
        acc["Backus (Vp efectiva)"].append(1000 * (S.twt_from_dt(1e6 * S.FT / S.backus_vp(vp, rho, L))[-1] - t_true))
        acc["Media móvil sobre Vp"].append(1000 * (S.twt_from_dt(1e6 * S.FT / uniform_filter1d(vp, w, mode="nearest"))[-1] - t_true))
    for k in e6:
        e6[k].append(boot_ci(acc[k]))
res["E6_traveltime_error_ms"] = dict(L_m=Ls, **e6)
json.dump(res, open("results/E5_welltie.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k != "design_table"}, indent=1, ensure_ascii=False)[:6000])

# ---------------- Figura 5
r = 20; em, t, o = data[r]
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
a = fig.add_subplot(gs[0, :2])
ta, trr = ref[r]
dtf = sg_filter(median_filter(o["dt"], 5, mode="nearest"), int(comp["Mediana(5)+SG N=4"]["param_dt"]), 4)
rhf = sg_filter(median_filter(o["rho"], 5, mode="nearest"), int(comp["Mediana(5)+SG N=4"]["param_rho"]), 4)
_, tr_good, _, _ = S.synthetic(dtf, rhf, t_axis=ta)
_, tr_raw, _, _ = S.synthetic(o["dt"], o["rho"], t_axis=ta)
dtb = sg_filter(median_filter(o["dt"], 5, mode="nearest"), w_big, 4); rhb = sg_filter(median_filter(o["rho"], 5, mode="nearest"), w_big, 4)
_, tr_big, _, _ = S.synthetic(dtb, rhb, t_axis=ta)
sel = (ta > ta[-1] - 0.16)
off = 0.25
items = [("Referencia (sin ruido)", trr, "k"), ("Residuo ×5: sin filtrar", 5 * (tr_raw - trr), INK2),
         ("Residuo ×5: Mediana(5)+SG N=4", 5 * (tr_good - trr), C[0]),
         (f"Residuo ×5: SG N=4 de {w_big*DZ:.0f} m", 5 * (tr_big - trr), C[1])]
for i, (lab, y, col) in enumerate(items):
    a.plot(1000 * ta[sel], y[sel] - i * off, color=col, lw=1.0)
    a.text(1000 * ta[sel][-1] + 3, -i * off, lab, fontsize=6.5, va="center", color=col)
a.set_xlim(1000 * ta[sel][0], 1000 * ta[sel][-1] + 75)
a.set_xlabel("Tiempo doble desde 1800 m (ms)"); a.set_yticks([]); a.set_title("Sintético y residuos (Ricker 30 Hz)"); panel(a, "a")
a.grid(False)
a = fig.add_subplot(gs[0, 2])
for i, (k, lab) in enumerate([("N2_limpio", "N=2, sin ruido"), ("N4_limpio", "N=4, sin ruido"), ("N4_ruido", "N=4, con ruido")]):
    d = sweep[k]; x = np.array(d["windows"]) * DZ; m = np.array([v[0] for v in d["corr"]])
    lo = np.array([v[1] for v in d["corr"]]); hi = np.array([v[2] for v in d["corr"]])
    a.plot(x, m, color=C[i], marker="o", ms=3, label=lab); a.fill_between(x, lo, hi, color=C[i], alpha=0.15, lw=0)
for N, ls in ((2, ":"), (4, "--")):
    a.axvline(W_RULE[N] * DZ, color=INK2, lw=0.9, ls=ls)
a.set_xscale("log"); a.set_xlabel("Ventana SG (m)"); a.set_ylabel("Correlación con referencia")
a.set_title("Barrido de ventana"); a.legend(fontsize=6.3, loc="lower left"); panel(a, "b")
a = fig.add_subplot(gs[1, :2])
names = list(comp)
for i, nme in enumerate(names):
    m, lo, hi = comp[nme]["drift_ms"]
    a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=C[0] if "SG" in nme else INK2, ms=4, capsize=2)
a.axvline(0, color=INK2, lw=0.8); a.set_yticks(range(len(names))); a.set_yticklabels([n.replace(", ventana", ",\nventana") for n in names], fontsize=6.8)
a.invert_yaxis(); a.set_xlabel("Deriva de tiempo en el fondo (ms TWT)"); a.set_title("Deriva t-z por espurios"); panel(a, "c")
a = fig.add_subplot(gs[1, 2])
for i, k in enumerate(e6):
    m = np.array([v[0] for v in e6[k]]); a.plot(Ls, m, marker="o", ms=3, color=C[i], label=k)
a.axhline(0, color=INK2, lw=0.8); a.set_xscale("log"); a.set_xlabel("Longitud de suavizado (m)"); a.set_ylabel("Error de tiempo (ms TWT)")
a.set_title("¿Vp o lentitud?"); a.legend(fontsize=6.0); panel(a, "d")
fig.tight_layout(); fig.savefig("figs/fig05_well_tie.png")
