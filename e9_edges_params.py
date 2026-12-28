"""E9: Efectos de borde (intervalos cortos de pozo).  E10: selección automática de ventana.

E9   200 segmentos de 25 m de GR (pozos de prueba).  Error del suavizado SG
     (N=4, 15 muestras) y de la derivada SG (N=4, 21 muestras) frente al perfil
     de herramienta sin ruido, en función de la distancia al extremo, para los
     modos interp, mirror, nearest, constant y wrap.
E10  SURE y GCV para SG N=4 frente al oráculo (mejor ventana por pozo), con
     ruido blanco heterocedástico (GR) y ruido coloreado AR(1) (RHOB, sin
     espurios), para 4 niveles de ruido.
"""
import json, numpy as np
import synth as S
from sgfilter import sg_filter, select_window
from style import plt, C, INK2, panel

DZ = S.DZ
R_TEST = range(20, 60)
MODES = ["interp", "mirror", "nearest", "constant", "wrap"]


def boot_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(v, float)
    m = rng.choice(v, (n, v.size)).mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ------------------- E9
rng = np.random.default_rng(3)
nseg, Lseg = 200, int(25 / DZ)
err_s = {m: [] for m in MODES}; err_d = {m: [] for m in MODES}
wells = {r: (lambda em: (em, *S.logs(em, r)[:2]))(S.earth_model(r)) for r in R_TEST}
for s in range(nseg):
    r = 20 + s % 40; em, t, o = wells[r]
    i0 = rng.integers(0, em["z"].size - Lseg)
    x, tr = o["gr"][i0:i0 + Lseg], t["gr"][i0:i0 + Lseg]
    dtr = np.gradient(t["gr"], DZ)[i0:i0 + Lseg]
    for m in MODES:
        err_s[m].append(sg_filter(x, 15, 4, mode=m) - tr)
        err_d[m].append(sg_filter(x, 21, 4, deriv=1, delta=DZ, mode=m) - dtr)
K = 30
e9 = {}
for m in MODES:
    es = np.array(err_s[m]); ed = np.array(err_d[m])
    # pliega ambos extremos: distancia al borde más cercano
    fs = np.concatenate([es[:, :K], es[:, ::-1][:, :K]]); fd = np.concatenate([ed[:, :K], ed[:, ::-1][:, :K]])
    e9[m] = dict(rmse_smooth_by_dist=np.sqrt(np.mean(fs ** 2, 0)).tolist(),
                 rmse_deriv_by_dist=np.sqrt(np.mean(fd ** 2, 0)).tolist(),
                 rmse_smooth_interior=float(np.sqrt(np.mean(es[:, K:-K] ** 2))),
                 rmse_deriv_interior=float(np.sqrt(np.mean(ed[:, K:-K] ** 2))),
                 rmse_smooth_edge0=float(np.sqrt(np.mean(fs[:, 0] ** 2))),
                 rmse_deriv_edge0=float(np.sqrt(np.mean(fd[:, 0] ** 2))))

# ------------------- E10
WINS = list(range(7, 202, 4))
levels = [0.5, 1.0, 2.0, 4.0]
e10 = {}
for key in ("gr", "rho"):
    e10[key] = {}
    for lev in levels:
        ratio_s, ratio_g, w_or, w_s, w_g = [], [], [], [], []
        for r in R_TEST:
            em = wells[r][0]; t, o, _ = S.logs(em, r, noise=lev, spikes=False)
            x, tr = o[key], t[key]
            errs = [np.sqrt(np.mean((sg_filter(x, w, 4) - tr) ** 2)) for w in WINS]
            k = int(np.argmin(errs)); w_or.append(WINS[k])
            ws, _ = select_window(x, 4, WINS, "sure"); wg, _ = select_window(x, 4, WINS, "gcv")
            w_s.append(ws); w_g.append(wg)
            ratio_s.append(errs[WINS.index(ws)] / errs[k]); ratio_g.append(errs[WINS.index(wg)] / errs[k])
        e10[key][str(lev)] = dict(ratio_sure=boot_ci(ratio_s), ratio_gcv=boot_ci(ratio_g),
                                  win_oracle_median=float(np.median(w_or)), win_sure_median=float(np.median(w_s)),
                                  win_gcv_median=float(np.median(w_g)))
res = dict(E9=e9, E10=e10)
json.dump(res, open("results/E9_E10.json", "w"), indent=1)
print(json.dumps({m: {k: v for k, v in d.items() if "by_dist" not in k} for m, d in e9.items()}, indent=1))
print(json.dumps(e10, indent=1))

# ------------------- Figura 8
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0))
names = {"interp": "interp (ajuste asimétrico)", "mirror": "mirror (reflexión)", "nearest": "nearest (repite borde)",
         "constant": "constant (ceros)", "wrap": "wrap (periódico)"}
d = np.arange(K) * DZ
for i, m in enumerate(MODES):
    ax[0].plot(d, e9[m]["rmse_smooth_by_dist"], color=C[i], label=names[m])
    ax[1].plot(d, e9[m]["rmse_deriv_by_dist"], color=C[i], label=names[m])
for j, (k, lab) in enumerate([("rmse_smooth_interior", "RMSE GR suavizado (API)"), ("rmse_deriv_interior", "RMSE dGR/dz (API/m)")]):
    a = ax[j]; a.axhline(e9["interp"][k], color=INK2, ls=":", lw=0.9)
    a.set_yscale("log"); a.set_xlabel("Distancia al extremo del intervalo (m)"); a.set_ylabel(lab)
    a.set_title(["Suavizado, 15 muestras", "Derivada, 21 muestras"][j]); panel(a, "ab"[j])
ax[0].legend(fontsize=6.0, loc="upper right")
a = ax[2]
for i, (key, lab) in enumerate([("gr", "GR (ruido blanco)"), ("rho", "RHOB (ruido AR(1))")]):
    for j, (crit, ls) in enumerate([("ratio_sure", "-"), ("ratio_gcv", "--")]):
        m = [e10[key][str(l)][crit][0] for l in levels]
        a.plot(levels, m, marker="o", ms=3, color=C[i], ls=ls, label=f"{lab}, {'SURE' if j == 0 else 'GCV'}")
a.axhline(1, color=INK2, lw=0.8); a.set_xscale("log"); a.set_xticks(levels); a.set_xticklabels([str(l) for l in levels]); a.xaxis.set_minor_formatter(plt.NullFormatter())
a.set_xlabel("Nivel de ruido (× nominal)"); a.set_ylabel("RMSE elegido / RMSE oráculo"); a.set_title("Selección automática"); a.legend(fontsize=5.8); panel(a, "c")
fig.tight_layout(); fig.savefig("figs/fig08_bordes_seleccion.png")
