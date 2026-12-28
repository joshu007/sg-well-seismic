"""Figuras 9–11: validación con datos reales del Poseidon 3D."""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from scipy.ndimage import gaussian_filter1d
import pdata as P
from style import plt, C, INK2, GRID, panel
from sgfilter import sg_filter, sg_cutoff
from r2_tie import despike, segments_apply, rc_time, to4ms, wavelet, best_corr

R1 = json.load(open("results/R1_repeat.json")); R2 = json.load(open("results/R2_tie.json"))
R3 = json.load(open("results/R3_traveltime.json")); R4 = json.load(open("results/R4_boundaries.json"))
R5 = json.load(open("results/R5_seismic.json"))


def fc_gauss(s): return np.sqrt(np.log(10 ** (3 / 20)) / (2 * np.pi ** 2)) / s / P.DZ


def fc_sg(w, N): return sg_cutoff(int(w), N) / P.DZ


# ============================ Figura 9: pasadas repetidas
fig = plt.figure(figsize=(7.2, 7.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
d = P.load_pair_warped("Poseidon-1_Suite2_Run3_OBMI-SS-GR_ML.las", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_RL.las", "GR_EDTC", (0, 300))
z = d["z"]; sel = (z > 4745) & (z < 4775)
a = fig.add_subplot(gs[0, 0])
a.plot(d["a"][sel], z[sel], color="#b9b8b2", lw=0.8, label="Pasada principal (ML)")
a.plot(d["b"][sel], z[sel], color="k", lw=0.9, label="Pasada repetida (RL)")
a.plot(gaussian_filter1d(d["a"], 1.5)[sel], z[sel], color=C[1], lw=1.1, label="ML, gaussiano σ = 0.23 m")
a.plot(sg_filter(d["a"], 13, 4)[sel], z[sel], color=C[0], lw=1.1, label="ML, SG N = 4, 2.0 m")
a.invert_yaxis(); a.set_xlabel("GR (API)"); a.set_ylabel("Profundidad (m, MD)"); a.set_title("Poseidon-1, Plover"); panel(a, "a")
a.legend(fontsize=5.8, loc="lower right")
a = fig.add_subplot(gs[0, 1:])
from scipy.signal import coherence
grp = {"GR (8 pares)": [l for l in R1["pairs"] if l.startswith(("GR", "HSGR"))], "RHOB (2 pares)": ["RHOB S2R1 ML/RL", "RHOB S1R1 ML/RL"],
       "DTCO y DTSM (2 pares)": ["DTCO S2R3 ML/RL", "DTSM S2R3 ML/RL"]}
pp = {lab: P.load_pair_warped(fa, fb, c, r) for lab, fa, fb, c, r in P.PAIRS + P.INTER_RUN}
for i, (name, labs) in enumerate(grp.items()):
    cs = []
    for lab in labs:
        f_, c_ = coherence(pp[lab]["a"], pp[lab]["b"], nperseg=64); cs.append(c_)
    a.plot(f_[1:] / P.DZ, np.mean(cs, 0)[1:], color=C[i], label=name)
a.axhline(0.5, color=INK2, lw=0.8, ls=":")
a.text(1.9, 0.52, "γ² = 0.5 ⇔ SNR = 1", fontsize=6.3, color=INK2)
a.axvline(fc_sg(13, 4), color=C[6], lw=0.9, ls="--"); a.axvline(fc_gauss(1.5), color=C[1], lw=0.9, ls=":")
a.text(fc_sg(13, 4) + 0.04, 0.93, "corte SG N=4,\n13 muestras", fontsize=6.3, color=C[6])
a.text(fc_gauss(1.5) - 0.04, 0.93, "corte gaussiano\nσ = 1.5 muestras", fontsize=6.3, color=C[1], ha="right")
a.set_xlim(0, 3.3); a.set_ylim(0, 1.02); a.set_xlabel("Número de onda (ciclos/m)"); a.set_ylabel("Coherencia entre pasadas γ²(k)")
a.set_title("Coherencia entre pasadas independientes"); a.legend(fontsize=6.5, loc="upper right"); panel(a, "b")
a = fig.add_subplot(gs[1, :2])
g = R1["groups"]["GR entre corridas"]["_curves"]
for i, (m, fc) in enumerate([("Gaussiano", lambda p: fc_gauss(p)), ("Media móvil", None), ("SG N=2", lambda p: fc_sg(p, 2)),
                              ("SG N=4", lambda p: fc_sg(p, 4)), ("SG N=6", lambda p: fc_sg(p, 6))]):
    if fc is None: continue
    grid = np.array(g[m]["grid"]); rel = np.array(g[m]["rel"]); x = np.array([fc(p) for p in grid])
    o = np.argsort(x); col = {"Gaussiano": C[1], "SG N=2": C[0], "SG N=4": C[6], "SG N=6": C[2]}[m]
    a.plot(x[o], rel[o], color=col, label=m, lw=1.3)
a.axhline(1, color=INK2, lw=0.8, ls=":"); a.set_xlim(0.15, 3.3); a.set_ylim(0.88, 1.3)
a.set_xlabel("Corte −3 dB del filtro (ciclos/m)"); a.set_ylabel("Error vs. otra pasada / sin filtrar")
a.set_title("GR entre corridas (1436 m): error según el corte"); a.legend(fontsize=6.5, ncol=2); panel(a, "c")
a = fig.add_subplot(gs[1, 2])
groups = [("GR entre corridas", "GR"), ("GR", "GR ML/RL"), ("DTCO", "DTCO"), ("DTSM", "DTSM"), ("RHOB", "RHOB")]
y = 0; yt = []; yl = []
for gname, short in groups:
    for j, (m, col) in enumerate([("Gaussiano", C[1]), ("SG N=2", C[0]), ("Mediana(5)+SG N=4", C[2])]):
        mm, lo, hi = R1["groups"][gname][m]["diff_vs_SG4"]
        a.errorbar(100 * mm, y, xerr=[[100 * (mm - lo)], [100 * (hi - mm)]], fmt="o", ms=3, color=col, capsize=1.5,
                   label=m if gname == "GR entre corridas" else None)
        y += 1
    yt.append(y - 2); yl.append(short); y += 0.8
a.axvline(0, color=INK2, lw=0.8); a.set_yticks(yt); a.set_yticklabels(yl, fontsize=7); a.invert_yaxis()
a.set_xlabel("Δ error vs. SG N=4\n(% del error sin filtrar)"); a.set_title("Diferencias pareadas"); a.legend(fontsize=5.6, loc="lower left"); panel(a, "d")
a.set_xlim(-12, 16)
fig.tight_layout(); fig.savefig("figs/fig09_pasadas_repetidas.png")

# ============================ Figura 10: amarre y tiempo de tránsito
fig = plt.figure(figsize=(7.2, 6.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1])
logs = {w: P.calibrated_logs(w) for w in ["Poseidon-2", "Kronos-1"]}
seis = {}
for w in logs:
    c, t4 = P.seismic(w); seis[w] = (c[29:32, 29:32].mean((0, 1)), c, t4)
t4 = seis["Poseidon-2"][2]; t1 = np.arange(t4[0], t4[-1] + 1e-9, 0.001)
def rc_for(w, fn):
    L = logs[w]; r1, ins = rc_time(L["twt"], segments_apply(L["dt"], fn), segments_apply(L["rho"], fn), t1); return to4ms(r1, t1, t4)
fns = {"despike": despike, "regla": lambda x: segments_apply(despike(x), lambda s: sg_filter(s, min(165, s.size - 1 - (s.size % 2 == 0)), 4, mode="nearest")),
       "601": lambda x: segments_apply(despike(x), lambda s: sg_filter(s, min(601, s.size - 1 - (s.size % 2 == 0)), 4, mode="nearest"))}
for k, (w, other) in enumerate([("Poseidon-2", "Kronos-1"), ("Kronos-1", "Poseidon-2")]):
    a = fig.add_subplot(gs[0, k])
    win = R2["tie"]["objetivo 2.95–3.40 s"]["Despike (mediana 15, 3.5 MAD)"][w]["window_s"]
    wo = R2["tie"]["objetivo 2.95–3.40 s"]["Despike (mediana 15, 3.5 MAD)"][other]["window_s"]
    aw, bw = np.searchsorted(t4, win); ao, bo = np.searchsorted(t4, wo)
    tr = seis[w][0]; sc = np.std(tr[aw:bw])
    a.plot(tr / sc, t4, color="k", lw=1.0); a.fill_betweenx(t4, 0, tr / sc, where=tr > 0, color="k", lw=0)
    rs = []
    for j, (key, col, lab) in enumerate([("despike", C[0], "Despike"), ("regla", C[2], "SG N=4, 25 m (regla)"), ("601", C[1], "SG N=4, 92 m")]):
        rco = rc_for(other, fns[key]); rcw = rc_for(w, fns[key])
        wl = wavelet(rco, seis[other][0], ao, bo); r, sh, _ = best_corr(rcw, wl, tr, aw, bw)
        syn = np.roll(np.convolve(rcw, wl, "same"), sh // 4); syn = syn / np.std(syn[aw:bw])
        off = 3.2 * (j + 1)
        a.plot(syn + off, t4, color=col, lw=0.9); a.fill_betweenx(t4, off, syn + off, where=syn > 0, color=col, lw=0, alpha=0.7)
        rs.append(r)
    a.set_ylim(win[1] + 0.012, win[0] - 0.01); a.set_xticks([0, 3.2, 6.4, 9.6]); a.set_xticklabels(["Traza", f"Desp.\nr={rs[0]:.2f}", f"25 m\nr={rs[1]:.2f}", f"92 m\nr={rs[2]:.2f}"], fontsize=6.3); a.xaxis.set_ticks_position("top")
    a.set_ylabel("TWT (s)" if k == 0 else ""); a.set_title(w, fontsize=8); a.grid(False); panel(a, "ab"[k])
    a.text(0.02, -0.11, f"ondícula estimada en {other}", transform=a.transAxes, fontsize=6.3, color=INK2)
a = fig.add_subplot(gs[0, 2])
ws_ = [15, 31, 61, 101, 151, 201, 301, 401, 601]
for i, w in enumerate(["Poseidon-2", "Kronos-1"]):
    rr = [R2["tie"]["objetivo 2.95–3.40 s"][f"Despike + SG N=4, {x}"][w]["r"] for x in ws_]
    r0 = R2["tie"]["objetivo 2.95–3.40 s"]["Despike (mediana 15, 3.5 MAD)"][w]["r"]
    a.plot(np.array(ws_) * P.DZ, np.array(rr) - r0, marker="o", ms=3, color=C[i], label=w)
    a.axvline(R2["spectrum"][w]["window_rule_N4_m"], color=C[i], lw=0.9, ls="--")
a.axhline(0, color=INK2, lw=0.8); a.set_xscale("log"); a.set_xlabel("Ventana SG N=4 (m)"); a.set_ylabel("Δr ciego vs. solo despike")
a.set_title("Δr vs. ventana"); a.legend(fontsize=6.5, loc="lower left"); panel(a, "c")
a.text(27, 0.035, "regla\nEc. (6)", fontsize=6.3, color=INK2)
a = fig.add_subplot(gs[1, :2])
for i, w in enumerate(["Poseidon-2", "Kronos-1"]):
    sp = R2["spectrum"][w]; a.plot(sp["f"], sp["amp_db"], color=C[i], label=f"{w}: pico {sp['f_peak']:.0f} Hz, −20 dB a {sp['f_max_20dB']:.0f} Hz")
a.axhline(-20, color=INK2, lw=0.8, ls=":"); a.set_xlim(0, 100); a.set_ylim(-40, 2)
a.set_xlabel("Frecuencia (Hz)"); a.set_ylabel("Amplitud (dB)"); a.set_title("Espectro sísmico en el pozo, 2.95–3.40 s"); a.legend(fontsize=6.5); panel(a, "d")
a = fig.add_subplot(gs[1, 2])
names = ["SG N=2 sobre Vp", "SG N=2 sobre DT", "Media móvil sobre Vp", "Backus (Vp efectiva)"]
for i, nm in enumerate(names):
    for j, w in enumerate(["Poseidon-2", "Kronos-1"]):
        a.plot(R3["L_m"], R3[w]["err_ms"][nm], color=C[i], marker="o" if j == 0 else "s", ms=3, lw=1.1, ls="-" if j == 0 else "--",
               label=nm if j == 0 else None)
a.axhline(0, color=INK2, lw=0.8); a.set_xscale("log"); a.set_xlabel("Longitud de suavizado (m)"); a.set_ylabel("Error de TWT (ms)")
a.set_title("¿Vp o lentitud? (real)"); a.legend(fontsize=5.6, loc="lower left"); panel(a, "e")
fig.tight_layout(); fig.savefig("figs/fig10_amarre_real.png")

# ============================ Figura 11: límites y sísmica
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 2)
a = fig.add_subplot(gs[0, 0])
mets = ["Diferencia finita", "Media móvil + DF", "Derivada de gaussiana", "SG d/dz N=2", "SG d/dz N=4"]
cols = [INK2, C[3], C[1], C[0], C[6]]
for si, (sname, short) in enumerate([("GR (5 pares ML/RL + 3 entre corridas)", "GR"), ("DTCO y DTSM (ML/RL)", "Sónico")]):
    for mi, m in enumerate(mets):
        r = R4[sname]["4 por 10 m"][m]; x = si * 6 + mi
        a.errorbar(x, r["repro"], yerr=[[r["repro"] - r["ci"][0]], [r["ci"][1] - r["repro"]]], fmt="o", color=cols[mi], ms=4, capsize=2,
                   label=m if si == 0 else None)
a.set_xticks([2, 8]); a.set_xticklabels(["GR (8 pares)", "Sónico (2 pares)"]); a.set_ylabel("Reproducibilidad de picks")
a.set_title("Límites: 4 picks por 10 m"); a.legend(fontsize=5.8, loc="lower right"); panel(a, "a"); a.set_ylim(0.6, 0.95)
a = fig.add_subplot(gs[0, 1])
wells = ["Poseidon-1", "Poseidon-2", "Kronos-1", "Boreas-1"]
fl = ["Wiener (cota)", "Butterworth fase cero", "SG N=6", "SG N=4", "SG N=2", "Gaussiano", "Media móvil"]
for i, f_ in enumerate(fl):
    v = [R5["temporal"][w][dn][f_]["gain_db"] for w in wells for dn in ("crossline (12.5 m)", "inline (18.8 m)")]
    col = INK2 if "Wiener" in f_ else (C[0] if f_.startswith("SG") else C[1])
    a.plot(v, np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), "o", ms=3, color=col)
a.axvline(0, color=INK2, lw=0.8); a.set_yticks(range(len(fl))); a.set_yticklabels(fl, fontsize=7); a.invert_yaxis()
a.set_xlabel("Ganancia de SNR óptima (dB)"); a.set_title("Filtrado temporal, 4 pozos"); panel(a, "b")
a = fig.add_subplot(gs[1, 0])
w = "Kronos-1"; sp = R5["temporal"][w]["crossline (12.5 m)"]
f = np.array(sp["_f"]); S = np.array(sp["_S"]); N = np.array(sp["_N"])
a.plot(f, 10 * np.log10(S / S.max()), color="k", label="Señal S(f)"); a.plot(f, 10 * np.log10(N / S.max()), color=C[7], label="Ruido N(f)")
for wnd, col in [(7, C[0]), (17, C[6])]:
    from r5_seismic import H_of
    H = H_of("SG N=4", wnd, f); a.plot(f, 20 * np.log10(np.abs(H) + 1e-6), color=col, lw=0.9, ls="--", label=f"|H| SG N=4, {wnd} muestras")
a.set_xlim(0, 125); a.set_ylim(-60, 3); a.set_xlabel("Frecuencia (Hz)"); a.set_ylabel("dB"); a.set_title("Kronos-1: S(f), N(f), 2.0–3.4 s")
a.legend(fontsize=6.0, loc="lower left"); panel(a, "c")
a = fig.add_subplot(gs[1, 1])
keys = [("M=2, N=0", "±2, N=0"), ("M=4, N=0", "±4, N=0"), ("M=6, N=0", "±6, N=0"), ("M=2, N=2", "±2, N=2"), ("M=4, N=2", "±4, N=2"), ("M=6, N=2", "±6, N=2")]
for j, (k, lab) in enumerate(keys):
    c0 = [R5["lateral"][w][f"tiempo constante, {k}"]["pred_snr_db"] for w in wells]
    c1 = [R5["lateral"][w][f"orientado a la estructura, {k}"]["pred_snr_db"] for w in wells]
    a.plot(np.full(4, j) - 0.12, c0, "o", ms=3, color=INK2, label="Tiempo constante" if j == 0 else None)
    a.plot(np.full(4, j) + 0.12, c1, "o", ms=3, color=C[0], label="Orientado a la estructura" if j == 0 else None)
a.set_xticks(range(len(keys))); a.set_xticklabels([l for _, l in keys], fontsize=6.5, rotation=30)
a.set_ylabel("SNR de predicción, traza excluida (dB)"); a.set_title("SG lateral (trazas vecinas)"); a.legend(fontsize=6.3); panel(a, "d")
fig.tight_layout(); fig.savefig("figs/fig11_limites_sismica_real.png")
print("ok")
