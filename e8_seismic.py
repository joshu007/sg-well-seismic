"""E8: SG sobre datos sísmicos.

E8a  Traza 1-D (dt = 2 ms, Ricker 30 Hz, ruido blanco gaussiano) para SNR de
     entrada 0.5, 1, 2 y 4 (razón de RMS): SG N=2/4/6, Butterworth de fase cero
     (filtfilt, orden 4), gaussiano, media móvil, y la cota del filtro de Wiener
     oráculo (espectros verdaderos).  Parámetros ajustados en trazas 0-19,
     evaluación en trazas 20-59.  Métricas: ganancia de SNR (dB) y error de
     amplitud pico-a-pico del evento más fuerte.
E8b  Sección 2-D con eventos inclinados: SG a lo largo del tiempo, SG lateral
     (a lo largo de x, sin corrección de buzamiento) y SG orientado a la
     estructura (a lo largo del buzamiento verdadero).
"""
import json, numpy as np
from scipy.signal import butter, filtfilt
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, map_coordinates
import synth as S
from sgfilter import sg_filter
from style import plt, C, INK2, panel

DT = 0.002
R_TRAIN, R_TEST = range(0, 20), range(20, 60)
SNRS = [0.5, 1.0, 2.0, 4.0]


def clean_trace(r):
    em = S.earth_model(r)
    t, tr, rc, _ = S.synthetic(em["dt"], em["rho"], f0=30.0, dt_s=DT)
    return tr


def bw(x, fc):
    b, a = butter(4, fc / (0.5 / DT)); return filtfilt(b, a, x)


METH = {
    "Media móvil": (lambda x, p: uniform_filter1d(x, p, mode="nearest"), list(range(3, 16, 2))),
    "Gaussiano": (lambda x, p: gaussian_filter1d(x, p, mode="nearest"), list(np.arange(0.5, 6.01, 0.1))),
    "Butterworth fase cero": (lambda x, p: bw(x, p), list(np.arange(20, 150.1, 2.5))),
    "SG N=2": (lambda x, p: sg_filter(x, p, 2), list(range(5, 42, 2))),
    "SG N=4": (lambda x, p: sg_filter(x, p, 4), list(range(7, 62, 2))),
    "SG N=6": (lambda x, p: sg_filter(x, p, 6), list(range(9, 82, 2))),
}


def snr_db(s, y):
    return float(10 * np.log10(np.sum(s ** 2) / np.sum((y - s) ** 2)))


def boot_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(v, float)
    m = rng.choice(v, (n, v.size)).mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


clean = {r: clean_trace(r) for r in list(R_TRAIN) + list(R_TEST)}
L = min(len(v) for v in clean.values())
clean = {r: v[:L] for r, v in clean.items()}
# PSD media de la señal (para Wiener oráculo)
Ps = np.mean([np.abs(np.fft.rfft(clean[r])) ** 2 for r in R_TRAIN], axis=0)

res = {}
for snr in SNRS:
    rng = np.random.default_rng(int(snr * 100))
    noisy = {}
    for r in clean:
        s = clean[r]; sd = np.sqrt(np.mean(s ** 2)) / snr
        noisy[r] = s + rng.normal(0, sd, L)
    out = {"Entrada": dict(snr_db=boot_ci([snr_db(clean[r], noisy[r]) for r in R_TEST]))}
    for name, (fn, grid) in METH.items():
        sc = [np.mean([snr_db(clean[r], fn(noisy[r], p)) for r in R_TRAIN]) for p in grid]
        p = grid[int(np.argmax(sc))]
        g, pa = [], []
        for r in R_TEST:
            y = fn(noisy[r], p); s = clean[r]
            g.append(snr_db(s, y) - snr_db(s, noisy[r]))
            i = np.argmax(np.abs(s)); w = slice(max(0, i - 15), i + 16)
            pa.append(100 * (np.ptp(y[w]) / np.ptp(s[w]) - 1))
        out[name] = dict(param=float(p), gain_db=boot_ci(g), peak_amp_err_pct=boot_ci(pa))
    # Wiener oráculo
    sig2 = np.mean([np.var(noisy[r] - clean[r]) for r in R_TRAIN]) * L
    Hw = Ps / (Ps + sig2)
    g = [snr_db(clean[r], np.fft.irfft(Hw * np.fft.rfft(noisy[r]), L)) - snr_db(clean[r], noisy[r]) for r in R_TEST]
    out["Wiener oráculo (cota)"] = dict(gain_db=boot_ci(g))
    res[f"SNR={snr}"] = out
print(json.dumps({k: {m: {kk: (np.round(vv, 2).tolist() if isinstance(vv, list) else vv) for kk, vv in d.items()} for m, d in v.items()} for k, v in res.items()}, indent=0, ensure_ascii=False)[:4000])

# ---------------- E8b: sección 2-D con buzamiento
nx, nt = 120, 300
x = np.arange(nx); tt = np.arange(nt) * DT
_, w = S.ricker(30.0, DT)
rng = np.random.default_rng(7)
sec = np.zeros((nt, nx))
events = [(0.12, 0.0, 1.0), (0.22, 0.4, -0.8), (0.32, 1.2, 0.7), (0.42, 2.0, -0.6)]  # (t0 s, buzamiento ms/traza, amplitud)
for t0, dip, amp in events:
    for ix in range(nx):
        ti = t0 + dip * 1e-3 * ix
        k = int(round(ti / DT))
        if k < nt:
            sec[k, ix] += amp
sec = np.apply_along_axis(lambda c: np.convolve(c, w, "same"), 0, sec)
noisy = sec + rng.normal(0, np.sqrt(np.mean(sec ** 2)) / 1.0, sec.shape)

def along_x(d, win, N):
    return np.apply_along_axis(lambda r: sg_filter(r, win, N, mode="nearest"), 1, d)

def along_t(d, win, N):
    return np.apply_along_axis(lambda c: sg_filter(c, win, N), 0, d)

def structure_oriented(d, win, N, dip_field):
    """SG lateral a lo largo del buzamiento local (campo de buzamiento conocido, muestras/traza)."""
    out = np.zeros_like(d); M = win // 2
    from sgfilter import sg_coeffs
    h = sg_coeffs(win, N)
    T, X = np.meshgrid(np.arange(d.shape[0]), np.arange(d.shape[1]), indexing="ij")
    for j, m in enumerate(range(-M, M + 1)):
        xs = np.clip(X + m, 0, d.shape[1] - 1)
        ts = T + dip_field * m
        out += h[j] * map_coordinates(d, [ts, xs], order=3, mode="nearest")
    return out

# campo de buzamiento verdadero: interpolado entre eventos (muestras/traza)
dips_s = np.array([e[1] * 1e-3 / DT for e in events]); t0s = np.array([e[0] for e in events])
dip_field = np.interp(tt[:, None] - 0 * x[None, :], t0s, dips_s) * np.ones((1, nx))
WT, WX = 15, 15
cases = {"Ruidosa (SNR = 1)": noisy,
         f"SG temporal N=4, {WT} muestras": along_t(noisy, WT, 4),
         f"SG lateral N=2, {WX} trazas": along_x(noisy, WX, 2),
         f"SG orientado a estructura N=2, {WX} trazas": structure_oriented(noisy, WX, 2, dip_field)}
cases[f"Orientado a estructura + temporal"] = along_t(cases[f"SG orientado a estructura N=2, {WX} trazas"], WT, 4)
e8b = {}
for k, v in cases.items():
    e8b[k] = dict(snr_db=snr_db(sec, v))
    # SNR en el evento más inclinado (ventana alrededor)
    m = np.zeros_like(sec, bool)
    t0, dip, _ = events[3]
    for ix in range(nx):
        kk = int(round((t0 + dip * 1e-3 * ix) / DT)); m[max(0, kk - 15):kk + 16, ix] = True
    e8b[k]["snr_db_evento_mas_inclinado"] = float(10 * np.log10(np.sum(sec[m] ** 2) / np.sum((v[m] - sec[m]) ** 2)))
res["E8b_2D"] = e8b
print(json.dumps(e8b, indent=1, ensure_ascii=False))
json.dump(res, open("results/E8_seismic.json", "w"), indent=1, ensure_ascii=False)

# ---------------- Figura 7
fig = plt.figure(figsize=(7.2, 6.6))
gs = fig.add_gridspec(1, 5)
a = fig.add_subplot(gs[0, :3])
names = list(METH) + ["Wiener oráculo (cota)"]
for i, nm in enumerate(names):
    m = [res[f"SNR={s}"][nm]["gain_db"][0] for s in SNRS]
    col = C[0] if nm.startswith("SG") else (INK2 if "Wiener" in nm else C[[1, 2, 3][["Media móvil", "Gaussiano", "Butterworth fase cero"].index(nm)]] if nm in ["Media móvil", "Gaussiano", "Butterworth fase cero"] else INK2)
    ls = {"SG N=2": "-", "SG N=4": "--", "SG N=6": ":"}.get(nm, "-")
    a.plot(SNRS, m, marker="o", ms=3, color=col, ls=ls if "Wiener" not in nm else (0, (1, 1)), label=nm, lw=1.3 if "Wiener" not in nm else 1.8)
a.set_xscale("log"); a.set_xticks(SNRS); a.set_xticklabels([str(s) for s in SNRS]); a.xaxis.set_minor_formatter(plt.NullFormatter())
a.set_xlabel("SNR de entrada (RMS señal / RMS ruido)"); a.set_ylabel("Ganancia de SNR (dB)"); a.set_title("Traza: ganancia de SNR"); a.legend(fontsize=6.0, ncol=2); panel(a, "a")
a = fig.add_subplot(gs[0, 3:])
s = 1.0
for i, nm in enumerate(list(METH)):
    m, lo, hi = res[f"SNR={s}"][nm]["peak_amp_err_pct"]
    a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", ms=4, capsize=2, color=C[0] if nm.startswith("SG") else INK2)
a.axvline(0, color=INK2, lw=0.8); a.set_yticks(range(len(METH))); a.set_yticklabels(list(METH), fontsize=6.8); a.invert_yaxis()
a.set_xlabel("Error de amplitud pico-a-pico (%)"); a.set_title("Amplitud (SNR = 1)"); panel(a, "b")
clip = np.percentile(np.abs(sec), 99)
fig.tight_layout(rect=(0, 0.52, 1, 1))
show = [("Limpia", sec)] + [(k, v) for k, v in list(cases.items()) if k != f"SG temporal N=4, {WT} muestras"]
short = {"Limpia": "Limpia", "Ruidosa (SNR = 1)": "Ruidosa", f"SG lateral N=2, {WX} trazas": "SG lateral",
         f"SG orientado a estructura N=2, {WX} trazas": "SG orient. estr.", "Orientado a estructura + temporal": "Orient. + temp."}
for j, (k, v) in enumerate(show):
    a = fig.add_axes([0.07 + j * 0.188, 0.05, 0.165, 0.37])
    a.imshow(v, cmap="gray_r", vmin=-clip, vmax=clip, aspect="auto", extent=[0, nx, 1000 * tt[-1], 0], interpolation="bilinear")
    snr_txt = "\n " if k == "Limpia" else f"\nSNR {e8b[k]['snr_db']:.1f} dB"
    a.set_title(short[k] + snr_txt, fontsize=7.2, loc="left"); a.grid(False)
    a.set_xlabel("Traza", fontsize=7)
    if j == 0: a.set_ylabel("Tiempo (ms)")
    else: a.set_yticklabels([])
    panel(a, "cdefg"[j])
fig.savefig("figs/fig07_sismica.png")
