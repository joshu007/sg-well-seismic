"""E2: Propiedades en frecuencia del filtro SG; comparación con MA, gaussiano y SG ponderado."""
import json, numpy as np
from scipy.optimize import brentq
from style import plt, C, INK2, panel
from sgfilter import sg_freq_response, sg_cutoff, sg_coeffs

res = {}
# --- (d) frecuencia de corte vs M y N; contraste con la fórmula de Schafer (2011)
Ms = np.arange(5, 101)
fc = {N: np.array([sg_cutoff(2 * M + 1, N) for M in Ms]) for N in (2, 4, 6)}
fits = {}
for N in (2, 4, 6):
    sel = Ms >= 25
    schafer = (N + 1) / (3.2 * Ms[sel] - 4.6)     # interpretación: f_c en unidades de ω/π
    ratio = fc[N][sel] / schafer                   # f_c (ciclos/muestra) = (ω/π)/2
    fits[N] = dict(mean_ratio=float(ratio.mean()), max_dev_pct=float(100 * np.max(np.abs(ratio / 0.5 - 1))))
res["schafer_check"] = fits

# --- (b) filtros de igual corte −3 dB que SG(31, N=2)
W0, N0 = 31, 2
fc0 = sg_cutoff(W0, N0)
def ma_fc(w):  # caja de ancho w (continuo vía fórmula exacta en frecuencia)
    f = np.linspace(1e-6, 0.5, 20001); H = np.abs(np.sin(np.pi * f * w) / (w * np.sin(np.pi * f)))
    return f[np.argmax(H < 10 ** (-3 / 20))]
ws = np.arange(3, 61, 2); w_ma = int(ws[np.argmin([abs(ma_fc(w) - fc0) for w in ws])])
sig_g = brentq(lambda s: np.sqrt(np.log(2)) / (2 * np.pi * s) * np.sqrt(2) / np.sqrt(2) - fc0, 0.2, 50)
# Gaussiano: |H| = exp(-2 pi^2 s^2 f^2) = 10^(-3/20) -> f = sqrt(ln(10^(3/20))/(2 pi^2 s^2))
sig_g = np.sqrt(np.log(10 ** (3 / 20)) / (2 * np.pi ** 2)) / fc0
wsgw = np.arange(5, 101, 2); w_sgw = int(wsgw[np.argmin([abs(sg_cutoff(w, N0, weighted=True) - fc0) for w in wsgw])])

def gauss_kernel(s):
    M = int(np.ceil(5 * s)); n = np.arange(-M, M + 1); h = np.exp(-0.5 * (n / s) ** 2); return h / h.sum()
kern = {f"SG N=2, 2M+1={W0}": sg_coeffs(W0, N0),
        f"Media móvil, {w_ma} muestras": np.ones(w_ma) / w_ma,
        f"Gaussiano, σ={sig_g:.2f} muestras": gauss_kernel(sig_g),
        f"SG ponderado (Hann), 2M+1={w_sgw}": sg_coeffs(w_sgw, N0, weights=__import__('sgfilter').hann_weights(w_sgw))}
stats = {}
f = np.linspace(0, 0.5, 8001)
for name, h in kern.items():
    _, H = sg_freq_response(len(h), 0, h=h, nfreq=8001); m = np.abs(H)
    fcut = f[np.argmax(m < 10 ** (-3 / 20))]
    stop = f >= 3 * fcut
    pb = f <= 0.5 * fcut
    stats[name] = dict(length=len(h), fc_3dB=float(fcut),
                       passband_dev_dB_at_half_fc=float(20 * np.log10(m[pb].min())),
                       max_stopband_gain_dB=float(20 * np.log10(m[stop].max())),
                       noise_gain_white=float(np.sum(h ** 2)))
res["equal_cutoff"] = stats

fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
a = ax[0, 0]
for i, N in enumerate((0, 2, 4, 6)):
    ff, H = sg_freq_response(31, N); a.plot(ff, 20 * np.log10(np.abs(H) + 1e-9), color=C[i], label=f"N={N}")
a.set_ylim(-60, 5); a.set_xlim(0, 0.5); a.set_xlabel("Frecuencia normalizada (ciclos/muestra)"); a.set_ylabel("|H| (dB)")
a.set_title("SG, 2M+1 = 31, grado N variable"); a.legend(ncol=2, loc="upper right"); panel(a, "a")
a = ax[0, 1]
for i, (name, h) in enumerate(kern.items()):
    _, H = sg_freq_response(len(h), 0, h=h, nfreq=8001)
    a.plot(f, 20 * np.log10(np.abs(H) + 1e-9), color=C[i], label=name)
a.axvline(fc0, color=INK2, lw=0.8, ls=":"); a.set_ylim(-80, 5); a.set_xlim(0, 0.5)
a.set_xlabel("Frecuencia normalizada (ciclos/muestra)"); a.set_ylabel("|H| (dB)")
a.set_title("Filtros con igual corte a −3 dB"); a.legend(loc="upper right", fontsize=6.5); panel(a, "b")
a = ax[1, 0]
ff = np.linspace(0, 0.5, 4001)
a.plot(ff, 2 * np.pi * ff, color=INK2, ls="--", lw=1, label="Derivada ideal 2πf")
for i, (W, N) in enumerate([(11, 2), (21, 2), (21, 4), (41, 4)]):
    _, H = sg_freq_response(W, N, deriv=1, nfreq=4001); a.plot(ff, np.abs(H), color=C[i], label=f"SG d/dz, 2M+1={W}, N={N}")
a.set_xlim(0, 0.5); a.set_ylim(0, 1.2); a.set_xlabel("Frecuencia normalizada (ciclos/muestra)"); a.set_ylabel("|H| (por muestra)")
a.set_title("Derivada SG vs. derivada ideal"); a.legend(fontsize=6.5); panel(a, "c")
a = ax[1, 1]
for i, N in enumerate((2, 4, 6)):
    a.plot(Ms, fc[N], color=C[i], label=f"N={N} (numérico)")
    a.plot(Ms[Ms >= 25], 0.5 * (N + 1) / (3.2 * Ms[Ms >= 25] - 4.6), color=C[i], ls="--", lw=1)
a.set_xlabel("Semiancho M (muestras)"); a.set_ylabel("Corte −3 dB (ciclos/muestra)")
a.set_title("Corte −3 dB: numérico vs. Schafer (--)"); a.legend(); a.set_yscale("log"); panel(a, "d")
fig.tight_layout(); fig.savefig("figs/fig02_frecuencia.png")
json.dump(res, open("results/E2_freq.json", "w"), indent=1); print(json.dumps(res, indent=1))
