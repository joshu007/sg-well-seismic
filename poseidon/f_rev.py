"""English figures for the revised manuscript: Fig. 11 (boundaries and seismic, revised)
and Fig. 12 (multi-well validation, misalignment test, calibrated synthetic, lateral kernels)."""
import sys, json
sys.path.insert(0, "."); sys.path.insert(0, "..")
import numpy as np
from style import plt, C, INK2, panel
from r5_seismic import H_of

R1b = json.load(open("results/R1b_multiwell.json")); R7 = json.load(open("results/R7_misalign.json"))
R4b = json.load(open("results/R4b_boundaries.json")); R5 = json.load(open("results/R5_seismic.json"))
R5b = json.load(open("results/R5b_lateral.json")); E3b = json.load(open("../results/E3b_calibrated.json"))
E8c = json.load(open("../results/E8c_dip.json"))
WELLS = ["Poseidon-1", "Poseidon-2", "Kronos-1", "Boreas-1"]

# ============================ Fig. 11 (revised): boundaries and seismic
fig = plt.figure(figsize=(7.2, 6.4)); gs = fig.add_gridspec(2, 2)
a = fig.add_subplot(gs[0, 0])
mets = ["Finite difference", "Moving average + FD", "Derivative of Gaussian", "SG derivative N=2", "SG derivative N=4"]
cols = [INK2, C[3], C[1], C[0], C[4]]
for si, (sname, short) in enumerate([("GR inter-run (3 wells)", "GR, 9 pairs\n(5135 m)"), ("Sonic DTCO+DTSM ML/RL (Poseidon-1)", "Sonic, 2 pairs\n(207 m)")]):
    for mi, m in enumerate(mets):
        r = R4b[sname][m]; x = si * 6 + mi
        a.errorbar(x, r["repro"], yerr=[[r["repro"] - r["ci"][0]], [r["ci"][1] - r["repro"]]], fmt="o", color=cols[mi], ms=4, capsize=2,
                   label=m if si == 0 else None)
a.set_xticks([2, 8]); a.set_xticklabels(["GR, 9 pairs (5135 m)", "Sonic, 2 pairs (207 m)"]); a.set_ylabel("Pick reproducibility")
a.set_title("Boundaries: 4 picks per 10 m"); a.legend(fontsize=5.8, loc="lower right"); panel(a, "a"); a.set_ylim(0.6, 0.96)
a = fig.add_subplot(gs[0, 1])
fl = [("Wiener (cota)", "Wiener bound"), ("Butterworth fase cero", "Zero-phase Butterworth"), ("SG N=6", "SG N=6"), ("SG N=4", "SG N=4"),
      ("SG N=2", "SG N=2"), ("Gaussiano", "Gaussian"), ("Media móvil", "Moving average")]
for i, (f_, lab) in enumerate(fl):
    v = [R5["temporal"][w][dn][f_]["gain_db"] for w in WELLS for dn in ("crossline (12.5 m)", "inline (18.8 m)")]
    col = INK2 if "Wiener" in f_ else (C[0] if f_.startswith("SG") else {"Butterworth fase cero": C[2], "Gaussiano": C[1], "Media móvil": C[3]}[f_])
    a.plot(v, np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), "o", ms=3, color=col)
a.axvline(0, color=INK2, lw=0.8); a.set_yticks(range(len(fl))); a.set_yticklabels([l for _, l in fl], fontsize=7); a.invert_yaxis()
a.set_xlabel("Optimal SNR gain (dB)"); a.set_title("Temporal filtering, 4 wells"); panel(a, "b")
a = fig.add_subplot(gs[1, 0])
sp = R5["temporal"]["Kronos-1"]["crossline (12.5 m)"]
f = np.array(sp["_f"]); S = np.array(sp["_S"]); N = np.array(sp["_N"])
a.plot(f, 10 * np.log10(S / S.max()), color="k", label="Signal S(f)"); a.plot(f, 10 * np.log10(N / S.max()), color=C[7], label="Noise N(f)")
for wnd, col in [(7, C[0]), (17, C[6])]:
    H = H_of("SG N=4", wnd, f); a.plot(f, 20 * np.log10(np.abs(H) + 1e-6), color=col, lw=0.9, ls="--", label=f"|H| SG N=4, {wnd} samples")
a.set_xlim(0, 125); a.set_ylim(-60, 3); a.set_xlabel("Frequency (Hz)"); a.set_ylabel("dB"); a.set_title("Kronos-1: S(f), N(f), 2.0–3.4 s")
a.legend(fontsize=6.0, loc="lower left"); panel(a, "c")
a = fig.add_subplot(gs[1, 1])
fam = [("mean", "Mean (SG N=0)", INK2), ("Gaussian", "Gaussian", C[1]), ("SG N=2", "SG N=2", C[0]), ("SG N=4", "SG N=4", C[6])]
for key, lab, col in fam:
    for mode, ls, mk in [("constant time", ":", "o"), ("dip-steered", "-", "s")]:
        d = R5b["by_width"][f"{key} | {mode}"]
        if key == "Gaussian":
            x = [3 * float(k) for k in d]; xl = None                  # Gaussian plotted at 3 sigma (traces)
        else:
            x = [float(k) for k in d]
        a.plot(x, list(d.values()), ls=ls, marker=mk, ms=3, color=col, lw=1.1, label=f"{lab}, {'dip-steered' if mode == 'dip-steered' else 'constant time'}")
a.set_xlabel("Half-width M (traces; Gaussian: 3σ)"); a.set_ylabel("Left-out-trace prediction SNR (dB)")
a.set_title("Lateral prediction, 24 lines"); a.legend(fontsize=5.2, ncol=2, loc="lower left"); a.set_ylim(12, 36); panel(a, "d")
fig.tight_layout(); fig.savefig("figs/fig12_real_boundaries_seismic.png")

# ============================ Fig. 12: robustness of the real-data log result
fig = plt.figure(figsize=(7.2, 6.9)); gs = fig.add_gridspec(2, 2)
a = fig.add_subplot(gs[0, 0])
meth = ["Gaussian", "Moving average", "SG N=2", "Weighted SG N=4", "SG N=4", "SG N=6", "Median"]
mcol = {"Gaussian": C[1], "Moving average": C[3], "SG N=2": C[0], "Weighted SG N=4": C[2], "SG N=4": C[6], "SG N=6": C[4], "Median": INK2}
scopes = ["Poseidon-1", "Poseidon-2", "Kronos-1", "pooled"]
for si, sc in enumerate(scopes):
    for mi, m in enumerate(meth):
        r = R1b["summary"][sc][m]["rel_error"]; x = si + (mi - 3) * 0.1
        a.errorbar(x, r[0], yerr=[[r[0] - r[1]], [r[2] - r[0]]], fmt="o", ms=3.2, capsize=1.5, color=mcol[m], label=m if si == 0 else None)
a.set_xticks(range(4)); a.set_xticklabels(["Poseidon-1\n1436 m", "Poseidon-2\n1918 m", "Kronos-1\n1781 m", "Pooled\n5135 m"], fontsize=7)
a.set_ylabel("Error vs. other pass / unfiltered"); a.set_title("GR, 9 inter-run pairs (lower is better)")
a.legend(fontsize=5.6, ncol=2, loc="upper left"); a.set_ylim(0.88, 1.03); panel(a, "a")

a = fig.add_subplot(gs[0, 1])
q = np.arange(1, 6)
rq = R1b["summary"]["pooled"]["dG_SG4_quintiles"]
m_ = np.array([x[0] for x in rq]) * 100; lo = np.array([x[1] for x in rq]) * 100; hi = np.array([x[2] for x in rq]) * 100
a.errorbar(q, m_, yerr=[m_ - lo, hi - m_], fmt="o-", color="k", ms=4, capsize=2, lw=1.2, label="Real, 9 pairs (95% CI)")
inter = ["GR S2R1/S2R2", "GR S2R1/S2R3", "GR S2R2/S2R3"]
for hyp, col, lab in [("noise", C[0], "Twin: all noise"), ("intermediate", C[3], "Twin: half of max. σr"), ("misalignment", C[7], "Twin: all misalignment")]:
    v = np.mean([[x[0] for x in R7["twin"][p][hyp]["dG_SG4_est_quintiles"]] for p in inter], 0) * 100
    a.plot(q, v, "s--", color=col, ms=3, lw=1.0, label=lab)
a.axhline(0, color=INK2, lw=0.8); a.set_xticks(q); a.set_xticklabels(["1\nflattest", "2", "3", "4", "5\nsteepest"])
a.set_xlabel("Quintile of local GR gradient"); a.set_ylabel("Gaussian − SG N=4 (% of unfiltered)")
a.set_title("Misalignment test"); a.legend(fontsize=5.8, loc="upper right"); panel(a, "b")

a = fig.add_subplot(gs[1, 0])
syn = E3b["levels"]["1.0"]["repeat_estimator_rel_error"]
for m in ["Gaussian", "Moving average", "SG N=2", "Weighted SG N=4", "SG N=4", "SG N=6", "Median"]:
    xr = R1b["summary"]["pooled"][m]["rel_error"]; ys = syn[m]
    a.errorbar(xr[0], ys[0], xerr=[[xr[0] - xr[1]], [xr[2] - xr[0]]], yerr=[[ys[0] - ys[1]], [ys[2] - ys[0]]], fmt="o", ms=4, capsize=1.5, color=mcol[m], label=m)
lim = [0.89, 0.995]; a.plot(lim, lim, color=INK2, lw=0.8, ls=":"); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("Real data, pooled (repeat-pass estimate)"); a.set_ylabel("Calibrated synthetic (same estimate)")
a.set_title("Calibrated synthetic vs. real"); a.legend(fontsize=5.6, loc="upper left"); panel(a, "c")

a = fig.add_subplot(gs[1, 1])
fams = [("mean", "Mean"), ("Gaussian", "Gaussian"), ("SG N=2", "SG N=2"), ("SG N=4", "SG N=4")]
for mi, (k, lab) in enumerate(fams):
    for j, (mode, col) in enumerate([("constant time", INK2), ("estimated dip", C[0]), ("true dip", C[2])]):
        v = E8c[f"{k} | {mode}"]["snr_db"]
        a.bar(mi + (j - 1) * 0.27, v, width=0.25, color=col, label=mode.capitalize() if mi == 0 else None)
a.axhline(E8c["input_snr_db"], color=INK2, lw=0.8, ls=":")
a.set_xticks(range(4)); a.set_xticklabels([l for _, l in fams]); a.set_ylabel("Output SNR (dB)"); a.set_ylim(0, 11.5)
a.set_title("Lateral denoising, 30 synthetic sections"); a.legend(fontsize=6.0, loc="upper right", ncol=3); panel(a, "d")
fig.tight_layout(); fig.savefig("figs/fig10_robustness.png")
print("ok")
