"""E1: Validación de sgfilter contra (a) coeficientes racionales exactos y (b) SciPy."""
import json, numpy as np, scipy
from fractions import Fraction
from math import factorial
from scipy.signal import savgol_coeffs, savgol_filter
from sgfilter import sg_coeffs, sg_filter, sg_hat_trace

def exact_coeffs(win, order, d):
    """Coeficientes SG exactos (aritmética racional, ecuaciones normales)."""
    M = win // 2; ns = list(range(-M, M + 1)); p = order + 1
    B = [[Fraction(sum(n ** (i + k) for n in ns)) for k in range(p)] for i in range(p)]
    I = [[Fraction(int(i == k)) for k in range(p)] for i in range(p)]
    for c in range(p):
        piv = next(r for r in range(c, p) if B[r][c] != 0)
        B[c], B[piv] = B[piv], B[c]; I[c], I[piv] = I[piv], I[c]
        f = B[c][c]; B[c] = [v / f for v in B[c]]; I[c] = [v / f for v in I[c]]
        for r in range(p):
            if r != c and B[r][c] != 0:
                g = B[r][c]
                B[r] = [a - g * b for a, b in zip(B[r], B[c])]
                I[r] = [a - g * b for a, b in zip(I[r], I[c])]
    return np.array([float(factorial(d) * sum(I[d][k] * n ** k for k in range(p))) for n in ns])

rng = np.random.default_rng(1)
x = np.cumsum(rng.normal(size=600)) + rng.normal(size=600)
err_ours, err_scipy, rows = [], [], []
for win in range(5, 102, 2):
    for order in range(0, min(9, win)):
        for d in range(0, min(order, 3) + 1):
            ex = exact_coeffs(win, order, d); s = np.max(np.abs(ex))
            eo = np.max(np.abs(sg_coeffs(win, order, d) - ex)) / s
            es = np.max(np.abs(savgol_coeffs(win, order, d, use="dot") - ex)) / s
            err_ours.append(eo); err_scipy.append(es); rows.append((win, order, d, eo, es))
maxf = 0.0; ncase = 0
for win in range(5, 102, 8):
    for order in range(0, min(7, win)):          # orden <= 6: SciPy también es exacto
        for d in range(0, min(order, 2) + 1):
            for mode in ["interp", "mirror", "nearest", "constant", "wrap"]:
                yc = sg_filter(x, win, order, d, 0.1524, mode)
                ys = savgol_filter(x, win, order, d, 0.1524, mode=mode)
                maxf = max(maxf, np.max(np.abs(yc - ys)) / np.max(np.abs(ys))); ncase += 1
n = 120; win, order = 21, 3
Hm = np.column_stack([sg_filter(np.eye(n)[:, k], win, order) for k in range(n)])
rows = np.array(rows)
bad = rows[rows[:, 4] > 1e-8]
res = dict(scipy=scipy.__version__, numpy=np.__version__,
           n_coeff_cases=len(err_ours),
           max_rel_err_ours_vs_exact=float(max(err_ours)),
           max_rel_err_scipy_vs_exact=float(max(err_scipy)),
           scipy_cases_err_gt_1e8=int(len(bad)),
           scipy_bad_min_window=int(bad[:, 0].min()) if len(bad) else None,
           scipy_bad_orders=sorted(set(int(o) for o in bad[:, 1])) if len(bad) else [],
           n_filter_cases=ncase, max_rel_err_filter_vs_scipy_order_le6=float(maxf),
           trace_abs_err=float(abs(np.trace(Hm) - sg_hat_trace(n, win, order))))
print(json.dumps(res, indent=1)); json.dump(res, open("results/E1_validation.json", "w"), indent=1)

# Equivalencias de orden (propiedad conocida de SG): suavizado N=2k ≡ N=2k+1; 1.ª derivada N=2k-1 ≡ N=2k
eq = {}
eq["smooth_N2_vs_N3"] = float(max(np.max(np.abs(sg_coeffs(w, 2) - sg_coeffs(w, 3))) for w in range(5, 102, 2)))
eq["smooth_N4_vs_N5"] = float(max(np.max(np.abs(sg_coeffs(w, 4) - sg_coeffs(w, 5))) for w in range(7, 102, 2)))
eq["deriv1_N1_vs_N2"] = float(max(np.max(np.abs(sg_coeffs(w, 1, 1) - sg_coeffs(w, 2, 1))) for w in range(5, 102, 2)))
eq["deriv1_N3_vs_N4"] = float(max(np.max(np.abs(sg_coeffs(w, 3, 1) - sg_coeffs(w, 4, 1))) for w in range(7, 102, 2)))
res["order_equivalences_max_abs_diff"] = eq
print(eq); json.dump(res, open("results/E1_validation.json", "w"), indent=1)
