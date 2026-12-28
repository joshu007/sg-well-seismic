"""Minimal reproducible example: accuracy of scipy.signal.savgol_coeffs for high polynomial orders.

Exact Savitzky-Golay smoothing coefficients are computed with rational arithmetic
(fractions.Fraction) and compared with SciPy and with a QR-based solution.
"""
from fractions import Fraction
import numpy as np, scipy
from scipy.signal import savgol_coeffs


def exact(window, order, deriv=0):
    M = window // 2; n = list(range(-M, M + 1)); p = order + 1
    B = [[Fraction(sum(k ** (i + j) for k in n)) for j in range(p)] for i in range(p)]
    I = [[Fraction(int(i == j)) for j in range(p)] for i in range(p)]
    for c in range(p):                                   # Gauss-Jordan in exact arithmetic
        f = B[c][c]; B[c] = [v / f for v in B[c]]; I[c] = [v / f for v in I[c]]
        for r in range(p):
            if r != c:
                g = B[r][c]; B[r] = [a - g * b for a, b in zip(B[r], B[c])]; I[r] = [a - g * b for a, b in zip(I[r], I[c])]
    from math import factorial
    return np.array([float(factorial(deriv) * sum(I[deriv][j] * k ** j for j in range(p))) for k in n])


def qr(window, order, deriv=0):
    from math import factorial
    n = np.arange(window) - window // 2; A = np.vander(n.astype(float), order + 1, increasing=True)
    Q, R = np.linalg.qr(A); return factorial(deriv) * np.linalg.solve(R, Q.T)[deriv]


print("scipy", scipy.__version__, "numpy", np.__version__)
print(f"{'window':>6} {'order':>5} {'SciPy rel. err':>15} {'QR rel. err':>12}")
for w, o in [(25, 6), (51, 6), (51, 8), (101, 6), (101, 8)]:
    ex = exact(w, o); s = np.abs(ex).max()
    print(f"{w:6d} {o:5d} {np.abs(savgol_coeffs(w, o, use='dot') - ex).max() / s:15.2e} {np.abs(qr(w, o) - ex).max() / s:12.2e}")
