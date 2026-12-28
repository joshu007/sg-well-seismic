"""
sgfilter.py — Implementación de referencia del filtro Savitzky-Golay (SG)
=========================================================================

Implementación independiente (no envuelve SciPy) del suavizado y la
diferenciación por mínimos cuadrados locales de Savitzky & Golay (1964),
con:

* coeficientes centrados y descentrados (para los bordes, Gorry 1990),
* derivadas de orden arbitrario con escala física (delta = paso de muestreo),
* pesos de ajuste opcionales (SG ponderado, idea de Schmid et al. 2022),
* tratamiento de bordes: 'interp' (ajuste polinómico asimétrico), 'mirror',
  'nearest', 'constant', 'wrap',
* respuesta en frecuencia, frecuencia de corte a −3 dB,
* traza de la matriz de suavizado y selección del ancho de ventana por
  SURE (Krishnan & Seelamantula 2013) y GCV.

Convención: ``window`` = 2M+1 muestras (impar), ``order`` = N (grado del
polinomio).  La salida y[i] = sum_j h[j] x[i - pos + j] (forma de correlación).

Autor: Investigación SG sísmica-pozo (IEE-USP), 2026.  Licencia MIT.
"""
from __future__ import annotations

from functools import lru_cache
from math import factorial

import numpy as np

__all__ = [
    "sg_coeffs", "sg_filter", "sg_freq_response", "sg_cutoff",
    "hann_weights", "sg_hat_trace", "sure_risk", "gcv_score",
    "select_window", "estimate_noise_sigma", "max_window_for_band",
]


# ---------------------------------------------------------------------------
# Coeficientes
# ---------------------------------------------------------------------------
def sg_coeffs(window: int, order: int, deriv: int = 0, delta: float = 1.0,
              pos: int | None = None, weights: np.ndarray | None = None) -> np.ndarray:
    """Coeficientes SG en forma de correlación.

    Resuelve el problema de mínimos cuadrados (ponderados)
        min_a  sum_n w_n (x_n - sum_k a_k n^k)^2 ,  n = -pos .. window-1-pos
    y devuelve la fila de (A^T W A)^{-1} A^T W asociada a a_deriv, escalada
    por deriv!/delta^deriv, de modo que y = h · x estima d^deriv x / dz^deriv
    en la muestra ``pos`` de la ventana.

    Se usa factorización QR de la matriz de diseño ponderada (condicionamiento
    óptimo frente a resolver las ecuaciones normales).
    """
    if window < 1:
        raise ValueError("window debe ser >= 1")
    if order >= window:
        raise ValueError("order debe ser < window")
    if deriv > order:
        return np.zeros(window)
    if pos is None:
        if window % 2 == 0:
            raise ValueError("window debe ser impar si pos no se especifica")
        pos = window // 2
    if not 0 <= pos < window:
        raise ValueError("pos fuera de la ventana")

    n = np.arange(window, dtype=float) - pos
    A = np.vander(n, order + 1, increasing=True)          # (window, N+1)
    w = np.ones(window) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)
    Q, R = np.linalg.qr(A * sw[:, None])                  # A_w = Q R
    # pseudo-inversa ponderada: (A^T W A)^{-1} A^T W = R^{-1} Q^T diag(sqrt w)
    Hp = np.linalg.solve(R, Q.T) * sw[None, :]            # (N+1, window)
    return factorial(deriv) * Hp[deriv] / (delta ** deriv)


def hann_weights(window: int) -> np.ndarray:
    """Pesos tipo Hann (cos^2) que se anulan justo fuera de la ventana.

    Variante simplificada del SG ponderado de Schmid, Rath & Diebold (2022):
    suprimir la discontinuidad de los pesos en los extremos de la ventana
    mejora la atenuación en la banda de rechazo.
    """
    M = window // 2
    n = np.arange(-M, M + 1)
    return np.cos(np.pi * n / (2 * (M + 1))) ** 2


# ---------------------------------------------------------------------------
# Filtrado
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _edge_mats(window, order, deriv, delta, weighted):
    """Núcleo central y matrices de borde (cacheadas) para mode='interp'."""
    M = window // 2
    w = hann_weights(window) if weighted else None
    h = sg_coeffs(window, order, deriv, delta, weights=w)
    L = np.array([sg_coeffs(window, order, deriv, delta, pos=i, weights=w) for i in range(M)]).reshape(M, window)
    R = np.array([sg_coeffs(window, order, deriv, delta, pos=window - M + i, weights=w)
                  for i in range(M)]).reshape(M, window)
    return h, L, R


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
_PAD = {"mirror": "reflect", "nearest": "edge", "constant": "constant",
        "wrap": "wrap"}


def sg_filter(x: np.ndarray, window: int, order: int, deriv: int = 0,
              delta: float = 1.0, mode: str = "interp",
              weighted: bool = False) -> np.ndarray:
    """Aplica el filtro SG (suavizado o derivada) a una serie 1-D.

    mode='interp' reproduce el ajuste polinómico asimétrico en los bordes
    (Gorry 1990; equivalente al modo homónimo de SciPy).  Los demás modos
    extienden la señal y aplican el núcleo centrado.
    """
    x = np.asarray(x, dtype=float)
    if window % 2 == 0:
        raise ValueError("window debe ser impar")
    if x.size < window:
        raise ValueError("la serie es más corta que la ventana")
    M = window // 2
    w = hann_weights(window) if weighted else None
    h = sg_coeffs(window, order, deriv, delta, weights=w)

    if mode == "interp":
        _, L, R = _edge_mats(window, order, deriv, float(delta), weighted)
        y = np.empty_like(x)
        y[M:x.size - M] = np.convolve(x, h[::-1], mode="valid")
        # bordes: polinomio ajustado a las primeras/últimas `window` muestras
        y[:M] = L @ x[:window]
        y[x.size - M:] = R @ x[-window:]
        return y
    if mode not in _PAD:
        raise ValueError(f"modo desconocido: {mode}")
    xp = np.pad(x, M, mode=_PAD[mode])
    return np.convolve(xp, h[::-1], mode="valid")


# ---------------------------------------------------------------------------
# Análisis en frecuencia
# ---------------------------------------------------------------------------
def sg_freq_response(window: int, order: int, deriv: int = 0, nfreq: int = 4096,
                     weighted: bool = False, h: np.ndarray | None = None):
    """Respuesta en frecuencia del núcleo centrado.

    Devuelve (f, H) con f en ciclos/muestra en [0, 0.5].  Para deriv=0 el
    núcleo es simétrico y H es real (fase cero); para deriv=1 es
    antisimétrico y H es imaginaria pura (se devuelve H completa compleja).
    """
    if h is None:
        w = hann_weights(window) if weighted else None
        h = sg_coeffs(window, order, deriv, weights=w)
    M = len(h) // 2
    f = np.linspace(0.0, 0.5, nfreq)
    n = np.arange(-M, M + 1)
    # y[i] = sum_n h[n] x[i+n]  ->  H(f) = sum_n h[n] e^{+i 2 pi f n}
    H = np.exp(2j * np.pi * np.outer(f, n)) @ h
    return f, H


def sg_cutoff(window: int, order: int, level_db: float = -3.0,
              weighted: bool = False) -> float:
    """Frecuencia (ciclos/muestra) donde |H| cae por primera vez a level_db."""
    f, H = sg_freq_response(window, order, nfreq=20001, weighted=weighted)
    mag = np.abs(H)
    thr = 10 ** (level_db / 20)
    idx = np.argmax(mag < thr)
    if idx == 0:
        return np.nan
    # interpolación lineal entre idx-1 e idx
    f0, f1, m0, m1 = f[idx - 1], f[idx], mag[idx - 1], mag[idx]
    return f0 + (thr - m0) * (f1 - f0) / (m1 - m0)


def max_window_for_band(f_norm: float, order: int, tol: float = 0.01,
                        weighted: bool = False, wmax: int = 4001) -> int:
    """Mayor ventana impar cuya ganancia en [0, f_norm] se aparta < tol de 1.

    Herramienta de diseño: garantiza que el suavizado no altera la banda
    útil (p. ej. la banda sísmica expresada en número de onda de profundidad).
    """
    best = order + 1 + ((order + 1) % 2 == 0)
    best = best if best % 2 == 1 else best + 1
    lo = best
    for wdw in range(lo, wmax + 1, 2):
        f, H = sg_freq_response(wdw, order, nfreq=2000, weighted=weighted)
        sel = f <= f_norm
        if np.max(np.abs(np.abs(H[sel]) - 1.0)) <= tol:
            best = wdw
        else:
            break
    return best


# ---------------------------------------------------------------------------
# Selección de parámetros (SURE / GCV)
# ---------------------------------------------------------------------------
def sg_hat_trace(n: int, window: int, order: int, weighted: bool = False) -> float:
    """Traza exacta de la matriz de suavizado SG (modo 'interp')."""
    M = window // 2
    h, L, R = _edge_mats(window, order, 0, 1.0, weighted)
    tr = (n - 2 * M) * h[M]
    tr += sum(L[i, i] for i in range(M))
    tr += sum(R[i, window - M + i] for i in range(M))
    return float(tr)


def estimate_noise_sigma(x: np.ndarray) -> float:
    """σ del ruido blanco por MAD de la tercera diferencia (robusto).

    Var(Δ^3 e) = 20 σ^2 para e blanco; la señal suave aporta poco a Δ^3.
    """
    d = np.diff(np.asarray(x, float), n=3)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(20.0)


def sure_risk(x, y, sigma, trace):
    """SURE: estimador insesgado del MSE por muestra (Stein, 1981)."""
    n = x.size
    return (np.sum((x - y) ** 2) + 2 * sigma ** 2 * trace) / n - sigma ** 2


def gcv_score(x, y, trace):
    """Validación cruzada generalizada (Craven & Wahba, 1979)."""
    n = x.size
    return n * np.sum((x - y) ** 2) / (n - trace) ** 2


def select_window(x: np.ndarray, order: int, windows, criterion: str = "sure",
                  sigma: float | None = None, weighted: bool = False):
    """Elige la ventana que minimiza SURE o GCV. Devuelve (ventana, curva)."""
    x = np.asarray(x, float)
    if sigma is None:
        sigma = estimate_noise_sigma(x)
    scores = []
    for wdw in windows:
        y = sg_filter(x, wdw, order, weighted=weighted)
        tr = sg_hat_trace(x.size, wdw, order, weighted=weighted)
        s = sure_risk(x, y, sigma, tr) if criterion == "sure" else gcv_score(x, y, tr)
        scores.append(s)
    scores = np.asarray(scores)
    return int(np.asarray(windows)[np.argmin(scores)]), scores
