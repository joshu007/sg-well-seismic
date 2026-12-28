"""pdata.py — Carga de datos reales del Poseidon 3D (Browse, NW Shelf, Australia).

Pasadas principal (ML) y repetida (RL) de Poseidon-1, perfiles calibrados de
Poseidon-2 y Kronos-1, checkshots VSP y subvolúmenes sísmicos de 61×61 trazas
alrededor de cada pozo (full stack AGC, dt = 4 ms, 1.5–5.0 s).
"""
from __future__ import annotations
import glob, os, warnings
import numpy as np
import lasio, segyio
warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
_REL = os.path.abspath(os.path.join(_HERE, "..", ".."))        # .../Poseidon/savitzky_golay/poseidon -> .../Poseidon
ROOT = os.environ.get("POSEIDON_ROOT") or (_REL if os.path.isdir(os.path.join(_REL, "pozos")) else os.path.abspath(os.path.join(_HERE, "..", "data", "Poseidon")))
W = f"{ROOT}/pozos"
DZ = 0.1524
FT = 0.3048
P1 = f"{W}/Poseidon-1/logs"

# Pares de pasadas con ruido independiente (mismo pozo, misma herramienta)
# (etiqueta, archivo A, archivo B, curva, rango físico)
PAIRS = [
    ("GR S2R1 ML/RL", "Poseidon-1_Suite2_Run1_CMR-LDS-CNL-GR_ML.las", "Poseidon-1_Suite2_Run1_CMR-LDS-CNL-GR_RL.las", "GR_EDTC", (0, 300)),
    ("GR S2R2 ML/RL", "Poseidon-1_Suite2_Run2_AIT-ECS-HNGS-GR_ML.las", "Poseidon-1_Suite2_Run2_AIT-ECS-HNGS-GR_RL.las", "GR_EDTC", (0, 300)),
    ("HSGR S2R2 ML/RL", "Poseidon-1_Suite2_Run2_AIT-ECS-HNGS-GR_ML.las", "Poseidon-1_Suite2_Run2_AIT-ECS-HNGS-GR_RL.las", "HSGR", (0, 300)),
    ("GR S2R3 ML/RL", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_ML.las", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_RL.las", "GR_EDTC", (0, 300)),
    ("GR S1R1 ML/RL", "Poseidon-1_Suite1_Run1_FMI-LDS-CNL-GR_ML.las", "Poseidon-1_Suite1_Run1_FMI-LDS-CNL-GR_RL.las", "GR_EDTC", (0, 300)),
    ("RHOB S2R1 ML/RL", "Poseidon-1_Suite2_Run1_CMR-LDS-CNL-GR_ML.las", "Poseidon-1_Suite2_Run1_CMR-LDS-CNL-GR_RL.las", "HROM", (1.8, 3.1)),
    ("RHOB S1R1 ML/RL", "Poseidon-1_Suite1_Run1_FMI-LDS-CNL-GR_ML.las", "Poseidon-1_Suite1_Run1_FMI-LDS-CNL-GR_RL.las", "HROM", (1.8, 3.1)),
    ("DTCO S2R3 ML/RL", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_ML.las", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_RL.las", "DTCO", (40, 200)),
    ("DTSM S2R3 ML/RL", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_ML.las", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_RL.las", "DTSM", (60, 300)),
]
# Pares entre corridas distintas (herramientas distintas, mismo GR EDTC): más metros
INTER_RUN = [
    ("GR S2R1/S2R2", "Poseidon-1_Suite2_Run1_CMR-LDS-CNL-GR_ML.las", "Poseidon-1_Suite2_Run2_AIT-ECS-HNGS-GR_ML.las", "GR_EDTC", (0, 300)),
    ("GR S2R1/S2R3", "Poseidon-1_Suite2_Run1_CMR-LDS-CNL-GR_ML.las", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_ML.las", "GR_EDTC", (0, 300)),
    ("GR S2R2/S2R3", "Poseidon-1_Suite2_Run2_AIT-ECS-HNGS-GR_ML.las", "Poseidon-1_Suite2_Run3_OBMI-SS-GR_ML.las", "GR_EDTC", (0, 300)),
]


def read_curve(path, curve, lo, hi):
    l = lasio.read(path, ignore_header_errors=True)
    z = np.asarray(l.index, float); v = np.asarray(l[curve], float)
    o = np.argsort(z); z, v = z[o], v[o]
    v[(v < lo) | (v > hi)] = np.nan
    # tramos constantes (herramienta detenida / relleno): >= 5 muestras sin cambio
    d = np.r_[1.0, np.diff(v)]
    run = np.zeros(v.size, int)
    for i in range(1, v.size):
        run[i] = run[i - 1] + 1 if d[i] == 0 else 0
    flat = run >= 4
    for i in np.flatnonzero(flat):
        flat[max(0, i - 4):i + 1] = True
    v[flat] = np.nan
    return z, v


def regrid(z, v, z0, z1, dz=DZ):
    zz = np.arange(z0, z1 + dz / 2, dz)
    ok = np.isfinite(v)
    out = np.interp(zz, z[ok], v[ok], left=np.nan, right=np.nan)
    # marcar huecos > 2 muestras como NaN
    gap = np.interp(zz, z, (~ok).astype(float)) > 0.5
    out[gap] = np.nan
    return zz, out


def align(a, b, maxlag=20):
    """Desplazamiento (muestras, fraccionario) que maximiza la correlación de las
    primeras diferencias de b respecto de a."""
    da, db = np.diff(a), np.diff(b)
    ok = np.isfinite(da) & np.isfinite(db)
    da = np.where(ok, da - np.nanmean(da), 0); db = np.where(ok, db - np.nanmean(db), 0)
    lags = np.arange(-maxlag, maxlag + 1)
    cc = np.array([np.sum(da * np.roll(db, -k)) for k in lags])
    k = int(np.argmax(cc))
    if 0 < k < len(lags) - 1:  # refinamiento parabólico
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    else:
        frac = 0.0
    return lags[k] + frac


def shift(v, s):
    n = np.arange(v.size)
    ok = np.isfinite(v)
    out = np.interp(n + s, n[ok], v[ok], left=np.nan, right=np.nan)
    return out


def load_pair(fa, fb, curve, rng, folder=P1):
    za, va = read_curve(f"{folder}/{fa}", curve, *rng)
    zb, vb = read_curve(f"{folder}/{fb}", curve, *rng)
    z0 = max(np.nanmin(za[np.isfinite(va)]), np.nanmin(zb[np.isfinite(vb)]))
    z1 = min(np.nanmax(za[np.isfinite(va)]), np.nanmax(zb[np.isfinite(vb)]))
    zz, a = regrid(za, va, z0, z1); _, b = regrid(zb, vb, z0, z1)
    s = align(a, b)
    b = shift(b, s)
    ok = np.isfinite(a) & np.isfinite(b)
    # recorta al tramo continuo más largo
    idx = np.flatnonzero(ok)
    breaks = np.flatnonzero(np.diff(idx) > 1)
    segs = np.split(idx, breaks + 1)
    seg = max(segs, key=len)
    sl = slice(seg[0], seg[-1] + 1)
    return dict(z=zz[sl], a=a[sl], b=b[sl], shift_samples=float(s))


def seismic(well, vol="full_stack_agc"):
    f = glob.glob(f"{ROOT}/{well}_{vol}_il*.sgy")[0]
    with segyio.open(f) as s:
        return segyio.tools.cube(s).astype(float), np.asarray(s.samples) / 1000.0


def calibrated_logs(well):
    """Perfiles calibrados con VSP (ADJS) de Poseidon-2 y Kronos-1.
    Devuelve z (m MD), twt (s, 2×ADJS), DT de entrada (µs/ft), RHOB, GR."""
    if well == "Poseidon-2":
        l = lasio.read(f"{W}/Poseidon-2/logs/CP_Poseidon2_logs_depth.las", ignore_header_errors=True)
        a = l.data; iT, iDT, iDTA, iGR, iR = 1, 4, 5, 6, 8   # columnas sin mnemónico: ADJS, DT entrada, DT ajustado, GR, RHOB
    elif well == "Kronos-1":
        l = lasio.read(f"{W}/Kronos-1/logs/CP_Kronos1_Logs_depth.las", ignore_header_errors=True)
        a = l.data; iT, iDT, iDTA, iGR, iR = 1, 5, 4, 7, 9   # ADJS, DTCO:2 (entrada), DTCO:1 (ajustado), GR, RHOB
    else:
        raise ValueError(well)
    z = a[:, 0]
    clean = lambda v, lo, hi: np.where((v >= lo) & (v <= hi), v, np.nan)
    return dict(z=z, twt=2 * clean(a[:, iT], 0.001, 3.0), dt=clean(a[:, iDT], 40, 200),
                dt_adj=clean(a[:, iDTA], 40, 210), rho=clean(a[:, iR], 1.8, 3.15),
                gr=clean(a[:, iGR], 0, 400))


# ---------------------------------------------------------------------------
# Alineamiento elástico de pasadas (dynamic warping, Hale 2013)
# ---------------------------------------------------------------------------
def dynamic_warp(a, b, maxlag=30, smooth_err=15, smooth_lag_m=6.0, pre_sigma=2.0, dz=DZ):
    """Desplazamientos u[i] (muestras) tales que b(i+u[i]) ≈ a(i).

    Se calculan sobre versiones suavizadas (gaussiano σ=pre_sigma muestras) y
    estandarizadas para que el ruido no guíe la alineación; los errores se
    promedian en ventanas de `smooth_err` muestras, el camino óptimo se halla por
    programación dinámica con |Δu| ≤ 1 por muestra y luego se suaviza con una
    ventana de `smooth_lag_m` m.
    """
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    fa = gaussian_filter1d(a, pre_sigma); fb = gaussian_filter1d(b, pre_sigma)
    fa = (fa - fa.mean()) / fa.std(); fb = (fb - fb.mean()) / fb.std()
    n = a.size; lags = np.arange(-maxlag, maxlag + 1); nl = lags.size
    E = np.empty((n, nl))
    idx = np.arange(n)
    for j, l in enumerate(lags):
        k = np.clip(idx + l, 0, n - 1)
        E[:, j] = (fa - fb[k]) ** 2
    E = uniform_filter1d(E, smooth_err, axis=0, mode="nearest")
    D = np.empty_like(E); D[0] = E[0]
    for i in range(1, n):
        prev = D[i - 1]
        m = np.minimum(prev, np.minimum(np.r_[np.inf, prev[:-1]], np.r_[prev[1:], np.inf]))
        D[i] = E[i] + m
    u = np.empty(n, int); u[-1] = int(np.argmin(D[-1]))
    for i in range(n - 2, -1, -1):
        j = u[i + 1]; cand = [j]
        if j > 0: cand.append(j - 1)
        if j < nl - 1: cand.append(j + 1)
        u[i] = min(cand, key=lambda c: D[i, c])
    lag = lags[u].astype(float)
    w = max(3, int(round(smooth_lag_m / dz)) | 1)
    return uniform_filter1d(lag, w, mode="nearest")


def warp(b, u):
    """Remuestreo de b en i+u[i] con interpolación cúbica (menos suavizado que la lineal)."""
    from scipy.interpolate import CubicSpline
    n = np.arange(b.size); x = n + u
    out = CubicSpline(n, b)(x)
    out[(x < 0) | (x > b.size - 1)] = np.nan
    return out


def load_pair_warped(fa, fb, curve, rng, trim_m=5.0, folder=P1, **kw):
    d = load_pair(fa, fb, curve, rng, folder)
    a, b0 = d["a"], d["b"]
    u = dynamic_warp(a, b0, **kw)
    b = warp(b0, u)
    k = int(round(trim_m / DZ))
    sl = slice(k, a.size - k)
    ok = np.isfinite(b[sl])
    z, a, b, u = d["z"][sl][ok], a[sl][ok], b[sl][ok], u[sl][ok]
    return dict(z=z, a=a, b=b, lag=u, shift_samples=d["shift_samples"])
