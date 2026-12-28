"""
synth.py — Modelo de tierra, perfiles de pozo y sísmica sintéticos
==================================================================

Genera un pozo sintético realista (secuencia siliciclástica-carbonática
con capas delgadas), lo convoluciona con respuestas verticales de
herramienta, añade ruido realista (estadístico, correlacionado y espurio:
cycle skips del sónico, washouts de densidad) y construye sismogramas
sintéticos con ondícula de Ricker.

Unidades: profundidad z en m (MD = TVD, pozo vertical); DT en µs/ft;
RHOB en g/cm³; GR en API; Vp en m/s; tiempo doble en s.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

FT = 0.3048
DZ = 0.5 * FT                     # 0.1524 m: muestreo estándar de perfiles
Z0, Z1 = 1800.0, 2600.0

# Litologías: (nombre, Vp media, sd Vp, GR media, sd GR, delta_rho fluido)
LITHO = {
    "lutita":       dict(vp=2750., svp=120., gr=105., sgr=8., drho=0.00),
    "arenisca_agua": dict(vp=3150., svp=130., gr=45., sgr=7., drho=0.00),
    "arenisca_gas":  dict(vp=2650., svp=100., gr=40., sgr=6., drho=-0.14),
    "caliza":       dict(vp=4300., svp=250., gr=25., sgr=5., drho=0.08),
}
NAMES = list(LITHO)
# Matriz de transición de Markov entre litologías (filas suman 1)
TRANS = np.array([[0.00, 0.60, 0.20, 0.20],
                  [0.75, 0.00, 0.15, 0.10],
                  [0.70, 0.25, 0.00, 0.05],
                  [0.80, 0.15, 0.05, 0.00]])


def earth_model(seed: int, z0=Z0, z1=Z1, dz=DZ, median_thk=2.5, sigma_thk=0.9):
    """Modelo de capas 'bloqueado' (verdad geológica a resolución infinita)."""
    rng = np.random.default_rng(seed)
    z = np.arange(z0, z1, dz)
    tops, lith = [z0], [0]
    while tops[-1] < z1:
        thk = rng.lognormal(np.log(median_thk), sigma_thk)
        thk = float(np.clip(thk, 0.30, 40.0))
        tops.append(tops[-1] + thk)
        lith.append(rng.choice(4, p=TRANS[lith[-1]]))
    tops = np.array(tops[:-1]); lith = np.array(lith[:-1])
    idx = np.searchsorted(tops, z, side="right") - 1
    vp = np.empty_like(z); gr = np.empty_like(z); drho = np.empty_like(z)
    for k in range(len(tops)):
        sel = idx == k
        if not sel.any():
            continue
        p = LITHO[NAMES[lith[k]]]
        comp = 0.35 * (tops[k] - z0)                      # compactación (m/s por m)
        v = p["vp"] + comp + rng.normal(0, p["svp"])
        g = p["gr"] + rng.normal(0, p["sgr"])
        # gradiente interno de la capa (granodecreciente / -creciente)
        zz = (z[sel] - z[sel].mean())
        vp[sel] = v + rng.normal(0, 4.0) * zz
        gr[sel] = g + rng.normal(0, 1.5) * zz
        drho[sel] = p["drho"]
    rho = 0.31 * vp ** 0.25 + drho                        # Gardner (1974) a=0.31, b=0.25
    dt = 1e6 * FT / vp                                    # µs/ft
    bounds = tops[1:]
    return dict(z=z, vp=vp, rho=rho, dt=dt, gr=gr, lith=lith[idx], tops=tops,
                bounds=bounds, bed_lith=lith)


def tool_response(prop: np.ndarray, fwhm_m: float, dz=DZ) -> np.ndarray:
    """Respuesta vertical gaussiana de la herramienta (FWHM en m)."""
    sigma = fwhm_m / (2 * np.sqrt(2 * np.log(2))) / dz
    return gaussian_filter1d(prop, sigma, mode="nearest")


def ar1(n, phi, sd, rng):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    out = np.empty(n); out[0] = rng.normal(0, sd)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def logs(em: dict, seed: int, noise: float = 1.0, spikes: bool = True):
    """Perfiles medidos: verdad de herramienta (sin ruido) y perfil ruidoso.

    noise escala todas las amplitudes de ruido (1.0 = nivel nominal).
    Nominal: GR estadístico sd = 0.6*sqrt(GR) API; DT blanco 1.5 µs/ft +
    AR(1) (phi=0.8, sd 1.0 µs/ft); RHOB blanco 0.018 g/cm³ + AR(1) 0.01.
    Espurios: cycle skips en DT (+10..+30 µs/ft, 1-4 muestras, ~1 cada 60 m)
    y washouts en RHOB (−0.10..−0.30 g/cm³, 2-15 muestras, ~1 cada 120 m).
    """
    rng = np.random.default_rng(10_000 + seed)
    n = em["z"].size
    true = dict(gr=tool_response(em["gr"], 0.60),
                dt=tool_response(em["dt"], 0.61),
                rho=tool_response(em["rho"], 0.45))
    obs = dict(gr=true["gr"] + noise * rng.normal(0, 0.6 * np.sqrt(np.maximum(true["gr"], 1)), n),
               dt=true["dt"] + noise * (rng.normal(0, 1.5, n) + ar1(n, 0.8, 1.0, rng)),
               rho=true["rho"] + noise * (rng.normal(0, 0.018, n) + ar1(n, 0.8, 0.01, rng)))
    spk = np.zeros(n, bool)
    if spikes:
        L = em["z"][-1] - em["z"][0]
        for _ in range(rng.poisson(L / 60)):
            i = rng.integers(0, n - 5); w = rng.integers(1, 5)
            obs["dt"][i:i + w] += rng.uniform(10, 30); spk[i:i + w] = True
        for _ in range(rng.poisson(L / 120)):
            i = rng.integers(0, n - 16); w = rng.integers(2, 16)
            obs["rho"][i:i + w] -= rng.uniform(0.10, 0.30); spk[i:i + w] = True
    return true, obs, spk


# ---------------------------------------------------------------------------
# Sísmica
# ---------------------------------------------------------------------------
def ricker(f0: float, dt: float, length: float = 0.256):
    t = np.arange(-length / 2, length / 2 + dt / 2, dt)
    a = (np.pi * f0 * t) ** 2
    return t, (1 - 2 * a) * np.exp(-a)


def twt_from_dt(dt_usft: np.ndarray, dz=DZ, t0=0.0):
    """Tiempo doble (s) integrando la lentitud del sónico."""
    slow = dt_usft * 1e-6 / FT                            # s/m
    return t0 + 2 * np.concatenate([[0.0], np.cumsum(0.5 * (slow[1:] + slow[:-1]) * dz)])


def synthetic(dt_usft, rho, f0=30.0, dt_s=0.001, z_t0=None, t_axis=None, dz=DZ):
    """Sismograma sintético de incidencia normal en tiempo doble.

    AI se remuestrea a dt_s con promedio en ventana (antialias por
    integración de la curva de impedancia sobre cada intervalo de tiempo).
    Devuelve (t, traza, reflectividad, AI_t).
    """
    vp = 1e6 * FT / dt_usft
    ai = rho * vp / 1000.0                                # km/s · g/cm³
    t_log = twt_from_dt(dt_usft, dz)
    if t_axis is None:
        t_axis = np.arange(0.0, t_log[-1], dt_s)
    # promedio de AI en cada celda temporal (integral acumulada)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (ai[1:] + ai[:-1]) * np.diff(t_log))])
    edges = np.concatenate([t_axis - dt_s / 2, [t_axis[-1] + dt_s / 2]])
    edges = np.clip(edges, t_log[0], t_log[-1])
    c = np.interp(edges, t_log, cum)
    width = np.maximum(np.diff(edges), 1e-12)
    ai_t = np.diff(c) / width
    valid = np.diff(edges) > 0.5 * dt_s
    ai_t = np.where(valid, ai_t, np.nan)
    ai_f = np.where(np.isnan(ai_t), np.nanmean(ai_t), ai_t)
    r = np.zeros_like(ai_f)
    r[1:] = (ai_f[1:] - ai_f[:-1]) / (ai_f[1:] + ai_f[:-1])
    r[~valid] = 0.0; r[np.roll(~valid, 1)] = 0.0
    _, w = ricker(f0, dt_s)
    trace = np.convolve(r, w, mode="same")
    return t_axis, trace, r, ai_t


def backus_vp(vp, rho, L_m: float, dz=DZ):
    """Promedio de Backus (1962) para Vp vertical en capas isótropas.

    M_eff = < 1/(rho Vp^2) >^-1 ; rho_eff = <rho> ; promedio con caja de L_m.
    """
    from scipy.ndimage import uniform_filter1d
    n = max(1, int(round(L_m / dz)) | 1)
    inv_m = uniform_filter1d(1.0 / (rho * vp ** 2), n, mode="nearest")
    rho_e = uniform_filter1d(rho, n, mode="nearest")
    return np.sqrt(1.0 / (inv_m * rho_e))
