# Validación del filtro Savitzky-Golay con datos reales — Poseidon 3D

| Archivo | Experimento | Datos |
|---|---|---|
| `pdata.py` | Lectura de LAS/SEG-Y, alineamiento elástico de pasadas (dynamic warping) | — |
| `r1_repeat.py` | R1: ruido en perfiles con pasadas independientes (principal vs. repetida, y entre corridas) | Poseidon-1: GR, HSGR, HROM, DTCO, DTSM |
| `r2_tie.py` | R2: amarre ciego con la sísmica real según el procesamiento de DT/RHOB; regla de ventana con el espectro real | Poseidon-2, Kronos-1, full stack AGC |
| `r3_traveltime.py` | R3: sesgo de tiempo de tránsito al suavizar Vp vs. DT vs. Backus | Poseidon-2, Kronos-1 |
| `r4_boundaries.py` | R4: reproducibilidad de límites detectados con derivadas | Poseidon-1 (pares de pasadas) |
| `r5_seismic.py` | R5: filtrado temporal (espectros S/N de trazas vecinas) y lateral (traza excluida) | 4 subvolúmenes 61×61 |
| `r6_sensitivity.py` | R6: sensibilidad de la regla de ventana (Ec. 6) a tolerancia, umbral espectral y V_min | Poseidon-2, Kronos-1 |
| `f_real.py` | Figuras 9–11 | resultados JSON |
| `run_all.py` | Ejecuta todo | |

Dependencias del directorio padre: `sgfilter.py` (implementación SG), `synth.py` (Backus), `style.py`.
Ejecutar desde esta carpeta: `python run_all.py` (encuentra los datos en `../../`; o fije `POSEIDON_ROOT`).
