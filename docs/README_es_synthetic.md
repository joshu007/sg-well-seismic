# Filtro Savitzky-Golay en el análisis sísmica-pozo — código reproducible

| Archivo | Contenido |
|---|---|
| `sgfilter.py` | Implementación propia de SG: coeficientes por QR (exactos a ~1e-13), bordes `interp`/`mirror`/`nearest`/`constant`/`wrap`, derivadas con escala física, SG ponderado (Hann), respuesta en frecuencia, corte −3 dB, regla de ventana máxima para una banda, traza de la matriz de suavizado, SURE y GCV. |
| `synth.py` | Pozo sintético (Markov de litologías, capas log-normales, Gardner), respuesta gaussiana de herramienta, ruido estadístico/AR(1)/espurios, sismograma de incidencia normal, promedio de Backus. |
| `validate.py` | E1: validación contra coeficientes racionales exactos y SciPy. |
| `e2_freq.py` | E2: respuesta en frecuencia, comparación a igual corte, fórmula de Schafer. |
| `e3_logs.py` | E3: atenuación de ruido en GR y DT (Monte Carlo 20+40 pozos). |
| `e5_welltie.py` | E5/E6: regla de diseño para la banda sísmica, barrido de ventana, deriva t-z, ¿Vp o lentitud? |
| `e7_boundaries.py` | E7: detección de límites de capa con derivadas. |
| `e8_seismic.py` | E8: traza sísmica (vs. Butterworth y Wiener oráculo) y sección 2-D orientada a estructura. |
| `e9_edges_params.py` | E9/E10: efectos de borde y selección automática de ventana. |
| `run_all.py` | Ejecuta todo; resultados en `results/*.json`, figuras en `figs/`. |

Requisitos: Python ≥ 3.10, NumPy, SciPy, Matplotlib. `python run_all.py`.

Uso mínimo:
```python
from sgfilter import sg_filter, max_window_for_band, select_window
dz = 0.1524                                    # m
w_max = max_window_for_band(2*80/2500*dz, order=4)   # no tocar la banda sísmica (80 Hz, Vmin 2500 m/s)
w, _ = select_window(gr, order=4, windows=range(7, w_max+1, 2), criterion="gcv")
gr_s = sg_filter(gr, w, 4)                      # suavizado
dgr = sg_filter(gr, w, 4, deriv=1, delta=dz)    # derivada en API/m
```
Para aplicarlo a datos reales (p. ej. pozos del Viking Graben), sustituir `synth.logs` por la lectura de LAS (lasio) y mantener el resto.
