# sg-well-seismic

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25728497.svg)](https://doi.org/10.5281/zenodo.25728497)

Reproducible code for the article **"Savitzky–Golay filtering in well-to-seismic analysis: Synthetic benchmarks and truth-free validation with repeat logs and open seismic data at Poseidon, Browse Basin"** (J. A. Teruya, submitted to *Geophysics*).

The repository contains:

- a validated Savitzky–Golay (SG) implementation (`sgfilter.py`);
- the synthetic benchmarks E1–E10, E3b and E8c (no external data needed);
- the real-data experiments R1–R7 on the open Poseidon 3D survey and NOPIMS wells;
- the pipeline twin that tests the repeat-pass estimator for bias, and a minimal reproducible example of the loss of accuracy of `scipy.signal.savgol_coeffs` at high polynomial orders.

Every number in the article is written by these scripts to `results/*.json` and `poseidon/results/*.json` (included in the repository).

## Installation

```bash
git clone https://github.com/joshu007/sg-well-seismic.git
cd sg-well-seismic
python -m pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, lasio 0.32 and segyio 1.9.14.

## Quick use

```python
import numpy as np
from sgfilter import sg_filter, max_window_for_band, select_window

dz = 0.1524                                   # log sample interval (m)
y  = sg_filter(gr, window=11, order=4)        # smoothing
d  = sg_filter(gr, 21, 4, deriv=1, delta=dz)  # zero-phase derivative (API/m)

# largest window that keeps |H| >= 0.99 up to the seismic band (equation 6):
f_norm = 2 * 80.0 * dz / 2500.0               # 2 f_max dz / V_min
w = max_window_for_band(f_norm, order=4)

# automatic window by SURE or GCV
w_sure, _ = select_window(gr, 4, range(7, 152, 4), "sure")
```

## Synthetic benchmarks (no data needed)

```bash
python run_all.py        # about 4 min on two cores
```

| Script | Experiment |
|---|---|
| `validate.py` | E1: validation against exact rational coefficients and SciPy |
| `e2_freq.py` | E2: frequency response, Schafer cutoff approximation |
| `e3_logs.py` | E3: log noise attenuation, 20 calibration + 40 test wells |
| `e5_welltie.py` | E5/E6: seismic-band window rule, synthetic tie, smoothing V<sub>P</sub> vs. slowness |
| `e7_boundaries.py` | E7: bed-boundary detection with derivatives |
| `e8_seismic.py` | E8: seismic trace and 2-D section |
| `e8c_dip.py` | E8c: lateral kernels (mean, Gaussian, SG) at constant time and along dip |
| `e9_edges_params.py` | E9/E10: edge effects and automatic window selection |
| `tools/mre_scipy_savgol.py` | SciPy accuracy reproducer |

Support modules: `synth.py` (synthetic wells and seismograms), `style.py` (figure style).

## Real data (Poseidon 3D, Browse Basin)

The data are open but are not redistributed here.

- **Seismic:** Poseidon 3D survey (TGS), CC BY 4.0, from the Registry of Open Data on AWS (<https://registry.opendata.aws/tgs-opendata-poseidon>). The scripts use 61 × 61-trace full-stack AGC subvolumes around each well.
- **Wells:** NOPIMS (<https://nopims.dmp.wa.gov.au/nopims>).

Put the data in `data/Poseidon/` (or anywhere, and set `POSEIDON_ROOT`) with this layout:

```
Poseidon/
├── Poseidon-1_full_stack_agc_il3150-3210_xl2307-2367.sgy
├── Poseidon-2_full_stack_agc_il2826-2886_xl2254-2314.sgy
├── Kronos-1_full_stack_agc_il2380-2440_xl2640-2700.sgy
├── Boreas-1_full_stack_agc_il2962-3022_xl2173-2233.sgy
└── pozos/
    ├── Poseidon-1/logs/   Poseidon-1_Suite{1,2}_Run*_*_{ML,RL}.las
    ├── Poseidon-2/logs/   CP_Poseidon2_logs_depth.las, ConocoPhillips_Poseidon-2_Suite2_Run{5,6,7}_*.las
    └── Kronos-1/logs/     CP_Kronos1_Logs_depth.las, Run {1,2,3} * Main Pass *.las
```

The exact file names are listed in `poseidon/pdata.py` and `poseidon/r1b_multiwell.py`. Then run:

```bash
cd poseidon
POSEIDON_ROOT=/path/to/Poseidon python run_all.py    # about 3 min
```

| Script | Experiment |
|---|---|
| `pdata.py` | LAS/SEG-Y loading, bulk alignment and dynamic warping of passes |
| `r1_repeat.py` | R1: repeat-pass validation at Poseidon-1 (GR, density, sonic) |
| `r1b_multiwell.py` | R1: nine inter-run GR pairs in Poseidon-1, Poseidon-2 and Kronos-1 |
| `r7_misalign.py` | R7: residual misalignment, gradient test and pipeline twins |
| `../e3b_calibrated.py` | E3b: synthetic benchmark calibrated to the measured spectra |
| `r2_tie.py` | R2: blind well tie with null distribution |
| `r3_traveltime.py` | R3: travel-time bias of smoothing V<sub>P</sub> |
| `r4_boundaries.py`, `r4b_boundaries.py` | R4: boundary reproducibility (three wells, paired CIs) |
| `r5_seismic.py`, `r5b_lateral.py` | R5: temporal filtering bound; cross-fitted dip-steered trace prediction |
| `r6_sensitivity.py` | R6: sensitivity of the window rule |
| `f_real.py`, `f_rev.py` | Figures |

All random draws use fixed seeds, so the JSON results are reproduced exactly.

## Notes

- Source comments are partly in Spanish; the original Spanish READMEs are in `docs/`.
- Figures are written to `figs/` and `poseidon/figs/` and are not versioned.

## Citation

See `CITATION.cff`. Until the article is published, please cite the archived code:

> Teruya, J. A., 2026, sg-well-seismic: Code for Savitzky–Golay filtering in well-to-seismic analysis, version 1.0.0: Zenodo, doi: [10.5281/zenodo.25728497](https://doi.org/10.5281/zenodo.25728497).

## License

MIT (see `LICENSE`). The Poseidon data are © TGS under CC BY 4.0; well data are subject to NOPIMS terms.
