"""Reproduce la validación con datos reales del Poseidon 3D (R1–R7, E3b) y las Figs. 9–12.

Uso:  POSEIDON_ROOT=/ruta/a/Poseidon python run_all.py
(POSEIDON_ROOT es la carpeta con pozos/ y los subvolúmenes *_full_stack_agc_il*.sgy)
Requiere: numpy, scipy, matplotlib, lasio, segyio.  ≈ 2 min en 2 núcleos.
"""
import json, platform, subprocess, sys, time
import numpy, scipy, matplotlib, lasio
steps = ["r1_repeat.py", "r2_tie.py", "r3_traveltime.py", "r4_boundaries.py", "r5_seismic.py", "r6_sensitivity.py", "f_real.py",
         "r1b_multiwell.py", "r4b_boundaries.py", "r5b_lateral.py", "r7_misalign.py", "../e3b_calibrated.py", "f_rev.py"]
t0 = time.time()
for s in steps:
    print("==", s, flush=True)
    subprocess.run([sys.executable, s.replace("../", "")], check=True, stdout=subprocess.DEVNULL, cwd=".." if s.startswith("..") else ".")
json.dump(dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
               lasio=lasio.__version__, seconds=round(time.time() - t0, 1)), open("results/environment.json", "w"), indent=1)
print("listo en", round(time.time() - t0, 1), "s")
