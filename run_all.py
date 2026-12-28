"""Reproduce todos los experimentos y figuras (≈2 min en 2 núcleos)."""
import json, platform, subprocess, sys, time
import numpy, scipy, matplotlib
steps = ["validate.py", "e2_freq.py", "e3_logs.py", "e5_welltie.py", "e7_boundaries.py", "e8_seismic.py", "e9_edges_params.py", "e8c_dip.py"]
t0 = time.time()
for s in steps:
    print(f"== {s}", flush=True)
    subprocess.run([sys.executable, s], check=True, stdout=subprocess.DEVNULL)
json.dump(dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
               matplotlib=matplotlib.__version__, platform=platform.platform(), seconds=round(time.time() - t0, 1)),
          open("results/environment.json", "w"), indent=1)
print("listo en", round(time.time() - t0, 1), "s")
