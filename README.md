# Quasi-1D Nozzle (MacCormack)

Python implementation of a quasi-1D compressible nozzle solver using the explicit MacCormack predictor–corrector scheme. Produces steady distributions of pressure, density, temperature, and Mach along the nozzle and exports plots.

## Requirements
- Python 3.10+
- Install deps:
  ```bash
  pip install -r requirements.txt
  ```

## How to Run
From the repo root, either run as a module (preferred) or as a script:
```bash
# Module mode
python -m src.nozzle --n 101 --plot --outdir plots

# Script mode (import shim included)
python src/nozzle.py --n 101 --plot --outdir plots
```
Common flags:
- `--n` grid points (default 51)
- `--gamma` specific heat ratio (default 1.4)
- `--cfl` CFL number (default 0.5)
- `--tol` steady-state tolerance on max |ΔU| (default 1e-8)
- `--max-steps` safety cap on iterations (default 50000)
- `--plot` generate PNGs
- `--show` display plots interactively
- `--outdir` output directory root (default `outputs`)

## Outputs
- Data: `OUTDIR/data/steady_solution.npz` containing `x, xbar, A, rho, T, V, p, mach, dt_history`.
- Plots (if `--plot`): `OUTDIR/figs/pressure.png`, `density.png`, `temperature.png`, `mach.png`.

## Notes and Troubleshooting
- The solver guards against non-physical temperatures (T ≤ 0). If triggered, lower `--cfl` or inspect boundary conditions.
- Geometry uses dimensional x ∈ [0, 3] m with A(x) = 1 + 2.2 (x − 1.5)^2; throat area ratio is 1 at x = 1.5 m.
- For finer resolution, increase `--n` and consider reducing `--cfl` to maintain stability.

## Repo Structure
- `src/geometry.py` — area and derivative
- `src/numerics.py` — MacCormack solver and BCs
- `src/postprocess.py` — plotting utilities
- `src/nozzle.py` — CLI entry point
- `requirements.txt` — Python dependencies

