"""Run MacCormack solver for quasi-1D nozzle and optionally plot results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Support both package (`python -m src.nozzle`) and script (`python src/nozzle.py`) execution
try:  # pragma: no cover - import shim
    from .numerics import SolverConfig, solve
    from .postprocess import plot_distributions
except ImportError:  # pragma: no cover
    import sys
    from pathlib import Path as _Path

    ROOT = _Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from src.numerics import SolverConfig, solve  # type: ignore
    from src.postprocess import plot_distributions  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quasi-1D nozzle MacCormack solver")
    parser.add_argument("--n", type=int, default=51, help="Number of grid points")
    parser.add_argument("--gamma", type=float, default=1.4, help="Specific heat ratio")
    parser.add_argument("--cfl", type=float, default=0.5, help="CFL number")
    parser.add_argument("--tol", type=float, default=1e-8, help="Steady-state tolerance")
    parser.add_argument("--max-steps", type=int, default=50_000, help="Maximum time steps")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output directory root")
    parser.add_argument("--plot", action="store_true", help="Generate plots")
    parser.add_argument("--show", action="store_true", help="Show plots interactively")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SolverConfig(
        gamma=args.gamma,
        n_points=args.n,
        cfl=args.cfl,
        tol=args.tol,
        max_steps=args.max_steps,
    )
    results = solve(cfg)
    outdir = Path(args.outdir)

    # Save steady fields for later use
    data_dir = outdir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_dir / "steady_solution.npz",
        x=results["x"],
        xbar=results["xbar"],
        A=results["A"],
        rho=results["rho"],
        T=results["T"],
        V=results["V"],
        p=results["p"],
        mach=results["mach"],
        dt_history=results["dt_history"],
    )

    if args.plot:
        figs_dir = outdir / "figs"
        plot_distributions(results["x"], results, outdir=figs_dir, show=args.show)

    print(f"Converged fields saved to {data_dir/'steady_solution.npz'}")
    if args.plot:
        print(f"Plots saved to {outdir/'figs'}")


if __name__ == "__main__":
    main()

