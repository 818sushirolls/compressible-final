"""Post-processing utilities: primitive recovery helpers and plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import matplotlib.pyplot as plt
import numpy as np


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_distributions(
    x: np.ndarray,
    results: Dict[str, np.ndarray],
    outdir: Path | str = "outputs/figs",
    show: bool = False,
) -> Iterable[Path]:
    """
    Plot steady pressure, density, temperature, and Mach number along the nozzle.

    Parameters
    ----------
    x : np.ndarray
        Grid coordinates (meters).
    results : dict
        Contains keys 'p', 'rho', 'T', 'mach' from solver output.
    outdir : Path or str
        Directory to write PNGs.
    show : bool
        If True, also show plots interactively.

    Returns
    -------
    Iterable[Path]
        Paths of saved figures.
    """
    outdir = ensure_dir(Path(outdir))
    curves = [
        ("pressure", results["p"], "Non-dimensional pressure $\\bar{p}$"),
        ("density", results["rho"], "Non-dimensional density $\\bar{\\rho}$"),
        ("temperature", results["T"], "Non-dimensional temperature $\\bar{T}$"),
        ("mach", results["mach"], "Mach number $M$"),
    ]

    saved = []
    for name, y, ylabel in curves:
        fig, ax = plt.subplots()
        ax.plot(x, y, "-b", lw=2, label=name)
        ax.set_xlabel("Axial position x (m)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{name.capitalize()} distribution")
        ax.grid(True, which="both", ls="--", alpha=0.5)
        ax.legend()
        fname = outdir / f"{name}.png"
        fig.savefig(fname, dpi=200, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        saved.append(fname)
    return saved

