"""MacCormack solver for quasi-1D isentropic nozzle flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .geometry import area, darea_dx


@dataclass
class SolverConfig:
    gamma: float = 1.4
    n_points: int = 51
    length: float = 3.0  # physical length (meters)
    cfl: float = 0.5
    max_steps: int = 50_000
    tol: float = 1e-8
    output_interval: int = 500  # can be used for debug/monitoring


def initial_conditions(x: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return rho, T, V initialized per task guide using dimensional x ∈ [0,3] m."""
    rho = 1.0 - 0.3146 * x
    T = 1.0 - 0.2314 * x
    V = (0.1 + 1.09 * x) * np.sqrt(T)
    return rho, T, V


def build_conservative(rho: np.ndarray, T: np.ndarray, V: np.ndarray, A: np.ndarray, gamma: float) -> np.ndarray:
    """Assemble conservative vector U from primitives."""
    E = T / (gamma * (gamma - 1.0)) + 0.5 * V**2
    U = np.zeros((rho.size, 3))
    U[:, 0] = rho * A
    U[:, 1] = rho * V * A
    U[:, 2] = rho * E * A
    return U


def recover_primitives(U: np.ndarray, A: np.ndarray, gamma: float) -> Dict[str, np.ndarray]:
    """Recover primitive variables and auxiliaries from conservative vector."""
    rho = U[:, 0] / A
    V = U[:, 1] / U[:, 0]
    E = U[:, 2] / U[:, 0]
    T = gamma * (gamma - 1.0) * (E - 0.5 * V**2)
    if np.any(T <= 0.0):
        Tmin = float(T.min())
        raise ValueError(
            f"Non-physical temperature encountered (min {Tmin:.3e}). "
            "Reduce CFL or revisit boundary conditions."
        )
    p = rho * T
    a = np.sqrt(T)
    mach = V / a
    return {"rho": rho, "V": V, "E": E, "T": T, "p": p, "a": a, "mach": mach}


def flux(prims: Dict[str, np.ndarray], A: np.ndarray, gamma: float) -> np.ndarray:
    """Compute flux vector F at each node."""
    rho, V, p = prims["rho"], prims["V"], prims["p"]
    E = prims["E"]
    F = np.zeros((rho.size, 3))
    F[:, 0] = rho * V * A
    F[:, 1] = (rho * V**2 + p / gamma) * A
    F[:, 2] = V * (rho * E + p / gamma) * A
    return F


def source(prims: Dict[str, np.ndarray], dAdx: np.ndarray, gamma: float) -> np.ndarray:
    """Compute source vector J at each node."""
    p = prims["p"]
    J = np.zeros((p.size, 3))
    J[:, 1] = (p / gamma) * dAdx
    return J


def apply_boundary_conditions(U: np.ndarray, A: np.ndarray, gamma: float) -> None:
    """
    In-place enforcement of boundary conditions on U.
    Uses second-order extrapolation for velocity at inlet and all primitives at exit.
    """
    prims = recover_primitives(U, A, gamma)
    V = prims["V"]
    rho = prims["rho"]
    T = prims["T"]

    # Inlet: fixed rho, T; extrapolated V
    V0 = 2.0 * V[1] - V[2]
    rho0 = 1.0
    T0 = 1.0
    E0 = T0 / (gamma * (gamma - 1.0)) + 0.5 * V0**2
    U[0, 0] = rho0 * A[0]
    U[0, 1] = rho0 * V0 * A[0]
    U[0, 2] = rho0 * E0 * A[0]

    # Exit: extrapolated rho, V, T
    rho_out = 2.0 * rho[-2] - rho[-3]
    V_out = 2.0 * V[-2] - V[-3]
    T_out = 2.0 * T[-2] - T[-3]
    E_out = T_out / (gamma * (gamma - 1.0)) + 0.5 * V_out**2
    U[-1, 0] = rho_out * A[-1]
    U[-1, 1] = rho_out * V_out * A[-1]
    U[-1, 2] = rho_out * E_out * A[-1]


def choose_dt(prims: Dict[str, np.ndarray], dx: float, cfl: float) -> float:
    """CFL time step."""
    wavespeed = np.abs(prims["V"]) + prims["a"]
    return cfl * dx / np.max(wavespeed)


def step_maccormack(
    U: np.ndarray, A: np.ndarray, dAdx: np.ndarray, dx: float, config: SolverConfig
) -> Tuple[np.ndarray, float]:
    """Perform one MacCormack step and return new U and dt used."""
    prims = recover_primitives(U, A, config.gamma)
    F = flux(prims, A, config.gamma)
    J = source(prims, dAdx, config.gamma)

    dt = choose_dt(prims, dx, config.cfl)
    dt_dx = dt / dx

    # Predictor (forward difference)
    U_star = U.copy()
    U_star[1:-1] = (
        U[1:-1]
        - dt_dx * (F[2:] - F[1:-1])
        + dt * J[1:-1]
    )
    apply_boundary_conditions(U_star, A, config.gamma)

    prims_star = recover_primitives(U_star, A, config.gamma)
    F_star = flux(prims_star, A, config.gamma)
    J_star = source(prims_star, dAdx, config.gamma)

    # Corrector (backward difference and average)
    U_new = U.copy()
    U_new[1:-1] = 0.5 * (
        U[1:-1]
        + U_star[1:-1]
        - dt_dx * (F_star[1:-1] - F_star[:-2])
        + dt * J_star[1:-1]
    )
    apply_boundary_conditions(U_new, A, config.gamma)

    return U_new, dt


def solve(config: SolverConfig) -> Dict[str, np.ndarray]:
    """
    Time-march to steady state. Returns dictionary with steady conservative
    variables, primitives, geometry, and time history of dt.
    """
    N = config.n_points
    x = np.linspace(0.0, config.length, N)
    dx = x[1] - x[0]
    A = area(x)
    dAdx = darea_dx(x)

    rho0, T0, V0 = initial_conditions(x, config.gamma)
    U = build_conservative(rho0, T0, V0, A, config.gamma)
    apply_boundary_conditions(U, A, config.gamma)

    dt_history = []
    for step in range(config.max_steps):
        U_new, dt = step_maccormack(U, A, dAdx, dx, config)
        change = np.max(np.abs(U_new - U))
        U = U_new
        dt_history.append(dt)
        if change < config.tol:
            break

    prims = recover_primitives(U, A, config.gamma)
    return {
        "x": x,
        "xbar": x / config.length,
        "A": A,
        "dAdx": dAdx,
        "U": U,
        "rho": prims["rho"],
        "T": prims["T"],
        "V": prims["V"],
        "E": prims["E"],
        "p": prims["p"],
        "mach": prims["mach"],
        "dt_history": np.asarray(dt_history),
    }

