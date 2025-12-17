"""Nozzle geometry definitions in dimensional x (meters)."""

import numpy as np


def area(x: np.ndarray) -> np.ndarray:
    """
    Area distribution A(x) = 1 + 2.2 (x - 1.5)^2 for 0 < x < 3 m.
    For the given parabola the throat area at x=1.5 m is 1, so A is
    already an area ratio relative to the throat.
    """
    return 1.0 + 2.2 * (x - 1.5) ** 2


def darea_dx(x: np.ndarray) -> np.ndarray:
    """
    Derivative dA/dx from A(x) = 1 + 2.2 (x - 1.5)^2.
    Analytic derivative: dA/dx = 4.4 (x - 1.5).
    """
    return 4.4 * (x - 1.5)

