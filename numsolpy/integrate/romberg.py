"""Romberg integration for numerical integration.

Romberg integration uses Richardson extrapolation on the trapezoidal
rule to achieve high accuracy. It builds a table of increasingly
accurate estimates by combining results from different step sizes.
"""

from typing import Callable

import numpy as np


def romberg(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_iter: int = 20
) -> float:
    """Compute definite integral using Romberg integration.

    Romberg integration applies Richardson extrapolation to the trapezoidal
    rule, producing increasingly accurate estimates. The method builds a
    triangular table where each entry R[i,j] is an estimate using 2^i
    trapezoids and j levels of extrapolation.

    Args:
        f: The function to integrate. Must be sufficiently smooth.
        a: Lower limit of integration.
        b: Upper limit of integration.
        tol: Desired absolute tolerance for convergence. Defaults to 1e-10.
        max_iter: Maximum number of iterations (levels of refinement).
            Defaults to 20.

    Returns:
        Approximation of the definite integral of f from a to b.

    Raises:
        ValueError: If max_iter is not positive.

    Examples:
        >>> import numpy as np
        >>> result = romberg(np.sin, 0, np.pi)
        >>> abs(result - 2.0) < 1e-8
        True
    """
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    r = np.zeros((max_iter, max_iter))
    h = b - a

    r[0, 0] = h * (f(a) + f(b)) / 2.0

    for i in range(1, max_iter):
        h = h / 2.0
        n = 2 ** (i - 1)

        sum_val = 0.0
        for k in range(1, n + 1):
            sum_val += f(a + (2 * k - 1) * h)

        r[i, 0] = r[i - 1, 0] / 2.0 + h * sum_val

        for j in range(1, i + 1):
            factor = 4 ** j
            r[i, j] = (factor * r[i, j - 1] - r[i - 1, j - 1]) / (factor - 1)

        if i >= 2 and abs(r[i, i] - r[i - 1, i - 1]) < tol:
            return r[i, i]

    return r[max_iter - 1, max_iter - 1]
