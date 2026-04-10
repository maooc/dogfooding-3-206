"""Adaptive Simpson's rule for numerical integration.

The adaptive Simpson's rule recursively subdivides intervals to achieve
desired accuracy, concentrating computational effort where the integrand
varies most rapidly.
"""

from typing import Callable

import numpy as np


def _simpson_rule(
    f: Callable[[float], float],
    a: float,
    b: float,
    fa: float,
    fb: float,
    fm: float
) -> float:
    """Apply Simpson's rule on interval [a, b].

    Args:
        f: The function to integrate.
        a: Left endpoint of interval.
        b: Right endpoint of interval.
        fa: Function value at a.
        fb: Function value at b.
        fm: Function value at midpoint (a+b)/2.

    Returns:
        Simpson's rule approximation of the integral.
    """
    return (b - a) / 6.0 * (fa + 4.0 * fm + fb)


def _adaptive_simpson_recursive(
    f: Callable[[float], float],
    a: float,
    b: float,
    fa: float,
    fb: float,
    fm: float,
    whole: float,
    tol: float,
    depth: int,
    max_depth: int
) -> float:
    """Recursively apply adaptive Simpson's rule.

    Args:
        f: The function to integrate.
        a: Left endpoint of current interval.
        b: Right endpoint of current interval.
        fa: Function value at a.
        fb: Function value at b.
        fm: Function value at midpoint.
        whole: Simpson's rule estimate for current interval.
        tol: Tolerance for stopping criterion.
        depth: Current recursion depth.
        max_depth: Maximum recursion depth.

    Returns:
        Adaptive Simpson's rule approximation.
    """
    m = (a + b) / 2.0
    lm = (a + m) / 2.0
    rm = (m + b) / 2.0

    flm = f(lm)
    frm = f(rm)

    left = _simpson_rule(f, a, m, fa, fm, flm)
    right = _simpson_rule(f, m, b, fm, fb, frm)
    delta = left + right - whole

    if depth >= max_depth or abs(delta) <= 15.0 * tol:
        return left + right + delta / 15.0

    return (
        _adaptive_simpson_recursive(
            f, a, m, fa, fm, flm, left, tol / 2.0, depth + 1, max_depth
        )
        + _adaptive_simpson_recursive(
            f, m, b, fm, fb, frm, right, tol / 2.0, depth + 1, max_depth
        )
    )


def adaptive_simpson(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_depth: int = 50
) -> float:
    """Compute definite integral using adaptive Simpson's rule.

    This method adaptively subdivides the integration interval to achieve
    the desired accuracy. It uses the error estimate from comparing
    Simpson's rule on the whole interval with the sum of Simpson's rule
    on two subintervals.

    Args:
        f: The function to integrate. Must be a continuous function.
        a: Lower limit of integration.
        b: Upper limit of integration.
        tol: Desired absolute tolerance for the result. Defaults to 1e-10.
        max_depth: Maximum recursion depth. Defaults to 50.

    Returns:
        Approximation of the definite integral of f from a to b.

    Raises:
        ValueError: If max_depth is not positive.

    Examples:
        >>> import numpy as np
        >>> result = adaptive_simpson(np.sin, 0, np.pi)
        >>> abs(result - 2.0) < 1e-8
        True
    """
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")

    fa = f(a)
    fb = f(b)
    m = (a + b) / 2.0
    fm = f(m)
    whole = _simpson_rule(f, a, b, fa, fb, fm)

    return _adaptive_simpson_recursive(f, a, b, fa, fb, fm, whole, tol, 0, max_depth)
