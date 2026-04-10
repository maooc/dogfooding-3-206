from typing import Callable
import math


def _simpson(f: Callable[[float], float], a: float, b: float) -> float:
    c = (a + b) / 2
    h = b - a
    return h * (f(a) + 4 * f(c) + f(b)) / 6


def _adaptive_simpson(f: Callable[[float], float], a: float, b: float,
                      eps: float, S: float, depth: int, max_depth: int) -> float:
    c = (a + b) / 2
    S_left = _simpson(f, a, c)
    S_right = _simpson(f, c, b)
    S_total = S_left + S_right

    if depth >= max_depth:
        return S_total

    if abs(S_total - S) <= 15 * eps:
        return S_total + (S_total - S) / 15

    return (_adaptive_simpson(f, a, c, eps / 2, S_left, depth + 1, max_depth) +
            _adaptive_simpson(f, c, b, eps / 2, S_right, depth + 1, max_depth))


def adaptive_simpson(f: Callable[[float], float], a: float, b: float,
                     eps: float = 1e-10, max_depth: int = 50) -> float:
    """
    Compute the definite integral of f from a to b using adaptive Simpson's rule.

    Parameters
    ----------
    f : callable
        The function to integrate. Should take a single float argument and return a float.
    a : float
        The lower limit of integration.
    b : float
        The upper limit of integration.
    eps : float, optional
        The desired accuracy. Default is 1e-10.
    max_depth : int, optional
        The maximum recursion depth. Default is 50.

    Returns
    -------
    float
        The approximate value of the integral.

    Examples
    --------
    >>> import math
    >>> result = adaptive_simpson(math.sin, 0, math.pi)
    >>> abs(result - 2) < 1e-8
    True
    """
    S = _simpson(f, a, b)
    return _adaptive_simpson(f, a, b, eps, S, 0, max_depth)
