from typing import Callable
import math


def _trapezoidal(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    h = (b - a) / n
    result = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        result += f(a + i * h)
    return h * result


def romberg(f: Callable[[float], float], a: float, b: float,
            max_iter: int = 20, eps: float = 1e-10) -> float:
    """
    Compute the definite integral of f from a to b using Romberg integration.

    Parameters
    ----------
    f : callable
        The function to integrate. Should take a single float argument and return a float.
    a : float
        The lower limit of integration.
    b : float
        The upper limit of integration.
    max_iter : int, optional
        The maximum number of iterations. Default is 20.
    eps : float, optional
        The desired accuracy. Default is 1e-10.

    Returns
    -------
    float
        The approximate value of the integral.

    Examples
    --------
    >>> import math
    >>> result = romberg(math.sin, 0, math.pi)
    >>> abs(result - 2) < 1e-10
    True
    """
    R = [[0.0] * (max_iter + 1) for _ in range(max_iter + 1)]

    n = 1
    R[0][0] = _trapezoidal(f, a, b, n)

    for i in range(1, max_iter + 1):
        n *= 2
        R[i][0] = _trapezoidal(f, a, b, n)

        for j in range(1, i + 1):
            R[i][j] = (4 ** j * R[i][j - 1] - R[i - 1][j - 1]) / (4 ** j - 1)

        if abs(R[i][i] - R[i - 1][i - 1]) < eps:
            return R[i][i]

    return R[max_iter][max_iter]
