from typing import Callable, Union, List
import math

Vector = Union[float, List[float]]

_RK45_A = [
    [0],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]
]

_RK45_B = [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0]
_RK45_BSTAR = [5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]
_RK45_C = [0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1]


def _add_vec(a: Vector, b: Vector, scale: float = 1.0) -> Vector:
    if isinstance(a, (int, float)):
        return a + scale * b
    return [a[i] + scale * b[i] for i in range(len(a))]


def _norm(a: Vector) -> float:
    if isinstance(a, (int, float)):
        return abs(a)
    return math.sqrt(sum(x * x for x in a))


def _rk45_step(f: Callable[[float, Vector], Vector], t: float, y: Vector, h: float):
    k = []
    for i in range(7):
        yi = y
        for j in range(i):
            yi = _add_vec(yi, k[j], _RK45_A[i][j] * h)
        ki = f(t + _RK45_C[i] * h, yi)
        k.append(ki)

    y4 = y
    y5 = y
    for i in range(7):
        y4 = _add_vec(y4, k[i], _RK45_B[i] * h)
        y5 = _add_vec(y5, k[i], _RK45_BSTAR[i] * h)

    error = _norm(_add_vec(y4, y5, -1))
    return y4, error


def ode_adaptive(f: Callable[[float, Vector], Vector], t0: float, y0: Vector,
                 t_end: float, eps: float = 1e-8, h0: float = 0.01,
                 max_step: float = 0.1, min_step: float = 1e-10) -> tuple[List[float], List[Vector]]:
    """
    Solve the ODE dy/dt = f(t, y) using adaptive step size Runge-Kutta-Fehlberg method (RK45).

    Parameters
    ----------
    f : callable
        The right-hand side of the ODE system. Should take (t, y) where t is a float
        and y is either a float or a list of floats. Returns the derivative dy/dt.
    t0 : float
        Initial time.
    y0 : float or list of float
        Initial value(s) at t0.
    t_end : float
        Final time.
    eps : float, optional
        The desired accuracy. Default is 1e-8.
    h0 : float, optional
        Initial step size. Default is 0.01.
    max_step : float, optional
        Maximum allowed step size. Default is 0.1.
    min_step : float, optional
        Minimum allowed step size. Default is 1e-10.

    Returns
    -------
    tuple
        (t_values, y_values) where t_values is a list of times, and y_values
        is a list of corresponding solutions.

    Examples
    --------
    >>> import math
    >>> def exponential(t, y):
    ...     return y
    >>> t, y = ode_adaptive(exponential, 0, 1, 1, eps=1e-10)
    >>> abs(y[-1] - math.exp(1)) < 1e-8
    True
    """
    t = t0
    y = y0
    h = h0
    t_values = [t]
    y_values = [y]
    safety = 0.9

    while t < t_end - 1e-12:
        if t + h > t_end:
            h = t_end - t

        y_new, error = _rk45_step(f, t, y, h)

        if error < eps:
            t = t + h
            y = y_new
            t_values.append(t)
            y_values.append(y)

        if error > 0:
            h_opt = h * (eps / error) ** 0.25
            h = min(max_step, max(min_step, safety * h_opt))
        else:
            h = min(max_step, 2 * h)

        if h < min_step and error > eps:
            raise RuntimeError(f"Step size fell below minimum at t={t}")

    return t_values, y_values
