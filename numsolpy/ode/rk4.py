from typing import Callable, Union, List
import math

Vector = Union[float, List[float]]


def _rk4_step(f: Callable[[float, Vector], Vector], t: float, y: Vector, h: float) -> Vector:
    if isinstance(y, (int, float)):
        k1 = h * f(t, y)
        k2 = h * f(t + h / 2, y + k1 / 2)
        k3 = h * f(t + h / 2, y + k2 / 2)
        k4 = h * f(t + h, y + k3)
        return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6
    else:
        n = len(y)
        k1 = [h * fi for fi in f(t, y)]
        k2 = [h * fi for fi in f(t + h / 2, [y[i] + k1[i] / 2 for i in range(n)])]
        k3 = [h * fi for fi in f(t + h / 2, [y[i] + k2[i] / 2 for i in range(n)])]
        k4 = [h * fi for fi in f(t + h, [y[i] + k3[i] for i in range(n)])]
        return [y[i] + (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(n)]


def rk4(f: Callable[[float, Vector], Vector], t0: float, y0: Vector,
        t_end: float, h: float = 0.01) -> tuple[List[float], List[Vector]]:
    """
    Solve the ODE dy/dt = f(t, y) using the classical 4th-order Runge-Kutta method.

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
    h : float, optional
        Step size. Default is 0.01.

    Returns
    -------
    tuple
        (t_values, y_values) where t_values is a list of times, and y_values
        is a list of corresponding solutions.

    Examples
    --------
    >>> def exponential(t, y):
    ...     return y
    >>> t, y = rk4(exponential, 0, 1, 1, h=0.1)
    >>> abs(y[-1] - math.exp(1)) < 1e-5
    True
    """
    t = t0
    y = y0
    t_values = [t]
    y_values = [y]

    while t < t_end - 1e-12:
        if t + h > t_end:
            h = t_end - t
        y = _rk4_step(f, t, y, h)
        t += h
        t_values.append(t)
        y_values.append(y)

    return t_values, y_values
