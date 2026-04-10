"""Runge-Kutta methods for solving ODEs.

This module implements:
- Classic fourth-order Runge-Kutta method (RK4)
- Adaptive step-size Runge-Kutta-Fehlberg method (RK45)
"""

from typing import Callable, Union

import numpy as np


def rk4(
    f: Callable[[float, Union[float, np.ndarray]], Union[float, np.ndarray]],
    t_span: tuple[float, float],
    y0: Union[float, np.ndarray],
    n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ODE using the classic fourth-order Runge-Kutta method.

    Solves the initial value problem:
        dy/dt = f(t, y)
        y(t0) = y0

    The RK4 method has local truncation error of O(h^5) and global
    error of O(h^4).

    Args:
        f: The right-hand side function f(t, y). Must accept a scalar t
            and either a scalar y or array y, returning the same shape.
        t_span: Tuple (t0, tf) specifying the integration interval.
        y0: Initial condition. Can be a scalar or array.
        n_steps: Number of integration steps.

    Returns:
        Tuple (t, y) where:
            - t: Array of time points, shape (n_steps + 1,)
            - y: Array of solution values, shape (n_steps + 1,) for scalar
              problems or (n_steps + 1, n) for systems of n equations.

    Raises:
        ValueError: If n_steps is not positive or t_span is invalid.

    Examples:
        >>> import numpy as np
        >>> def f(t, y): return -y
        >>> t, y = rk4(f, (0, 1), 1.0, 10)
        >>> exact = np.exp(-t)
        >>> np.max(np.abs(y - exact)) < 1e-4
        True
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")

    t0, tf = t_span
    if tf <= t0:
        raise ValueError("t_span[1] must be greater than t_span[0]")

    y0_arr = np.atleast_1d(np.asarray(y0, dtype=float))
    is_scalar = np.isscalar(y0)

    h = (tf - t0) / n_steps

    t = np.linspace(t0, tf, n_steps + 1)
    y = np.zeros((n_steps + 1, y0_arr.shape[0]))
    y[0] = y0_arr

    for i in range(n_steps):
        ti = t[i]
        yi = y[i]

        k1 = np.atleast_1d(f(ti, yi if is_scalar else yi))
        k2 = np.atleast_1d(f(ti + h / 2, yi + h * k1 / 2))
        k3 = np.atleast_1d(f(ti + h / 2, yi + h * k2 / 2))
        k4 = np.atleast_1d(f(ti + h, yi + h * k3))

        y[i + 1] = yi + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    if is_scalar:
        return t, y[:, 0]
    return t, y


def rk45(
    f: Callable[[float, Union[float, np.ndarray]], Union[float, np.ndarray]],
    t_span: tuple[float, float],
    y0: Union[float, np.ndarray],
    tol: float = 1e-8,
    h_init: Union[float, None] = None,
    h_min: float = 1e-12,
    h_max: Union[float, None] = None,
    max_steps: int = 10000
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ODE using adaptive step-size Runge-Kutta-Fehlberg method.

    Uses the RK45 (Dormand-Prince) method with embedded error estimation
    to automatically adjust the step size for optimal accuracy and
    efficiency.

    Args:
        f: The right-hand side function f(t, y). Must accept a scalar t
            and either a scalar y or array y, returning the same shape.
        t_span: Tuple (t0, tf) specifying the integration interval.
        y0: Initial condition. Can be a scalar or array.
        tol: Desired absolute tolerance for error control. Defaults to 1e-8.
        h_init: Initial step size. If None, estimated automatically.
        h_min: Minimum allowed step size. Defaults to 1e-12.
        h_max: Maximum allowed step size. If None, set to (tf-t0)/10.
        max_steps: Maximum number of steps. Defaults to 10000.

    Returns:
        Tuple (t, y) where:
            - t: Array of time points
            - y: Array of solution values at corresponding times

    Raises:
        ValueError: If parameters are invalid.
        RuntimeError: If maximum steps exceeded.

    Examples:
        >>> import numpy as np
        >>> def f(t, y): return -y
        >>> t, y = rk45(f, (0, 1), 1.0, tol=1e-8)
        >>> exact = np.exp(-t)
        >>> np.max(np.abs(y - exact)) < 1e-6
        True
    """
    t0, tf = t_span
    if tf <= t0:
        raise ValueError("t_span[1] must be greater than t_span[0]")
    if tol <= 0:
        raise ValueError("tol must be positive")
    if h_min <= 0:
        raise ValueError("h_min must be positive")

    y0_arr = np.atleast_1d(np.asarray(y0, dtype=float))
    is_scalar = np.isscalar(y0)
    n = y0_arr.shape[0]

    if h_max is None:
        h_max = (tf - t0) / 10.0
    if h_init is None:
        h_init = min((tf - t0) / 100.0, h_max)

    a2, a3, a4, a5, a6, a7 = 1/5, 3/10, 4/5, 8/9, 1, 1
    b21 = 1/5
    b31, b32 = 3/40, 9/40
    b41, b42, b43 = 44/45, -56/15, 32/9
    b51, b52, b53, b54 = 19372/6561, -25360/2187, 64448/6561, -212/729
    b61, b62, b63, b64, b65 = 9017/3168, -355/33, 46732/5247, 49/176, -5103/18656
    b71, b72, b73, b74, b75, b76 = 35/384, 0, 500/1113, 125/192, -2187/6784, 11/84

    c1, c3, c4, c5, c6 = 35/384, 500/1113, 125/192, -2187/6784, 11/84

    e1, e3, e4, e5, e6, e7 = 71/57600, -71/16695, 71/1920, -17253/339200, 22/525, -1/40

    t_list = [t0]
    y_list = [y0_arr.copy()]

    t = t0
    y = y0_arr.copy()
    h = h_init

    step_count = 0

    while t < tf:
        if step_count >= max_steps:
            raise RuntimeError(f"Maximum steps ({max_steps}) exceeded")

        if t + h > tf:
            h = tf - t

        k1 = np.atleast_1d(f(t, y if is_scalar else y))
        k2 = np.atleast_1d(f(t + a2 * h, y + h * b21 * k1))
        k3 = np.atleast_1d(f(t + a3 * h, y + h * (b31 * k1 + b32 * k2)))
        k4 = np.atleast_1d(f(t + a4 * h, y + h * (b41 * k1 + b42 * k2 + b43 * k3)))
        k5 = np.atleast_1d(f(t + a5 * h, y + h * (b51 * k1 + b52 * k2 + b53 * k3 + b54 * k4)))
        k6 = np.atleast_1d(f(t + a6 * h, y + h * (b61 * k1 + b62 * k2 + b63 * k3 + b64 * k4 + b65 * k5)))

        y_new = y + h * (c1 * k1 + c3 * k3 + c4 * k4 + c5 * k5 + c6 * k6)

        k7 = np.atleast_1d(f(t + h, y_new if is_scalar else y_new))

        error = h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7)
        error_norm = np.linalg.norm(error)

        if error_norm < tol or h <= h_min:
            t = t + h
            y = y_new
            t_list.append(t)
            y_list.append(y.copy())
            step_count += 1

        if error_norm > 0:
            factor = 0.9 * (tol / error_norm) ** 0.2
            factor = max(0.1, min(factor, 5.0))
            h = h * factor
            h = max(h_min, min(h, h_max))

    t_arr = np.array(t_list)
    y_arr = np.array(y_list)

    if is_scalar:
        return t_arr, y_arr[:, 0]
    return t_arr, y_arr
