"""numsolpy - Numerical Integration and ODE Solver Library.

A Python library for numerical integration and ordinary differential equation
(ODE) solving, providing high-accuracy numerical methods with adaptive
step-size control.

Modules:
    integrate: Numerical integration methods
        - adaptive_simpson: Adaptive Simpson's rule
        - romberg: Romberg integration
        - gauss_legendre: Gauss-Legendre quadrature
    
    ode: ODE solver methods
        - rk4: Fourth-order Runge-Kutta method
        - rk45: Adaptive step-size Runge-Kutta method

Example:
    >>> import numsolpy
    >>> import numpy as np
    
    # Numerical integration
    >>> result = numsolpy.adaptive_simpson(np.sin, 0, np.pi)
    >>> print(f"Integral of sin(x) from 0 to pi: {result:.8f}")
    
    # ODE solving
    >>> def f(t, y): return -y
    >>> t, y = numsolpy.rk45(f, (0, 1), 1.0)
    >>> print(f"Solution at t=1: {y[-1]:.8f}")
"""

__version__ = "0.1.0"

from numsolpy.integrate import adaptive_simpson, gauss_legendre, romberg
from numsolpy.ode import rk4, rk45

__all__ = [
    "adaptive_simpson",
    "romberg",
    "gauss_legendre",
    "rk4",
    "rk45",
]
