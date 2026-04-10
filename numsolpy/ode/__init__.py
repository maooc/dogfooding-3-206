"""ODE (Ordinary Differential Equation) solver module for numsolpy.

This module provides numerical methods for solving initial value problems
of the form dy/dt = f(t, y), including:
- Fourth-order Runge-Kutta method (RK4)
- Adaptive step-size Runge-Kutta method (RK45)
"""

from .runge_kutta import rk4, rk45

__all__ = ["rk4", "rk45"]
