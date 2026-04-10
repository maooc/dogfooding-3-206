"""
numsolpy - 数值积分与常微分方程求解工具库

该库提供以下功能：
- 数值积分：Simpson法、Romberg法、高斯-勒让德积分
- ODE求解：四阶Runge-Kutta法、自适应步长ODE求解器

示例:
    >>> import numsolpy as nsp
    >>> # 数值积分
    >>> result = nsp.simpson(lambda x: x**2, 0, 1)
    >>> # ODE求解
    >>> sol = nsp.rk4(lambda t, y: y, 0, [1], 1.0, 100)
"""

from numsolpy.integrate import (
    simpson,
    romberg,
    gauss_legendre,
    adaptive_simpson,
)

from numsolpy.ode import (
    rk4,
    rk45,
    solve_ivp,
)

__version__ = "0.1.0"
__author__ = "numsolpy"

__all__ = [
    # 数值积分
    "simpson",
    "romberg",
    "gauss_legendre",
    "adaptive_simpson",
    # ODE求解
    "rk4",
    "rk45",
    "solve_ivp",
]
