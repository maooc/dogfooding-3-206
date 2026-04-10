"""
常微分方程（ODE）求解模块

提供多种ODE求解算法：
- RK4：经典四阶Runge-Kutta法
- RK45：自适应步长Runge-Kutta-Fehlberg法
- solve_ivp：统一的ODE初值问题求解接口
"""

from .solver import (
    rk4,
    rk45,
    solve_ivp,
)

__all__ = [
    "rk4",
    "rk45",
    "solve_ivp",
]
