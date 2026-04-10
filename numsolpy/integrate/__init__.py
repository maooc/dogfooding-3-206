"""
数值积分模块

提供多种数值积分算法：
- Simpson法：经典的抛物线近似积分
- Romberg法：基于Richardson外推的高精度积分
- Gauss-Legendre积分：高斯求积法
- 自适应Simpson法：自动调整步长以满足精度要求
"""

from .quadrature import (
    simpson,
    romberg,
    gauss_legendre,
    adaptive_simpson,
)

__all__ = [
    "simpson",
    "romberg",
    "gauss_legendre",
    "adaptive_simpson",
]
