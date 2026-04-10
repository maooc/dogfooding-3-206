"""Numerical integration module for numsolpy.

This module provides adaptive numerical integration methods including:
- Adaptive Simpson's rule
- Romberg integration
- Gauss-Legendre quadrature
"""

from .simpson import adaptive_simpson
from .romberg import romberg
from .gauss_legendre import gauss_legendre

__all__ = ["adaptive_simpson", "romberg", "gauss_legendre"]
