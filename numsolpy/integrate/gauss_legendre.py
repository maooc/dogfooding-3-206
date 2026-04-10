"""Gauss-Legendre quadrature for numerical integration.

Gauss-Legendre quadrature uses optimally chosen nodes and weights to
achieve high accuracy for smooth functions. An n-point Gauss-Legendre
rule can exactly integrate polynomials of degree up to 2n-1.
"""

from typing import Callable

import numpy as np


def _legendre_polynomial(n: int, x: float) -> float:
    """Evaluate Legendre polynomial P_n(x) using recurrence relation.

    Args:
        n: Degree of the Legendre polynomial.
        x: Point at which to evaluate.

    Returns:
        Value of P_n(x).
    """
    if n == 0:
        return 1.0
    if n == 1:
        return x

    p_prev2 = 1.0
    p_prev1 = x
    p_curr = 0.0

    for k in range(2, n + 1):
        p_curr = ((2 * k - 1) * x * p_prev1 - (k - 1) * p_prev2) / k
        p_prev2 = p_prev1
        p_prev1 = p_curr

    return p_curr


def _legendre_derivative(n: int, x: float) -> float:
    """Evaluate derivative of Legendre polynomial P'_n(x).

    Uses the relation: P'_n(x) = n * (x * P_n(x) - P_{n-1}(x)) / (x^2 - 1)

    Args:
        n: Degree of the Legendre polynomial.
        x: Point at which to evaluate.

    Returns:
        Value of P'_n(x).
    """
    if n == 0:
        return 0.0
    if abs(abs(x) - 1.0) < 1e-14:
        if x > 0:
            return n * (n + 1) / 2.0
        else:
            return (-1) ** (n + 1) * n * (n + 1) / 2.0

    return n * (x * _legendre_polynomial(n, x) - _legendre_polynomial(n - 1, x)) / (
        x * x - 1
    )


def _gauss_legendre_nodes_weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gauss-Legendre nodes and weights.

    Uses Newton's method to find the roots of the Legendre polynomial,
    which are the nodes for Gauss-Legendre quadrature.

    Args:
        n: Number of quadrature points.

    Returns:
        Tuple of (nodes, weights) arrays.

    Raises:
        ValueError: If n is not positive.
    """
    if n <= 0:
        raise ValueError("n must be positive")

    nodes = np.zeros(n)
    weights = np.zeros(n)

    m = (n + 1) // 2

    for i in range(m):
        x = np.cos(np.pi * (i + 0.75) / (n + 0.5))

        for _ in range(100):
            p = _legendre_polynomial(n, x)
            dp = _legendre_derivative(n, x)
            dx = -p / dp
            x = x + dx
            if abs(dx) < 1e-15:
                break

        nodes[i] = -x
        nodes[n - 1 - i] = x

        dp = _legendre_derivative(n, x)
        w = 2.0 / ((1 - x * x) * dp * dp)
        weights[i] = w
        weights[n - 1 - i] = w

    return nodes, weights


def gauss_legendre(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int = 10
) -> float:
    """Compute definite integral using Gauss-Legendre quadrature.

    Gauss-Legendre quadrature uses n optimally chosen points to achieve
    high accuracy. An n-point rule can exactly integrate polynomials of
    degree up to 2n-1.

    The integration domain [a, b] is mapped to the standard interval [-1, 1]
    where the Gauss-Legendre nodes and weights are defined.

    Args:
        f: The function to integrate. Should be smooth for best results.
        a: Lower limit of integration.
        b: Upper limit of integration.
        n: Number of quadrature points. Defaults to 10.

    Returns:
        Approximation of the definite integral of f from a to b.

    Raises:
        ValueError: If n is not positive.

    Examples:
        >>> import numpy as np
        >>> result = gauss_legendre(np.sin, 0, np.pi)
        >>> abs(result - 2.0) < 1e-8
        True
    """
    if n <= 0:
        raise ValueError("n must be positive")

    nodes, weights = _gauss_legendre_nodes_weights(n)

    mid = (a + b) / 2.0
    half_width = (b - a) / 2.0

    result = 0.0
    for i in range(n):
        x = mid + half_width * nodes[i]
        result += weights[i] * f(x)

    return half_width * result
