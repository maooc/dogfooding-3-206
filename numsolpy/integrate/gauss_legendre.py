from typing import Callable
import math


_GAUSS_LEGENDRE_POINTS = {
    1: ([0.0], [2.0]),
    2: ([-1 / math.sqrt(3), 1 / math.sqrt(3)], [1.0, 1.0]),
    3: ([-math.sqrt(3 / 5), 0.0, math.sqrt(3 / 5)],
        [5 / 9, 8 / 9, 5 / 9]),
    4: ([-math.sqrt(3 / 7 + 2 / 7 * math.sqrt(6 / 5)),
         -math.sqrt(3 / 7 - 2 / 7 * math.sqrt(6 / 5)),
         math.sqrt(3 / 7 - 2 / 7 * math.sqrt(6 / 5)),
         math.sqrt(3 / 7 + 2 / 7 * math.sqrt(6 / 5))],
        [(18 - math.sqrt(30)) / 36,
         (18 + math.sqrt(30)) / 36,
         (18 + math.sqrt(30)) / 36,
         (18 - math.sqrt(30)) / 36]),
    5: ([-math.sqrt(5 + 2 * math.sqrt(10 / 7)) / 3,
         -math.sqrt(5 - 2 * math.sqrt(10 / 7)) / 3,
         0.0,
         math.sqrt(5 - 2 * math.sqrt(10 / 7)) / 3,
         math.sqrt(5 + 2 * math.sqrt(10 / 7)) / 3],
        [(322 - 13 * math.sqrt(70)) / 900,
         (322 + 13 * math.sqrt(70)) / 900,
         128 / 225,
         (322 + 13 * math.sqrt(70)) / 900,
         (322 - 13 * math.sqrt(70)) / 900]),
    10: ([-0.9739065285171717, -0.8650633666889845, -0.6794095682990244,
          -0.4333953941292472, -0.1488743389816312, 0.1488743389816312,
          0.4333953941292472, 0.6794095682990244, 0.8650633666889845,
          0.9739065285171717],
         [0.0666713443086881, 0.1494513491505806, 0.2190863625159820,
          0.2692667193099964, 0.2955242247147529, 0.2955242247147529,
          0.2692667193099964, 0.2190863625159820, 0.1494513491505806,
          0.0666713443086881]),
    20: ([-0.9931285991850949, -0.9639719272779138, -0.9122344282513259,
          -0.8391169718222188, -0.7463319064601508, -0.6360536807265150,
          -0.5108670019508271, -0.3737060887154195, -0.2277858511416451,
          -0.0765265211334973, 0.0765265211334973, 0.2277858511416451,
          0.3737060887154195, 0.5108670019508271, 0.6360536807265150,
          0.7463319064601508, 0.8391169718222188, 0.9122344282513259,
          0.9639719272779138, 0.9931285991850949],
         [0.0176140071391521, 0.0406014298003869, 0.0626720483341091,
          0.0832767415767048, 0.1019301198172404, 0.1181945319615184,
          0.1316886384491766, 0.1420961093183820, 0.1491729864726037,
          0.1527533871307258, 0.1527533871307258, 0.1491729864726037,
          0.1420961093183820, 0.1316886384491766, 0.1181945319615184,
          0.1019301198172404, 0.0832767415767048, 0.0626720483341091,
          0.0406014298003869, 0.0176140071391521])
}


def gauss_legendre(f: Callable[[float], float], a: float, b: float,
                   n: int = 10) -> float:
    """
    Compute the definite integral of f from a to b using Gauss-Legendre quadrature.

    Parameters
    ----------
    f : callable
        The function to integrate. Should take a single float argument and return a float.
    a : float
        The lower limit of integration.
    b : float
        The upper limit of integration.
    n : int, optional
        The number of quadrature points. Available values: 1, 2, 3, 4, 5, 10, 20.
        Default is 10.

    Returns
    -------
    float
        The approximate value of the integral.

    Examples
    --------
    >>> import math
    >>> result = gauss_legendre(math.sin, 0, math.pi, n=20)
    >>> abs(result - 2) < 1e-10
    True
    """
    if n not in _GAUSS_LEGENDRE_POINTS:
        available = sorted(_GAUSS_LEGENDRE_POINTS.keys())
        raise ValueError(f"n must be one of {available}")

    points, weights = _GAUSS_LEGENDRE_POINTS[n]

    scale = (b - a) / 2
    shift = (a + b) / 2

    result = 0.0
    for x_i, w_i in zip(points, weights):
        t = scale * x_i + shift
        result += w_i * f(t)

    return scale * result
