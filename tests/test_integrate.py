import pytest
import math
from numsolpy import adaptive_simpson, romberg, gauss_legendre


class TestAdaptiveSimpson:
    def test_sine_integral(self):
        result = adaptive_simpson(math.sin, 0, math.pi)
        assert abs(result - 2) < 1e-10

    def test_polynomial_integral(self):
        def f(x):
            return x ** 3 - 2 * x ** 2 + 1

        result = adaptive_simpson(f, 0, 2)
        expected = 2 / 3
        assert abs(result - expected) < 1e-10

    def test_exponential_integral(self):
        result = adaptive_simpson(math.exp, 0, 1)
        expected = math.exp(1) - 1
        assert abs(result - expected) < 1e-10

    def test_gaussian_integral(self):
        result = adaptive_simpson(lambda x: math.exp(-x ** 2), -10, 10)
        expected = math.sqrt(math.pi)
        assert abs(result - expected) < 1e-8


class TestRomberg:
    def test_sine_integral(self):
        result = romberg(math.sin, 0, math.pi)
        assert abs(result - 2) < 1e-12

    def test_polynomial_integral(self):
        def f(x):
            return x ** 4

        result = romberg(f, 0, 1)
        expected = 1 / 5
        assert abs(result - expected) < 1e-12

    def test_exponential_integral(self):
        result = romberg(math.exp, 0, 1)
        expected = math.exp(1) - 1
        assert abs(result - expected) < 1e-12

    def test_convergence(self):
        result = romberg(lambda x: 1 / (1 + x ** 2), 0, 1)
        expected = math.pi / 4
        assert abs(result - expected) < 1e-10


class TestGaussLegendre:
    def test_sine_integral(self):
        result = gauss_legendre(math.sin, 0, math.pi, n=20)
        assert abs(result - 2) < 1e-10

    def test_polynomial_exact(self):
        def f(x):
            return x ** 5

        result = gauss_legendre(f, 0, 1, n=5)
        expected = 1 / 6
        assert abs(result - expected) < 1e-12

    def test_exponential_integral(self):
        result = gauss_legendre(math.exp, 0, 1, n=10)
        expected = math.exp(1) - 1
        assert abs(result - expected) < 1e-10

    def test_invalid_n(self):
        with pytest.raises(ValueError):
            gauss_legendre(math.sin, 0, 1, n=99)

    def test_n_5_points(self):
        result = gauss_legendre(lambda x: x ** 9, -1, 1, n=5)
        expected = 0
        assert abs(result - expected) < 1e-12
