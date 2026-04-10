"""Unit tests for numerical integration methods."""

import numpy as np
import pytest

from numsolpy.integrate import adaptive_simpson, gauss_legendre, romberg


class TestAdaptiveSimpson:
    """Tests for adaptive Simpson's rule."""

    def test_polynomial(self):
        """Test integration of polynomial (exact for degree <= 3)."""
        def f(x):
            return x ** 2

        result = adaptive_simpson(f, 0, 1, tol=1e-10)
        expected = 1 / 3
        assert abs(result - expected) < 1e-8

    def test_sine(self):
        """Test integration of sin(x) from 0 to pi."""
        result = adaptive_simpson(np.sin, 0, np.pi, tol=1e-10)
        expected = 2.0
        assert abs(result - expected) < 1e-8

    def test_exponential(self):
        """Test integration of exp(x)."""
        def f(x):
            return np.exp(x)

        result = adaptive_simpson(f, 0, 1, tol=1e-10)
        expected = np.e - 1
        assert abs(result - expected) < 1e-8

    def test_gaussian(self):
        """Test integration of Gaussian function."""
        def f(x):
            return np.exp(-x ** 2)

        result = adaptive_simpson(f, -1, 1, tol=1e-10)
        expected = np.sqrt(np.pi) * 0.8427007929497149
        assert abs(result - expected) < 1e-6

    def test_oscillatory(self):
        """Test integration of oscillatory function."""
        def f(x):
            return np.sin(10 * x)

        result = adaptive_simpson(f, 0, np.pi, tol=1e-10)
        expected = 0.0
        assert abs(result - expected) < 1e-8

    def test_rational(self):
        """Test integration of rational function."""
        def f(x):
            return 1 / (1 + x ** 2)

        result = adaptive_simpson(f, 0, 1, tol=1e-10)
        expected = np.pi / 4
        assert abs(result - expected) < 1e-8

    def test_negative_interval(self):
        """Test integration with a > b."""
        def f(x):
            return x

        result = adaptive_simpson(f, 1, 0, tol=1e-10)
        expected = -0.5
        assert abs(result - expected) < 1e-8

    def test_invalid_max_depth(self):
        """Test that invalid max_depth raises ValueError."""
        with pytest.raises(ValueError):
            adaptive_simpson(np.sin, 0, 1, max_depth=0)


class TestRomberg:
    """Tests for Romberg integration."""

    def test_polynomial(self):
        """Test integration of polynomial."""
        def f(x):
            return x ** 3

        result = romberg(f, 0, 1, tol=1e-10)
        expected = 0.25
        assert abs(result - expected) < 1e-8

    def test_sine(self):
        """Test integration of sin(x) from 0 to pi."""
        result = romberg(np.sin, 0, np.pi, tol=1e-10)
        expected = 2.0
        assert abs(result - expected) < 1e-8

    def test_exponential(self):
        """Test integration of exp(x)."""
        def f(x):
            return np.exp(x)

        result = romberg(f, 0, 1, tol=1e-10)
        expected = np.e - 1
        assert abs(result - expected) < 1e-8

    def test_cosine(self):
        """Test integration of cos(x)."""
        result = romberg(np.cos, 0, np.pi / 2, tol=1e-10)
        expected = 1.0
        assert abs(result - expected) < 1e-8

    def test_rational(self):
        """Test integration of rational function."""
        def f(x):
            return 1 / (1 + x ** 2)

        result = romberg(f, 0, 1, tol=1e-10)
        expected = np.pi / 4
        assert abs(result - expected) < 1e-8

    def test_logarithm(self):
        """Test integration of log(x)."""
        def f(x):
            return np.log(x)

        result = romberg(f, 1, np.e, tol=1e-10)
        expected = 1.0
        assert abs(result - expected) < 1e-8

    def test_high_degree_polynomial(self):
        """Test integration of high degree polynomial."""
        def f(x):
            return x ** 10

        result = romberg(f, 0, 1, tol=1e-10)
        expected = 1 / 11
        assert abs(result - expected) < 1e-8

    def test_invalid_max_iter(self):
        """Test that invalid max_iter raises ValueError."""
        with pytest.raises(ValueError):
            romberg(np.sin, 0, 1, max_iter=0)


class TestGaussLegendre:
    """Tests for Gauss-Legendre quadrature."""

    def test_polynomial_degree_1(self):
        """Test exact integration of linear polynomial."""
        def f(x):
            return 2 * x + 1

        result = gauss_legendre(f, 0, 1, n=2)
        expected = 2.0
        assert abs(result - expected) < 1e-8

    def test_polynomial_degree_3(self):
        """Test exact integration of cubic polynomial with n=2."""
        def f(x):
            return x ** 3

        result = gauss_legendre(f, 0, 1, n=2)
        expected = 0.25
        assert abs(result - expected) < 1e-8

    def test_sine(self):
        """Test integration of sin(x) from 0 to pi."""
        result = gauss_legendre(np.sin, 0, np.pi, n=10)
        expected = 2.0
        assert abs(result - expected) < 1e-8

    def test_exponential(self):
        """Test integration of exp(x)."""
        def f(x):
            return np.exp(x)

        result = gauss_legendre(f, 0, 1, n=10)
        expected = np.e - 1
        assert abs(result - expected) < 1e-8

    def test_gaussian(self):
        """Test integration of Gaussian function."""
        def f(x):
            return np.exp(-x ** 2)

        result = gauss_legendre(f, -1, 1, n=15)
        expected = np.sqrt(np.pi) * 0.8427007929497149
        assert abs(result - expected) < 1e-8

    def test_rational(self):
        """Test integration of rational function."""
        def f(x):
            return 1 / (1 + x ** 2)

        result = gauss_legendre(f, 0, 1, n=10)
        expected = np.pi / 4
        assert abs(result - expected) < 1e-8

    def test_different_n_values(self):
        """Test that increasing n improves accuracy."""
        def f(x):
            return np.sin(x) * np.exp(-x)

        result_n5 = gauss_legendre(f, 0, 1, n=5)
        result_n10 = gauss_legendre(f, 0, 1, n=10)

        expected = 0.24583700700023146
        error_n5 = abs(result_n5 - expected)
        error_n10 = abs(result_n10 - expected)

        assert error_n10 < error_n5 or error_n10 < 1e-8

    def test_invalid_n(self):
        """Test that invalid n raises ValueError."""
        with pytest.raises(ValueError):
            gauss_legendre(np.sin, 0, 1, n=0)


class TestIntegrationComparison:
    """Compare results from different integration methods."""

    def test_sine_comparison(self):
        """All methods should give similar results for sin(x)."""
        expected = 2.0

        simpson_result = adaptive_simpson(np.sin, 0, np.pi, tol=1e-10)
        romberg_result = romberg(np.sin, 0, np.pi, tol=1e-10)
        gauss_result = gauss_legendre(np.sin, 0, np.pi, n=10)

        assert abs(simpson_result - expected) < 1e-8
        assert abs(romberg_result - expected) < 1e-8
        assert abs(gauss_result - expected) < 1e-8

    def test_exponential_comparison(self):
        """All methods should give similar results for exp(x)."""
        expected = np.e - 1

        simpson_result = adaptive_simpson(np.exp, 0, 1, tol=1e-10)
        romberg_result = romberg(np.exp, 0, 1, tol=1e-10)
        gauss_result = gauss_legendre(np.exp, 0, 1, n=10)

        assert abs(simpson_result - expected) < 1e-8
        assert abs(romberg_result - expected) < 1e-8
        assert abs(gauss_result - expected) < 1e-8

    def test_rational_comparison(self):
        """All methods should give similar results for 1/(1+x^2)."""
        expected = np.pi / 4

        def f(x):
            return 1 / (1 + x ** 2)

        simpson_result = adaptive_simpson(f, 0, 1, tol=1e-10)
        romberg_result = romberg(f, 0, 1, tol=1e-10)
        gauss_result = gauss_legendre(f, 0, 1, n=10)

        assert abs(simpson_result - expected) < 1e-8
        assert abs(romberg_result - expected) < 1e-8
        assert abs(gauss_result - expected) < 1e-8
