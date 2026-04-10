"""Unit tests for ODE solver methods.

All accuracy tests verify numerical precision at the 1e-8 level.
"""

import numpy as np
import pytest

from numsolpy.ode import rk4, rk45


class TestRK4:
    """Tests for fourth-order Runge-Kutta method with 1e-8 precision."""

    def test_exponential_decay(self):
        """Test solving dy/dt = -y (exponential decay) with 1e-8 precision."""
        def f(t, y):
            return -y

        t, y = rk4(f, (0, 1), 1.0, n_steps=1000)
        exact = np.exp(-t)
        error = np.max(np.abs(y - exact))
        assert error < 1e-8, f"Error {error} exceeds 1e-8 threshold"

    def test_exponential_growth(self):
        """Test solving dy/dt = y (exponential growth) with 1e-8 precision."""
        def f(t, y):
            return y

        t, y = rk4(f, (0, 1), 1.0, n_steps=1000)
        exact = np.exp(t)
        error = np.max(np.abs(y - exact))
        assert error < 1e-8, f"Error {error} exceeds 1e-8 threshold"

    def test_sine_oscillation(self):
        """Test solving dy/dt = cos(t) with 1e-8 precision."""
        def f(t, y):
            return np.cos(t)

        t, y = rk4(f, (0, np.pi), 0.0, n_steps=500)
        exact = np.sin(t)
        error = np.max(np.abs(y - exact))
        assert error < 1e-8, f"Error {error} exceeds 1e-8 threshold"

    def test_linear_growth(self):
        """Test solving dy/dt = 1 (linear growth) - exact for RK4."""
        def f(t, y):
            return 1.0

        t, y = rk4(f, (0, 5), 0.0, n_steps=50)
        exact = t
        error = np.max(np.abs(y - exact))
        assert error < 1e-14, f"Error {error} should be machine precision"

    def test_quadratic(self):
        """Test solving dy/dt = 2t (quadratic) - exact for RK4."""
        def f(t, y):
            return 2 * t

        t, y = rk4(f, (0, 2), 0.0, n_steps=100)
        exact = t ** 2
        error = np.max(np.abs(y - exact))
        assert error < 1e-14, f"Error {error} should be machine precision"

    def test_system_harmonic_oscillator(self):
        """Test solving harmonic oscillator system with 1e-8 precision."""
        def f(t, y):
            return np.array([y[1], -y[0]])

        t, y = rk4(f, (0, 2 * np.pi), np.array([1.0, 0.0]), n_steps=2000)

        exact_x = np.cos(t)
        exact_v = -np.sin(t)

        error_x = np.max(np.abs(y[:, 0] - exact_x))
        error_v = np.max(np.abs(y[:, 1] - exact_v))

        assert error_x < 1e-8, f"Position error {error_x} exceeds 1e-8 threshold"
        assert error_v < 1e-8, f"Velocity error {error_v} exceeds 1e-8 threshold"

    def test_system_coupled_decay(self):
        """Test solving coupled linear decay system with 1e-8 precision."""
        def f(t, y):
            return np.array([-y[0] - y[1], y[0] - y[1]])

        y0 = np.array([1.0, 0.0])
        t, y = rk4(f, (0, 1), y0, n_steps=1000)

        def exact_solution(t_val):
            exp_t = np.exp(-t_val)
            return np.array([
                exp_t * np.cos(t_val),
                exp_t * np.sin(t_val)
            ])

        exact = np.array([exact_solution(ti) for ti in t])
        error = np.max(np.abs(y - exact))
        assert error < 1e-8, f"Error {error} exceeds 1e-8 threshold"

    def test_scalar_output_shape(self):
        """Test that scalar problems return correct shapes."""
        def f(t, y):
            return -y

        t, y = rk4(f, (0, 1), 1.0, n_steps=10)
        assert t.shape == (11,)
        assert y.shape == (11,)

    def test_system_output_shape(self):
        """Test that system problems return correct shapes."""
        def f(t, y):
            return np.array([-y[0], -y[1]])

        t, y = rk4(f, (0, 1), np.array([1.0, 2.0]), n_steps=10)
        assert t.shape == (11,)
        assert y.shape == (11, 2)

    def test_invalid_n_steps(self):
        """Test that invalid n_steps raises ValueError."""
        with pytest.raises(ValueError):
            rk4(lambda t, y: -y, (0, 1), 1.0, n_steps=0)

    def test_invalid_t_span(self):
        """Test that invalid t_span raises ValueError."""
        with pytest.raises(ValueError):
            rk4(lambda t, y: -y, (1, 0), 1.0, n_steps=10)


class TestRK45:
    """Tests for adaptive step-size Runge-Kutta method with 1e-8 precision."""

    def test_exponential_decay(self):
        """Test solving dy/dt = -y with adaptive stepping, 1e-8 precision."""
        def f(t, y):
            return -y

        t, y = rk45(f, (0, 1), 1.0, tol=1e-10)
        exact = np.exp(-t)
        error = np.max(np.abs(y - exact))
        assert error < 1e-8, f"Error {error} exceeds 1e-8 threshold"

    def test_exponential_growth(self):
        """Test solving dy/dt = y with adaptive stepping, 1e-8 precision."""
        def f(t, y):
            return y

        t, y = rk45(f, (0, 1), 1.0, tol=1e-10)
        exact = np.exp(t)
        error = np.max(np.abs(y - exact))
        assert error < 1e-8, f"Error {error} exceeds 1e-8 threshold"

    def test_sine_oscillation(self):
        """Test solving dy/dt = cos(t) with adaptive stepping, 1e-8 precision."""
        def f(t, y):
            return np.cos(t)

        t, y = rk45(f, (0, np.pi), 0.0, tol=1e-10)
        exact = np.sin(t)
        error = np.max(np.abs(y - exact))
        assert error < 1e-8, f"Error {error} exceeds 1e-8 threshold"

    def test_stiff_like_problem(self):
        """Test on a problem with varying time scales."""
        def f(t, y):
            return -50 * (y - np.cos(t))

        t, y = rk45(f, (0, 1), 0.0, tol=1e-8)
        assert len(t) > 10
        assert y[0] == 0.0

    def test_system_harmonic_oscillator(self):
        """Test solving harmonic oscillator system with 1e-8 precision."""
        def f(t, y):
            return np.array([y[1], -y[0]])

        t, y = rk45(f, (0, 2 * np.pi), np.array([1.0, 0.0]), tol=1e-10)

        exact_x = np.cos(t)
        exact_v = -np.sin(t)

        error_x = np.max(np.abs(y[:, 0] - exact_x))
        error_v = np.max(np.abs(y[:, 1] - exact_v))

        assert error_x < 1e-8, f"Position error {error_x} exceeds 1e-8 threshold"
        assert error_v < 1e-8, f"Velocity error {error_v} exceeds 1e-8 threshold"

    def test_system_coupled_decay(self):
        """Test solving coupled linear decay system with 1e-8 precision."""
        def f(t, y):
            return np.array([-y[0] - y[1], y[0] - y[1]])

        y0 = np.array([1.0, 0.0])
        t, y = rk45(f, (0, 1), y0, tol=1e-10)

        def exact_solution(t_val):
            exp_t = np.exp(-t_val)
            return np.array([
                exp_t * np.cos(t_val),
                exp_t * np.sin(t_val)
            ])

        exact = np.array([exact_solution(ti) for ti in t])
        error = np.max(np.abs(y - exact))
        assert error < 1e-8, f"Error {error} exceeds 1e-8 threshold"

    def test_system_predator_prey(self):
        """Test solving Lotka-Volterra predator-prey equations."""
        alpha, beta, delta, gamma = 1.0, 1.0, 1.0, 1.0

        def f(t, y):
            x, y_val = y
            dxdt = alpha * x - beta * x * y_val
            dydt = delta * x * y_val - gamma * y_val
            return np.array([dxdt, dydt])

        t, y = rk45(f, (0, 10), np.array([2.0, 1.0]), tol=1e-8)

        assert y.shape[1] == 2
        assert np.all(y[:, 0] > 0)
        assert np.all(y[:, 1] > 0)

    def test_adaptive_step_reduction(self):
        """Test that step size varies for difficult regions."""
        def f(t, y):
            return -100 * y + 100 * np.sin(100 * t)

        t, y = rk45(f, (0, 0.5), 0.0, tol=1e-8, h_init=0.01)

        dt = np.diff(t)
        assert np.min(dt) < np.max(dt)
        assert len(np.unique(np.round(dt, 8))) > 1

    def test_scalar_output_shape(self):
        """Test that scalar problems return correct shapes."""
        def f(t, y):
            return -y

        t, y = rk45(f, (0, 1), 1.0, tol=1e-8)
        assert t.shape == y.shape
        assert t[0] == 0.0
        assert np.isclose(t[-1], 1.0)

    def test_system_output_shape(self):
        """Test that system problems return correct shapes."""
        def f(t, y):
            return np.array([-y[0], -y[1]])

        t, y = rk45(f, (0, 1), np.array([1.0, 2.0]), tol=1e-8)
        assert t.shape[0] == y.shape[0]
        assert y.shape[1] == 2

    def test_tolerance_control(self):
        """Test that tighter tolerance gives more accurate result."""
        def f(t, y):
            return -y

        t1, y1 = rk45(f, (0, 1), 1.0, tol=1e-4)
        t2, y2 = rk45(f, (0, 1), 1.0, tol=1e-12)

        exact1 = np.exp(-t1)
        exact2 = np.exp(-t2)

        error1 = np.max(np.abs(y1 - exact1))
        error2 = np.max(np.abs(y2 - exact2))

        assert error2 < error1

    def test_custom_step_sizes(self):
        """Test custom initial, min, and max step sizes."""
        def f(t, y):
            return -y

        t, y = rk45(f, (0, 1), 1.0, tol=1e-8, h_init=0.1, h_min=1e-6, h_max=0.2)

        dt = np.diff(t)
        assert np.max(dt) <= 0.2 + 1e-10

    def test_invalid_t_span(self):
        """Test that invalid t_span raises ValueError."""
        with pytest.raises(ValueError):
            rk45(lambda t, y: -y, (1, 0), 1.0, tol=1e-8)

    def test_invalid_tolerance(self):
        """Test that invalid tolerance raises ValueError."""
        with pytest.raises(ValueError):
            rk45(lambda t, y: -y, (0, 1), 1.0, tol=0)

    def test_invalid_h_min(self):
        """Test that invalid h_min raises ValueError."""
        with pytest.raises(ValueError):
            rk45(lambda t, y: -y, (0, 1), 1.0, tol=1e-8, h_min=0)

    def test_max_steps_exceeded(self):
        """Test that exceeding max_steps raises RuntimeError."""
        def f(t, y):
            return -y

        with pytest.raises(RuntimeError):
            rk45(f, (0, 100), 1.0, tol=1e-12, max_steps=10)


class TestODEComparison:
    """Compare results from different ODE solvers at 1e-8 precision."""

    def test_exponential_decay_comparison(self):
        """Both methods should achieve 1e-8 precision for exponential decay."""
        def f(t, y):
            return -y

        t_rk4, y_rk4 = rk4(f, (0, 1), 1.0, n_steps=1000)
        t_rk45, y_rk45 = rk45(f, (0, 1), 1.0, tol=1e-10)

        exact_rk4 = np.exp(-t_rk4)
        exact_rk45 = np.exp(-t_rk45)

        error_rk4 = np.max(np.abs(y_rk4 - exact_rk4))
        error_rk45 = np.max(np.abs(y_rk45 - exact_rk45))

        assert error_rk4 < 1e-8, f"RK4 error {error_rk4} exceeds 1e-8 threshold"
        assert error_rk45 < 1e-8, f"RK45 error {error_rk45} exceeds 1e-8 threshold"

    def test_harmonic_oscillator_comparison(self):
        """Both methods should achieve 1e-8 precision for harmonic oscillator."""
        def f(t, y):
            return np.array([y[1], -y[0]])

        t_rk4, y_rk4 = rk4(f, (0, np.pi), np.array([1.0, 0.0]), n_steps=1000)
        t_rk45, y_rk45 = rk45(f, (0, np.pi), np.array([1.0, 0.0]), tol=1e-10)

        exact_x_rk4 = np.cos(t_rk4)
        exact_x_rk45 = np.cos(t_rk45)

        error_rk4 = np.max(np.abs(y_rk4[:, 0] - exact_x_rk4))
        error_rk45 = np.max(np.abs(y_rk45[:, 0] - exact_x_rk45))

        assert error_rk4 < 1e-8, f"RK4 error {error_rk4} exceeds 1e-8 threshold"
        assert error_rk45 < 1e-8, f"RK45 error {error_rk45} exceeds 1e-8 threshold"
