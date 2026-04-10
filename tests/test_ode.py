import pytest
import math
from numsolpy import rk4, ode_adaptive


class TestRK4:
    def test_exponential_decay_high_precision(self):
        def f(t, y):
            return -y

        t, y = rk4(f, 0, 1, 1, h=0.0001)
        expected = math.exp(-1)
        assert abs(y[-1] - expected) < 1e-8, \
            f"RK4指数衰减误差过大: {abs(y[-1] - expected):.2e}"

    def test_exponential_growth_high_precision(self):
        def f(t, y):
            return y

        t, y = rk4(f, 0, 1, 1, h=0.0001)
        expected = math.exp(1)
        assert abs(y[-1] - expected) < 1e-8, \
            f"RK4指数增长误差过大: {abs(y[-1] - expected):.2e}"

    def test_sinusoidal_ode_high_precision(self):
        def f(t, y):
            return math.cos(t)

        t, y = rk4(f, 0, 0, 1, h=0.0001)
        expected = math.sin(1)
        assert abs(y[-1] - expected) < 1e-8, \
            f"RK4正弦ODE误差过大: {abs(y[-1] - expected):.2e}"

    def test_linear_system_high_precision(self):
        def f(t, y):
            return [y[1], -y[0]]

        t, y = rk4(f, 0, [1, 0], 1, h=0.0001)
        expected_y0 = math.cos(1)
        expected_y1 = -math.sin(1)
        assert abs(y[-1][0] - expected_y0) < 1e-8, \
            f"RK4线性系统y0误差过大: {abs(y[-1][0] - expected_y0):.2e}"
        assert abs(y[-1][1] - expected_y1) < 1e-8, \
            f"RK4线性系统y1误差过大: {abs(y[-1][1] - expected_y1):.2e}"

    def test_quadratic_ode(self):
        def f(t, y):
            return 2 * t

        t, y = rk4(f, 0, 0, 1, h=0.001)
        expected = 1.0
        assert abs(y[-1] - expected) < 1e-10, \
            f"RK4二次函数ODE误差过大: {abs(y[-1] - expected):.2e}"

    def test_t_values(self):
        def f(t, y):
            return y

        t, y = rk4(f, 0, 1, 1, h=0.1)
        assert abs(t[0]) < 1e-12
        assert abs(t[-1] - 1) < 1e-12


class TestODEAdaptive:
    def test_exponential_growth_1e8_precision(self):
        def f(t, y):
            return y

        t, y = ode_adaptive(f, 0, 1, 1, eps=1e-12)
        expected = math.exp(1)
        assert abs(y[-1] - expected) < 1e-8, \
            f"自适应指数增长误差过大: {abs(y[-1] - expected):.2e}"

    def test_exponential_decay_1e8_precision(self):
        def f(t, y):
            return -y

        t, y = ode_adaptive(f, 0, 1, 1, eps=1e-12)
        expected = math.exp(-1)
        assert abs(y[-1] - expected) < 1e-8, \
            f"自适应指数衰减误差过大: {abs(y[-1] - expected):.2e}"

    def test_high_precision_analytical(self):
        def f(t, y):
            return -2 * t * y

        t, y = ode_adaptive(f, 0, 1, 1, eps=1e-12)
        expected = math.exp(-1)
        assert abs(y[-1] - expected) < 1e-9, \
            f"自适应高斯型ODE误差过大: {abs(y[-1] - expected):.2e}"

    def test_harmonic_oscillator_1e8_precision(self):
        def f(t, y):
            return [y[1], -y[0]]

        t, y = ode_adaptive(f, 0, [1, 0], 1, eps=1e-10)
        expected_y0 = math.cos(1)
        expected_y1 = -math.sin(1)
        assert abs(y[-1][0] - expected_y0) < 1e-8, \
            f"自适应谐振子y0误差过大: {abs(y[-1][0] - expected_y0):.2e}"
        assert abs(y[-1][1] - expected_y1) < 1e-8, \
            f"自适应谐振子y1误差过大: {abs(y[-1][1] - expected_y1):.2e}"

    def test_stiffish_problem_1e8(self):
        def f(t, y):
            return -10 * y

        t, y = ode_adaptive(f, 0, 1, 1, eps=1e-10)
        expected = math.exp(-10)
        assert abs(y[-1] - expected) < 1e-8, \
            f"自适应刚性问题误差过大: {abs(y[-1] - expected):.2e}"

    def test_long_time_integration_precision(self):
        def f(t, y):
            return 0.5 * y

        t, y = ode_adaptive(f, 0, 1, 2, eps=1e-10)
        expected = math.exp(1)
        assert abs(y[-1] - expected) < 1e-8, \
            f"自适应长时间积分误差过大: {abs(y[-1] - expected):.2e}"

    def test_adaptive_step_count(self):
        def f(t, y):
            return y

        t, y = ode_adaptive(f, 0, 1, 1, eps=1e-8)
        assert len(t) < 50
