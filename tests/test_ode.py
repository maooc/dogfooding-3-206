"""
ODE求解模块的单元测试

测试所有ODE求解算法的精度和正确性，确保数值误差在1e-8量级以内。
"""

import math
import pytest
from numsolpy.ode import rk4, rk45, solve_ivp


# 测试精度
TOLERANCE = 1e-8


class TestRK4:
    """四阶Runge-Kutta法测试类"""

    def test_exponential_growth(self):
        """测试指数增长方程：dy/dt = y, y(0) = 1
        
        精确解：y(t) = e^t
        """
        f = lambda t, y: [y[0]]
        t0, y0 = 0, [1.0]
        t_end = 1.0
        n_steps = 1000

        t_values, y_values = rk4(f, t0, y0, t_end, n_steps)

        # 验证终点值
        y_final = y_values[-1][0]
        expected = math.exp(t_end)
        assert abs(y_final - expected) < TOLERANCE

    def test_exponential_decay(self):
        """测试指数衰减方程：dy/dt = -y, y(0) = 1
        
        精确解：y(t) = e^(-t)
        """
        f = lambda t, y: [-y[0]]
        t0, y0 = 0, [1.0]
        t_end = 5.0
        n_steps = 5000

        t_values, y_values = rk4(f, t0, y0, t_end, n_steps)

        y_final = y_values[-1][0]
        expected = math.exp(-t_end)
        assert abs(y_final - expected) < TOLERANCE

    def test_linear_ode(self):
        """测试线性ODE：dy/dt = 2t, y(0) = 0
        
        精确解：y(t) = t^2
        """
        f = lambda t, y: [2 * t]
        t0, y0 = 0, [0.0]
        t_end = 2.0
        n_steps = 1000

        t_values, y_values = rk4(f, t0, y0, t_end, n_steps)

        y_final = y_values[-1][0]
        expected = t_end ** 2
        assert abs(y_final - expected) < TOLERANCE

    def test_harmonic_oscillator(self):
        """测试简谐振子：dy1/dt = y2, dy2/dt = -y1
        
        精确解：y1(t) = cos(t), y2(t) = -sin(t)
        """
        f = lambda t, y: [y[1], -y[0]]
        t0, y0 = 0, [1.0, 0.0]
        t_end = 2 * math.pi
        n_steps = 5000

        t_values, y_values = rk4(f, t0, y0, t_end, n_steps)

        y1_final = y_values[-1][0]
        y2_final = y_values[-1][1]

        # 经过一个周期应回到初始值
        assert abs(y1_final - 1.0) < TOLERANCE
        assert abs(y2_final - 0.0) < TOLERANCE

    def test_damped_oscillator(self):
        """测试阻尼振子：dy1/dt = y2, dy2/dt = -y1 - 0.1*y2
        
        验证能量衰减
        """
        gamma = 0.1
        f = lambda t, y: [y[1], -y[0] - gamma * y[1]]
        t0, y0 = 0, [1.0, 0.0]
        t_end = 10.0
        n_steps = 10000

        t_values, y_values = rk4(f, t0, y0, t_end, n_steps)

        # 验证解的合理性（振幅应衰减）
        y1_final = y_values[-1][0]
        assert abs(y1_final) < 1.0  # 振幅应小于初始值

    def test_logistic_growth(self):
        """测试逻辑斯蒂增长：dy/dt = y(1-y), y(0) = 0.5
        
        精确解：y(t) = 1 / (1 + e^(-t))
        """
        f = lambda t, y: [y[0] * (1 - y[0])]
        t0, y0 = 0, [0.5]
        t_end = 5.0
        n_steps = 5000

        t_values, y_values = rk4(f, t0, y0, t_end, n_steps)

        y_final = y_values[-1][0]
        expected = 1 / (1 + math.exp(-t_end))
        assert abs(y_final - expected) < TOLERANCE

    def test_scalar_input(self):
        """测试标量输入自动转换为列表"""
        f = lambda t, y: [y[0]]
        t_values, y_values = rk4(f, 0, 1.0, 1.0, 100)
        assert len(y_values[0]) == 1


class TestRK45:
    """自适应步长Runge-Kutta-Fehlberg法测试类"""

    def test_exponential_growth(self):
        """测试指数增长方程"""
        f = lambda t, y: [y[0]]
        t0, y0 = 0, [1.0]
        t_end = 1.0

        t_values, y_values = rk45(f, t0, y0, t_end, tol=TOLERANCE)

        y_final = y_values[-1][0]
        expected = math.exp(t_end)
        assert abs(y_final - expected) < TOLERANCE

    def test_exponential_decay(self):
        """测试指数衰减方程"""
        f = lambda t, y: [-y[0]]
        t0, y0 = 0, [1.0]
        t_end = 5.0

        t_values, y_values = rk45(f, t0, y0, t_end, tol=TOLERANCE)

        y_final = y_values[-1][0]
        expected = math.exp(-t_end)
        assert abs(y_final - expected) < TOLERANCE

    def test_stiff_problem(self):
        """测试刚性问题：dy/dt = -15*y
        
        需要较小步长来保持稳定
        """
        f = lambda t, y: [-15 * y[0]]
        t0, y0 = 0, [1.0]
        t_end = 1.0

        t_values, y_values = rk45(f, t0, y0, t_end, tol=1e-10)

        y_final = y_values[-1][0]
        expected = math.exp(-15 * t_end)
        assert abs(y_final - expected) < TOLERANCE

    def test_harmonic_oscillator(self):
        """测试简谐振子"""
        f = lambda t, y: [y[1], -y[0]]
        t0, y0 = 0, [1.0, 0.0]
        t_end = 2 * math.pi

        # 使用更严格的容差以获得更高精度
        t_values, y_values = rk45(f, t0, y0, t_end, tol=1e-10)

        y1_final = y_values[-1][0]
        y2_final = y_values[-1][1]

        assert abs(y1_final - 1.0) < TOLERANCE
        assert abs(y2_final - 0.0) < TOLERANCE

    def test_van_der_pol(self):
        """测试Van der Pol振荡器
        
        dy1/dt = y2
        dy2/dt = mu*(1-y1^2)*y2 - y1
        """
        mu = 1.0
        f = lambda t, y: [y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]]
        t0, y0 = 0, [2.0, 0.0]
        t_end = 10.0

        t_values, y_values = rk45(f, t0, y0, t_end, tol=1e-8)

        # 验证解的存在性和合理性
        assert len(t_values) > 0
        assert len(y_values) > 0
        assert len(y_values[-1]) == 2

    def test_adaptive_step_size(self):
        """测试自适应步长确实会变化"""
        f = lambda t, y: [y[0]]
        t0, y0 = 0, [1.0]
        t_end = 5.0

        t_values, y_values = rk45(f, t0, y0, t_end, tol=1e-6)

        # 计算步长
        steps = [t_values[i + 1] - t_values[i] for i in range(len(t_values) - 1)]

        # 步长应该有所变化（不是完全相等）
        assert len(set(round(s, 10) for s in steps)) > 1 or len(steps) < 100


class TestSolveIVP:
    """统一ODE求解接口测试类"""

    def test_rk4_method(self):
        """测试RK4方法接口"""
        f = lambda t, y: [y[0]]
        sol = solve_ivp(f, (0, 1), [1.0], method='rk4', rtol=1e-10)

        assert sol['success']
        assert len(sol['t']) > 0
        assert len(sol['y']) == 1

        y_final = sol['y'][0][-1]
        expected = math.exp(1)
        assert abs(y_final - expected) < TOLERANCE

    def test_rk45_method(self):
        """测试RK45方法接口"""
        f = lambda t, y: [-y[0]]
        sol = solve_ivp(f, (0, 5), [1.0], method='rk45', rtol=1e-10)

        assert sol['success']
        y_final = sol['y'][0][-1]
        expected = math.exp(-5)
        assert abs(y_final - expected) < TOLERANCE

    def test_invalid_method(self):
        """测试无效方法名"""
        with pytest.raises(ValueError, match="未知求解方法"):
            solve_ivp(lambda t, y: y, (0, 1), [1.0], method='invalid')

    def test_system_of_equations(self):
        """测试方程组求解"""
        # Lotka-Volterra捕食者-猎物模型
        alpha, beta, gamma, delta = 1.0, 0.1, 1.5, 0.075

        def f(t, y):
            return [
                alpha * y[0] - beta * y[0] * y[1],
                delta * y[0] * y[1] - gamma * y[1]
            ]

        sol = solve_ivp(f, (0, 10), [10.0, 5.0], method='rk45', rtol=1e-8)

        assert sol['success']
        assert len(sol['y']) == 2
        # 验证种群数量保持正值
        assert all(y > 0 for y in sol['y'][0])
        assert all(y > 0 for y in sol['y'][1])


class TestODEEdgeCases:
    """ODE求解边界情况测试"""

    def test_zero_time_interval(self):
        """测试零时间区间"""
        f = lambda t, y: [y[0]]
        t_values, y_values = rk4(f, 0, [1.0], 0, 100)

        assert len(t_values) == 101
        assert len(y_values) == 101
        assert y_values[0][0] == 1.0
        assert all(y[0] == 1.0 for y in y_values)

    def test_single_step(self):
        """测试单步求解"""
        f = lambda t, y: [y[0]]
        t_values, y_values = rk4(f, 0, [1.0], 0.1, 1)

        assert len(t_values) == 2
        assert len(y_values) == 2

    def test_large_system(self):
        """测试较大方程组"""
        n = 10

        def f(t, y):
            return [-y[i] for i in range(n)]

        y0 = [1.0] * n
        t_values, y_values = rk4(f, 0, y0, 1.0, 1000)

        assert len(y_values[-1]) == n
        # 所有分量都应该衰减
        assert all(abs(y) < 1.0 for y in y_values[-1])


class TestPrecisionAndConvergence:
    """精度和收敛性测试"""

    def test_rk4_convergence_rate(self):
        """测试RK4的四阶收敛性"""
        f = lambda t, y: [y[0]]
        t_end = 1.0
        expected = math.exp(t_end)

        errors = []
        n_steps_list = [100, 200, 400, 800]

        for n in n_steps_list:
            t_values, y_values = rk4(f, 0, [1.0], t_end, n)
            error = abs(y_values[-1][0] - expected)
            errors.append(error)

        # 检查收敛阶数（误差应该按h^4减小）
        # 当步长减半，误差应减小约16倍
        for i in range(len(errors) - 1):
            ratio = errors[i] / errors[i + 1]
            assert ratio > 10  # 应该接近16

    def test_rk45_error_control(self):
        """测试RK45误差控制"""
        f = lambda t, y: [y[0]]
        t_end = 1.0
        expected = math.exp(t_end)

        tols = [1e-4, 1e-6, 1e-8, 1e-10]
        errors = []

        for tol in tols:
            t_values, y_values = rk45(f, 0, [1.0], t_end, tol=tol)
            error = abs(y_values[-1][0] - expected)
            errors.append(error)
            assert error < tol * 10  # 误差应在容差范围内

        # 更严格的容差应该得到更小的误差
        assert errors[-1] < errors[0]
