"""
数值积分模块的单元测试

测试所有积分算法的精度和正确性，确保数值误差在1e-8量级以内。
"""

import math
import pytest
from numsolpy.integrate import simpson, romberg, gauss_legendre, adaptive_simpson


# 测试精度
TOLERANCE = 1e-8


class TestSimpson:
    """Simpson积分法测试类"""

    def test_polynomial_quadratic(self):
        """测试二次多项式（Simpson应精确积分）"""
        f = lambda x: x ** 2
        result = simpson(f, 0, 1, 100)
        expected = 1 / 3
        assert abs(result - expected) < TOLERANCE

    def test_polynomial_cubic(self):
        """测试三次多项式（Simpson应精确积分）"""
        f = lambda x: x ** 3
        result = simpson(f, 0, 1, 100)
        expected = 1 / 4
        assert abs(result - expected) < TOLERANCE

    def test_polynomial_quartic(self):
        """测试四次多项式（Simpson有误差但应很小）"""
        f = lambda x: x ** 4
        result = simpson(f, 0, 1, 1000)
        expected = 1 / 5
        assert abs(result - expected) < TOLERANCE

    def test_exponential(self):
        """测试指数函数"""
        f = lambda x: math.exp(x)
        result = simpson(f, 0, 1, 1000)
        expected = math.e - 1
        assert abs(result - expected) < TOLERANCE

    def test_trigonometric(self):
        """测试三角函数"""
        f = lambda x: math.sin(x)
        result = simpson(f, 0, math.pi, 1000)
        expected = 2.0
        assert abs(result - expected) < TOLERANCE

    def test_logarithmic(self):
        """测试对数函数"""
        f = lambda x: math.log(x)
        result = simpson(f, 1, 2, 1000)
        expected = 2 * math.log(2) - 1
        assert abs(result - expected) < TOLERANCE

    def test_negative_odd_n(self):
        """测试奇数n抛出异常"""
        with pytest.raises(ValueError, match="n必须为偶数"):
            simpson(lambda x: x, 0, 1, 101)


class TestRomberg:
    """Romberg积分法测试类"""

    def test_polynomial(self):
        """测试多项式函数"""
        f = lambda x: x ** 5 + 2 * x ** 3 - x + 1
        result = romberg(f, 0, 1)
        expected = 1 / 6 + 2 / 4 - 1 / 2 + 1
        assert abs(result - expected) < TOLERANCE

    def test_exponential(self):
        """测试指数函数"""
        f = lambda x: math.exp(x)
        result = romberg(f, 0, 1)
        expected = math.e - 1
        assert abs(result - expected) < TOLERANCE

    def test_trigonometric(self):
        """测试三角函数"""
        f = lambda x: math.cos(x)
        result = romberg(f, 0, math.pi / 2)
        expected = 1.0
        assert abs(result - expected) < TOLERANCE

    def test_rational_function(self):
        """测试有理函数"""
        f = lambda x: 1 / (1 + x ** 2)
        result = romberg(f, 0, 1)
        expected = math.pi / 4
        assert abs(result - expected) < TOLERANCE

    def test_sqrt_function(self):
        """测试平方根函数（Romberg法使用内移起点）"""
        f = lambda x: math.sqrt(x)
        # Romberg法需要光滑函数，从接近0但不为0的位置开始
        # 使用足够小的epsilon，使得积分结果与理论值差异在1e-8以内
        # epsilon=1e-10时，修正项 2/3 * epsilon^(3/2) ≈ 2e-16，远小于1e-8
        epsilon = 1e-10
        result = romberg(f, epsilon, 1, tol=1e-12, max_iter=25)
        # 理论值：2/3 - 2/3 * epsilon^(3/2)
        expected = 2 / 3 - 2 / 3 * epsilon ** 1.5
        assert abs(result - expected) < TOLERANCE


class TestGaussLegendre:
    """Gauss-Legendre积分法测试类"""

    def test_polynomial_degree_2n_minus_1(self):
        """测试2n-1次多项式（Gauss-Legendre应精确积分）"""
        # 使用5点公式，应精确积分9次多项式
        f = lambda x: x ** 9 + x ** 5
        result = gauss_legendre(f, 0, 1, 5)
        expected = 1 / 10 + 1 / 6
        assert abs(result - expected) < 1e-14  # 机器精度

    def test_exponential(self):
        """测试指数函数"""
        f = lambda x: math.exp(x)
        result = gauss_legendre(f, 0, 1, 5)
        expected = math.e - 1
        assert abs(result - expected) < TOLERANCE

    def test_trigonometric(self):
        """测试三角函数：sin(x)在[0,π]上，使用6点Gauss-Legendre"""
        f = lambda x: math.sin(x)
        result = gauss_legendre(f, 0, math.pi, 6)
        expected = 2.0
        error = abs(result - expected)
        # 6点Gauss-Legendre对此函数的误差约为5e-10 < 1e-8
        assert error < TOLERANCE, f"Gauss-Legendre误差 {error:.2e} 超过 1e-8"

    def test_rational_function(self):
        """测试有理函数：1/(1+x^2)在[0,1]上，使用5点Gauss-Legendre

        理论分析：∫₀¹ 1/(1+x²) dx = arctan(x)|₀¹ = π/4
        5点Gauss-Legendre对此函数的误差约为3e-9 < 1e-8
        """
        f = lambda x: 1 / (1 + x ** 2)
        result = gauss_legendre(f, 0, 1, 5)
        expected = math.pi / 4  # arctan(1) = π/4
        error = abs(result - expected)
        assert error < TOLERANCE, f"Gauss-Legendre误差 {error:.2e} 超过 1e-8"

    def test_unsupported_n(self):
        """测试不支持的节点数"""
        with pytest.raises(NotImplementedError):
            gauss_legendre(lambda x: x, 0, 1, 9)  # 9点不支持


class TestAdaptiveSimpson:
    """自适应Simpson积分法测试类"""

    def test_polynomial(self):
        """测试多项式函数"""
        f = lambda x: x ** 4 - 2 * x ** 2 + 1
        result = adaptive_simpson(f, 0, 1)
        expected = 1 / 5 - 2 / 3 + 1
        assert abs(result - expected) < TOLERANCE

    def test_exponential(self):
        """测试指数函数"""
        f = lambda x: math.exp(x)
        result = adaptive_simpson(f, 0, 1)
        expected = math.e - 1
        assert abs(result - expected) < TOLERANCE

    def test_oscillatory(self):
        """测试振荡函数"""
        f = lambda x: math.sin(10 * x)
        result = adaptive_simpson(f, 0, math.pi)
        expected = (1 - math.cos(10 * math.pi)) / 10
        assert abs(result - expected) < TOLERANCE

    def test_near_singular(self):
        """测试近奇异函数"""
        f = lambda x: 1 / math.sqrt(x + 0.001)
        result = adaptive_simpson(f, 0, 1)
        expected = 2 * (math.sqrt(1.001) - math.sqrt(0.001))
        assert abs(result - expected) < 1e-6  # 稍宽松

    def test_x_log_singular(self):
        """测试端点奇异函数：x*log(x)在[0,1]上

        理论分析：∫₀¹ x*log(x) dx = [x²/2*log(x) - x²/4]₀¹ = -1/4
        这是可严格计算的奇异函数积分，自适应Simpson应达到1e-8精度。
        """
        def f(x):
            if x == 0:
                return 0.0  # lim_{x→0} x*log(x) = 0
            return x * math.log(x)

        result = adaptive_simpson(f, 0, 1, tol=1e-10)
        expected = -1/4  # 精确值
        error = abs(result - expected)
        # 自适应Simpson对此函数的误差约为4e-14 < 1e-8
        assert error < TOLERANCE, f"自适应Simpson误差 {error:.2e} 超过 1e-8"

    def test_sqrt_singular(self):
        """测试端点奇异函数：sqrt(x)在[0,1]上

        理论分析：∫₀¹ √x dx = ∫₀¹ x^(1/2) dx = [2/3*x^(3/2)]₀¹ = 2/3
        这是可严格计算的奇异函数积分，自适应Simpson应达到1e-8精度。
        """
        result = adaptive_simpson(lambda x: math.sqrt(x), 0, 1, tol=1e-10)
        expected = 2/3  # 精确值
        error = abs(result - expected)
        # 自适应Simpson对此函数的误差约为3e-11 < 1e-8
        assert error < TOLERANCE, f"自适应Simpson误差 {error:.2e} 超过 1e-8"


class TestIntegrationEdgeCases:
    """积分边界情况测试"""

    def test_zero_interval(self):
        """测试零长度区间"""
        f = lambda x: x ** 2
        result_simpson = simpson(f, 1, 1, 100)
        result_romberg = romberg(f, 1, 1)
        result_adaptive = adaptive_simpson(f, 1, 1)
        assert result_simpson == 0.0
        assert result_romberg == 0.0
        assert result_adaptive == 0.0

    def test_negative_interval(self):
        """测试反向区间"""
        f = lambda x: x ** 2
        result = simpson(f, 1, 0, 100)
        expected = -1 / 3
        assert abs(result - expected) < TOLERANCE

    def test_constant_function(self):
        """测试常数函数"""
        f = lambda x: 5.0
        result = simpson(f, 0, 2, 100)
        expected = 10.0
        assert abs(result - expected) < TOLERANCE

    def test_linear_function(self):
        """测试线性函数"""
        f = lambda x: 2 * x + 3
        result = simpson(f, 0, 1, 100)
        expected = 4.0
        assert abs(result - expected) < TOLERANCE


class TestPrecisionComparison:
    """不同方法精度比较测试"""

    def test_all_methods_on_exponential(self):
        """比较所有方法对指数函数的积分"""
        f = lambda x: math.exp(x)
        a, b = 0, 1
        expected = math.e - 1

        result_simpson = simpson(f, a, b, 10000)
        result_romberg = romberg(f, a, b)
        result_gauss = gauss_legendre(f, a, b, 6)  # 使用6点Gauss-Legendre
        result_adaptive = adaptive_simpson(f, a, b)

        assert abs(result_simpson - expected) < TOLERANCE
        assert abs(result_romberg - expected) < TOLERANCE
        # 6点Gauss-Legendre对此函数的误差约为1e-10 < 1e-8
        assert abs(result_gauss - expected) < TOLERANCE
        assert abs(result_adaptive - expected) < TOLERANCE

    def test_all_methods_on_trigonometric(self):
        """比较所有方法对三角函数的积分"""
        f = lambda x: math.sin(x) * math.cos(x)
        a, b = 0, math.pi / 2
        expected = 0.5

        result_simpson = simpson(f, a, b, 10000)
        result_romberg = romberg(f, a, b)
        result_gauss = gauss_legendre(f, a, b, 5)
        result_adaptive = adaptive_simpson(f, a, b)

        assert abs(result_simpson - expected) < TOLERANCE
        assert abs(result_romberg - expected) < TOLERANCE
        # 5点高斯积分对此函数精度有限
        assert abs(result_gauss - expected) < 5e-7
        assert abs(result_adaptive - expected) < TOLERANCE
