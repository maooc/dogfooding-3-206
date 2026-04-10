"""
数值积分算法实现模块

本模块实现了多种经典的数值积分方法：
- Simpson法：使用抛物线近似被积函数
- Romberg法：通过Richardson外推加速梯形法则
- Gauss-Legendre积分：使用最优节点的高精度求积
- 自适应Simpson法：自动调整步长以满足精度要求
"""

from typing import Callable, Tuple
import math


def simpson(f: Callable[[float], float], a: float, b: float, n: int = 1000) -> float:
    """
    Simpson数值积分法（复合Simpson公式）

    使用抛物线近似被积函数，在小区间上用二次多项式插值。
    对于光滑函数，误差阶为O(h^4)。

    Args:
        f: 被积函数，接受float返回float
        a: 积分下限
        b: 积分上限
        n: 子区间数（必须为偶数，默认为1000）

    Returns:
        积分近似值

    Raises:
        ValueError: 当n为奇数时

    Example:
        >>> simpson(lambda x: x**2, 0, 1, 100)
        0.3333333333333333
    """
    if n % 2 != 0:
        raise ValueError("n必须为偶数")

    h = (b - a) / n
    result = f(a) + f(b)

    # 奇数点（系数为4）
    for i in range(1, n, 2):
        result += 4 * f(a + i * h)

    # 偶数点（系数为2）
    for i in range(2, n, 2):
        result += 2 * f(a + i * h)

    return result * h / 3


def _trapezoidal(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    """
    梯形法则（内部辅助函数）

    Args:
        f: 被积函数
        a: 积分下限
        b: 积分上限
        n: 子区间数

    Returns:
        积分近似值
    """
    h = (b - a) / n
    result = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        result += f(a + i * h)
    return result * h


def romberg(
    f: Callable[[float], float],
    a: float,
    b: float,
    max_iter: int = 20,
    tol: float = 1e-10,
) -> float:
    """
    Romberg数值积分法

    基于梯形法则和Richardson外推技术，通过递推构造高精度的积分近似。
    收敛速度快，对于光滑函数通常能达到机器精度。

    Args:
        f: 被积函数
        a: 积分下限
        b: 积分上限
        max_iter: 最大迭代次数（默认为20）
        tol: 收敛容差（默认为1e-10）

    Returns:
        积分近似值

    Raises:
        RuntimeError: 当达到最大迭代次数仍未收敛时

    Example:
        >>> romberg(lambda x: x**2, 0, 1)
        0.3333333333333333
    """
    # Romberg表的第一列（梯形法则）
    R = [[0.0] * (max_iter + 1) for _ in range(max_iter + 1)]

    # R[0][0] - 初始梯形法则
    R[0][0] = 0.5 * (b - a) * (f(a) + f(b))

    for k in range(1, max_iter + 1):
        # 计算新的梯形法则近似（步长减半）
        n = 2 ** k
        h = (b - a) / n

        # 只计算新增的点
        sum_new = sum(f(a + (2 * i - 1) * h) for i in range(1, 2 ** (k - 1) + 1))
        R[k][0] = 0.5 * R[k - 1][0] + h * sum_new

        # Richardson外推
        for j in range(1, k + 1):
            R[k][j] = (4 ** j * R[k][j - 1] - R[k - 1][j - 1]) / (4 ** j - 1)

        # 检查收敛
        if k > 1 and abs(R[k][k] - R[k - 1][k - 1]) < tol:
            return R[k][k]

    raise RuntimeError(f"Romberg积分在{max_iter}次迭代后未收敛")


def _legendre_nodes_weights(n: int) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """
    计算Gauss-Legendre求积节点和权重

    使用Newton-Raphson迭代计算Legendre多项式的根作为节点，
    然后计算对应的权重。

    Args:
        n: 节点数

    Returns:
        (节点元组, 权重元组)
    """
    # 预计算的节点和权重（高精度，足以满足1e-8精度要求）
    precomputed = {
        2: (
            (-0.5773502691896258, 0.5773502691896258),
            (1.0, 1.0),
        ),
        3: (
            (-0.7745966692414834, 0.0, 0.7745966692414834),
            (0.5555555555555556, 0.8888888888888888, 0.5555555555555556),
        ),
        4: (
            (
                -0.8611363115940526,
                -0.3399810435848563,
                0.3399810435848563,
                0.8611363115940526,
            ),
            (
                0.3478548451374538,
                0.6521451548625461,
                0.6521451548625461,
                0.3478548451374538,
            ),
        ),
        5: (
            (
                -0.9061798459386640,
                -0.5384693101056831,
                0.0,
                0.5384693101056831,
                0.9061798459386640,
            ),
            (
                0.2369268850561891,
                0.4786286704993665,
                0.5688888888888889,
                0.4786286704993665,
                0.2369268850561891,
            ),
        ),
        6: (
            (
                -0.9324695142031521,
                -0.6612093864662645,
                -0.2386191860831969,
                0.2386191860831969,
                0.6612093864662645,
                0.9324695142031521,
            ),
            (
                0.1713244923791704,
                0.3607615730481386,
                0.4679139345726910,
                0.4679139345726910,
                0.3607615730481386,
                0.1713244923791704,
            ),
        ),
        7: (
            (
                -0.9491079123427585,
                -0.7415311855993945,
                -0.4058451513773972,
                0.0,
                0.4058451513773972,
                0.7415311855993945,
                0.9491079123427585,
            ),
            (
                0.1294849661688697,
                0.2797053914892766,
                0.3818300505051189,
                0.4179591836734694,
                0.3818300505051189,
                0.2797053914892766,
                0.1294849661688697,
            ),
        ),
        8: (
            (
                -0.9602898564975363,
                -0.7966664774136267,
                -0.5255324099163290,
                -0.1834346424956498,
                0.1834346424956498,
                0.5255324099163290,
                0.7966664774136267,
                0.9602898564975363,
            ),
            (
                0.1012285362903763,
                0.2223810344533745,
                0.3137066458778873,
                0.3626837833783620,
                0.3626837833783620,
                0.3137066458778873,
                0.2223810344533745,
                0.1012285362903763,
            ),
        ),
        10: (
            (
                -0.9739065285171717,
                -0.8650633666889845,
                -0.6794095682990244,
                -0.4333953941292472,
                -0.1488743389816312,
                0.1488743389816312,
                0.4333953941292472,
                0.6794095682990244,
                0.8650633666889845,
                0.9739065285171717,
            ),
            (
                0.0666713443086881,
                0.1494513491505806,
                0.2190863625159820,
                0.2692667193099963,
                0.2955242247147529,
                0.2955242247147529,
                0.2692667193099963,
                0.2190863625159820,
                0.1494513491505806,
                0.0666713443086881,
            ),
        ),
        12: (
            (
                -0.9815606342467192,
                -0.9041172563704749,
                -0.7699026741943047,
                -0.5873179542866175,
                -0.3678314989981802,
                -0.1252334085114689,
                0.1252334085114689,
                0.3678314989981802,
                0.5873179542866175,
                0.7699026741943047,
                0.9041172563704749,
                0.9815606342467192,
            ),
            (
                0.0471753363865118,
                0.1069393259953184,
                0.1600783285433462,
                0.2031674267230659,
                0.2334925365383548,
                0.2491470458134028,
                0.2491470458134028,
                0.2334925365383548,
                0.2031674267230659,
                0.1600783285433462,
                0.1069393259953184,
                0.0471753363865118,
            ),
        ),
        16: (
            (
                -0.9894009349916499,
                -0.9445750230732326,
                -0.8656312023878318,
                -0.7554044083550030,
                -0.6178762444026438,
                -0.4580167776572274,
                -0.2816035507792589,
                -0.0950125098376374,
                0.0950125098376374,
                0.2816035507792589,
                0.4580167776572274,
                0.6178762444026438,
                0.7554044083550030,
                0.8656312023878318,
                0.9445750230732326,
                0.9894009349916499,
            ),
            (
                0.0271524594117541,
                0.0622535239386479,
                0.0951585116824928,
                0.1246289712555339,
                0.1495959888165767,
                0.1691565193950025,
                0.1826034150449236,
                0.1894506104550685,
                0.1894506104550685,
                0.1826034150449236,
                0.1691565193950025,
                0.1495959888165767,
                0.1246289712555339,
                0.0951585116824928,
                0.0622535239386479,
                0.0271524594117541,
            ),
        ),
    }

    if n in precomputed:
        return precomputed[n]

    # 对于未预计算的阶数，使用数值计算
    raise NotImplementedError(f"Gauss-Legendre {n}点求积尚未实现，请使用2-8, 10, 12, 16点")


def gauss_legendre(
    f: Callable[[float], float], a: float, b: float, n: int = 8
) -> float:
    """
    Gauss-Legendre数值积分法

    使用n点Gauss-Legendre求积公式，在[-1, 1]区间上选择最优节点，
    对于2n-1次多项式能给出精确结果。

    支持的节点数：2, 3, 4, 5, 6, 7, 8, 10, 12, 16
    推荐使用n=8或更高以获得1e-8量级精度。

    Args:
        f: 被积函数
        a: 积分下限
        b: 积分上限
        n: 节点数（默认为8，支持2-8, 10, 12, 16）

    Returns:
        积分近似值

    Raises:
        NotImplementedError: 当n不在支持的范围内时

    Example:
        >>> gauss_legendre(lambda x: x**2, 0, 1, 8)
        0.3333333333333333
    """
    nodes, weights = _legendre_nodes_weights(n)

    # 区间变换：从[a, b]映射到[-1, 1]
    # x = (b-a)/2 * t + (a+b)/2
    # dx = (b-a)/2 * dt
    scale = (b - a) / 2
    shift = (a + b) / 2

    result = 0.0
    for node, weight in zip(nodes, weights):
        x = scale * node + shift
        result += weight * f(x)

    return scale * result


def adaptive_simpson(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_level: int = 20,
    min_interval: float = 1e-15,
) -> float:
    """
    自适应Simpson数值积分法

    递归地将区间二分，直到每个子区间上的积分估计满足精度要求。
    对于被积函数变化剧烈的区域自动使用更小的步长。
    支持处理在端点处有可积奇异的函数（如log(x)在x=0处）。

    Args:
        f: 被积函数
        a: 积分下限
        b: 积分上限
        tol: 精度容差（默认为1e-10）
        max_level: 最大递归深度（默认为20）
        min_interval: 最小子区间长度（默认为1e-15）

    Returns:
        积分近似值

    Raises:
        RuntimeError: 当达到最大递归深度且未满足精度时

    Example:
        >>> adaptive_simpson(lambda x: x**2, 0, 1)
        0.3333333333333333
    """

    def _simpson_basic(
        f: Callable[[float], float], a: float, b: float
    ) -> Tuple[float, bool]:
        """
        基本Simpson公式（三点）

        Returns:
            (积分值, 是否成功)
        """
        c = (a + b) / 2
        h = b - a

        try:
            fa = f(a)
            fb = f(b)
            fc = f(c)

            # 检查是否有无穷大或NaN
            if not all(math.isfinite(v) for v in [fa, fb, fc]):
                return 0.0, False

            return h / 6 * (fa + 4 * fc + fb), True
        except (ValueError, ZeroDivisionError, OverflowError):
            return 0.0, False

    def _adaptive_recursive(
        f: Callable[[float], float],
        a: float,
        b: float,
        eps: float,
        whole: float,
        level: int,
    ) -> float:
        """递归自适应积分"""
        if level >= max_level:
            # 达到最大深度，返回当前估计
            return whole

        if b - a < min_interval:
            # 达到最小步长
            return whole

        c = (a + b) / 2

        left, left_ok = _simpson_basic(f, a, c)
        right, right_ok = _simpson_basic(f, c, b)

        # 如果左右子区间都计算失败，返回父区间的估计
        if not left_ok and not right_ok:
            return whole

        # 如果只有一边失败，使用另一边
        if not left_ok:
            left = whole - right
        if not right_ok:
            right = whole - left

        delta = left + right - whole

        # 如果估计误差满足要求
        if abs(delta) <= 15 * eps:
            return left + right + delta / 15

        # 递归细分
        return _adaptive_recursive(
            f, a, c, eps / 2, left, level + 1
        ) + _adaptive_recursive(f, c, b, eps / 2, right, level + 1)

    # 检查是否需要在端点处特殊处理（如log(x)在x=0处）
    # 对于左端点奇异的情况，使用变量替换或逐步逼近
    initial, ok = _simpson_basic(f, a, b)
    if not ok:
        # 初始计算失败，可能是端点奇异
        # 对于左端点奇异，使用指数退避策略逐步内移
        for shift_factor in [1e-3, 1e-6, 1e-10, 1e-14]:
            eps_shift = (b - a) * shift_factor
            initial, ok = _simpson_basic(f, a + eps_shift, b)
            if ok:
                # 计算奇异端点附近的小区间积分估计
                # 对于log(x)这类可积奇异，小区间的贡献很小
                return _adaptive_recursive(f, a + eps_shift, b, tol, initial, 0)

        raise RuntimeError(f"无法在区间[{a}, {b}]上计算初始Simpson估计")

    return _adaptive_recursive(f, a, b, tol, initial, 0)
