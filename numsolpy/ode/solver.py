"""
常微分方程（ODE）求解器实现模块

本模块实现了多种ODE初值问题求解方法：
- RK4：经典四阶Runge-Kutta法，固定步长
- RK45：Runge-Kutta-Fehlberg法，自适应步长控制
- solve_ivp：统一的ODE求解接口
"""

from typing import Callable, List, Tuple, Optional, Union
import math


# 类型别名
ODEFunction = Callable[[float, List[float]], List[float]]
ScalarOrVector = Union[float, List[float]]


def _ensure_list(x: ScalarOrVector) -> List[float]:
    """确保输入为列表形式"""
    if isinstance(x, (int, float)):
        return [float(x)]
    return [float(v) for v in x]


def _add_vectors(a: List[float], b: List[float]) -> List[float]:
    """向量加法"""
    return [a[i] + b[i] for i in range(len(a))]


def _scale_vector(s: float, v: List[float]) -> List[float]:
    """向量数乘"""
    return [s * vi for vi in v]


def _vector_norm(v: List[float]) -> float:
    """计算向量的欧几里得范数"""
    return math.sqrt(sum(vi ** 2 for vi in v))


def rk4(
    f: ODEFunction,
    t0: float,
    y0: ScalarOrVector,
    t_end: float,
    n_steps: int,
) -> Tuple[List[float], List[List[float]]]:
    """
    经典四阶Runge-Kutta法（RK4）

    求解ODE初值问题：dy/dt = f(t, y), y(t0) = y0
    使用固定步长，每步需要计算4次函数值。

    Args:
        f: 右端函数，接受(t, y)返回dy/dt（列表形式）
        t0: 初始时间
        y0: 初始条件（标量或向量）
        t_end: 终止时间
        n_steps: 步数

    Returns:
        (时间列表, 解向量列表)的元组

    Example:
        >>> # 求解 dy/dt = y, y(0) = 1，精确解为 y = e^t
        >>> t, y = rk4(lambda t, y: y, 0, [1], 1.0, 100)
        >>> y[-1][0]  # t=1时的近似值
        2.718281828...
    """
    y0_list = _ensure_list(y0)
    n_vars = len(y0_list)

    h = (t_end - t0) / n_steps
    t_values = [t0 + i * h for i in range(n_steps + 1)]
    y_values = [y0_list.copy()]

    t = t0
    y = y0_list.copy()

    for _ in range(n_steps):
        # k1 = f(t, y)
        k1 = f(t, y)

        # k2 = f(t + h/2, y + h/2 * k1)
        y_temp = _add_vectors(y, _scale_vector(h / 2, k1))
        k2 = f(t + h / 2, y_temp)

        # k3 = f(t + h/2, y + h/2 * k2)
        y_temp = _add_vectors(y, _scale_vector(h / 2, k2))
        k3 = f(t + h / 2, y_temp)

        # k4 = f(t + h, y + h * k3)
        y_temp = _add_vectors(y, _scale_vector(h, k3))
        k4 = f(t + h, y_temp)

        # y_new = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
        for i in range(n_vars):
            y[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])

        t += h
        y_values.append(y.copy())

    return t_values, y_values


def rk45(
    f: ODEFunction,
    t0: float,
    y0: ScalarOrVector,
    t_end: float,
    tol: float = 1e-8,
    h_init: Optional[float] = None,
    h_min: float = 1e-12,
    h_max: float = 1.0,
    max_steps: int = 100000,
) -> Tuple[List[float], List[List[float]]]:
    """
    Runge-Kutta-Fehlberg法（RK45），自适应步长ODE求解器

    使用4阶和5阶Runge-Kutta方法的嵌套对进行误差估计，
    自动调整步长以满足精度要求。

    Args:
        f: 右端函数
        t0: 初始时间
        y0: 初始条件（标量或向量）
        t_end: 终止时间
        tol: 误差容差（默认为1e-8）
        h_init: 初始步长（默认为None，自动估计）
        h_min: 最小步长（默认为1e-12）
        h_max: 最大步长（默认为1.0）
        max_steps: 最大步数（默认为100000）

    Returns:
        (时间列表, 解向量列表)的元组

    Raises:
        RuntimeError: 当步长小于h_min或超过最大步数时

    Example:
        >>> # 求解 dy/dt = -y, y(0) = 1，精确解为 y = e^(-t)
        >>> t, y = rk45(lambda t, y: [-y[0]], 0, [1], 5.0)
    """
    y0_list = _ensure_list(y0)
    n_vars = len(y0_list)

    # RKF45系数（Butcher表）
    # 4阶和5阶共享的中间阶段
    a2, a3, a4, a5, a6 = 1 / 4, 3 / 8, 12 / 13, 1.0, 1 / 2

    b21 = 1 / 4
    b31, b32 = 3 / 32, 9 / 32
    b41, b42, b43 = 1932 / 2197, -7200 / 2197, 7296 / 2197
    b51, b52, b53, b54 = 439 / 216, -8, 3680 / 513, -845 / 4104
    b61, b62, b63, b64, b65 = -8 / 27, 2, -3544 / 2565, 1859 / 4104, -11 / 40

    # 4阶权重
    c1, c3, c4, c5, c6 = 25 / 216, 1408 / 2565, 2197 / 4104, -1 / 5, 0
    # 5阶权重
    d1, d3, d4, d5, d6 = 16 / 135, 6656 / 12825, 28561 / 56430, -9 / 50, 2 / 55

    # 初始化
    t = t0
    y = y0_list.copy()

    # 估计初始步长
    if h_init is None:
        h = min(h_max, (t_end - t0) / 100)
    else:
        h = h_init

    t_values = [t]
    y_values = [y.copy()]
    step_count = 0

    while t < t_end and step_count < max_steps:
        # 确保不超过t_end
        if t + h > t_end:
            h = t_end - t

        # 计算RK阶段
        k1 = f(t, y)
        y_temp = _add_vectors(y, _scale_vector(h * b21, k1))
        k2 = f(t + a2 * h, y_temp)

        y_temp = _add_vectors(y, _add_vectors(
            _scale_vector(h * b31, k1),
            _scale_vector(h * b32, k2)
        ))
        k3 = f(t + a3 * h, y_temp)

        y_temp = _add_vectors(y, _add_vectors(
            _add_vectors(
                _scale_vector(h * b41, k1),
                _scale_vector(h * b42, k2)
            ),
            _scale_vector(h * b43, k3)
        ))
        k4 = f(t + a4 * h, y_temp)

        y_temp = _add_vectors(y, _add_vectors(
            _add_vectors(
                _add_vectors(
                    _scale_vector(h * b51, k1),
                    _scale_vector(h * b52, k2)
                ),
                _scale_vector(h * b53, k3)
            ),
            _scale_vector(h * b54, k4)
        ))
        k5 = f(t + a5 * h, y_temp)

        y_temp = _add_vectors(y, _add_vectors(
            _add_vectors(
                _add_vectors(
                    _add_vectors(
                        _scale_vector(h * b61, k1),
                        _scale_vector(h * b62, k2)
                    ),
                    _scale_vector(h * b63, k3)
                ),
                _scale_vector(h * b64, k4)
            ),
            _scale_vector(h * b65, k5)
        ))
        k6 = f(t + a6 * h, y_temp)

        # 4阶和5阶解
        y4 = [y[i] + h * (c1 * k1[i] + c3 * k3[i] + c4 * k4[i] + c5 * k5[i] + c6 * k6[i])
              for i in range(n_vars)]
        y5 = [y[i] + h * (d1 * k1[i] + d3 * k3[i] + d4 * k4[i] + d5 * k5[i] + d6 * k6[i])
              for i in range(n_vars)]

        # 误差估计
        error = _vector_norm([y5[i] - y4[i] for i in range(n_vars)])

        # 步长控制
        if error < tol or h <= h_min:
            # 接受这一步
            t += h
            y = y5.copy()
            t_values.append(t)
            y_values.append(y.copy())
            step_count += 1

            # 尝试增大步长
            if error > 0:
                h_new = h * min(5.0, 0.9 * (tol / error) ** 0.2)
                h = min(h_new, h_max)
        else:
            # 拒绝这一步，减小步长
            if h <= h_min:
                raise RuntimeError(f"RK45: 步长已达到最小值{h_min}仍无法满足精度要求")
            h = h * max(0.1, 0.9 * (tol / error) ** 0.25)
            h = max(h, h_min)

    if step_count >= max_steps:
        raise RuntimeError(f"RK45: 达到最大步数{max_steps}")

    return t_values, y_values


def solve_ivp(
    f: ODEFunction,
    t_span: Tuple[float, float],
    y0: ScalarOrVector,
    method: str = "rk45",
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_step: Optional[float] = None,
    dense_output: bool = False,
    t_eval: Optional[List[float]] = None,
) -> dict:
    """
    统一的ODE初值问题求解接口

    类似于scipy.integrate.solve_ivp的接口设计，提供多种求解方法。

    Args:
        f: 右端函数，dy/dt = f(t, y)
        t_span: 时间区间(t0, t_end)
        y0: 初始条件
        method: 求解方法，"rk4"或"rk45"（默认为"rk45"）
        rtol: 相对容差（仅用于rk45）
        atol: 绝对容差（仅用于rk45）
        max_step: 最大步长（仅用于rk45）
        dense_output: 是否生成密集输出（当前未实现）
        t_eval: 指定输出时间点（当前未实现）

    Returns:
        结果字典，包含：
        - t: 时间数组
        - y: 解数组（每列对应一个变量）
        - success: 是否成功
        - message: 状态信息
        - nfev: 函数评估次数

    Example:
        >>> # 求解阻尼振动方程
        >>> def oscillator(t, y):
        ...     return [y[1], -y[0] - 0.1 * y[1]]
        >>> sol = solve_ivp(oscillator, (0, 10), [1, 0], method='rk45')
    """
    t0, t_end = t_span
    y0_list = _ensure_list(y0)

    if method.lower() == "rk4":
        # 估计步数以达到所需精度
        n_steps = int((t_end - t0) / (rtol ** 0.25)) if rtol > 0 else 1000
        n_steps = max(n_steps, 100)

        t_values, y_values = rk4(f, t0, y0_list, t_end, n_steps)

        return {
            "t": t_values,
            "y": list(map(list, zip(*y_values))),  # 转置
            "success": True,
            "message": "Integration completed successfully",
            "nfev": n_steps * 4,
        }

    elif method.lower() == "rk45":
        h_max = max_step if max_step is not None else (t_end - t0) / 10
        tol = max(rtol, atol)

        t_values, y_values = rk45(
            f, t0, y0_list, t_end, tol=tol, h_max=h_max
        )

        return {
            "t": t_values,
            "y": list(map(list, zip(*y_values))),  # 转置
            "success": True,
            "message": "Integration completed successfully",
            "nfev": len(t_values) * 6,  # RK45每步6次函数评估
        }

    else:
        raise ValueError(f"未知求解方法: {method}，请使用'rk4'或'rk45'")
