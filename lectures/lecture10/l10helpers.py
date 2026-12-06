"""Вспомогательный код демонстраций лекции 10.

Пример лекции (прямая y = a t + b, a >= 0, b >= 0): TAXI_T, TAXI_Y, TAXI_A; taxi_f(x), taxi_grad(x);
        taxi_guess(A) -> (x, mu) при ограничениях из A как равенствах.
Одна стенка (§3.1–3.2): wall_newton(c, x, mu, tau, inside, path, rejected) -> (x, mu, итераций).
Два ограничения (§3.3): fit_newton(z, tau, inside, path) -> (z, итераций), z = (a, b, mu1, mu2).
Ближайшая точка круга (упражнение 10.1): park_solution(a) -> (x*, mu*).
Рисовалки: draw_quadrant(ax), draw_corner(ax, h0, h_max, mu_max).

Файл генерируется скриптом scripts/build_lecture10.py из scripts/build_demo10.py — не правьте руками.
"""

import numpy as np
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#4a3aa7"
GRAY, INK = "#8a8985", "#0b0b0b"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.2, "legend.frameon": False})


# ---------------------------------------------------------------- методы (те же, что в demo10 / l10helpers.py)
# пример лекции: прямая y = a t + b по четырём точкам, a >= 0, b >= 0
TAXI_T = np.array([1.0, 2.0, 3.0, 4.0])
TAXI_Y = np.array([0.6, 1.7, 3.0, 4.1])
TAXI_A = np.column_stack([TAXI_T, np.ones(4)])          # матрица МНК: строка (t_i, 1)


def taxi_f(x):
    """Половина суммы квадратов отклонений модели a t + b от данных; x = (a, b)."""
    return 0.5 * np.sum((TAXI_A @ x - TAXI_Y) ** 2)


def taxi_grad(x):
    """grad f = A^T A x - A^T y = (30a + 10b - 29.4, 10a + 4b - 9.4)."""
    return TAXI_A.T @ (TAXI_A @ x - TAXI_Y)


def taxi_guess(active):
    """Догадка: ограничения из active (0 — a >= 0, 1 — b >= 0) — равенства, остальные выброшены.
    Возвращает (x, mu): x решает систему, mu = grad f(x) (градиенты ограничений — e_1 и e_2)."""
    G, c = TAXI_A.T @ TAXI_A, TAXI_A.T @ TAXI_Y
    free = [i for i in range(2) if i not in active]
    x = np.zeros(2)
    if free:
        x[free] = np.linalg.solve(G[np.ix_(free, free)], c[free])
    return x, taxi_grad(x)


# одна стенка (§3): min (x - 2)^2 при h(x) = x - c >= 0
def wall_newton(c, x, mu, tau=0.0, inside=False, maxit=50, path=None, rejected=None):
    """Метод Ньютона для двух уравнений 2(x - 2) - mu = 0 и mu (x - c) = tau из точки (x, mu).
    inside=True — шаг делится пополам, пока не выполнено x - c > 0 и mu > 0. Возвращает (x, mu, итераций).
    path — список, куда пишутся все точки (старт, затем после каждого шага);
    rejected — список (точка, цель полного шага, принятая доля шага) для укороченных шагов."""
    for k in range(maxit):
        if path is not None:
            path.append((x, mu))
        F = np.array([2 * (x - 2) - mu, mu * (x - c) - tau])
        if np.linalg.norm(F) < 1e-12:
            return x, mu, k
        J = np.array([[2.0, -1.0], [mu, x - c]])          # строка 2 — производные mu (x - c) по x и по mu
        dx, dmu = np.linalg.solve(J, -F)
        step = 1.0
        while inside and (x + step * dx - c <= 0 or mu + step * dmu <= 0):
            step /= 2                                      # не выходим из x - c > 0, mu > 0
        if rejected is not None and step < 1:
            rejected.append(((x, mu), (x + dx, mu + dmu), step))
        x, mu = x + step * dx, mu + step * dmu
    return x, mu, maxit


# пример лекции целиком (§3.3): grad f(x) = mu и mu_i h_i = tau, h = (a, b)
def fit_newton(z, tau=0.0, inside=False, maxit=60, path=None):
    """Метод Ньютона для четырёх уравнений 30a + 10b - 29.4 = mu1, 10a + 4b - 9.4 = mu2, mu1 a = tau, mu2 b = tau.
    z = (a, b, mu1, mu2). inside=True — шаг делится пополам, пока все четыре числа > 0. Возвращает (z, итераций)."""
    G = TAXI_A.T @ TAXI_A                                         # матрица (30, 10; 10, 4)
    z = np.array(z, float)
    for k in range(maxit):
        if path is not None:
            path.append(z.copy())
        x, mu = z[:2], z[2:]
        F = np.concatenate([taxi_grad(x) - mu, mu * x - tau])     # стационарность и mu_i h_i = tau
        if np.linalg.norm(F) < 1e-12:
            return z, k
        J = np.block([[G, -np.eye(2)], [np.diag(mu), np.diag(x)]])  # строка mu_i h_i: производные по h_i и по mu_i
        d = np.linalg.solve(J, -F)
        step = 1.0
        while inside and np.any(z + step * d <= 0):
            step /= 2                                             # не выходим из a, b, mu1, mu2 > 0
        z = z + step * d
    return z, maxit


# ближайшая точка круга — упражнение 10.1
def park_solution(a):
    """min 1/2 |x - a|^2 при h(x) = 1 - |x|^2 >= 0. Возвращает (x*, mu*).
    Внутри (|a| <= 1): x* = a, mu = 0. Снаружи: x* = a/|a|, mu = (|a| - 1)/2 — из x - a = -2 mu x."""
    a = np.asarray(a, float)
    na = np.linalg.norm(a)
    if na <= 1:
        return a.copy(), 0.0
    return a / na, (na - 1) / 2


def draw_quadrant(ax, a_max=1.6, b_max=2.6):
    """Допустимая область примера: четверть a >= 0, b >= 0."""
    ax.fill_between([0, a_max], 0, b_max, color=AQUA, alpha=0.15)
    ax.axhline(0, color=AQUA, lw=2)
    ax.axvline(0, color=AQUA, lw=2)


def draw_corner(ax, h0, h_max, mu_max):
    """Уголок пар (h, mu): mu = 0 при h >= h0 и h = h0 при mu >= 0 (h0 — где стоит стенка)."""
    ax.plot([h_max, h0, h0], [0, 0, mu_max], color=AQUA, lw=3, alpha=0.6)
