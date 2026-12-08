"""Вспомогательный код демонстраций лекции 11.

Треугольник x1 >= 0, x2 >= 0, x1 + x2 <= 3: TRI_A, TRI_B, TRI_VERTICES; точка Z = (2, 4).
Метод активного множества: active_set_qp(H, q, A, b, x0, W0), triangle_qp(z, x0, W0) -> список итераций;
        step_length(A, b, x, p, W) -> (t, j).
LP, обход вершин: lp_vertex_walk(c, A, b, x0, W0) -> список вершин.
Внутренняя точка: interior_point_qp(H, q, A, b, x0, mu0, taus) -> (x, mu, шаги); central_path(z, taus).
Рисовалка: draw_triangle(ax).

Файл генерируется скриптом scripts/build_lecture11.py из scripts/build_demo11.py — не правьте руками.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#4a3aa7"
GRAY, INK = "#8a8985", "#0b0b0b"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.2, "legend.frameon": False})


# ---------------------------------------------------------------- методы (те же, что в demo11 / l11helpers.py)
# Треугольник: стенки a_i^T x >= b_i, номера 1–3 в тексте — индексы 0–2 в коде
TRI_A = np.array([[1.0, 0.0],        # 1: x1 >= 0
                  [0.0, 1.0],        # 2: x2 >= 0
                  [-1.0, -1.0]])     # 3: -x1 - x2 >= -3, то есть x1 + x2 <= 3
TRI_B = np.array([0.0, 0.0, -3.0])
TRI_VERTICES = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])


def step_length(A, b, x, p, W):
    """Длина шага по отрезку x + t p: t = min(1, min по стенкам вне W с a_i^T p < 0 от h_i(x) / (-a_i^T p)).
    Возвращает (t, j): j — стенка, в которую упёрлись, или None, если шаг полный."""
    t, j = 1.0, None
    for i in range(len(A)):
        ap = A[i] @ p
        if i not in W and ap < -1e-12:
            ti = (A[i] @ x - b[i]) / (-ap)              # запас h_i(x) кончается при этом t
            if ti < t:
                t, j = ti, i
    return t, j


def active_set_qp(H, q, A, b, x0, W0, maxit=50):
    """Метод активного множества для min 1/2 x^T H x + q^T x при A x >= b. Старт x0 допустим, W0 — рабочие стенки.
    Возвращает список итераций: словари x, W, xhat (минимум при равенствах из W), mu и что сделано:
    k — убранная стенка, или t и j — длина шага и добавленная стенка (j = None — шаг полный)."""
    n = len(x0)
    x, W = np.array(x0, float), sorted(W0)
    trace = []
    for _ in range(maxit):
        AW = A[W]
        m = len(W)
        K = np.block([[H, -AW.T], [AW, np.zeros((m, m))]])          # матрица ККТ
        sol = np.linalg.solve(K, np.concatenate([-q, b[W]]))
        xhat, mu = sol[:n], sol[n:]
        step = dict(x=x.copy(), W=list(W), xhat=xhat, mu=mu)
        trace.append(step)
        p = xhat - x
        if np.linalg.norm(p) < 1e-10:                              # уже в минимуме на стенках W
            if m == 0 or mu.min() >= -1e-12:
                return trace                                       # все mu >= 0 — ответ
            k = W[int(np.argmin(mu))]                              # стенка с самым отрицательным mu
            step["k"] = k
            W.remove(k)
            continue
        t, j = step_length(A, b, x, p, W)
        step.update(t=t, j=j)
        x = x + t * p
        if j is not None:
            W = sorted(W + [j])
    raise RuntimeError("не сошлось за maxit итераций")


def lp_vertex_walk(c, A, b, x0, W0, maxit=50):
    """Обход вершин (симплекс-метод) для min c^T x при A x >= b. Старт — вершина x0 на n стенках W0.
    Возвращает список вершин: словари x, W, mu и, если шагали дальше, k (убранная стенка), d, t, j (новая стенка)."""
    x, W = np.array(x0, float), sorted(W0)
    trace = []
    for _ in range(maxit):
        AW = A[W]
        mu = np.linalg.solve(AW.T, c)                              # c = A_W^T mu
        step = dict(x=x.copy(), W=list(W), mu=mu)
        trace.append(step)
        if mu.min() >= -1e-12:
            return trace
        pos = int(np.argmin(mu))
        e = np.zeros(len(W))
        e[pos] = 1.0
        d = np.linalg.solve(AW, e)                                 # от стенки k внутрь, остальные держим
        t, j = np.inf, None                                        # в LP шаг идёт до стенки, без ограничения t <= 1
        for i in range(len(A)):
            ad = A[i] @ d
            if i not in W and ad < -1e-12 and (A[i] @ x - b[i]) / (-ad) < t:
                t, j = (A[i] @ x - b[i]) / (-ad), i
        assert j is not None, "f не ограничена снизу"
        step.update(k=W[pos], d=d, t=t, j=j)
        x = x + t * d
        W = sorted([i for i in W if i != W[pos]] + [j])
    raise RuntimeError("не сошлось за maxit итераций")


def interior_point_qp(H, q, A, b, x0, mu0, taus):
    """Метод внутренней точки для min 1/2 x^T H x + q^T x при A x >= b.
    Уравнения F(x, mu) = (H x + q - A^T mu, mu_i h_i(x) - tau) = 0, h = A x - b.
    При каждом tau из списка taus — шаги Ньютона, пока |F| > tau; шаг делится пополам, пока все h_i > 0 и mu_i > 0.
    Возвращает (x, mu, список шагов): шаг — словарь tau, t (доля шага), x, mu."""
    x, mu = np.array(x0, float), np.array(mu0, float)
    n, m = len(x), len(mu)
    steps = []

    def F(x, mu, tau):
        return np.concatenate([H @ x + q - A.T @ mu, mu * (A @ x - b) - tau])

    for tau in taus:
        while np.linalg.norm(F(x, mu, tau)) > tau:
            h = A @ x - b
            J = np.block([[H, -A.T], [mu[:, None] * A, np.diag(h)]])     # матрица шага
            d = np.linalg.solve(J, -F(x, mu, tau))
            t = 1.0
            while np.any(A @ (x + t * d[:n]) - b <= 0) or np.any(mu + t * d[n:] <= 0):
                t /= 2                                                   # остаться строго внутри
            x, mu = x + t * d[:n], mu + t * d[n:]
            steps.append(dict(tau=tau, t=t, x=x.copy(), mu=mu.copy()))
    return x, mu, steps


def central_path(z, taus):
    """Точки центрального пути x(tau) для треугольника и f = 1/2 |x - z|^2: при каждом tau уравнения решаются
    методом Ньютона до машинной точности, старт — точка при прошлом tau (первая — из (1, 1), mu = (1, 1, 1))."""
    x, mu = np.array([1.0, 1.0]), np.ones(3)
    points = []
    for tau in taus:
        for _ in range(100):
            h = TRI_A @ x - TRI_B
            Fv = np.concatenate([x - z - TRI_A.T @ mu, mu * h - tau])
            if np.linalg.norm(Fv) < 1e-13:
                break
            J = np.block([[np.eye(2), -TRI_A.T], [mu[:, None] * TRI_A, np.diag(h)]])
            d = np.linalg.solve(J, -Fv)
            t = 1.0
            while np.any(TRI_A @ (x + t * d[:2]) - TRI_B <= 0) or np.any(mu + t * d[2:] <= 0):
                t /= 2
            x, mu = x + t * d[:2], mu + t * d[2:]
        points.append((x.copy(), mu.copy()))
    return points


def triangle_qp(a, x0, W0):
    """Ближайшая к a точка треугольника методом активного множества: H = I, q = -a."""
    return active_set_qp(np.eye(2), -np.asarray(a, float), TRI_A, TRI_B, x0, W0)


def klee_minty(n):
    """Куб Клее–Минти: max sum 2^(n-j) x_j при sum_{j<i} 2^(i-j+1) x_j + x_i <= 5^i, x >= 0.
    Возвращает (c, A, b) в форме min c^T x при A x >= b; первые n строк — x_j >= 0. Вершин 2^n."""
    A, b = [np.eye(n)[j] for j in range(n)], [0.0] * n
    for i in range(1, n + 1):
        row = np.zeros(n)
        for j in range(1, i):
            row[j - 1] = 2.0 ** (i - j + 1)
        row[i - 1] = 1.0
        A.append(-row)                                             # -row^T x >= -5^i
        b.append(-(5.0 ** i))
    c = -np.array([2.0 ** (n - j) for j in range(1, n + 1)])      # max -> min
    return c, np.array(A), np.array(b)


Z = np.array([2.0, 4.0])                                        # точка z основного примера


def draw_triangle(ax, xlim=(-0.6, 3.4), ylim=(-0.6, 4.4)):
    """Треугольник x1 >= 0, x2 >= 0, x1 + x2 <= 3 и номера сторон."""
    ax.add_patch(Polygon(TRI_VERTICES, closed=True, facecolor=AQUA, alpha=0.13, edgecolor="none"))
    ax.plot([0, 3, 0, 0], [0, 0, 3, 0], color=AQUA, lw=2)
    for text, xy in (("1", (-0.25, 1.4)), ("2", (1.45, -0.4)), ("3", (1.6, 1.55))):
        ax.text(*xy, text, color=GRAY, fontsize=12)
    ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="$x_1$", ylabel="$x_2$")
