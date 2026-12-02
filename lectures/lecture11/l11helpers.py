"""Вспомогательный код демонстраций лекции 11.

Ферма: FARM_A, FARM_B (стенки A x >= b, номера 1–4 в тексте — индексы 0–3), FARM_C (доход с гектара), FARM_H (QP),
       FARM_VERTICES; farm_income_lp(x), farm_income_qp(x).
Методы: lp_vertex_walk(g, A, b, x0, W0) — обход вершин для min g^T x при A x >= b;
        active_set_qp(H, q, A, b, x0, W0, E=None, e=None) — метод активного множества для QP.
        Оба возвращают список итераций (словари x, W, mu, ...). random_lp(rng, n, m) — случайная LP.
Портфель (упражнение 11.4): PF_R, PF_SIGMA. Рисовалка: draw_farm(ax); walls(W) — номера стенок как в тексте.

Файл генерируется скриптом scripts/build_lecture11.py из scripts/build_demo11.py — не правьте руками.
"""

from math import comb

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.optimize import linprog

BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#4a3aa7"
GRAY, INK = "#8a8985", "#0b0b0b"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.2, "legend.frameon": False})


# ---------------------------------------------------------------- методы (те же, что в demo11 / l11helpers.py)
# Ферма: x = (x1, x2) — гектары пшеницы и подсолнечника. Стенки h_i(x) = a_i^T x - b_i >= 0, номера 1–4 в тексте:
FARM_A = np.array([[1.0, 0.0],        # 1: x1 >= 0
                   [0.0, 1.0],        # 2: x2 >= 0
                   [-1.0, -1.0],      # 3: земля  10 - x1 - x2 >= 0
                   [-1.0, -2.0]])     # 4: вода   14 - x1 - 2 x2 >= 0
FARM_B = np.array([0.0, 0.0, -10.0, -14.0])
FARM_C = np.array([3.0, 4.0])         # доход с гектара; задача 1 (LP): min f = -c^T x
FARM_H = 0.4 * np.eye(2)              # задача 2 (QP): f = 1/2 x^T H x - c^T x = 0.2 x1^2 - 3 x1 + 0.2 x2^2 - 4 x2
FARM_VERTICES = np.array([[0.0, 0.0], [10.0, 0.0], [6.0, 4.0], [0.0, 7.0]])   # обход многоугольника


def lp_vertex_walk(g, A, b, x0, W0, rule="dantzig", maxit=5000):
    """Обход вершин (симплекс-метод) для min g^T x при A x >= b.
    Старт — вершина x0, W0 — номера (с нуля) n стенок, на которых она стоит.
    rule — какую стенку отпустить: "dantzig" — с самым отрицательным mu, "bland" — с наименьшим номером среди mu < 0.
    Возвращает список вершин: словари x, W, mu и, если шагали дальше, k (отпущенная стенка), d, t, j (новая стенка)."""
    x, W = np.array(x0, float), sorted(W0)
    trace = []
    for _ in range(maxit):
        AW = A[W]                                   # строки — нормали рабочих стенок, матрица n x n
        mu = np.linalg.solve(AW.T, g)               # grad f = A_W^T mu
        step = dict(x=x.copy(), W=list(W), mu=mu)
        trace.append(step)
        if mu.min() >= -1e-12:
            return trace                            # все mu >= 0 — ответ
        if rule == "dantzig":
            pos = int(np.argmin(mu))                # самый отрицательный множитель
        else:
            pos = int(np.flatnonzero(mu < -1e-12)[0])   # Бленд: наименьший номер среди отрицательных
        e = np.zeros(len(W))
        e[pos] = 1.0
        d = np.linalg.solve(AW, e)                  # a_k^T d = 1, у остальных рабочих a_i^T d = 0
        t, j = np.inf, None
        for i in range(len(A)):                     # до первой стенки, к которой идём (a_i^T d < 0)
            ad = A[i] @ d
            if i not in W and ad < -1e-12:
                ti = (A[i] @ x - b[i]) / (-ad)
                if ti < t:
                    t, j = ti, i
        if j is None:
            raise ValueError("доход растёт без предела: стенок на пути нет")
        step.update(k=W[pos], d=d, t=t, j=j)
        x = x + t * d
        W = sorted([i for i in W if i != W[pos]] + [j])
    raise RuntimeError("не сошлось за maxit шагов")


def active_set_qp(H, q, A, b, x0, W0, E=None, e=None, maxit=50):
    """Метод активного множества для min 1/2 x^T H x + q^T x при A x >= b (и равенствах E x = e).
    Старт x0 допустим, W0 — номера (с нуля) рабочих стенок. Шаг — к минимуму f на рабочих стенках
    (линейная система Лагранжа), укороченный до первой новой стенки.
    Возвращает список итераций: словари x, W, xhat (минимум на W), lam (множители равенств), mu (множители стенок W)
    и что сделано: k (отпущенная стенка) или t и j (длина шага и новая стенка; j = None — полный шаг)."""
    n = len(x0)
    E = np.zeros((0, n)) if E is None else np.atleast_2d(E)
    e = np.zeros(0) if e is None else np.atleast_1d(e)
    x, W = np.array(x0, float), sorted(W0)
    trace = []
    for _ in range(maxit):
        C = np.vstack([E, A[W]])                    # строки: равенства, затем рабочие стенки
        r = np.concatenate([e, b[W]])
        m = len(C)
        K = np.block([[H, -C.T], [C, np.zeros((m, m))]])
        sol = np.linalg.solve(K, np.concatenate([-q, r]))   # H x + q = C^T (lam, mu),  C x = r
        xhat, lam, mu = sol[:n], sol[n:n + len(E)], sol[n + len(E):]
        step = dict(x=x.copy(), W=list(W), xhat=xhat, lam=lam, mu=mu)
        trace.append(step)
        p = xhat - x
        if np.linalg.norm(p) < 1e-10:               # уже в минимуме на рабочих стенках
            if mu.size == 0 or mu.min() >= -1e-12:
                return trace                        # все mu >= 0 — ответ
            k = W[int(np.argmin(mu))]               # отпустить стенку с самым отрицательным mu
            step["k"] = k
            W.remove(k)
            continue
        t, j = 1.0, None                            # шаг к xhat, но не дальше первой новой стенки
        for i in range(len(A)):
            ap = A[i] @ p
            if i not in W and ap < -1e-12:
                ti = (A[i] @ x - b[i]) / (-ap)
                if ti < t:
                    t, j = ti, i
        step.update(t=t, j=j)
        x = x + t * p
        if j is not None:
            W = sorted(W + [j])
    raise RuntimeError("не сошлось за maxit шагов")


def farm_income_lp(x):
    """Доход задачи 1: 3 x1 + 4 x2."""
    return FARM_C @ np.asarray(x, float)


def farm_income_qp(x):
    """Доход задачи 2: (3 - 0.2 x1) x1 + (4 - 0.2 x2) x2."""
    x = np.asarray(x, float)
    return (3 - 0.2 * x[0]) * x[0] + (4 - 0.2 * x[1]) * x[1]


def random_lp(rng, n, m):
    """Случайная LP max c^T x при A x <= b, x >= 0 с n переменными и m ограничениями (для linprog: min -c^T x).
    Все числа положительны: x = 0 допустим, доход ограничен."""
    A = rng.uniform(0, 1, (m, n))
    b = rng.uniform(1, 2, m) * n / 4
    c = rng.uniform(0, 1, n)
    return c, A, b


# портфель (упражнение 11.4): четыре актива, учебные данные
PF_R = np.array([0.04, 0.08, 0.11, 0.15])               # средние доходности
PF_SIGMA = np.array([[0.0025, 0.0012, 0.0009, 0.0],     # ковариации доходностей
                     [0.0012, 0.0144, 0.0108, 0.0108],
                     [0.0009, 0.0108, 0.0324, 0.0216],
                     [0.0, 0.0108, 0.0216, 0.09]])


def walls(W):
    """Номера стенок в тексте лекции: 1–4 (в коде — с нуля)."""
    return "{" + ", ".join(str(i + 1) for i in W) + "}"


def draw_farm(ax):
    """Многоугольник фермы: допустимые планы задач 1 и 2."""
    ax.add_patch(Polygon(FARM_VERTICES, closed=True, facecolor=AQUA, alpha=0.15, edgecolor=AQUA, lw=2))
    ax.set_xlim(-0.5, 11)
    ax.set_ylim(-0.5, 11)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$ — пшеница, га")
    ax.set_ylabel("$x_2$ — подсолнечник, га")
