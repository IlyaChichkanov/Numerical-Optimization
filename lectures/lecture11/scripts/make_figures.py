"""Иллюстрации к конспекту лекции 11 -> папка ../img/ (коммитится в репозиторий).

Запуск:  uv run python lectures/lecture11/scripts/make_figures.py

Скрипт самодостаточен: ферма (LP и QP), обход вершин и метод активного множества определены здесь
тем же кодом, что в build_demo11.py / l11helpers.py; числа конспекта считаются в скрипте и проверяются ассертами.

Картинки в порядке появления в конспекте:
  00_farm                 введение: многоугольник фермы, прямые уровня дохода (LP) и окружности (QP); ответов нет
  01_vertex_multipliers   §1: вершина (0, 7) — рост дохода раскладывается по нормалям двух стенок, mu = (-1, 2)
  02_lp_path              §2.3: обход вершин (0, 0) -> (0, 7) -> (6, 4), доход 0 -> 28 -> 34
  03_qp_path              §3.3: метод активного множества (0, 0) -> (0, 7) -> (4.8, 4.6)
"""

from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon
from PIL import Image
from scipy.optimize import linprog

IMG = Path(__file__).resolve().parent.parent / "img"
IMG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#4a3aa7")
GRAY, INK = "#8a8985", "#0b0b0b"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.2, "grid.linewidth": 0.6,
    "lines.linewidth": 2, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 100,
})

MAX_WIDTH = 920        # px: картинка показывается с width до 900


def save(name: str, min_width: int = 500) -> None:
    plt.tight_layout()
    path = IMG / name
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    w, h = Image.open(path).size
    assert min_width <= w <= MAX_WIDTH, f"{name}: ширина {w} px — нужна {min_width}–{MAX_WIDTH}"
    print(f"   {name}: {w}x{h}")


def arrow(ax, p, q, color, lw=2.2, ms=16, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, zorder=6))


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


# ---------------------------------------------------------------- числа конспекта
G_LP = -FARM_C                                          # grad f задачи 1
Q_QP = -FARM_C                                          # линейная часть f задачи 2
U = np.linalg.solve(FARM_H, FARM_C)                     # лучший план без ограничений
assert np.allclose(U, [7.5, 10])

# вершины многоугольника: все стенки выполнены, две — равенства
for v in FARM_VERTICES:
    h = FARM_A @ v - FARM_B
    assert h.min() >= -1e-12 and np.sum(np.abs(h) < 1e-12) == 2, v

# §1: вершина (0, 7), стенки 1 и 4
mu_07 = np.linalg.solve(FARM_A[[0, 3]].T, G_LP)
assert np.allclose(mu_07, [-1, 2])
assert np.allclose(-G_LP, -mu_07[0] * FARM_A[0] + mu_07[1] * (-FARM_A[3]))    # (3, 4) = 1*(1, 0) + 2*(1, 2)

# §2.3: обход вершин задачи 1 из (0, 0)
lp = lp_vertex_walk(G_LP, FARM_A, FARM_B, [0, 0], [0, 1])
assert len(lp) == 3
assert np.allclose(lp[0]["x"], [0, 0]) and np.allclose(lp[0]["mu"], [-3, -4])
assert lp[0]["k"] == 1 and np.allclose(lp[0]["d"], [0, 1]) and np.isclose(lp[0]["t"], 7) and lp[0]["j"] == 3
assert np.allclose(lp[1]["x"], [0, 7]) and lp[1]["W"] == [0, 3] and np.allclose(lp[1]["mu"], [-1, 2])
assert lp[1]["k"] == 0 and np.allclose(lp[1]["d"], [1, -0.5]) and np.isclose(lp[1]["t"], 6) and lp[1]["j"] == 2
assert np.allclose(lp[2]["x"], [6, 4]) and lp[2]["W"] == [2, 3] and np.allclose(lp[2]["mu"], [2, 1])
assert [farm_income_lp(s["x"]) for s in lp] == [0, 28, 34]
# дальние стенки на тех же рёбрах: земля на t = 10 (первое ребро), x2 >= 0 на t = 14 (второе)
assert np.isclose((FARM_A[2] @ [0, 0] - FARM_B[2]) / -(FARM_A[2] @ [0, 1]), 10)
assert np.isclose((FARM_A[1] @ [0, 7] - FARM_B[1]) / -(FARM_A[1] @ [1, -0.5]), 14)
# за шаг f меняется на mu_k * t: -4 * 7 = -28, -1 * 6 = -6
assert np.isclose(lp[0]["mu"][1] * lp[0]["t"], -28) and np.isclose(lp[1]["mu"][0] * lp[1]["t"], -6)

# проверка солвером: linprog (HiGHS, двойственный симплекс)
res = linprog(G_LP, A_ub=[[1, 1], [1, 2]], b_ub=[10, 14], bounds=(0, None), method="highs-ds")
assert np.allclose(res.x, [6, 4]) and np.isclose(-res.fun, 34)
assert np.allclose(res.ineqlin.marginals, [-2, -1])      # производные min f по запасам: наши mu со знаком минус
assert res.nit == 2                                      # столько же шагов, сколько у нашего обхода вершин
# §4: случайные LP со 100 переменными и 200 ограничениями — десятки итераций при C(300, 100) > 1e81 вариантах
rng = np.random.default_rng(2026)
nits = []
for _ in range(5):
    c_r, A_r, b_r = random_lp(rng, 100, 200)
    nits.append(linprog(-c_r, A_ub=A_r, b_ub=b_r, bounds=(0, None), method="highs-ds").nit)
assert nits == [70, 58, 60, 69, 61], nits
assert 81 < np.log10(float(comb(300, 100))) < 82
# упражнение 11.3: наш обход вершин на тех же LP из x = 0 — правило Данцига и правило Бленда
rng = np.random.default_rng(2026)
steps = {"dantzig": [], "bland": []}
for k in range(5):
    c_r, A_r, b_r = random_lp(rng, 100, 200)
    A_w = np.vstack([np.eye(100), -A_r])             # стенки x_i >= 0 и b - A x >= 0
    b_w = np.concatenate([np.zeros(100), -b_r])
    ref = linprog(-c_r, A_ub=A_r, b_ub=b_r, bounds=(0, None), method="highs-ds")
    for rule in steps:
        tr = lp_vertex_walk(-c_r, A_w, b_w, np.zeros(100), range(100), rule=rule)
        assert np.isclose(c_r @ tr[-1]["x"], -ref.fun)
        steps[rule].append(len(tr) - 1)
assert steps == {"dantzig": [30, 58, 36, 42, 30], "bland": [845, 628, 339, 471, 759]}, steps
bland_farm = lp_vertex_walk(G_LP, FARM_A, FARM_B, [0, 0], [0, 1], rule="bland")
assert [list(s["x"]) for s in bland_farm] == [[0, 0], [10, 0], [6, 4]]

# §2.4: двойственная задача — цены земли и воды
dual = linprog([10, 14], A_ub=[[-1, -1], [-1, -2]], b_ub=[-3, -4], bounds=(0, None), method="highs-ds")
assert np.allclose(dual.x, [2, 1]) and np.isclose(dual.fun, 34)
assert np.allclose(dual.x, lp[2]["mu"])                  # цены = множители земли и воды в ответе
y_try = np.array([3.0, 1.0])                             # допустимые цены, не лучшие
assert y_try.sum() >= 3 and y_try[0] + 2 * y_try[1] >= 4 and 10 * y_try[0] + 14 * y_try[1] == 44
# +1 га земли: ответ на тех же стенках
x_land11 = np.linalg.solve([[1, 1], [1, 2]], [11, 14])
assert np.allclose(x_land11, [8, 3]) and farm_income_lp(x_land11) == 36
x_water15 = np.linalg.solve([[1, 1], [1, 2]], [10, 15])    # +1 единица воды
assert np.allclose(x_water15, [5, 5]) and farm_income_lp(x_water15) == 35

# §3.3: метод активного множества для задачи 2 из (0, 0)
qp = active_set_qp(FARM_H, Q_QP, FARM_A, FARM_B, [0, 0], [0, 1])
assert len(qp) == 5
assert np.allclose(qp[0]["mu"], [-3, -4]) and qp[0]["k"] == 1
assert qp[1]["W"] == [0] and np.allclose(qp[1]["xhat"], [0, 10]) and np.isclose(qp[1]["t"], 0.7) and qp[1]["j"] == 3
assert np.allclose(qp[2]["x"], [0, 7]) and qp[2]["W"] == [0, 3] and np.allclose(qp[2]["mu"], [-2.4, 0.6]) and qp[2]["k"] == 0
assert qp[3]["W"] == [3] and np.allclose(qp[3]["xhat"], [4.8, 4.6]) and qp[3]["t"] == 1 and qp[3]["j"] is None
assert np.allclose(qp[4]["x"], [4.8, 4.6]) and np.allclose(qp[4]["mu"], [1.08])
assert np.isclose(FARM_A[2] @ [4.8, 4.6] - FARM_B[2], 0.6)               # земля в ответе с запасом 0.6
assert np.isclose(farm_income_qp([4.8, 4.6]), 23.96) and np.isclose(farm_income_qp([6, 4]), 23.6)
assert np.isclose(farm_income_qp([0, 7]), 18.2)

# семинар С1: цены (4, 3) — один шаг (0, 0) -> (10, 0)
c1 = lp_vertex_walk(-np.array([4.0, 3.0]), FARM_A, FARM_B, [0, 0], [0, 1])
assert len(c1) == 2 and np.allclose(c1[0]["mu"], [-4, -3]) and c1[0]["k"] == 0 and np.isclose(c1[0]["t"], 10)
assert np.allclose(c1[1]["x"], [10, 0]) and c1[1]["W"] == [1, 2] and np.allclose(c1[1]["mu"], [1, 4])
dual_c1 = linprog([10, 14], A_ub=[[-1, -1], [-1, -2]], b_ub=[-4, -3], bounds=(0, None), method="highs-ds")
assert np.allclose(dual_c1.x, [4, 0]) and np.isclose(dual_c1.fun, 40)
# семинар С2: цена падает быстрее, (3 - 0.5 x1) x1 + (4 - 0.5 x2) x2 — ответ внутри
c2 = active_set_qp(np.eye(2), Q_QP, FARM_A, FARM_B, [0, 0], [0, 1])
assert np.allclose(c2[-1]["x"], [3, 4]) and c2[-1]["W"] == []
assert np.allclose(c2[1]["xhat"], [0, 4]) and c2[1]["j"] is None and np.allclose(c2[2]["mu"], [-3])

# упражнение 11.0: вершина (10, 0) задачи 1
ex0 = lp_vertex_walk(G_LP, FARM_A, FARM_B, [10, 0], [1, 2])
assert np.allclose(ex0[0]["mu"], [-1, 3]) and ex0[0]["k"] == 1 and np.allclose(ex0[0]["d"], [-1, 1])
assert np.isclose(ex0[0]["t"], 4) and ex0[0]["j"] == 3 and np.allclose(ex0[1]["x"], [6, 4])
# упражнение 11.1: задача 2 из (10, 0)
ex1 = active_set_qp(FARM_H, Q_QP, FARM_A, FARM_B, [10, 0], [1, 2])
assert np.allclose(ex1[0]["mu"], [-5, -1]) and ex1[0]["k"] == 1
assert np.allclose(ex1[1]["xhat"], [3.75, 6.25]) and np.isclose(ex1[1]["t"], 0.64) and ex1[1]["j"] == 3
assert np.allclose(ex1[2]["x"], [6, 4]) and np.allclose(ex1[2]["mu"], [-1.2, 1.8]) and ex1[2]["k"] == 2
assert np.allclose(ex1[-1]["x"], [4.8, 4.6]) and np.allclose(ex1[-1]["mu"], [1.08])
# упражнение 11.4: портфель из (0, 0, 0.75, 0.25), x_1 = x_2 = 0 — рабочие стенки
pf = active_set_qp(PF_SIGMA, np.zeros(4), np.eye(4), np.zeros(4), [0, 0, 0.75, 0.25], [0, 1],
                   E=np.vstack([np.ones(4), PF_R]), e=[1, 0.12])
moves = [s for s in pf if "t" in s]
assert len(moves) == 3 and [s.get("j") for s in moves] == [None, 0, None]
assert [s.get("k") for s in pf if "k" in s] == [0, 1]
assert np.allclose(pf[-1]["x"], [0, 0.1414, 0.5026, 0.3560], atol=5e-5) and pf[-1]["W"] == [0]
assert np.isclose(pf[-1]["mu"][0], 0.0082, atol=5e-5)
assert np.allclose(pf[-1]["lam"], [-0.0265, 0.4731], atol=5e-5)
print("числа конспекта: ассерты прошли")


# ---------------------------------------------------------------- рисование
def draw_farm(ax, xmax=11.0, ymax=11.0, labels=True, land=True, land_xy=(2.85, 7.55)):
    """Многоугольник фермы; прямые земли и воды целиком — пунктиром, подписи — на их продолжениях вне поля."""
    ax.add_patch(Polygon(FARM_VERTICES, closed=True, facecolor=AQUA, alpha=0.15, edgecolor="none", zorder=1))
    xs = np.linspace(0, xmax, 2)
    if land:
        ax.plot(xs, 10 - xs, color=GRAY, lw=1.2, ls="--", zorder=2)      # прямая земли целиком
    ax.plot(xs, (14 - xs) / 2, color=GRAY, lw=1.2, ls="--", zorder=2)    # прямая воды целиком
    ax.plot(np.r_[FARM_VERTICES[:, 0], 0], np.r_[FARM_VERTICES[:, 1], 0], color=AQUA, lw=2.2, zorder=3)
    if labels:
        ax.text(*land_xy, "земля", color=GRAY, fontsize=11, rotation=-45, ha="center", va="center")
        ax.text(8.75, 3.0, "вода", color=GRAY, fontsize=11, rotation=-26.6, ha="center", va="center")
    ax.set_xlim(-0.6, xmax)
    ax.set_ylim(-0.6, ymax)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$ — пшеница, га")
    ax.set_ylabel("$x_2$ — подсолнечник, га")


print("рисую:")

# 00 — введение: одна ферма, две задачи
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9))
ax = axes[0]
draw_farm(ax)
xs = np.linspace(-0.6, 11, 2)
for level in (10, 20, 30, 40):
    ax.plot(xs, (level - 3 * xs) / 4, color=BLUE, lw=1, alpha=0.7, zorder=2)
arrow(ax, (1.0, 1.0), (1.0 + 3 * 0.55, 1.0 + 4 * 0.55), BLUE)
ax.text(2.0, 0.55, "доход растёт", color=BLUE, fontsize=10.5)
ax.set_title("Задача 1: доход постоянен")
ax = axes[1]
draw_farm(ax)
t = np.linspace(0, 2 * np.pi, 200)
for rad in (2.5, 5, 7.5, 10):
    ax.plot(U[0] + rad * np.cos(t), U[1] + rad * np.sin(t), color=ORANGE, lw=1, alpha=0.7, zorder=2)
ax.plot(*U, "o", color=ORANGE, ms=7, zorder=5)
ax.annotate("$u$ — лучший план\nбез ограничений", U, (5.0, 10.4), fontsize=10.5, color=INK,
            ha="right", va="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
ax.set_title("Задача 2: цена падает")
save("00_farm.png", min_width=800)

# 01 — §1: вершина (0, 7), раскладываем рост дохода по нормалям стенок
fig, ax = plt.subplots(figsize=(8.8, 6.0))
draw_farm(ax, xmax=8.0, ymax=10.6, labels=False, land=False)
ax.text(4.6, 5.0, "стенка воды", color=GRAY, fontsize=11, rotation=-26.6, ha="center")
ax.text(-0.15, 5.2, "стенка $x_1=0$", color=GRAY, fontsize=11, ha="right")
v = np.array([0.0, 7.0])
s = 0.62                                                   # масштаб стрелок
a = v + s * np.array([1.0, 0.0])                           # 1*(1, 0): от стенки x1 = 0 внутрь
c_end = v + s * FARM_C                                     # (3, 4): куда растёт доход
ax.plot([a[0], c_end[0]], [a[1], c_end[1]], color=GRAY, lw=1, ls=":", zorder=4)
ax.plot([v[0] + s * 2, c_end[0]], [v[1] + s * 4, c_end[1]], color=GRAY, lw=1, ls=":", zorder=4)
arrow(ax, v, c_end, BLUE)
arrow(ax, v, a, RED)
arrow(ax, v, v + s * np.array([2.0, 4.0]), AQUA)
ax.plot(*v, "o", color=INK, ms=7, zorder=7)
ax.text(c_end[0] + 0.12, c_end[1] + 0.05, "рост дохода $(3,\\ 4)$", color=BLUE, fontsize=11, va="bottom")
ax.text(0.8, 7.2, "$1\\cdot(1,\\ 0)$: от стенки $x_1=0$ внутрь,\n$\\mu_1=-1$ — стенку отпустить",
        color=RED, fontsize=11, va="top")
ax.text(2.35, 8.85, "$2\\cdot(1,\\ 2)$: в стенку воды,\n$\\mu_4=2$ — стенка держит", color=AQUA, fontsize=11, va="center")
ax.text(-0.15, 7.0, "$(0,\\ 7)$", color=INK, fontsize=11, ha="right", va="center")
ax.set_xlim(-1.6, 8.0)
ax.set_ylim(4.2, 10.6)
ax.set_title("Вершина $(0,\\ 7)$: какую стенку отпустить")
save("01_vertex_multipliers.png", min_width=600)

# 02 — §2.3: обход вершин
fig, ax = plt.subplots(figsize=(9.4, 6.8))
draw_farm(ax, xmax=14.8, ymax=10.8, land_xy=(3.75, 6.6))
xs = np.linspace(-0.6, 14.8, 2)
for level in (28, 34):
    ax.plot(xs, (level - 3 * xs) / 4, color=BLUE, lw=1, alpha=0.6, zorder=2)
pts = [s["x"] for s in lp]
for p, q in zip(pts[:-1], pts[1:]):
    arrow(ax, p, q, ORANGE, lw=2.6)
for p in pts[:-1]:
    ax.plot(*p, "o", color=ORANGE, ms=8, zorder=7)
ax.plot(*pts[-1], "*", color=RED, ms=17, zorder=8)
ax.plot([0, 14], [10, 0], "x", color=GRAY, ms=10, mew=2, zorder=7)
ax.text(0.25, 10.1, "земля: $t=10$, дальше", color=GRAY, fontsize=10.5, va="center")
ax.text(13.9, 0.45, "$x_2=0$: $t=14$,\nдальше", color=GRAY, fontsize=10.5, ha="right")
ax.text(0.3, 0.35, "$(0,\\ 0)$: доход 0, $\\mu=(-3,\\ -4)$", fontsize=11, va="bottom")
ax.text(0.3, 7.35, "$(0,\\ 7)$: доход 28, $\\mu=(-1,\\ 2)$", fontsize=11, va="bottom")
ax.text(6.3, 4.25, "$(6,\\ 4)$: доход 34,\n$\\mu=(2,\\ 1)$ — ответ", fontsize=11, va="bottom")
ax.text(0.3, 3.4, "$t=7$", color=ORANGE, fontsize=11)
ax.text(2.6, 4.75, "$t=6$", color=ORANGE, fontsize=11)
ax.set_title("Задача 1: обход вершин")
save("02_lp_path.png", min_width=800)

# 03 — §3.3: метод активного множества
fig, ax = plt.subplots(figsize=(9.2, 6.9))
draw_farm(ax, xmax=11.0, ymax=11.0)
t = np.linspace(0, 2 * np.pi, 200)
for rad in (np.linalg.norm(U - [4.8, 4.6]), 7.5, 9.5):
    ax.plot(U[0] + rad * np.cos(t), U[1] + rad * np.sin(t), color=ORANGE, lw=1, alpha=0.6, zorder=2)
ax.plot(*U, "o", color=ORANGE, ms=6, zorder=5)
ax.text(U[0] + 0.2, U[1] + 0.2, "$u$", color=ORANGE, fontsize=12)
ax.plot([0, 0], [7, 10], color=VIOLET, lw=1.5, ls="--", zorder=4)
ax.plot(0, 10, "o", mfc="white", mec=VIOLET, mew=2, ms=9, zorder=7)
ax.text(0.3, 10.0, "минимум на прямой $x_1=0$:\n$(0,\\ 10)$ — за стенкой воды", color=VIOLET, fontsize=10.5, va="center")
qpts = [np.array([0.0, 0.0]), np.array([0.0, 7.0]), np.array([4.8, 4.6])]
for p, q in zip(qpts[:-1], qpts[1:]):
    arrow(ax, p, q, VIOLET, lw=2.6)
for p in qpts[:-1]:
    ax.plot(*p, "o", color=VIOLET, ms=8, zorder=7)
ax.plot(4.8, 4.6, "*", color=RED, ms=17, zorder=8)
ax.plot(6, 4, "o", color=GRAY, ms=8, zorder=6)
ax.text(6.3, 4.1, "$(6,\\ 4)$ — ответ задачи 1", color=GRAY, fontsize=10.5, va="bottom")
ax.text(0.3, 3.4, "$t=0.7$", color=VIOLET, fontsize=11)
ax.text(-0.3, 7.0, "$(0,\\ 7)$: $\\mu=(-2.4,\\ 0.6)$", fontsize=11, ha="right", va="center")
ax.text(4.9, 5.1, "$(4.8,\\ 4.6)$: $\\mu_4=1.08$ — ответ", fontsize=11, va="bottom")
ax.set_xlim(-4.6, 11.0)
ax.set_title("Задача 2: метод активного множества")
save("03_qp_path.png", min_width=800)
print("готово")
