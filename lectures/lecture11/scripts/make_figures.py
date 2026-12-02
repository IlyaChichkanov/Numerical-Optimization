"""Иллюстрации к конспекту лекции 11 -> папка ../img/ (коммитится в репозиторий).

Запуск:  uv run python lectures/lecture11/scripts/make_figures.py

Один пример на всю лекцию — треугольник x1 >= 0, x2 >= 0, x1 + x2 <= 3. QP: f = 1/2 |x - z|^2, LP: f = c^T x.
Метод активного множества и обход вершин определены здесь; все числа конспекта, семинара и упражнений проверяются ассертами.

Картинки в порядке появления в конспекте:
  01_three_answers   §0: три положения z — ответ внутри, на стороне, в вершине
  02_kkt_cone        §1: условия минимума — -grad f в конусе внешних нормалей; при mu_1 < 0 точка не минимум
  03_step_length     §2.2: длина шага — запасы стенок вдоль отрезка x + t p, шаг укорачивается и полный
  04_qp_path         §3: путь метода при z = (2, 4): (0, 0) -> (0, 3) -> (0.5, 2.5)
  05_lp_path         §4: LP min -2 x1 - 4 x2: обход вершин (0, 0) -> (0, 3)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon
from PIL import Image

IMG = Path(__file__).resolve().parent.parent / "img"
IMG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#4a3aa7")
GRAY, INK = "#8a8985", "#0b0b0b"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11, "legend.fontsize": 10.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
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


def arrow(ax, p, q, color, lw=2.4, ms=15, ls="-", z=6):
    ax.add_patch(FancyArrowPatch(tuple(p), tuple(q), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, zorder=z))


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


def triangle_qp(a, x0, W0):
    """Ближайшая к a точка треугольника методом активного множества: H = I, q = -a."""
    return active_set_qp(np.eye(2), -np.asarray(a, float), TRI_A, TRI_B, x0, W0)


# ---------------------------------------------------------------- числа конспекта
def close(u, v):
    return np.allclose(u, v, atol=1e-12)


# §0: три положения z — три вида ответа
ans_in = triangle_qp([1, 1], [1, 1], [])[-1]
ans_edge = triangle_qp([2, 4], [0, 0], [0, 1])[-1]
ans_corner = triangle_qp([-1, 4], [0, 0], [0, 1])[-1]
assert close(ans_in["x"], [1, 1]) and ans_in["W"] == []
assert close(ans_edge["x"], [0.5, 2.5]) and ans_edge["W"] == [2] and close(ans_edge["mu"], [1.5])
assert close(ans_corner["x"], [0, 3]) and ans_corner["W"] == [0, 2] and close(ans_corner["mu"], [2, 1])

# §1: в вершине (0, 3) при a = (-1, 4) — минимум, при z = (2, 4) — нет
OUT_NORMAL = {0: np.array([-1.0, 0.0]), 1: np.array([0.0, -1.0]), 2: np.array([1.0, 1.0])}   # внешние нормали
mu_vertex = np.linalg.solve(np.column_stack([OUT_NORMAL[0], OUT_NORMAL[2]]), np.array([-1, 4]) - [0, 3])
mu_bad = np.linalg.solve(np.column_stack([OUT_NORMAL[0], OUT_NORMAL[2]]), np.array([2, 4]) - [0, 3])
assert close(mu_vertex, [2, 1]) and close(mu_bad, [-1, 1])
d_bad = np.array([1.0, -1.0])                                   # от стенки 1 по стенке 3: a_1^T d = 1, a_3^T d = 0
assert close([TRI_A[0] @ d_bad, TRI_A[2] @ d_bad], [1, 0])
assert np.isclose((np.array([0, 3]) - [2, 4]) @ d_bad, -1)      # grad f^T d = mu_1 = -1

# §2.1: минимум при равенстве стенки 3 — система 3 x 3
K3 = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-1.0, -1.0, 0.0]])
assert close(np.linalg.solve(K3, [2, 4, -3]), [0.5, 2.5, 1.5])

# §2.2: длина шага из x = (1, 0.5) при W пустом
x_step = np.array([1.0, 0.5])
assert close(TRI_A @ x_step - TRI_B, [1, 0.5, 1.5])             # запасы h_1, h_2, h_3
t_cut, j_cut = step_length(TRI_A, TRI_B, x_step, np.array([-1.0, 4.5]) - x_step, [])
assert np.isclose(t_cut, 0.5) and j_cut == 0
assert np.isclose(1.5 / 2, 0.75)                                # t_3 = h_3 / (-a_3^T p) = 1.5 / 2
assert close(x_step + t_cut * (np.array([-1.0, 4.5]) - x_step), [0, 2.5])
t_full, j_full = step_length(TRI_A, TRI_B, x_step, np.array([0.5, 1.5]) - x_step, [])
assert t_full == 1 and j_full is None

# §3: путь метода при z = (2, 4)
path = triangle_qp([2, 4], [0, 0], [0, 1])
assert len(path) == 5
assert close(path[0]["mu"], [-2, -4]) and path[0]["k"] == 1
assert path[1]["W"] == [0] and close(path[1]["xhat"], [0, 4]) and close(path[1]["mu"], [-2])
assert np.isclose(path[1]["t"], 0.75) and path[1]["j"] == 2
assert close(path[2]["x"], [0, 3]) and path[2]["W"] == [0, 2] and close(path[2]["mu"], [-1, 1]) and path[2]["k"] == 0
assert path[3]["W"] == [2] and close(path[3]["xhat"], [0.5, 2.5]) and path[3]["t"] == 1 and path[3]["j"] is None
assert close(path[4]["x"], [0.5, 2.5]) and close(path[4]["mu"], [1.5])
f_path = [0.5 * np.sum((s["x"] - [2, 4]) ** 2) for s in path]
assert close(f_path, [10, 10, 2.5, 2.5, 2.25])                  # f не растёт

# §4: LP min -2 x1 - 4 x2
lp = lp_vertex_walk(np.array([-2.0, -4.0]), TRI_A, TRI_B, [0, 0], [0, 1])
assert len(lp) == 2 and close(lp[0]["mu"], [-2, -4]) and lp[0]["k"] == 1 and close(lp[0]["d"], [0, 1])
assert np.isclose(lp[0]["t"], 3) and lp[0]["j"] == 2
assert close(lp[1]["x"], [0, 3]) and lp[1]["W"] == [0, 2] and close(lp[1]["mu"], [2, 4])
assert np.isclose(np.array([-2, -4]) @ lp[1]["x"], -12)

# семинар С1: QP при a = (5, 1) — ответ в вершине (3, 0)
c1 = triangle_qp([5, 1], [0, 0], [0, 1])
assert close(c1[0]["mu"], [-5, -1]) and c1[0]["k"] == 0
assert close(c1[1]["xhat"], [5, 0]) and np.isclose(c1[1]["t"], 0.6) and c1[1]["j"] == 2
assert close(c1[-1]["x"], [3, 0]) and c1[-1]["W"] == [1, 2] and close(c1[-1]["mu"], [1, 2]) and len(c1) == 3
# семинар С2: LP min -x1 - 3 x2 из вершины (3, 0)
c2 = lp_vertex_walk(np.array([-1.0, -3.0]), TRI_A, TRI_B, [3, 0], [1, 2])
assert close(c2[0]["mu"], [-2, 1]) and c2[0]["k"] == 1 and close(c2[0]["d"], [-1, 1]) and np.isclose(c2[0]["t"], 3)
assert close(c2[1]["x"], [0, 3]) and close(c2[1]["mu"], [2, 3]) and len(c2) == 2
assert np.isclose(np.array([-1, -3]) @ [3, 0], -3) and np.isclose(np.array([-1, -3]) @ [0, 3], -9)
# семинар С3: двойственная к С2 — max b^T y при A^T y = c, y >= 0
y_c3 = np.array([2.0, 0.0, 3.0])
assert close(TRI_A.T @ y_c3, [-1, -3]) and np.isclose(TRI_B @ y_c3, -9)
y_try = np.array([3.0, 1.0, 4.0])                               # допустимые y, не лучшие
assert close(TRI_A.T @ y_try, [-1, -3]) and np.isclose(TRI_B @ y_try, -12)

# упражнение 11.0: вершина (0, 3) при a = (-1, 5)
mu_ex0 = np.linalg.solve(np.column_stack([TRI_A[0], TRI_A[2]]), np.array([0, 3]) - [-1, 5])
assert close(mu_ex0, [3, 2])
# упражнение 11.1: a = (4, 2) из (0, 0)
ex1 = triangle_qp([4, 2], [0, 0], [0, 1])
assert close(ex1[0]["mu"], [-4, -2]) and ex1[0]["k"] == 0 and np.isclose(ex1[1]["t"], 0.75)
assert close(ex1[2]["x"], [3, 0]) and close(ex1[2]["mu"], [-1, 1]) and close(ex1[-1]["x"], [2.5, 0.5])
assert close(ex1[-1]["mu"], [1.5])
# упражнение 11.2: тот же ответ из разных стартов при z = (2, 4)
for x0, W0 in (([0, 0], [0, 1]), ([3, 0], [1, 2]), ([1, 1], [])):
    assert close(triangle_qp([2, 4], x0, W0)[-1]["x"], [0.5, 2.5])
print("числа конспекта: ассерты прошли")


# ---------------------------------------------------------------- рисование
def draw_triangle(ax, xlim=(-1.6, 3.4), ylim=(-0.6, 4.6), labels=True):
    """Треугольник и номера стенок."""
    ax.add_patch(Polygon(TRI_VERTICES, closed=True, facecolor=AQUA, alpha=0.13, edgecolor="none", zorder=1))
    ax.plot([0, 3, 0, 0], [0, 0, 3, 0], color=AQUA, lw=2, zorder=2)
    if labels:
        ax.text(-0.12, 0.6, "1", color=GRAY, fontsize=12, ha="right")
        ax.text(1.45, -0.42, "2", color=GRAY, fontsize=12)
        ax.text(1.62, 1.52, "3", color=GRAY, fontsize=12)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")


def circles(ax, a, radii, alpha=0.5):
    t = np.linspace(0, 2 * np.pi, 300)
    for r in radii:
        ax.plot(a[0] + r * np.cos(t), a[1] + r * np.sin(t), color=ORANGE, lw=0.9, alpha=alpha, zorder=2)


def notes(ax, lines, step=0.075, start=-0.1):
    """Подписи под панелью построчно: (текст, цвет)."""
    for k, (text, color) in enumerate(lines):
        ax.text(0.0, start - step * k, text, color=color, fontsize=11, transform=ax.transAxes, va="top")


print("рисую:")

# 01 — три положения z
fig, ax = plt.subplots(figsize=(7.4, 7.6))
draw_triangle(ax)
cases = [((1.0, 1.0), ans_in["x"], AQUA), ((2.0, 4.0), ans_edge["x"], BLUE), ((-1.0, 4.0), ans_corner["x"], VIOLET)]
for a_i, x_i, color in cases:
    ax.plot([a_i[0], x_i[0]], [a_i[1], x_i[1]], color=color, lw=1.4, ls="--", zorder=3)
    ax.plot(*a_i, "x", color=color, ms=9, mew=2.2, zorder=5)
    ax.plot(*x_i, "o", color=color, ms=8, zorder=6)
ax.text(1.15, 1.12, "$z$", color=AQUA, fontsize=13)
ax.text(2.12, 4.0, "$z$", color=BLUE, fontsize=13, va="center")
ax.text(-1.12, 4.12, "$z$", color=VIOLET, fontsize=13, ha="right")
ax.set_title("Три положения $z$ — три вида ответа")
notes(ax, [("$z$ внутри: ответ $=z$, равенств нет", AQUA),
           ("$z$ напротив стороны 3: ответ на ней", BLUE),
           ("$z$ напротив угла: ответ в вершине, стенки 1 и 3", VIOLET)])
save("01_three_answers.png")

# 02 — условия минимума: конус внешних нормалей
fig, axes = plt.subplots(2, 2, figsize=(9.2, 10.2))
s = 0.5                                                          # масштаб стрелок


def cone(ax, x, dirs, length=2.2):
    angles = sorted(np.arctan2(d[1], d[0]) for d in dirs)
    ang = np.linspace(angles[0], angles[1], 50)
    pts = np.vstack([x, np.column_stack([x[0] + length * np.cos(ang), x[1] + length * np.sin(ang)])])
    ax.add_patch(Polygon(pts, closed=True, facecolor=YELLOW, alpha=0.22, edgecolor="none", zorder=3))
    for d in dirs:
        u = d / np.linalg.norm(d)
        ax.plot([x[0], x[0] + length * u[0]], [x[1], x[1] + length * u[1]], color=YELLOW, lw=1.2, zorder=3)


def kkt_panel(ax, a, x, title, note, r_scale=(0.55, 1.0, 1.35)):
    a, x = np.asarray(a, float), np.asarray(x, float)
    draw_triangle(ax)
    r0 = np.linalg.norm(a - x)
    circles(ax, a, [0.6, 1.2, 1.8] if r0 < 1e-9 else [r0 * k for k in r_scale], alpha=0.55)
    ax.plot(*a, "x", color=ORANGE, ms=9, mew=2.2, zorder=5)
    ax.text(a[0] + 0.12, a[1] + 0.08, "$z$", color=ORANGE, fontsize=12)
    ax.plot(*x, "o", color=INK, ms=7, zorder=8)
    ax.set_title(title)
    ax.set_xlabel(note, fontsize=11, labelpad=8)


ax = axes[0, 0]
kkt_panel(ax, [1, 1], [1, 1], "Минимум внутри", "работающих стенок нет\n$\\nabla f=0$, все $\\mu_i=0$")

ax = axes[0, 1]
kkt_panel(ax, [2, 4], [0.5, 2.5], "Минимум на стороне",
          "работает стенка 3\n$-\\nabla f=\\mu_3\\,(1,\\ 1)$, $\\mu_3=1.5\\geq0$")
u = OUT_NORMAL[2] / np.linalg.norm(OUT_NORMAL[2])
ax.plot([0.5, 0.5 + 2.2 * u[0]], [2.5, 2.5 + 2.2 * u[1]], color=YELLOW, lw=1.6, zorder=3)
arrow(ax, (0.5, 2.5), (0.5 + s * 1.5, 2.5 + s * 1.5), BLUE)
ax.text(1.05, 2.55, "$-\\nabla f$", color=BLUE, fontsize=12)

for ax, a, mu, title, note in (
        (axes[1, 0], np.array([-1.0, 4.0]), mu_vertex, "Минимум в вершине",
         "работают 1 и 3: $-\\nabla f=2\\cdot(-1,\\ 0)+1\\cdot(1,\\ 1)$\n$\\mu_1=2\\geq0$, $\\mu_3=1\\geq0$: стрелка внутри конуса"),
        (axes[1, 1], np.array([2.0, 4.0]), mu_bad, "Не минимум: $\\mu_1<0$",
         "$-\\nabla f=(2,\\ 1)=-1\\cdot(-1,\\ 0)+1\\cdot(1,\\ 1)$\n$\\mu_1=-1<0$: стрелка вне конуса")):
    x = np.array([0.0, 3.0])
    kkt_panel(ax, a, x, title, note)
    cone(ax, x, [OUT_NORMAL[0], OUT_NORMAL[2]])
    c1_, c3_ = s * mu[0] * OUT_NORMAL[0], s * mu[1] * OUT_NORMAL[2]
    ax.plot([x[0] + c1_[0], x[0] + c1_[0] + c3_[0]], [x[1] + c1_[1], x[1] + c1_[1] + c3_[1]], ":", color=GRAY, lw=1.2)
    ax.plot([x[0] + c3_[0], x[0] + c1_[0] + c3_[0]], [x[1] + c3_[1], x[1] + c1_[1] + c3_[1]], ":", color=GRAY, lw=1.2)
    arrow(ax, x, x + c1_, AQUA if mu[0] >= 0 else RED, lw=2)
    arrow(ax, x, x + c3_, AQUA, lw=2)
    arrow(ax, x, x + s * (a - x), BLUE)
ax = axes[1, 0]
ax.text(-1.6, 2.72, "$2\\cdot(-1,\\ 0)$", color=AQUA, fontsize=11)
ax.text(0.55, 3.45, "$1\\cdot(1,\\ 1)$", color=AQUA, fontsize=11)
ax.text(-0.5, 3.62, "$-\\nabla f$", color=BLUE, fontsize=12, ha="right")
ax = axes[1, 1]
arrow(ax, (0, 3), (0.5, 2.5), VIOLET, lw=2, ls="--")
ax.plot(0.5, 2.5, "o", mfc="white", mec=VIOLET, mew=1.8, ms=7, zorder=8)
ax.text(0.62, 2.98, "$-1\\cdot(-1,\\ 0)$: от стенки 1", color=RED, fontsize=10.5, va="center")
ax.text(0.2, 3.65, "$1\\cdot(1,\\ 1)$", color=AQUA, fontsize=11)
ax.text(1.05, 3.25, "$-\\nabla f$", color=BLUE, fontsize=12)
ax.text(0.9, 2.5, "по стенке 3 от стенки 1:\n$f$ уменьшается", color=VIOLET, fontsize=10.5, va="center")
plt.tight_layout(h_pad=3.0)
save("02_kkt_cone.png", min_width=800)

# 03 — длина шага
WALL_COLOR = {0: RED, 1: GRAY, 2: BLUE}
fig, axes = plt.subplots(2, 2, figsize=(9.2, 9.0), gridspec_kw={"width_ratios": [1, 1.05]})
for row, (xhat, title, tmax) in enumerate(((np.array([-1.0, 4.5]), "Шаг укорачивается: $t=0.5$", 1.3),
                                           (np.array([0.5, 1.5]), "Шаг полный: $t=1$", 3.3))):
    p = xhat - x_step
    t, j = step_length(TRI_A, TRI_B, x_step, p, [])
    ts = {i: (TRI_A[i] @ x_step - TRI_B[i]) / -(TRI_A[i] @ p) for i in range(3) if TRI_A[i] @ p < 0}
    ax = axes[row, 0]
    draw_triangle(ax, labels=False)
    ax.plot([0, 0], [-0.6, 4.6], color=RED, lw=1.2, ls="--", alpha=0.6)
    ax.plot([-1.6, 3.4], [0, 0], color=GRAY, lw=1.2, ls="--", alpha=0.6)
    ax.plot([-1.6, 3.4], [4.6, -0.4], color=BLUE, lw=1.2, ls="--", alpha=0.6)
    ax.plot([0, 0], [0, 3], color=RED, lw=2.4)
    ax.plot([0, 3], [0, 0], color=GRAY, lw=2.4)
    ax.plot([3, 0], [0, 3], color=BLUE, lw=2.4)
    ax.text(-0.12, 0.55, "1", color=RED, fontsize=12, ha="right")
    ax.text(1.45, -0.42, "2", color=GRAY, fontsize=12)
    ax.text(1.65, 1.5, "3", color=BLUE, fontsize=12)
    stop = x_step + t * p
    ax.plot([stop[0], xhat[0]], [stop[1], xhat[1]], color=GRAY, lw=1.5, ls=":", zorder=4)
    arrow(ax, x_step, stop, INK)
    ax.plot(*x_step, "o", color=INK, ms=7, zorder=7)
    ax.text(x_step[0] + 0.12, x_step[1] - 0.12, "$x$", fontsize=13, va="top")
    ax.plot(*xhat, "o", mfc="white", mec=ORANGE, mew=2, ms=9, zorder=7)
    ax.text(xhat[0] + 0.15, xhat[1], "$\\hat x$", color=ORANGE, fontsize=13, va="center")
    for i, ti in ts.items():
        if ti <= 1:
            q = x_step + ti * p
            ax.plot(*q, "o" if i == j else "x", color=WALL_COLOR[i], ms=9, mew=2.2, zorder=8)
            px, py, ha = (-0.15, q[1] - 0.15, "right") if i == j else (-1.55, q[1] - 0.35, "left")
            ax.text(px, py, f"$t_{i + 1}={ti:g}$", color=WALL_COLOR[i], fontsize=12, ha=ha, va="center")
    ax.set_title(title)
    ax = axes[row, 1]
    tt = np.linspace(0, tmax, 200)
    for i in range(3):
        h0, slope = TRI_A[i] @ x_step - TRI_B[i], TRI_A[i] @ p
        ax.plot(tt, h0 + slope * tt, color=WALL_COLOR[i], lw=2.2, label=f"$h_{i + 1}={h0:g}{slope:+g}\\,t$")
    ax.axhline(0, color=INK, lw=1)
    ax.axvspan(0, t, color=AQUA, alpha=0.15, zorder=0)
    ax.axvline(t, color=INK, lw=1.4, ls="--")
    ax.text(t + 0.03 * tmax, 2.75, "стоп" if j is not None else "стоп: $t=1$, это $\\hat x$", fontsize=11, va="top")
    if j is not None:
        ax.axvline(1.0, color=ORANGE, lw=1.2, ls=":")
        ax.text(1.0 + 0.02 * tmax, -0.85, "$t=1$: это $\\hat x$", color=ORANGE, fontsize=10.5)
    ax.set_xlim(0, tmax)
    ax.set_ylim(-1.0, 3.0)
    ax.set_xlabel("$t$")
    ax.set_ylabel("запас стенки $h_i(x+tp)$")
    ax.legend(loc="lower left")
    ax.set_title("Запасы стенок вдоль отрезка")
fig.text(0.5, 0.005, "$h_i(x+tp)=h_i(x)+t\\,a_i^\\top p$,      "
         "$t=\\min\\,(1,\\ \\min_{i:\\ a_i^\\top p<0}\\ \\frac{h_i(x)}{-a_i^\\top p})$", ha="center", va="bottom", fontsize=13)
plt.tight_layout(rect=(0, 0.05, 1, 1), h_pad=2.0)
save("03_step_length.png", min_width=800)

# 04 — путь метода при z = (2, 4)
fig, ax = plt.subplots(figsize=(7.4, 7.6))
draw_triangle(ax)
a = np.array([2.0, 4.0])
circles(ax, a, [np.linalg.norm(a - [0.5, 2.5]), np.linalg.norm(a - [0, 3])], alpha=0.45)
ax.plot(*a, "x", color=ORANGE, ms=9, mew=2.2, zorder=5)
ax.text(a[0] + 0.12, a[1] + 0.05, "$z$", color=ORANGE, fontsize=13)
ax.plot([0, 0], [3, 4], color=GRAY, lw=1.4, ls=":", zorder=4)
ax.plot(0, 4, "o", mfc="white", mec=GRAY, mew=1.6, ms=8, zorder=6)
ax.text(-0.15, 4.0, "$\\hat x=(0,\\ 4)$", color=GRAY, fontsize=11, ha="right", va="center")
arrow(ax, (0, 0), (0, 3), INK)
arrow(ax, (0, 3), (0.5, 2.5), INK, ms=13)
for q in ([0, 0], [0, 3]):
    ax.plot(*q, "o", color=INK, ms=7, zorder=7)
ax.plot(0.5, 2.5, "*", color=RED, ms=16, zorder=8)
ax.text(-0.15, -0.05, "①", fontsize=13, ha="right", va="top")
ax.text(-0.15, 1.6, "②", fontsize=13, ha="right", va="center")
ax.text(-0.15, 3.0, "③", fontsize=13, ha="right", va="center")
ax.text(0.62, 2.62, "④", fontsize=13, color=RED, va="bottom")
ax.set_title("Путь метода при $z=(2,\\ 4)$")
notes(ax, [("① $\\mathcal{W}=\\{1,2\\}$: $\\mu_2=-4<0$ → убрать 2", INK),
           ("② к $\\hat x=(0,\\ 4)$; стенка 3 при $t=0.75$ → добавить 3", INK),
           ("③ $\\mathcal{W}=\\{1,3\\}$: $\\mu_1=-1<0$ → убрать 1", INK),
           ("④ $\\mathcal{W}=\\{3\\}$: $\\mu_3=1.5\\geq0$ → ответ $(0.5,\\ 2.5)$", RED)])
save("04_qp_path.png")

# 05 — LP: обход вершин
fig, ax = plt.subplots(figsize=(7.4, 7.6))
draw_triangle(ax)
xs = np.linspace(-1.6, 3.4, 2)
for level in (-4, -8, -12):                                     # прямые -2 x1 - 4 x2 = level
    ax.plot(xs, (-level - 2 * xs) / 4, color=BLUE, lw=1, alpha=0.6, zorder=2)
    ax.text(3.35, (-level - 2 * 3.35) / 4 + 0.2, f"$f={level}$", color=BLUE, fontsize=10, ha="right", va="bottom")
arrow(ax, (2.0, 2.9), (2.0 + 0.3, 2.9 + 0.6), BLUE, lw=1.8, ms=12)
ax.text(3.35, 3.95, "$f$ уменьшается", color=BLUE, fontsize=10.5, ha="right")
arrow(ax, (0, 0), (0, 3), INK)
ax.plot(0, 0, "o", color=INK, ms=7, zorder=7)
ax.plot(0, 3, "*", color=RED, ms=16, zorder=8)
ax.plot(0.5, 2.5, "o", color=GRAY, ms=7, zorder=6)
ax.annotate("ответ QP $(0.5,\\ 2.5)$", (0.5, 2.5), (0.55, 4.15), color=GRAY, fontsize=10.5,
            arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
ax.text(-0.15, -0.05, "①", fontsize=13, ha="right", va="top")
ax.text(-0.15, 3.0, "②", fontsize=13, ha="right", va="center", color=RED)
ax.text(0.1, 1.0, "$d=(0,\\ 1)$,\nстенка 3 при $t=3$", fontsize=10.5, va="center")
ax.set_title("LP: $\\min\\ -2x_1-4x_2$")
notes(ax, [("① $(0,\\ 0)$, $\\mathcal{W}=\\{1,2\\}$: $\\mu=(-2,\\ -4)$ → убрать 2", INK),
           ("② $(0,\\ 3)$, $\\mathcal{W}=\\{1,3\\}$: $\\mu_1=2$, $\\mu_3=4$ → ответ, $f=-12$", RED)])
save("05_lp_path.png")
print("готово")
