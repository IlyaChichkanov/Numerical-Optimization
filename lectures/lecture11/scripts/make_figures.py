"""Иллюстрации к конспекту лекции 11 -> папка ../img/ (коммитится в репозиторий).

Запуск:  uv run python lectures/lecture11/scripts/make_figures.py

Один пример на всю лекцию — треугольник x1 >= 0, x2 >= 0, x1 + x2 <= 3. QP: f = 1/2 |x - z|^2, LP: f = c^T x.
Метод активного множества, обход вершин и метод внутренней точки определены здесь;
все числа конспекта, семинара и упражнений проверяются ассертами. Задачи семинара и упражнений 11.0–11.1 —
примеры из конспекта M. Diehl, Lecture Notes on Numerical Optimization (14.1, 14.2, 2.2, 2.3).

Картинки в порядке появления в конспекте:
  01_three_answers    §0: три положения z — ответ внутри, на стороне, в вершине
  02_kkt_cone         §1: одна вершина (0, 3) — минимум при z = (-1, 4) и не минимум при z = (2, 4)
  03_active_set_1..5  §2: четыре итерации метода активного множества при z = (2, 4) и проверка в ответе, по кадру
  04_lp_path          §3: LP min -2 x1 - 4 x2: обход вершин (0, 0) -> (0, 3)
  04_klee_minty       §3: сплющенный квадрат Клее–Минти — правило «самый отрицательный множитель» обходит все вершины
  05_central_path     §4: барьер при tau = 1, 0.3, 0.1, 0.01 — точка центрального пути идёт к ответу
  06_two_paths        §5: два метода на одном треугольнике
  07_c1_path          семинар С1 (пример Диля 14.1): путь метода активного множества
  08_svm              для желающих: SVM — прямая, полоса и опорные векторы
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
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


# ---------------------------------------------------------------- числа конспекта
def close(u, v, atol=1e-12):
    return np.allclose(u, v, atol=atol)


Z = np.array([2.0, 4.0])                                        # точка z основного примера

# §0: три положения z — три вида ответа
ans_in = triangle_qp([1, 1], [1, 1], [])[-1]
ans_edge = triangle_qp(Z, [0, 0], [0, 1])[-1]
ans_corner = triangle_qp([-1, 4], [0, 0], [0, 1])[-1]
assert close(ans_in["x"], [1, 1]) and ans_in["W"] == []
assert close(ans_edge["x"], [0.5, 2.5]) and ans_edge["W"] == [2] and close(ans_edge["mu"], [1.5])
assert close(ans_corner["x"], [0, 3]) and ans_corner["W"] == [0, 2] and close(ans_corner["mu"], [2, 1])

# §1: вершина (0, 3); grad f = x - z = mu_1 a_1 + mu_3 a_3
X03 = np.array([0.0, 3.0])
A13 = np.column_stack([TRI_A[0], TRI_A[2]])
mu_vertex = np.linalg.solve(A13, X03 - [-1, 4])                 # z = (-1, 4): минимум
mu_bad = np.linalg.solve(A13, X03 - Z)                          # z = (2, 4): не минимум
assert close(X03 - [-1, 4], [1, -1]) and close(mu_vertex, [2, 1])
assert close(X03 - Z, [-2, -1]) and close(mu_bad, [-1, 1])
d_bad = np.array([1.0, -1.0])                                   # от стороны 1 вдоль стороны 3
assert close([TRI_A[0] @ d_bad, TRI_A[2] @ d_bad], [1, 0])
assert np.isclose((X03 - Z) @ d_bad, -1)                        # grad f^T d = mu_1 = -1

# §2: минимум на прямой x1 + x2 = 3 — система 3 x 3
K3 = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-1.0, -1.0, 0.0]])
assert close(np.linalg.solve(K3, [2, 4, -3]), [0.5, 2.5, 1.5])

# §2: путь метода при z = (2, 4)
path = triangle_qp(Z, [0, 0], [0, 1])
assert len(path) == 5                                           # 4 итерации и проверка в ответе
assert close(path[0]["mu"], [-2, -4]) and path[0]["k"] == 1
assert path[1]["W"] == [0] and close(path[1]["xhat"], [0, 4]) and close(path[1]["mu"], [-2])
assert np.isclose(path[1]["t"], 0.75) and path[1]["j"] == 2
assert np.isclose(3 / 4, 0.75)                                  # t_3 = h_3 / (-a_3^T p) = 3 / 4
assert close(path[2]["x"], [0, 3]) and path[2]["W"] == [0, 2] and close(path[2]["mu"], [-1, 1]) and path[2]["k"] == 0
assert path[3]["W"] == [2] and close(path[3]["xhat"], [0.5, 2.5]) and path[3]["t"] == 1 and path[3]["j"] is None
assert close(path[4]["x"], [0.5, 2.5]) and close(path[4]["mu"], [1.5])
f_path = [0.5 * np.sum((s["x"] - Z) ** 2) for s in path]
assert close(f_path, [10, 10, 2.5, 2.5, 2.25])                  # f не растёт

# §3: LP min -2 x1 - 4 x2
lp = lp_vertex_walk(np.array([-2.0, -4.0]), TRI_A, TRI_B, [0, 0], [0, 1])
assert len(lp) == 2 and close(lp[0]["mu"], [-2, -4]) and lp[0]["k"] == 1 and close(lp[0]["d"], [0, 1])
assert np.isclose(lp[0]["t"], 3) and lp[0]["j"] == 2
assert close(lp[1]["x"], [0, 3]) and lp[1]["W"] == [0, 2] and close(lp[1]["mu"], [2, 4])
assert np.isclose(np.array([-2, -4]) @ lp[1]["x"], -12)

# §3: Клее–Минти — правило «самый отрицательный множитель» обходит все 2^n вершин
for n_km in (2, 3, 4, 5):
    c_km, A_km, b_km = klee_minty(n_km)
    walk_km = lp_vertex_walk(c_km, A_km, b_km, np.zeros(n_km), list(range(n_km)))
    assert len(walk_km) == 2 ** n_km and np.isclose(-c_km @ walk_km[-1]["x"], 5.0 ** n_km)
c_km, A_km, b_km = klee_minty(2)                                  # max 2 x1 + x2 при x1 <= 5, 4 x1 + x2 <= 25
KM = lp_vertex_walk(c_km, A_km, b_km, np.zeros(2), [0, 1])
KM_PATH = np.array([s["x"] for s in KM])
KM_F = [-c_km @ x for x in KM_PATH]
assert close(KM_PATH, [[0, 0], [5, 0], [5, 5], [0, 25]]) and close(KM_F, [0, 10, 15, 25])
assert close(KM[0]["mu"], [-2, -1]) and KM[0]["k"] == 0          # убрать x1 >= 0 (mu = -2), а не x2 >= 0 (mu = -1)
d_short = np.array([0.0, 1.0])                                  # если убрать x2 >= 0: вдоль x1 = 0
t_short = min((A_km[i] @ np.zeros(2) - b_km[i]) / -(A_km[i] @ d_short) for i in range(4) if A_km[i] @ d_short < 0)
assert np.isclose(t_short, 25)                                   # упирается в 4 x1 + x2 <= 25 в точке (0, 25)
assert close(np.linalg.solve(A_km[[0, 3]].T, c_km), [2, 1])     # в (0, 25): mu = (2, 1) >= 0 — ответ за один шаг

# §4: центральный путь при z = (2, 4)
TAU_SHOW = [100.0, 10.0, 1.0, 0.3, 0.1, 0.01]
cp = dict(zip(TAU_SHOW, central_path(Z, TAU_SHOW)))
assert close(cp[100.0][0], [1.0, 1.0], atol=0.02)               # большое tau — около (1, 1)
assert close(cp[1.0][0], [0.73, 1.89], atol=0.005)
assert close(cp[0.3][0], [0.603, 2.239], atol=5e-4)
TAU_PANELS = [1.0, 0.3, 0.1, 0.01]                               # панели картинки 05
H3_PANELS = [TRI_A[2] @ cp[t][0] - TRI_B[2] for t in TAU_PANELS]
assert close(H3_PANELS, [0.379, 0.158, 0.061, 0.007], atol=5e-4)
assert close(cp[0.1][0], [0.541, 2.398], atol=5e-4)
assert close(cp[0.01][0], [0.505, 2.489], atol=5e-4)
x01, mu01 = cp[0.01]
assert close(TRI_A @ x01 - TRI_B, [0.505, 2.489, 0.007], atol=5e-4)       # h_3 -> 0
assert close(mu01, [0.020, 0.004, 1.515], atol=5e-4)                      # mu_1, mu_2 -> 0, mu_3 -> 1.5
# барьер: grad (f - tau sum ln h_i) = 0 в точке центрального пути
xb, mub = cp[0.1]
assert close((xb - Z) - 0.1 * TRI_A.T @ (1 / (TRI_A @ xb - TRI_B)), [0, 0], atol=1e-10)

# §4: метод внутренней точки из (1, 1), mu = (1, 1, 1), tau = 1, 0.1, ..., 1e-6
TAUS = [10.0 ** -k for k in range(7)]
x_ip, mu_ip, ip_steps = interior_point_qp(np.eye(2), -Z, TRI_A, TRI_B, [1, 1], [1, 1, 1], TAUS)
assert len(ip_steps) == 10
assert [s["t"] for s in ip_steps].count(0.5) == 2 and all(s["t"] in (0.5, 1.0) for s in ip_steps)
assert close(ip_steps[0]["x"], [1, 1.5]) and close(ip_steps[0]["mu"], [1, 0.5, 1.5])
assert ip_steps[0]["t"] == 0.5                                  # §4.2: первый шаг укорочен вдвое
assert close((ip_steps[0]["x"] - [1, 1]) / 0.5, [0, 1])          # полный шаг: dx = (0, 1)
assert close((ip_steps[0]["mu"] - 1) / 0.5, [0, -1, 1])          # dmu = (0, -1, 1): mu2 и h3 дошли бы до нуля
assert close(x_ip, [0.5, 2.5], atol=1e-5) and close(mu_ip, [0, 0, 1.5], atol=1e-5)
assert [sum(s["tau"] == t for s in ip_steps) for t in TAUS] == [2, 2, 2, 1, 1, 1, 1]

# семинар С1 (пример Диля 14.1): min |x|^2 при x1 >= 1, x2 + 1 >= 0, 1 - x2 >= 0; старт (3, 1), W = {3}
C1_A = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
C1_B = np.array([1.0, -1.0, -1.0])
c1 = active_set_qp(2 * np.eye(2), np.zeros(2), C1_A, C1_B, [3, 1], [2])
assert len(c1) == 4
assert close(c1[0]["xhat"], [0, 1]) and np.isclose(c1[0]["t"], 2 / 3) and c1[0]["j"] == 0
assert close(c1[1]["x"], [1, 1]) and c1[1]["W"] == [0, 2] and close(c1[1]["mu"], [2, -2]) and c1[1]["k"] == 2
assert c1[2]["W"] == [0] and close(c1[2]["xhat"], [1, 0]) and c1[2]["t"] == 1 and c1[2]["j"] is None
assert close(c1[3]["x"], [1, 0]) and close(c1[3]["mu"], [2])
C1_F = [s["x"] @ s["x"] for s in c1]
assert close(C1_F, [10, 2, 2, 1])
# семинар С2: LP min -x1 - 3 x2 из вершины (3, 0)
c2 = lp_vertex_walk(np.array([-1.0, -3.0]), TRI_A, TRI_B, [3, 0], [1, 2])
assert close(c2[0]["mu"], [-2, 1]) and c2[0]["k"] == 1 and close(c2[0]["d"], [-1, 1]) and np.isclose(c2[0]["t"], 3)
assert close(c2[1]["x"], [0, 3]) and close(c2[1]["mu"], [2, 3]) and len(c2) == 2
assert np.isclose(np.array([-1, -3]) @ [3, 0], -3) and np.isclose(np.array([-1, -3]) @ [0, 3], -9)
# семинар С3 (а) (пример Диля 14.2): min x при x >= 0, барьер x - tau ln x: x(tau) = tau, mu = tau / x = 1
for tau in (1.0, 0.1, 0.01):
    x_n, mu_n, _ = interior_point_qp(np.zeros((1, 1)), np.ones(1), np.eye(1), np.zeros(1), [1.0], [1.0], [tau])
    assert np.isclose(x_n[0], tau, rtol=1e-2) and np.isclose(mu_n[0], 1, rtol=1e-2)
# для желающих: SVM — min 1/2 |w|^2 при h_i = y_i (w^T s_i + w0) - 1 >= 0; неизвестные (w, w0)
SVM_S = np.array([[2.0, 2.0], [0.0, 0.0], [1.0, 4.0], [1.0, -2.0]])   # точки s_1..s_4
SVM_Y = np.array([1.0, -1.0, 1.0, -1.0])                               # метки y_i


def svm_kkt(active):
    """Активные ограничения как равенства: w = sum mu_i y_i s_i, sum mu_i y_i = 0, h_i = 0 (i в active).
    Неизвестные (w1, w2, w0, mu_active) — линейная система."""
    k = len(active)
    M = np.zeros((3 + k, 3 + k))
    r = np.zeros(3 + k)
    M[:2, :2] = np.eye(2)
    for j, i in enumerate(active):
        M[:2, 3 + j] = -SVM_Y[i] * SVM_S[i]                          # w - sum mu_i y_i s_i = 0
        M[2, 3 + j] = SVM_Y[i]                                        # sum mu_i y_i = 0
        M[3 + j, :2] = SVM_Y[i] * SVM_S[i]                            # y_i (w^T s_i + w0) = 1
        M[3 + j, 2] = SVM_Y[i]
        r[3 + j] = 1.0
    sol = np.linalg.lstsq(M, r, rcond=None)[0]
    if not np.allclose(M @ sol, r):
        return None
    mu = np.zeros(4)
    mu[list(active)] = sol[3:]
    return sol[:2], sol[2], mu


def svm_h(w, w0):
    return SVM_Y * (SVM_S @ w + w0) - 1


svm_ok = []                                                           # варианты, где все условия ККТ выполнены
for mask in range(16):
    act = [i for i in range(4) if mask >> i & 1]
    res = svm_kkt(act) if act else None
    if res is not None and np.all(res[2] >= -1e-12) and np.all(svm_h(res[0], res[1]) >= -1e-12):
        svm_ok.append((act, res))
assert [a for a, _ in svm_ok] == [[0, 1]]                             # ответ один: активны точки 1 и 2
W_SVM, W0_SVM, MU_SVM = svm_ok[0][1]
assert close(W_SVM, [0.5, 0.5]) and np.isclose(W0_SVM, -1) and close(MU_SVM, [0.25, 0.25, 0, 0])
assert close(svm_h(W_SVM, W0_SVM), [0, 0, 0.5, 0.5])
assert np.isclose(2 / np.linalg.norm(W_SVM), np.linalg.norm(SVM_S[0] - SVM_S[1]))   # ширина полосы 2 sqrt 2
f_svm = 0.5 * W_SVM @ W_SVM
dual_svm = MU_SVM.sum() - 0.5 * np.linalg.norm((MU_SVM * SVM_Y) @ SVM_S) ** 2   # значение двойственной
assert np.isclose(f_svm, 0.25) and np.isclose(dual_svm, 0.25)
# упражнение 11.5: двойственная к LP С2 — max b^T mu при A^T mu = c, mu >= 0
mu_dual = np.array([2.0, 0.0, 3.0])
assert close(TRI_A.T @ mu_dual, [-1, -3]) and np.isclose(TRI_B @ mu_dual, -9)
assert close(mu_dual[[0, 2]], c2[1]["mu"])                             # это множители вершины (0, 3) из С2

# упражнения 11.0–11.1 (примеры Диля 2.3 и 2.2): f = 2 x2 + 1/2 x^T H x на прямоугольнике
# -1 <= x1 <= 1, -1 <= x2 <= 10; стороны 1: x1 >= -1, 2: x1 <= 1, 3: x2 >= -1, 4: x2 <= 10
BOX_A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
BOX_B = np.array([-1.0, -1.0, -1.0, -10.0])
BOX_Q = np.array([0.0, 2.0])


def box_kkt_points(H):
    """Все точки ККТ на прямоугольнике: x1 свободна или на стороне 1/2, x2 свободна или на стороне 3/4."""
    pts = []
    for W in ([], [0], [1], [2], [3], [0, 2], [0, 3], [1, 2], [1, 3]):
        m = len(W)
        K = np.block([[H, -BOX_A[W].T], [BOX_A[W], np.zeros((m, m))]])
        sol = np.linalg.solve(K, np.concatenate([-BOX_Q, BOX_B[W]]))
        x, mu = sol[:2], sol[2:]
        if np.all(BOX_A @ x - BOX_B >= -1e-12) and np.all(mu >= -1e-12):
            pts.append((W, x, mu, 0.5 * x @ H @ x + BOX_Q @ x))
    return pts


H_CONVEX, H_NONCONVEX = np.diag([5.0, 1.0]), np.diag([5.0, -1.0])
kkt_convex = box_kkt_points(H_CONVEX)                            # 11.0: одна точка ККТ — ответ
assert len(kkt_convex) == 1 and kkt_convex[0][0] == [2]
assert close(kkt_convex[0][1], [0, -1]) and close(kkt_convex[0][2], [1]) and np.isclose(kkt_convex[0][3], -1.5)
assert close(np.linalg.solve(H_CONVEX, -BOX_Q), [0, -2])         # минимум без ограничений вне прямоугольника
kkt_nonconvex = box_kkt_points(H_NONCONVEX)                      # 11.1: три точки ККТ
assert [p[0] for p in kkt_nonconvex] == [[], [2], [3]]
assert close(kkt_nonconvex[0][1], [0, 2]) and np.isclose(kkt_nonconvex[0][3], 2)          # седло
assert close(kkt_nonconvex[1][1], [0, -1]) and close(kkt_nonconvex[1][2], [3]) and np.isclose(kkt_nonconvex[1][3], -2.5)
assert close(kkt_nonconvex[2][1], [0, 10]) and close(kkt_nonconvex[2][2], [8]) and np.isclose(kkt_nonconvex[2][3], -30)
ex_saddle = active_set_qp(H_NONCONVEX, BOX_Q, BOX_A, BOX_B, [0, 0], [])
assert close(ex_saddle[-1]["x"], [0, 2]) and ex_saddle[-1]["W"] == []   # из (0, 0) метод приходит в седло
# упражнение 11.2: z = (4, 2) из (0, 0)
ex1 = triangle_qp([4, 2], [0, 0], [0, 1])
assert close(ex1[0]["mu"], [-4, -2]) and ex1[0]["k"] == 0 and np.isclose(ex1[1]["t"], 0.75)
assert close(ex1[2]["x"], [3, 0]) and close(ex1[2]["mu"], [-1, 1]) and close(ex1[-1]["x"], [2.5, 0.5])
assert close(ex1[-1]["mu"], [1.5])
# упражнение 11.3: тот же ответ из разных стартов при z = (2, 4)
for x0, W0 in (([0, 0], [0, 1]), ([3, 0], [1, 2]), ([1, 1], [])):
    assert close(triangle_qp(Z, x0, W0)[-1]["x"], [0.5, 2.5])
# семинар С3 (б): min 1/2 (x - c)^2 при x >= 0: x - c = mu, mu x = tau  =>  x(tau) = (c + sqrt(c^2 + 4 tau)) / 2
for c, (x_lim, mu_lim) in ((-1.0, (0.0, 1.0)), (1.0, (1.0, 0.0))):
    for tau in (1.0, 0.1, 1e-8):
        x_t = (c + np.sqrt(c * c + 4 * tau)) / 2
        x_n, mu_n, _ = interior_point_qp(np.eye(1), np.array([-c]), np.eye(1), np.zeros(1), [1.0], [1.0], [tau])
        assert np.isclose(x_n[0], x_t, atol=tau) and np.isclose(x_t * (x_t - c), tau)
    assert np.isclose(x_t, x_lim, atol=1e-7) and np.isclose(x_t - c, mu_lim, atol=1e-7)
print("числа конспекта: ассерты прошли")


# ---------------------------------------------------------------- рисование
def draw_triangle(ax, xlim=(-1.6, 3.4), ylim=(-0.6, 4.6), labels=True):
    """Треугольник и номера сторон."""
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


def mark_z(ax, a=Z):
    ax.plot(*a, "x", color=ORANGE, ms=9, mew=2.2, zorder=5)
    ax.text(a[0] + 0.12, a[1] + 0.05, "$z$", color=ORANGE, fontsize=13)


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
notes(ax, [("$z$ внутри: ответ — сама $z$", AQUA),
           ("$z$ напротив стороны 3: ответ на этой стороне", BLUE),
           ("$z$ напротив угла: ответ — вершина $(0,\\ 3)$", VIOLET)])
save("01_three_answers.png")

# 02 — одна вершина (0, 3): минимум и не минимум
OUT_NORMAL = {0: np.array([-1.0, 0.0]), 2: np.array([1.0, 1.0])}  # внешние нормали сторон 1 и 3
s = 0.5                                                          # масштаб стрелок


def cone(ax, x, dirs, length=2.2):
    angles = sorted(np.arctan2(d[1], d[0]) for d in dirs)
    ang = np.linspace(angles[0], angles[1], 50)
    pts = np.vstack([x, np.column_stack([x[0] + length * np.cos(ang), x[1] + length * np.sin(ang)])])
    ax.add_patch(Polygon(pts, closed=True, facecolor=YELLOW, alpha=0.22, edgecolor="none", zorder=3))
    for d in dirs:
        u = d / np.linalg.norm(d)
        ax.plot([x[0], x[0] + length * u[0]], [x[1], x[1] + length * u[1]], color=YELLOW, lw=1.2, zorder=3)


fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.6))
for ax, a, mu, title, note in (
        (axes[0], np.array([-1.0, 4.0]), mu_vertex, "$z=(-1,\\ 4)$: минимум",
         "$\\mu_1=2$, $\\mu_3=1$ — оба $\\geq0$\nстрелка внутри жёлтого угла"),
        (axes[1], Z, mu_bad, "$z=(2,\\ 4)$: не минимум",
         "$\\mu_1=-1<0$, $\\mu_3=1$\nстрелка вне жёлтого угла")):
    draw_triangle(ax)
    r0 = np.linalg.norm(a - X03)
    circles(ax, a, [r0 * k for k in (0.55, 1.0, 1.35)], alpha=0.55)
    mark_z(ax, a)
    cone(ax, X03, [OUT_NORMAL[0], OUT_NORMAL[2]])
    c1_, c3_ = s * mu[0] * OUT_NORMAL[0], s * mu[1] * OUT_NORMAL[2]
    ax.plot([X03[0] + c1_[0], X03[0] + c1_[0] + c3_[0]], [X03[1] + c1_[1], X03[1] + c1_[1] + c3_[1]], ":", color=GRAY, lw=1.2)
    ax.plot([X03[0] + c3_[0], X03[0] + c1_[0] + c3_[0]], [X03[1] + c3_[1], X03[1] + c1_[1] + c3_[1]], ":", color=GRAY, lw=1.2)
    arrow(ax, X03, X03 + c1_, AQUA if mu[0] >= 0 else RED, lw=2)
    arrow(ax, X03, X03 + c3_, AQUA, lw=2)
    arrow(ax, X03, X03 + s * (a - X03), BLUE)
    ax.plot(*X03, "o", color=INK, ms=7, zorder=8)
    ax.set_title(title)
    ax.set_xlabel(note, fontsize=11, labelpad=8)
ax = axes[0]
ax.text(-1.6, 2.72, "$2\\cdot(-1,\\ 0)$", color=AQUA, fontsize=11)
ax.text(0.55, 3.45, "$1\\cdot(1,\\ 1)$", color=AQUA, fontsize=11)
ax.text(-0.5, 3.62, "$-\\nabla f$", color=BLUE, fontsize=12, ha="right")
ax = axes[1]
arrow(ax, (0, 3), (0.5, 2.5), VIOLET, lw=2, ls="--")
ax.text(0.62, 2.98, "$-1\\cdot(-1,\\ 0)$", color=RED, fontsize=10.5, va="center")
ax.text(0.2, 3.65, "$1\\cdot(1,\\ 1)$", color=AQUA, fontsize=11)
ax.text(1.05, 3.25, "$-\\nabla f$", color=BLUE, fontsize=12)
ax.text(-1.55, 2.2, "вдоль стороны 3\n$f$ уменьшается", color=VIOLET, fontsize=10.5, va="center")
save("02_kkt_cone.png", min_width=800)

# 03 — четыре итерации метода активного множества при z = (2, 4) и проверка в ответе, по кадру
GREEN = "#1a9a5a"                                                # «ближе к z» на кадрах
SIDES = {1: ([0, 0], [0, 3]), 2: ([0, 3], [0, 0]), 3: ([3, 0], [0, 3])}


def frame_base(ax, W=(), trail=()):
    """Треугольник; стороны из W — толстые фиолетовые; z; пройденный путь пунктиром."""
    ax.add_patch(Polygon(TRI_VERTICES, closed=True, facecolor=AQUA, alpha=0.12, edgecolor="none", zorder=1))
    ax.plot([0, 3, 0, 0], [0, 0, 3, 0], color=AQUA, lw=2, zorder=2)
    for side in W:
        ax.plot(*SIDES[side], color=VIOLET, lw=6, solid_capstyle="round", zorder=4)
    for text, xy in (("1", (-0.33, 1.35)), ("2", (1.42, -0.45)), ("3", (1.62, 1.55))):
        ax.text(*xy, text, color=VIOLET if int(text) in W else GRAY, fontsize=15, fontweight="bold")
    ax.plot(*Z, "X", color=ORANGE, ms=12, zorder=8)
    ax.text(Z[0] + 0.12, Z[1] + 0.08, "$z$", color=ORANGE, fontsize=15)
    if len(trail) > 1:
        ax.plot(*np.array(trail).T, color=GRAY, lw=2, ls=(0, (4, 3)), zorder=3)
    ax.set(xlim=(-0.9, 3.6), ylim=(-0.75, 4.75), aspect="equal", xticks=[0, 1, 2, 3], yticks=[0, 1, 2, 3, 4])


def closer_disc(ax, x, label_xy):
    """Круг вокруг z через текущую точку: внутри точки ближе к z, там f меньше."""
    r = np.linalg.norm(np.asarray(x) - Z)
    ax.add_patch(Circle(Z, r, facecolor=to_rgba(ORANGE, 0.08), edgecolor=ORANGE, lw=1.6, ls="--", zorder=1))
    ax.text(*label_xy, "ближе к $z$", color=ORANGE, fontsize=12, ha="center")


def tangent_line_point(ax, xhat):
    """Лучшая точка прямой: окружность уровня касается прямой, перпендикуляр из z."""
    r = np.linalg.norm(np.asarray(xhat) - Z)
    ax.add_patch(Circle(Z, r, facecolor="none", edgecolor=ORANGE, lw=1.6, ls="--", zorder=1))
    ax.plot([Z[0], xhat[0]], [Z[1], xhat[1]], color=ORANGE, lw=1.2, ls=":", zorder=3)


def dot(ax, x, color=INK):
    ax.plot(*x, "o", color=color, ms=10, zorder=9, mec="white", mew=1.5)


def frame_title(ax, title, W):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13.5)
    w_text = "$\\mathcal{W}=\\{" + ",".join(str(i) for i in W) + "\\}$"
    ax.text(0.0, 1.0, w_text, transform=ax.transAxes, fontsize=13.5, color=VIOLET, va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))


ARROW_FRAME = dict(lw=3.2, ms=20)
# кадр 1: вершина (0, 0), W = {1, 2}; убрать 2 — вверх по стороне 1 (mu_2 = -4), убрать 1 — вправо (mu_1 = -2)
fig, ax = plt.subplots(figsize=(6.0, 6.8))
frame_base(ax, W=(1, 2))
closer_disc(ax, [0, 0], (2.0, 2.8))
arrow(ax, (0, 0), (0, 1.25), GREEN, lw=3.8, ms=22, z=10)
arrow(ax, (0, 0), (1.25, 0), GREEN, z=10)
ax.text(0.12, 0.85, f"убрать 2:\nвверх, ближе\n$\\mu_2={path[0]['mu'][1]:g}$", color=GREEN, fontsize=12)
ax.text(0.75, 0.15, f"убрать 1:\nвправо, ближе\n$\\mu_1={path[0]['mu'][0]:g}$", color=GREEN, fontsize=12)
dot(ax, [0, 0])
frame_title(ax, "Итерация 1: вершина $(0,\\ 0)$", [1, 2])
save("03_active_set_1.png")

# кадр 2: W = {1}; лучшая точка прямой x1 = 0 — (0, 4); сторона 3 останавливает шаг при t = 0.75
fig, ax = plt.subplots(figsize=(6.0, 6.8))
frame_base(ax, W=(1,))
ax.plot([0, 0], [3, 4.6], color=VIOLET, lw=2, ls=(0, (2, 3)), zorder=4)
ax.text(-0.1, 3.45, "прямая\n$x_1=0$", color=VIOLET, fontsize=12, ha="right")
tangent_line_point(ax, path[1]["xhat"])
ax.plot(*path[1]["xhat"], "o", ms=11, mfc="white", mec=BLUE, mew=2.2, zorder=9)
ax.annotate("лучшая точка\nпрямой $(0,\\ 4)$", path[1]["xhat"], xytext=(12, -38), textcoords="offset points",
            fontsize=12, color=BLUE)
ax.plot([0, 3], [3, 0], color=RED, lw=4, zorder=5)
arrow(ax, (0, 0), (0, 3), BLUE, z=10, **ARROW_FRAME)
ax.plot([0, 0], [3, 4], color=BLUE, lw=1.6, ls=":", zorder=6)
dot(ax, [0, 0])
dot(ax, [0, 3], RED)
ax.annotate(f"сторона 3\nостанавливает\nшаг, $t={path[1]['t']:g}$", (0, 3), xytext=(-12, -58),
            textcoords="offset points", fontsize=12, color=RED, ha="right")
frame_title(ax, "Итерация 2: шаг вдоль стороны 1", [1])
save("03_active_set_2.png")

# кадр 3: вершина (0, 3), W = {1, 3}; убрать 1 — вдоль стороны 3, ближе (mu_1 = -1); убрать 3 — вниз, дальше (mu_3 = 1)
fig, ax = plt.subplots(figsize=(6.0, 6.8))
frame_base(ax, W=(1, 3), trail=[[0, 0], [0, 3]])
closer_disc(ax, [0, 3], (2.75, 3.35))
arrow(ax, (0, 3), (0.95, 2.05), GREEN, lw=3.8, ms=22, z=10)
arrow(ax, (0, 3), (0, 1.75), RED, z=10)
ax.text(0.78, 2.45, f"убрать 1:\nвдоль стороны 3,\nближе, $\\mu_1={path[2]['mu'][0]:g}$", color=GREEN, fontsize=12)
ax.text(0.1, 1.15, f"убрать 3:\nвниз, дальше,\n$\\mu_3=+{path[2]['mu'][1]:g}$", color=RED, fontsize=12)
dot(ax, [0, 3])
frame_title(ax, "Итерация 3: вершина $(0,\\ 3)$", [1, 3])
save("03_active_set_3.png")

# кадр 4: W = {3}; лучшая точка прямой x1 + x2 = 3 — (0.5, 2.5), на отрезке; полный шаг
xhat4 = path[3]["xhat"]
fig, ax = plt.subplots(figsize=(6.0, 6.8))
frame_base(ax, W=(3,), trail=[[0, 0], [0, 3]])
ax.plot([-0.6, 3.5], [3.6, -0.5], color=VIOLET, lw=2, ls=(0, (2, 3)), zorder=4)
ax.text(-0.55, 3.75, "прямая $x_1+x_2=3$", color=VIOLET, fontsize=12)
tangent_line_point(ax, xhat4)
u, v = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)          # прямой угол у основания
ax.plot(*np.array([xhat4 + 0.16 * u, xhat4 + 0.16 * (u + v), xhat4 + 0.16 * v]).T, color=ORANGE, lw=1.2)
arrow(ax, (0, 3), xhat4, BLUE, z=10, **ARROW_FRAME)
dot(ax, [0, 3])
dot(ax, xhat4)
ax.annotate("лучшая точка прямой\n$(0.5,\\ 2.5)$ — на отрезке", xhat4, xytext=(0.08, 0.6), fontsize=12,
            color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=1))
frame_title(ax, "Итерация 4: шаг вдоль стороны 3", [3])
save("03_active_set_4.png")

# кадр 5: (0.5, 2.5), W = {3}; убрать 3 — внутрь, дальше (mu_3 = 1.5); убирать нечего — ответ
fig, ax = plt.subplots(figsize=(6.0, 6.8))
frame_base(ax, W=(3,), trail=[[0, 0], [0, 3], xhat4])
closer_disc(ax, xhat4, (2.55, 3.1))
arrow(ax, xhat4, xhat4 + 0.75 * np.array([-1, -1]) / np.sqrt(2), RED, z=10, **ARROW_FRAME)
ax.text(0.12, 1.0, f"убрать 3:\nвнутрь, дальше,\n$\\mu_3=+{path[4]['mu'][0]:g}$", color=RED, fontsize=12)
ax.plot(*xhat4, "*", color=RED, ms=24, zorder=10, mec="white", mew=1.2)
ax.annotate("ответ", xhat4, xytext=(14, 6), textcoords="offset points", fontsize=13, color=RED, fontweight="bold")
frame_title(ax, "Проверка: ответ $(0.5,\\ 2.5)$", [3])
save("03_active_set_5.png")

# 04 — LP: обход вершин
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
ax.text(0.1, 1.0, "вдоль стороны 1\nдо стороны 3", fontsize=10.5, va="center")
ax.set_title("LP: $\\min\\ -2x_1-4x_2$")
notes(ax, [("① $(0,\\ 0)$: $\\mu_1=-2$, $\\mu_2=-4$ — отойти от стороны 2", INK),
           ("② $(0,\\ 3)$: $\\mu_1=2$, $\\mu_3=4$ — ответ, $f=-12$", RED)])
save("04_lp_path.png")

# 04 — Клее–Минти при n = 2: правило «самый отрицательный множитель» — 3 шага, другой выбор — 1 шаг
fig, ax = plt.subplots(figsize=(6.6, 6.6))
ax.add_patch(Polygon(KM_PATH[[0, 1, 2, 3]], closed=True, facecolor=AQUA, alpha=0.13, edgecolor=AQUA, lw=2))
for level in (10, 20, 30):                                       # прямые уровня 2 x1 + x2 = level
    xs = np.array([-1.0, 7.0])
    ax.plot(xs, level - 2 * xs, color=GRAY, lw=1, ls="--", alpha=0.6, zorder=1)
    if level > 10:
        ax.text(6.05, level - 2 * 6.05 + 0.4, f"$f={level}$", color=GRAY, fontsize=11)
for k in range(3):
    ax.add_patch(FancyArrowPatch(tuple(KM_PATH[k]), tuple(KM_PATH[k + 1]), arrowstyle="-|>", mutation_scale=20,
                                 color=ORANGE, lw=3.2, zorder=6, shrinkA=6, shrinkB=6))
for k, xy in enumerate([(2.5, -1.6), (5.35, 2.5), (2.9, 15.6)]):
    ax.text(*xy, f"шаг {k + 1}", color=ORANGE, fontsize=12.5, fontweight="bold")
ax.add_patch(FancyArrowPatch((0, 0), (0, 25), arrowstyle="-|>", mutation_scale=20, color=GREEN, lw=3.0, zorder=6,
                             shrinkA=6, shrinkB=6))
ax.text(-0.25, 12.5, "1 шаг", color=GREEN, fontsize=13, fontweight="bold", ha="right", rotation=90, va="center")
for x in KM_PATH:
    ax.plot(*x, "o", color=INK, ms=9, zorder=8, mec="white", mew=1.5)
for x, fv, (dx, dy, ha) in zip(KM_PATH, KM_F, [(-10, -18, "right"), (8, -18, "left"), (10, 2, "left"), (10, 2, "left")]):
    ax.annotate(f"$({x[0]:g},\\ {x[1]:g})$, $f={fv:g}$", x, xytext=(dx, dy), textcoords="offset points",
                fontsize=11.5, ha=ha)
ax.plot(0, 25, "*", color=RED, ms=22, zorder=9, mec="white", mew=1)
ax.set(xlim=(-1.3, 7.2), ylim=(-3, 28), xlabel="$x_1$", ylabel="$x_2$")
ax.set_title("Сплющенный квадрат: 3 шага вместо 1")
save("04_klee_minty.png")

# 05 — барьер при tau = 1, 0.3, 0.1, 0.01: точка центрального пути идёт к ответу
taus_curve = np.logspace(2, -5, 300)
curve = np.array([p[0] for p in central_path(Z, taus_curve)])
g1, g2 = np.meshgrid(np.linspace(1e-4, 3, 500), np.linspace(1e-4, 3, 500))
h_grid = np.stack([g1, g2, 3 - g1 - g2])
inside = np.all(h_grid > 0, axis=0)
fig, axes = plt.subplots(2, 2, figsize=(8.6, 9.4))
for ax, tau, h3 in zip(axes.flat, TAU_PANELS, H3_PANELS):
    x = cp[tau][0]
    draw_triangle(ax, xlim=(-0.5, 3.3), ylim=(-0.5, 4.5))
    mark_z(ax)
    with np.errstate(invalid="ignore", divide="ignore"):
        f_tau = 0.5 * ((g1 - Z[0]) ** 2 + (g2 - Z[1]) ** 2) - tau * np.log(h_grid).sum(axis=0)
    f_tau = np.where(inside, f_tau, np.nan)
    f_min = 0.5 * np.sum((x - Z) ** 2) - tau * np.sum(np.log(TRI_A @ x - TRI_B))
    ax.contour(g1, g2, f_tau, levels=f_min + np.array([0.05, 0.25, 0.7, 1.4, 2.4, 3.8]), colors=BLUE,
               linewidths=1.0, alpha=0.55)
    ax.plot(curve[:, 0], curve[:, 1], color=BLUE, lw=1.3, alpha=0.5, zorder=4)
    ax.plot(0.5, 2.5, "*", color=RED, ms=15, zorder=9, mec="white", mew=1)
    ax.plot(*x, "o", color=BLUE, ms=10, zorder=10, mec="white", mew=1.5)
    ax.set_title(f"$\\tau={tau:g}$: точка $({x[0]:.2f},\\ {x[1]:.2f})$", fontsize=12.5)
    ax.text(1.05, 3.25, f"запас стороны 3:\n$h_3={h3:.3f}$", fontsize=11.5)
fig.suptitle("Барьер слабеет — точка идёт к ответу", fontsize=13.5, fontweight="bold")
save("05_central_path.png")

# 06 — два метода на одном треугольнике
ip_pts = np.array([[1.0, 1.0]] + [s["x"] for s in ip_steps])
fig, ax = plt.subplots(figsize=(7.4, 7.6))
draw_triangle(ax)
circles(ax, Z, [np.linalg.norm(Z - [0.5, 2.5]), 2.8, 3.4], alpha=0.35)
mark_z(ax)
ax.plot(curve[:, 0], curve[:, 1], color=BLUE, lw=1, alpha=0.4, zorder=3)
ax.plot([0, 0, 0.5], [0, 3, 2.5], "-o", color=VIOLET, lw=2.4, ms=7, zorder=6)
ax.plot(ip_pts[:, 0], ip_pts[:, 1], "-o", color=BLUE, lw=1.6, ms=5, zorder=6)
ax.plot(0.5, 2.5, "*", color=RED, ms=16, zorder=8)
ax.set_title("Два метода, один ответ")
notes(ax, [("активное множество: по границе, 4 итерации", VIOLET),
           (f"внутренняя точка: внутри, {len(ip_steps)} шагов Ньютона", BLUE)])
save("06_two_paths.png")

# 07 — семинар С1 (пример Диля 14.1): min |x|^2 при x1 >= 1, -1 <= x2 <= 1, старт (3, 1), W = {3}
fig, ax = plt.subplots(figsize=(7.4, 5.4))
ax.add_patch(Polygon([[1, -1], [3.9, -1], [3.9, 1], [1, 1]], closed=True, facecolor=AQUA, alpha=0.13,
                     edgecolor="none", zorder=1))
ax.plot([3.9, 1, 1, 3.9], [-1, -1, 1, 1], color=AQUA, lw=2, zorder=2)
ax.plot([1, 3.9], [1, 1], color=VIOLET, lw=6, solid_capstyle="round", zorder=3)          # W = {3} на старте
for text, xy in (("1", (0.72, 0.0)), ("2", (2.4, -1.35)), ("3", (2.4, 1.12))):
    ax.text(*xy, text, color=GRAY, fontsize=14, fontweight="bold")
circles(ax, np.zeros(2), [1.0, np.sqrt(2), np.sqrt(10)], alpha=0.5)
ax.plot(0, 0, "x", color=ORANGE, ms=9, mew=2.2, zorder=5)
ax.plot([1, 0], [1, 1], color=BLUE, lw=1.6, ls=":", zorder=4)
ax.plot(0, 1, "o", ms=10, mfc="white", mec=BLUE, mew=2, zorder=7)
ax.annotate("$\\hat x=(0,\\ 1)$", (0, 1), xytext=(-8, 10), textcoords="offset points", ha="right", fontsize=11.5,
            color=BLUE)
arrow(ax, (3, 1), (1, 1), BLUE, lw=3, ms=18, z=8)
arrow(ax, (1, 1), (1, 0), BLUE, lw=3, ms=18, z=8)
for x, fv, (dx, dy) in zip([c1[0]["x"], c1[1]["x"]], C1_F[:2], [(8, 10), (8, 10)]):
    ax.plot(*x, "o", color=INK, ms=9, zorder=9, mec="white", mew=1.5)
    ax.annotate(f"$({x[0]:g},\\ {x[1]:g})$, $f={fv:g}$", x, xytext=(dx, dy), textcoords="offset points", fontsize=11.5)
ax.plot(1, 0, "*", color=RED, ms=20, zorder=10, mec="white", mew=1)
ax.annotate("ответ $(1,\\ 0)$, $f=1$, $\\mu_1=2$", (1, 0), xytext=(14, -4), textcoords="offset points",
            fontsize=11.5, color=RED)
ax.text(1.12, 0.5, f"убрать 3:\n$\\mu_3={c1[1]['mu'][1]:g}$", fontsize=11.5, color=GREEN)
ax.set(xlim=(-1.8, 3.9), ylim=(-1.8, 1.9), aspect="equal", xlabel="$x_1$", ylabel="$x_2$")
ax.set_title("С1: пример Диля 14.1")
save("07_c1_path.png")

# 08 — для желающих: SVM
fig, ax = plt.subplots(figsize=(7.6, 8.0))
xs = np.array([-1.5, 4.5])
ax.fill_between(xs, -xs, 4 - xs, color=GRAY, alpha=0.12, zorder=1)          # полоса 0 <= x1 + x2 <= 4
ax.plot(xs, 2 - xs, color=INK, lw=2, zorder=3)                               # w^T x + w0 = 0: x1 + x2 = 2
for lev in (0, 4):
    ax.plot(xs, lev - xs, color=GRAY, lw=1.2, ls="--", zorder=2)
for i, (s_i, y_i) in enumerate(zip(SVM_S, SVM_Y)):
    col = BLUE if y_i > 0 else ORANGE
    ax.plot(*s_i, "o" if y_i > 0 else "s", color=col, ms=10, zorder=6)
    if MU_SVM[i] > 0:
        ax.plot(*s_i, "o", ms=20, mfc="none", mec=RED, mew=2, zorder=7)
    dx = 0.22 if i != 1 else -0.25
    ax.text(s_i[0] + dx, s_i[1] + 0.15, f"$s_{i + 1}$", fontsize=12, color=col, ha="left" if dx > 0 else "right")
arrow(ax, (1, 1), (1.5, 1.5), RED, lw=2, ms=13)
ax.text(1.55, 1.25, "$w$", color=RED, fontsize=12)
ax.text(3.45, -1.25, "$x_1+x_2=2$", fontsize=11, ha="center", va="center", rotation=-45, rotation_mode="anchor")
ax.set(xlim=(-1.5, 4.5), ylim=(-2.6, 4.6), aspect="equal", xlabel="$x_1$", ylabel="$x_2$")
ax.set_title("SVM: самая широкая полоса")
notes(ax, [("красные кружки — опорные векторы: $\\mu_1=\\mu_2=0.25$", RED),
           ("точки 3 и 4: $\\mu_i=0$, запас $h_i=0.5$", INK)], step=0.05)
save("08_svm.png")
print("готово")
