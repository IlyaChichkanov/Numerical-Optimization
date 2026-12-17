"""Иллюстрации к конспекту лекции 12 -> папка ../img/ (коммитится в репозиторий).

Запуск:  uv run python lectures/lecture12/scripts/make_figures.py

Один пример на всю лекцию — ближайшая к z = (0.9, 1.2) точка единичного круга:
    min 1/2 |x - z|^2  при  h(x) = 1 - x1^2 - x2^2 >= 0,   ответ x* = (0.6, 0.8), mu* = 0.25.
Метод SQP с двумя матрицами B и двумя правилами выбора шага определён здесь;
все числа конспекта, семинара и упражнений проверяются ассертами.

Картинки в порядке появления в конспекте:
  00_car              §1: компоненты ускорения
  00_problem          §1: круг, точка z и ответ
  01_idea             §2: от круга к линейной модели
  01_sqp_step         §3: первый шаг — круг заменён полуплоскостью под касательной, точка вышла из круга
  01a_qp_in_step_coordinates  §3: шаг в двух системах координат
  02_steps            §5: три последовательных шага
  02_two_matrices     §5: B из вторых производных f против B из функции Лагранжа — пути и ошибка по итерациям
  03_penalty          §7: штрафная функция вдоль луча на z при весе меньше и больше множителя
  04_filter           §7: плоскость (нарушение, f) — что принимает фильтр и что принимает штрафная функция
  05_seminar_tangent  семинар С1: h(x) = 1 - x^2 и его линейная часть в точке 0.5
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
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


def fill(color, alpha=0.10):
    r = list(to_rgba(color))
    r[3] = alpha
    return tuple(r)


# ---------------------------------------------------------------- методы
class Disk:
    """Пример лекции: f = 1/2 |x - z|^2, ограничение h(x) = 1 - x1^2 - x2^2 >= 0."""

    def __init__(self, z):
        self.z = np.array(z, float)

    def f(self, x):
        return 0.5 * (x - self.z) @ (x - self.z)

    def grad_f(self, x):
        return x - self.z

    def hess_f(self, x):
        return np.eye(2)

    def h(self, x):
        return 1.0 - x @ x

    def grad_h(self, x):
        return -2.0 * x

    def hess_h(self, x):
        return -2.0 * np.eye(2)


class Segment:
    """Пример семинара: f = 1/2 (x - 2)^2, ограничение h(x) = 1 - x^2 >= 0 (одна переменная)."""

    def f(self, x):
        return 0.5 * (x[0] - 2.0) ** 2

    def grad_f(self, x):
        return np.array([x[0] - 2.0])

    def hess_f(self, x):
        return np.eye(1)

    def h(self, x):
        return 1.0 - x[0] ** 2

    def grad_h(self, x):
        return np.array([-2.0 * x[0]])

    def hess_h(self, x):
        return -2.0 * np.eye(1)


def violation(prob, x):
    """Величина нарушения ограничения h(x) >= 0."""
    return max(0.0, -prob.h(x))


def solve_qp(g, B, a, c):
    """QP с одним ограничением: min g^T p + 1/2 p^T B p при c + a^T p >= 0.

    Вариантов активного множества два: ограничение неактивно или активно. Возвращает шаг p и множитель mu.
    """
    p = np.linalg.solve(B, -g)                                   # ограничение неактивно: минимум модели
    if c + a @ p >= -1e-14:
        return p, 0.0
    n = len(g)                                                    # ограничение активно: система с матрицей ККТ
    K = np.block([[B, -a[:, None]], [a[None, :], np.zeros((1, 1))]])
    sol = np.linalg.solve(K, np.concatenate([-g, [-c]]))
    return sol[:n], sol[n]


def sqp(prob, x0, curvature="lagrange", rule="full", rho=1.0, mu0=0.0, maxit=200, tol=1e-12):
    """SQP для задачи с одним ограничением h(x) >= 0.

    curvature: "lagrange" — B = вторые производные функции Лагранжа, "objective" — B = вторые производные f.
    rule: "full" — полный шаг; "penalty" — делить шаг пополам, пока f + rho v не уменьшится;
          "filter" — делить шаг пополам, пока какая-то из пройденных пар (v, f) не хуже новой по обоим числам.
    """
    x, mu = np.array(x0, float), mu0
    xs, mus, alphas, pairs, status = [x.copy()], [], [], [], "maxit"
    for _ in range(maxit):
        B = prob.hess_f(x) - (mu * prob.hess_h(x) if curvature == "lagrange" else 0.0)
        p, mu_qp = solve_qp(prob.grad_f(x), B, prob.grad_h(x), prob.h(x))
        if np.linalg.norm(p) <= tol:
            status = "ok"
            break
        alpha = 1.0
        if rule == "penalty":
            phi = lambda y: prob.f(y) + rho * violation(prob, y)                     # noqa: E731
            while phi(x + alpha * p) >= phi(x) and alpha >= 1e-10:
                alpha /= 2
        if rule == "filter":
            pairs.append((violation(prob, x), prob.f(x)))
            blocked = lambda y: any(v <= violation(prob, y) and fv <= prob.f(y) for v, fv in pairs)   # noqa: E731
            while blocked(x + alpha * p) and alpha >= 1e-10:
                alpha /= 2
        if alpha < 1e-10:
            status = "no step"
            break
        x, mu = x + alpha * p, mu_qp
        xs.append(x.copy())
        mus.append(mu_qp)
        alphas.append(alpha)
    return {"x": np.array(xs), "mu": np.array(mus), "alpha": alphas, "status": status}


def iterations_to(xs, x_star, eps=1e-10):
    """Номер первой итерации, на которой ошибка |x^{(k)} - x*| меньше eps."""
    err = np.linalg.norm(xs - x_star, axis=1)
    return int(np.argmax(err < eps)) if (err < eps).any() else None


# ---------------------------------------------------------------- числа конспекта
def close(u, v, atol=1e-12):
    return np.allclose(u, v, atol=atol, rtol=0)


Z = np.array([0.9, 1.2])
DISK = Disk(Z)
X_STAR = Z / np.linalg.norm(Z)
MU_STAR = (np.linalg.norm(Z) - 1) / 2
X0 = np.array([0.0, 1.0])

# §1: ответ и множитель из условий ККТ
assert close(X_STAR, [0.6, 0.8]) and close(MU_STAR, 0.25) and close(DISK.f(X_STAR), 0.125)
assert close(DISK.grad_f(X_STAR), MU_STAR * DISK.grad_h(X_STAR))

# §3: первый шаг из (0, 1) с B = I
assert close(DISK.grad_f(X0), [-0.9, -0.2]) and close(DISK.grad_h(X0), [0, -2]) and close(DISK.h(X0), 0)
P0, MU_QP0 = solve_qp(DISK.grad_f(X0), np.eye(2), DISK.grad_h(X0), DISK.h(X0))
X1 = X0 + P0
assert close(P0, [0.9, 0]) and close(MU_QP0, 0.1) and close(X1, [0.9, 1.0]) and close(DISK.h(X1), -0.81)
assert close(DISK.h(X1), DISK.h(X0) + DISK.grad_h(X0) @ P0 - P0 @ P0)       # h(x + p) = h + grad_h^T p - |p|^2

# §5: второй шаг из x1 с B1 = (1 + 2*mu1)I;
# так текст связывает точку x2 на рисунке с реальной QP.
B1 = DISK.hess_f(X1) - MU_QP0 * DISK.hess_h(X1)
P1, MU_QP1 = solve_qp(DISK.grad_f(X1), B1, DISK.grad_h(X1), DISK.h(X1))
X2 = X1 + P1
assert close(B1, 1.2 * np.eye(2))
assert close(P1, [-0.28425414, -0.14917127], atol=1e-7)
assert close(MU_QP1, 0.18950276, atol=1e-7)
assert close(X2, [0.61574586, 0.85082873], atol=1e-7)


# §5: две матрицы
run_f = sqp(DISK, X0, curvature="objective")
run_L = sqp(DISK, X0, curvature="lagrange")
err_f = np.linalg.norm(run_f["x"] - X_STAR, axis=1)
err_L = np.linalg.norm(run_L["x"] - X_STAR, axis=1)
assert (iterations_to(run_f["x"], X_STAR), iterations_to(run_L["x"], X_STAR)) == (31, 5)
assert close(run_f["x"][1], X1) and close(run_L["x"][1], X1)                # первый шаг общий
assert np.allclose(err_f[10:25] / err_f[9:24], 0.5, atol=2e-3)              # ошибка вдвое за шаг
assert np.allclose(err_L[1:6], [0.36, 0.053, 0.0020, 7.7e-6, 7.3e-11], rtol=0.03)
assert all(DISK.h(x) < 0 for x in run_L["x"][1:5])                          # точки подходят к окружности снаружи
assert close(DISK.hess_f(X_STAR) - MU_STAR * DISK.hess_h(X_STAR), 1.5 * np.eye(2))

# §7: штрафная функция
PHI = lambda x, rho: DISK.f(x) + rho * violation(DISK, x)                    # noqa: E731
X_HALF = X0 + 0.5 * P0
assert close([DISK.f(X0), violation(DISK, X0), PHI(X0, 1)], [0.425, 0, 0.425])
assert close([DISK.f(X1), violation(DISK, X1), PHI(X1, 1)], [0.02, 0.81, 0.83])
assert close([DISK.f(X_HALF), violation(DISK, X_HALF), PHI(X_HALF, 1)], [0.12125, 0.2025, 0.32375])
assert DISK.f(X1) < DISK.f(X_STAR)                                          # f в x1 меньше, чем в ответе
run_p1 = sqp(DISK, X0, rule="penalty", rho=1.0)
assert run_p1["alpha"][:5] == [0.5, 1, 1, 1, 1] and iterations_to(run_p1["x"], X_STAR) == 5
run_p01 = sqp(DISK, X0, rule="penalty", rho=0.1)
X_STOP = run_p01["x"][-1]
assert run_p01["status"] == "no step" and close(X_STOP, [0.758, 0.925], atol=1e-3) and abs(DISK.h(X_STOP) + 0.431) < 1e-3
X_MIN01 = Z / (1 + 2 * 0.1)                                                 # минимум Phi при rho = 0.1
assert close(X_MIN01, [0.75, 1.0]) and close(PHI(X_MIN01, 0.1), 0.0875) and PHI(X_MIN01, 0.1) < PHI(X_STAR, 0.1)
run_p03 = sqp(DISK, X0, rule="penalty", rho=0.3)
assert run_p03["status"] == "ok" and all(a == 1 for a in run_p03["alpha"]) and close(run_p03["x"][-1], X_STAR)
run_p5 = sqp(DISK, X0, rule="penalty", rho=5.0)
assert run_p5["alpha"][:2] == [0.125, 0.125] and iterations_to(run_p5["x"], X_STAR) == 9

# §7: фильтр
PAIR0, PAIR1 = (violation(DISK, X0), DISK.f(X0)), (violation(DISK, X1), DISK.f(X1))
assert close(PAIR0, (0, 0.425)) and close(PAIR1, (0.81, 0.02))
run_flt = sqp(DISK, X0, rule="filter")
assert run_flt["status"] == "ok" and all(a == 1 for a in run_flt["alpha"]) and iterations_to(run_flt["x"], X_STAR) == 5

# семинар: одна переменная, f = 1/2 (x - 2)^2, h = 1 - x^2
SEG = Segment()
S0 = np.array([0.5])
assert close(SEG.grad_f(S0), [-1.5]) and close(SEG.h(S0), 0.75) and close(SEG.grad_h(S0), [-1.0])
ps, mus_ = solve_qp(SEG.grad_f(S0), np.eye(1), SEG.grad_h(S0), SEG.h(S0))
assert close(ps, [0.75]) and close(mus_, 0.75) and close(SEG.h(S0 + ps), -0.5625)
PHI_S = lambda x, rho: SEG.f(np.array([x])) + rho * violation(SEG, np.array([x]))     # noqa: E731
assert close([PHI_S(0.5, 2), PHI_S(1.25, 2), PHI_S(0.875, 2)], [1.125, 1.40625, 0.6328125])
assert close(SEG.grad_f(np.array([1.0])), 0.5 * SEG.grad_h(np.array([1.0])))          # mu* = 0.5
assert close(0.28125 + 0.5625 * 1.5, 1.125)                                 # полный шаг принят при rho < 1.5
seg_p03 = sqp(SEG, S0, rule="penalty", rho=0.3)
assert seg_p03["status"] == "no step" and close(seg_p03["x"][-1], [1.25]) and close(2 / (1 + 2 * 0.3), 1.25)
seg_flt = sqp(SEG, S0, rule="filter")
assert all(a == 1 for a in seg_flt["alpha"])
assert np.allclose(seg_flt["x"][:5, 0], [0.5, 1.25, 1.025, 1.000305, 1.00000005], atol=5e-7)

# упражнение 12.0: старт (1, 0)
E0 = np.array([1.0, 0.0])
pe, mue = solve_qp(DISK.grad_f(E0), np.eye(2), DISK.grad_h(E0), DISK.h(E0))
assert close(pe, [-0.1, 1.2]) and mue == 0 and close(E0 + pe, Z) and close(DISK.h(E0 + pe), -1.25)
assert close([PHI(E0, 1), PHI(E0 + pe, 1), PHI(E0 + pe / 2, 1)], [0.725, 1.25, 0.44375])

# упражнение 12.1: минимум Phi на луче x = t (0.6, 0.8) — в t = 1.5 / (1 + 2 rho) при rho < 0.25, иначе в t = 1
for rho_, t_ in [(0.1, 1.25), (0.2, 1.5 / 1.4), (0.25, 1.0), (1.0, 1.0)]:
    ts = np.linspace(0.5, 2.0, 150001)
    vals = 0.5 * (ts - 1.5) ** 2 + rho_ * np.maximum(0, ts ** 2 - 1)
    assert abs(ts[np.argmin(vals)] - t_) < 1e-4
assert close(0.02 + 0.81 * 0.5, 0.425)                                      # полный первый шаг принят при rho < 0.5


# упражнение 12.2: min x1 + x2 при 2 - x1^2 - x2^2 >= 0 — вся кривизна от ограничения
class LinearOnDisk(Disk):
    def __init__(self):
        pass

    def f(self, x):
        return x[0] + x[1]

    def grad_f(self, x):
        return np.array([1.0, 1.0])

    def hess_f(self, x):
        return np.zeros((2, 2))

    def h(self, x):
        return 2.0 - x @ x


LIN = LinearOnDisk()
L_STAR = np.array([-1.0, -1.0])
assert close(LIN.grad_f(L_STAR), 0.5 * LIN.grad_h(L_STAR)) and close(LIN.h(L_STAR), 0)        # mu* = 0.5
assert close(LIN.hess_f(L_STAR) - 0.5 * LIN.hess_h(L_STAR), np.eye(2))                        # вторые производные L
L0 = np.array([-1.0, 0.0])
pl, mul = solve_qp(LIN.grad_f(L0), np.eye(2), LIN.grad_h(L0), LIN.h(L0))                       # B при mu0 = 0.5
assert close(pl, [-0.5, -1.0]) and close(mul, 0.25) and close(LIN.h(L0 + pl), -1.25)
lin_run = sqp(LIN, L0, mu0=0.5)
assert lin_run["status"] == "ok" and close(lin_run["x"][-1], L_STAR, atol=1e-9)

# упражнение 12.3: фильтр после старта и полного шага
FILTER = [PAIR0, PAIR1]
accepted = lambda pair: not any(v <= pair[0] and fv <= pair[1] for v, fv in FILTER)           # noqa: E731
assert [accepted(p) for p in [(0.9, 0.5), (0.2025, 0.121), (0.85, 0.03)]] == [False, True, False]

# упражнение 12.5: h = x^2 - 1 >= 0; в точке 0.5 линейная часть -0.75 + p >= 0, новая точка 1.25 допустима
assert close(0.5 ** 2 - 1, -0.75) and close(1.25 ** 2 - 1, 0.5625)

print(f"x* = {X_STAR}, mu* = {MU_STAR}; итераций: B от f — {iterations_to(run_f['x'], X_STAR)}, "
      f"B от L — {iterations_to(run_L['x'], X_STAR)}; при rho = 0.1 остановка в {X_STOP.round(3)}")


# ---------------------------------------------------------------- рисование
def draw_disk(ax, xlim, ylim, levels=(0.02, 0.08, 0.18, 0.32, 0.5, 0.72, 0.98), z_label="$z$"):
    ax.add_patch(Circle((0, 0), 1, fc=fill(BLUE), ec=BLUE, lw=2, zorder=1))
    g1, g2 = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    ax.contour(g1, g2, 0.5 * ((g1 - Z[0]) ** 2 + (g2 - Z[1]) ** 2), levels=levels, colors=GRAY,
               linewidths=0.8, alpha=0.7, zorder=2)
    ax.plot(*Z, "o", color=INK, ms=6, zorder=7)
    ax.annotate(z_label, Z, xytext=(8, 3), textcoords="offset points", fontsize=11.5)
    ax.plot(*X_STAR, "*", color=YELLOW, mec=INK, ms=17, zorder=8)
    ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="$x_1$", ylabel="$x_2$")


# 00 — §1: задача
fig, ax = plt.subplots(figsize=(6.2, 5.4))
draw_disk(ax, (-1.25, 1.9), (-1.2, 1.6), z_label="$z=(0.9,\\ 1.2)$")
ax.plot([Z[0], X_STAR[0]], [Z[1], X_STAR[1]], color=INK, lw=1.3, ls="--", zorder=5)
ax.annotate("ответ $x^*=(0.6,\\ 0.8)$", X_STAR, xytext=(-128, -22), textcoords="offset points", fontsize=11)
ax.text(-0.55, -0.35, "$h(x)\\geq 0$", color=BLUE, fontsize=12)
ax.set_title("Ближайшая к $z$ точка круга")
save("00_problem.png")

# 01 — §3: первый шаг
fig, ax = plt.subplots(figsize=(6.4, 5.5))
XL, YL = (-0.45, 1.5), (-0.2, 1.45)
ax.add_patch(Polygon([(XL[0], YL[0]), (XL[1], YL[0]), (XL[1], 1.0), (XL[0], 1.0)], closed=True,
                     fc=fill(VIOLET, 0.07), ec="none", zorder=0))
draw_disk(ax, XL, YL)
ax.axhline(1.0, color=VIOLET, lw=2, ls="--", zorder=3)
ax.text(-0.42, 1.04, "касательная $x_2=1$", color=VIOLET, fontsize=10.5, va="bottom")
ax.text(-0.42, 0.06, "линейная часть:\nполуплоскость $x_2\\leq 1$", color=VIOLET, fontsize=10.5)
ax.plot(*X0, "o", color=BLUE, ms=8, zorder=7)
ax.annotate("$x^{(0)}=(0,\\ 1)$", X0, xytext=(-18, -24), textcoords="offset points", fontsize=11)
arrow(ax, X0, X1, ORANGE, lw=2.6, ms=16)
ax.text(0.33, 1.04, "шаг $p^{(0)}$", color=ORANGE, fontsize=11, va="bottom")
ax.plot(*X1, "o", color=RED, ms=8, zorder=7)
ax.annotate("$x^{(1)}=(0.9,\\ 1)$\n$h(x^{(1)})=-0.81$", X1, xytext=(10, -34), textcoords="offset points", color=RED,
            fontsize=11)
ax.annotate("$x^*$", X_STAR, xytext=(-24, -16), textcoords="offset points", fontsize=12)
ax.set_title("Первый шаг выходит из круга")
save("01_sqp_step.png")

# 01a — две системы координат. Одинаковая длина единицы на обеих осях.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.65), layout="constrained")
for j, ax in enumerate(axes):
    ax.set(xlim=(-.28, 1.65), ylim=(-.96+j, .7+j), aspect="equal")
    ax.axhspan(-1+j, j, color=fill(BLUE))
    for radius in (.2, .4, .6, .8, 1.):
        ax.add_patch(Circle((.9, j+.2), radius, fill=False, lw=1.1, color="#b4bbc4"))
    ax.axhline(j, c=VIOLET, ls="--", lw=1.6)
    if j:
        ax.add_patch(Circle((0, 0), 1, fill=False, lw=2, color=BLUE))
    arrow(ax, (0, j), (.9, j), ORANGE, lw=2.5)
    ax.plot([.9, .9], [j, j+.2], ":", color=INK)
    for x, y, color, label, off in [
        (0, j, INK, ("(0, 0)", "(0, 1)")[j], (-20, 12)),
        (.9, j+.2, ORANGE, ("(0.9, 0.2)", "z = (0.9, 1.2)")[j], (-26, 12)),
        (.9, j, RED if j else AQUA, ("(0.9, 0)", "(0.9, 1)")[j], (6, -17))]:
        ax.plot(x, y, 'o', c=color, zorder=7)
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", fontsize=10)
    ax.text(-.18, j-.68, ("$p_2≤0$", "$x_2≤1$")[j], color=VIOLET,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
    var = "px"[j]
    ax.set(xlabel=f"${var}_1$", ylabel=f"${var}_2$",
           title=("Шаг в координатах p", "Тот же шаг в координатах x")[j])
with matplotlib.rc_context({"svg.hashsalt":"sqp12"}):
    fig.savefig(IMG / "01a_qp_in_step_coordinates.svg", metadata={"Date":None})
plt.close(fig)

# 02 — §5: две матрицы
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.0, 4.3))
draw_disk(ax, (-0.12, 1.08), (0.6, 1.3), levels=(0.02, 0.08, 0.18, 0.32))
ax.plot(run_L["x"][:6, 0], run_L["x"][:6, 1], "o-", color=BLUE, ms=6, lw=1.8, zorder=6)
for k, off in [(0, (-4, 9)), (1, (6, -15)), (2, (9, 2))]:
    ax.annotate(f"$x^{{({k})}}$", run_L["x"][k], xytext=off, textcoords="offset points", fontsize=11.5)
ax.set_title("Путь при $B_k=\\nabla^2_{xx}L$")
bx.semilogy(np.arange(32), err_f[:32], "o-", color=ORANGE, ms=4, lw=1.4, label="$B_k=\\nabla^2 f$: 31 итерация")
bx.semilogy(np.arange(6), err_L[:6], "o-", color=BLUE, ms=5, lw=1.8, label="$B_k=\\nabla^2_{xx}L$: 5 итераций")
bx.axhline(1e-10, color=GRAY, lw=1, ls=":")
bx.set(xlabel="итерация $k$", ylabel="ошибка $\\Vert x^{(k)}-x^*\\Vert$")
bx.legend(loc="upper right", fontsize=9.5)
bx.set_title("Ошибка по итерациям")
save("02_two_matrices.png")

# 03 — §7: штрафная функция вдоль луча x = t (0.6, 0.8)
t = np.linspace(0.6, 1.6, 500)
fig, ax = plt.subplots(figsize=(6.6, 4.4))
for rho_, col, lab in [(0.1, RED, "$\\rho=0.1<\\mu^*$"), (1.0, BLUE, "$\\rho=1>\\mu^*$")]:
    phi_t = 0.5 * (t - 1.5) ** 2 + rho_ * np.maximum(0, t ** 2 - 1)
    ax.plot(t, phi_t, color=col, label=lab)
ax.plot(1.0, 0.125, "*", color=YELLOW, mec=INK, ms=17, zorder=6)
ax.plot(1.25, 0.0875, "o", color=RED, ms=8, zorder=6)
ax.axvline(1.0, color=GRAY, ls="--", lw=1.2)
ax.text(0.985, 0.012, "в круге", color=GRAY, fontsize=10, ha="right")
ax.text(1.015, 0.012, "вне круга", color=GRAY, fontsize=10, ha="left")
ax.annotate("ответ $x^*$", (1.0, 0.125), xytext=(0.74, 0.06), fontsize=10.5,
            arrowprops=dict(arrowstyle="->", color=INK, lw=1))
ax.annotate("минимум при $\\rho=0.1$:\nточка $(0.75,\\ 1)$ вне круга", (1.25, 0.0875), xytext=(1.27, 0.2), color=RED,
            fontsize=10.5, arrowprops=dict(arrowstyle="->", color=RED, lw=1))
ax.set(xlabel="$t$: точка луча $x=t\\,(0.6,\\ 0.8)$", ylabel="$\\Phi_\\rho=f+\\rho\\,v$", ylim=(0, 0.45))
ax.legend(loc="upper left")
ax.set_title("Штрафная функция вдоль луча на $z$")
save("03_penalty.png")

# 04 — §7: фильтр на плоскости (v, f)
fig, ax = plt.subplots(figsize=(6.6, 4.6))
ax.add_patch(Polygon([(0, 0.425), (1.0, 0.425), (1.0, 0.52), (0, 0.52)], fc=fill(GRAY, 0.28), ec="none", zorder=1))
ax.text(0.56, 0.47, "фильтр не примет: старт не хуже по обоим числам", ha="center", va="center", color=INK,
        fontsize=9.5)
vv = np.array([0.0, 0.425])
ax.plot(vv, 0.425 - vv, color=BLUE, ls="--", lw=1.5, label="$f+v=0.425$: ниже прямой — шаг\nпринят штрафной функцией, $\\rho=1$")
for name, x_, col, off in [("старт", X0, INK, (9, -4)), ("полный шаг", X1, RED, (-34, 12)),
                           ("половина шага", X_HALF, AQUA, (-12, -30))]:
    pv, pf = violation(DISK, x_), DISK.f(x_)
    ax.plot(pv, pf, "o", color=col, ms=9, zorder=5)
    ax.annotate(f"{name}\n$({pv:.4g},\\ {pf:.3g})$", (pv, pf), xytext=off, textcoords="offset points", color=col,
                fontsize=10.5, ha="right" if name == "половина шага" else "left")
ax.set(xlim=(-0.03, 1.0), ylim=(0, 0.52), xlabel="нарушение $v$", ylabel="$f$")
ax.legend(loc="center right", fontsize=9.5)
ax.set_title("Пары (нарушение, $f$)")
save("04_filter.png")

# 05 — семинар С1: линейная часть в одной переменной
xs_ = np.linspace(-0.3, 1.6, 300)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.axhline(0, color=INK, lw=0.8)
ax.plot(xs_, 1 - xs_ ** 2, color=BLUE, label="$h(x)=1-x^2$")
ax.plot(xs_, 0.75 - (xs_ - 0.5), color=VIOLET, ls="--", label="линейная часть в $x^{(0)}=0.5$")
ax.plot([-0.3, 1.0], [0, 0], color=BLUE, lw=6, alpha=0.3, solid_capstyle="butt", label="допустимые точки")
ax.plot(0.5, 0.75, "o", color=BLUE, ms=8, zorder=5)
ax.plot(1.25, 0.0, "o", color=VIOLET, ms=7, zorder=5)
ax.plot(1.25, -0.5625, "o", color=RED, ms=8, zorder=5)
ax.plot([1.25, 1.25], [0, -0.5625], color=RED, lw=1.2, ls=":")
ax.plot(1.0, 0.0, "*", color=YELLOW, mec=INK, ms=16, zorder=6)
ax.annotate("$x^{(0)}=0.5$", (0.5, 0.75), xytext=(8, 8), textcoords="offset points", fontsize=11)
ax.annotate("$x^{(0)}+p=1.25$:\n$h=-0.5625$", (1.25, -0.5625), xytext=(-98, -12), textcoords="offset points", color=RED,
            fontsize=11)
ax.annotate("$x^*=1$", (1.0, 0.0), xytext=(-56, -20), textcoords="offset points", fontsize=11)
ax.set(xlim=(-0.3, 1.6), ylim=(-0.9, 1.35), xlabel="$x$")
ax.legend(loc="lower left")
ax.set_title("С1: шаг по линейной части")
save("05_seminar_tangent.png")



# Два компонента ускорения при входе в левый поворот.
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.set(aspect='equal', xlim=(-4.4, 4.4), ylim=(-1.5, 2.1))
ax.axis('off')
ax.axhspan(-1.1, 1.1, color='#edf1f6')
for y in [-1, 1]:
    ax.axhline(y, color='white', ls='--', lw=2)
for x in [-.73, .43]:
    for y in [-.49, .31]:
        ax.add_patch(FancyBboxPatch((x,y),.34,.18,boxstyle='round,pad=.02',fc='#203044'))
ax.add_patch(FancyBboxPatch((-.93,-.4),1.86,.8,boxstyle='round,pad=.04,rounding_size=.2',fc='#adc8e3',ec='#315471'))
ax.add_patch(Polygon([(-.6,-.29),(.26,-.29),(.47,-.22),(.47,.22),(.26,.29),(-.6,.29)],fc='#384e64'))
arrow(ax,(0,0),(-2.2,0),ORANGE,3)
arrow(ax,(0,0),(0,1.8),BLUE,3)
arrow(ax,(1.13,0),(3.75,0),'#465567')
ax.text(-2.7,.24,'Торможение',ha='center',color='#b33910')
ax.text(.22,1.53,'К центру поворота',color='#1657a1')
ax.text(2.55,.24,'Скорость',ha='center')
ax.text(0,-1.42,'Вид сверху. Длины стрелок условны.',ha='center',fontsize=10)
save('00_car.png')

# Граница линейной модели проходит через конец шага для активного ограничения.
def approximation(ax, k):
    path = run_L['x']
    x, y = path[k:k+2]
    n = x / np.linalg.norm(x)
    tangent = np.array([-n[1], n[0]])
    line = y + np.array([-3,3])[:,None]*tangent
    ax.set(aspect='equal',xlim=(-.28,1.42),ylim=(-.23,1.47),xlabel='x₁',ylabel='x₂')
    ax.add_patch(Polygon(np.vstack([line,line[::-1]-3*n]),fc=fill(VIOLET,.075)))
    ax.add_patch(Circle((0,0),1,fc=fill(BLUE),ec=BLUE,lw=2))
    ax.plot(*line.T,'--',color=VIOLET)
    ax.plot(*path[:k+1].T,'o-',color='#526271',ms=5)
    ax.plot(*Z,'x',color=INK,ms=8)
    ax.text(Z[0]+.055,Z[1],'z')
    ax.plot(*X_STAR,'*',color=YELLOW,ms=13)
    arrow(ax,x,y,ORANGE)
    ax.plot(*y,'o',color=ORANGE,zorder=7)
    ax.set_title(f'Шаг {k+1}     •     нарушение после шага {violation(DISK,y):.4f}')

frames=[]
for k in range(3):
    fig,ax=plt.subplots(figsize=(6.3,5))
    approximation(ax,k)
    fig.subplots_adjust(bottom=.22)
    fig.text(.5,.08,'Синий круг — исходное ограничение. Пунктир — линейная модель.',ha='center',fontsize=10)
    fig.text(.5,.03,'Оранжевая стрелка — полный шаг. Звезда — решение.',ha='center',fontsize=10)
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB'))
    plt.close(fig)
frames[0].save(IMG/'02_steps.gif',save_all=True,append_images=frames[1:],duration=2400,loop=0)

fig,axes=plt.subplots(1,3,figsize=(9,3.35))
for i,ax in enumerate(axes):
    ax.set(aspect='equal',xlim=(-.33,1.42),ylim=(-.28,1.47))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[['left','bottom']].set_visible(False)
    ax.add_patch(Circle((0,0),1,fc=fill(BLUE),ec=BLUE))
    ax.plot(*X0,'o',color=BLUE,zorder=5)
    ax.text(-.18,1.12,'Старт',fontsize=10)
    ax.plot(*Z,'x',color=INK,ms=8)
    ax.text(1.,1.19,'z')
    if i:
        ax.axhspan(-.28,1,color=fill(VIOLET,.08))
        ax.axhline(1,ls='--',color=VIOLET)
    if i==2:
        arrow(ax,X0,X1,ORANGE)
        ax.plot(*X1,'o',color=ORANGE,zorder=6)
    ax.set_title(['1. Исходная область','2. Граница модели','3. Пробная точка'][i])
save('01_idea.png')
print("готово")
