"""Иллюстрации к конспекту лекции 10 -> папка ../img/ (коммитится в репозиторий).

Запуск:  uv run python lectures/lecture10/scripts/make_figures.py

Скрипт самодостаточен: пример лекции (прямая y = a t + b по четырём точкам, a >= 0, b >= 0) и путь при mu*h = tau
определены здесь тем же кодом, что в build_demo10.py / l10helpers.py; числа конспекта проверяются ассертами.

Картинки в порядке появления в конспекте:
  00_line_fit          §0: четыре точки и прямая без ограничений — сдвиг b = -0.60 < 0
  01_wall_sign         §1: знак множителя у стенки — min (x - 2)^2 при x >= 3 (mu = 2) и при x >= 1 (у стенки mu = -2)
  02_clip              §2.1: «обрезка» — прямая 1.18 t выше всех точек, прямая 0.98 t; отклонения и f
  03_four_guesses      §2.2: плоскость (a, b), линии уровня f и четыре догадки; «обрезка» — не ответ
  04_complementarity   §3.1–3.2: стенка x >= 3, старт (3.5, 0.1) — путь Ньютона для mu*h = 0 в лишнее решение (2, 0)
                       и путь для mu*h = 0.1 с делением шага внутри области
  05_two_walls         §3.3: пример лекции, пары (a, mu1) и (b, mu2) при mu_i h_i = tau, tau = 1, 0.1, 0.01, 0.001
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from PIL import Image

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


def arrow(ax, p, q, color, lw=2.2, ms=16):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=6))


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


# ---------------------------------------------------------------- числа конспекта
print("числа лекции 10:")

# ---- пример лекции
G_taxi, c_taxi = TAXI_A.T @ TAXI_A, TAXI_A.T @ TAXI_Y
assert np.allclose(G_taxi, [[30, 10], [10, 4]]) and np.allclose(c_taxi, [29.4, 9.4])      # суммы в §0
guess = {A: taxi_guess(A) for A in ((), (0, 1), (0,), (1,))}
x_free, _ = guess[()]
assert np.allclose(x_free, [1.18, -0.60])                                                  # без ограничений: b < 0
assert np.allclose(guess[(0, 1)][1], [-29.4, -9.4])                                        # оба как равенства: mu < 0
assert np.allclose(guess[(0,)][0], [0, 2.35]) and np.allclose(guess[(0,)][1], [-5.9, 0])    # только a = 0: mu_1 < 0
x_taxi, mu_taxi = guess[(1,)]
assert np.allclose(x_taxi, [0.98, 0]) and np.allclose(mu_taxi, [0, 0.4])                  # только b = 0: ответ
x_clip = np.array([x_free[0], 0.0])
assert np.allclose(taxi_grad(x_clip), [6, 2.4])                                            # «обрезка»: стационарность нарушена
assert abs(taxi_f(x_clip) - 0.724) < 5e-4 and abs(taxi_f(x_taxi) - 0.124) < 5e-4 and abs(taxi_f(x_free) - 0.004) < 5e-4
dev_clip, dev_ans = x_clip[0] * TAXI_T - TAXI_Y, x_taxi[0] * TAXI_T - TAXI_Y          # отклонения a t_i - y_i при b = 0
assert np.allclose(dev_clip, [0.58, 0.66, 0.54, 0.62]) and np.allclose(dev_ans, [0.38, 0.26, -0.06, -0.18])
assert np.isclose(TAXI_T @ dev_clip, 6) and np.isclose(TAXI_T @ dev_ans, 0)               # df/da при b = 0: 30a - 29.4
assert np.isclose(30 * 1.18 - 29.4, 6) and np.isclose(29.4 / 30, 0.98)
assert np.allclose(guess[(0,)][0], [0, 9.4 / 4]) and np.isclose(10 * 2.35 - 29.4, -5.9)   # строка «только a >= 0»
print(f"   пример: без ограничений {x_free.round(2)}, ответ {x_taxi.round(2)}, mu = {mu_taxi.round(2)}; "
      f"f: обрезка {taxi_f(x_clip):.3f}, ответ {taxi_f(x_taxi):.3f}")

# ---- одна стенка (§3.1): обычный Ньютон для 2(x - 2) = mu, mu (x - 3) = 0
plain_path = []
x_w, mu_w, k_w = wall_newton(3, 3.5, 0.1, path=plain_path)
assert np.allclose([x_w, mu_w], [2, 0]) and k_w == 5               # из допустимой (3.5, 0.1) — в лишнее решение (2, 0)
dx1 = -1.5 / 1.1                                                    # первый шаг руками: dmu = 2 dx + 2.9, 1.1 dx = -1.5
assert np.allclose(np.subtract(plain_path[1], (3.5, 0.1)), [dx1, 2 * dx1 + 2.9])
assert np.allclose(plain_path[1], [2.136, 0.273], atol=5e-4) and np.allclose(plain_path[2], [1.974, -0.051], atol=5e-4)
path_41 = []
x_41, mu_41, k_41 = wall_newton(3, 4.0, 1.0, path=path_41)
assert np.allclose([x_41, mu_41], [3, 2]) and k_41 == 7             # из (4, 1) — сначала за стенку, потом в ответ (3, 2)
assert np.allclose(path_41[1], [2.667, 1.333], atol=5e-4)
try:
    wall_newton(3, 3.0, 0.0)                                          # вершина уголка: строка (mu, x - 3) = (0, 0)
    raise AssertionError("в вершине матрица должна быть вырождена")
except np.linalg.LinAlgError:
    pass

# ---- одна стенка (§3.2): mu (x - 3) = tau, шаг внутри области x - 3 > 0, mu > 0
smooth_path, smooth_rejected = [], []
x_s, mu_s, k_s = wall_newton(3, 3.5, 0.1, tau=0.1, inside=True, path=smooth_path, rejected=smooth_rejected)
assert k_s == 7 and np.allclose([x_s, mu_s], [3.048, 2.095], atol=5e-4)
assert [r[2] for r in smooth_rejected] == [0.25, 0.25]               # укорочены два первых шага, оба до четверти
assert np.allclose(smooth_rejected[0][1], [2.227, 0.455], atol=5e-4)  # полный первый шаг — за стенку
assert np.allclose(smooth_path[1:5], [[3.182, 0.189], [3.033, 0.434], [3.098, 2.197], [3.050, 2.100]], atol=5e-4)
x_s2, mu_s2, k_s2 = wall_newton(3, x_s, mu_s, tau=0.01, inside=True)
assert k_s2 == 4 and np.allclose([x_s2, mu_s2], [3.005, 2.010], atol=5e-4)
x_s3, mu_s3, k_s3 = wall_newton(3, x_s2, mu_s2, tau=0.001, inside=True)
assert k_s3 == 3 and np.allclose([x_s3, mu_s3], [3.0005, 2.0010], atol=5e-5)
x_root = lambda tau, sign: 2.5 + sign * np.sqrt(0.25 + tau / 2)     # корни 2(x - 2)(x - 3) = tau
assert np.isclose(x_s, x_root(0.1, 1)) and np.isclose(x_s2, x_root(0.01, 1)) and np.isclose(x_s3, x_root(0.001, 1))
x_minus = x_root(0.1, -1)                                           # второй корень — вне x > 3, mu > 0
assert np.allclose([x_minus, 2 * (x_minus - 2)], [1.952, -0.095], atol=5e-4)
print(f"   одна стенка: mu*h = 0 из (3.5, 0.1) -> (2, 0) за {k_w}; из (4, 1) -> (3, 2) за {k_41}; "
      f"mu*h = 0.1 -> ({x_s:.3f}, {mu_s:.3f}) за {k_s}, 0.01 -> ({x_s2:.3f}, {mu_s2:.3f}) за {k_s2}")

# ---- много ограничений (§3.3): пример лекции, mu1 a = tau, mu2 b = tau
z_ok, k_ok = fit_newton([0.5, 0.5, 1, 1])
assert np.allclose(z_ok, [0.98, 0, 0, 0.4]) and k_ok == 6                 # обычный Ньютон из (0.5, 0.5) — в ответ
z_bad, k_bad = fit_newton([0.1, 0.5, 1, 1])
assert np.allclose(z_bad, [0, 2.35, -5.9, 0]) and k_bad == 10             # из (0.1, 0.5) — в догадку «работает только a >= 0»
FIT_START = np.array([0.1, 0.5, 1.0, 1.0])
fit_rows, z_t = {}, FIT_START
for tau in (1, 0.1, 0.01, 0.001):
    z_t, k_t = fit_newton(z_t, tau, inside=True)
    assert 3 <= k_t <= 6 and np.all(z_t > 0)                              # 3–6 шагов на каждое tau, точки внутри
    fit_rows[tau] = z_t
for tau, v in {1: [0.773, 0.751, 1.294, 1.332], 0.1: [0.924, 0.180, 0.108, 0.556],
               0.01: [0.972, 0.024, 0.010, 0.419]}.items():             # таблица §3.3: z = (a, b, mu1, mu2)
    assert np.allclose(fit_rows[tau], v, atol=5e-4)
assert np.allclose(fit_rows[0.001], [0.979, 0.002, 0.001, 0.402], atol=1e-3)
print("   пример, mu_i h_i = tau:", "; ".join(f"tau={t}: {v.round(3)}" for t, v in fit_rows.items()))

# ---- ближайшая точка круга (упражнение 10.1)
assert np.allclose(park_solution((2, 1))[0], [0.894, 0.447], atol=5e-4) and abs(park_solution((2, 1))[1] - 0.618) < 5e-4
assert park_solution((0.5, 0.3))[1] == 0
x_c, mu_c = park_solution((0, 3))
assert np.allclose(x_c, [0, 1]) and mu_c == 1
x_c, mu_c = park_solution((0.6, 0.8))
assert np.allclose(x_c, [0.6, 0.8]) and mu_c == 0 and abs(1 - x_c @ x_c) < 1e-12              # на границе: h = 0 и mu = 0

# ---- упражнение 10.3: min -x^2 при h1 = x + 1 >= 0, h2 = 2 - x >= 0; стационарность -2x = mu1 - mu2
kkt_points = {"пусто": (0.0, 0.0, 0.0), "{1}": (-1.0, 2.0, 0.0), "{2}": (2.0, 0.0, 4.0)}   # x, mu1, mu2
for x_k, m1, m2 in kkt_points.values():
    assert -2 * x_k == m1 - m2 and m1 >= 0 and m2 >= 0 and -1 <= x_k <= 2                  # стационарность, знаки, допустимость
    assert m1 * (x_k + 1) == 0 and m2 * (2 - x_k) == 0                                      # дополняющая нежёсткость
assert [-x ** 2 for x, *_ in kkt_points.values()] == [-0.0, -1.0, -4.0]                    # f: 0 (максимум), -1, -4 (минимум)
print("   упражнение 10.3: точки ККТ x = 0 (максимум), -1 (mu1 = 2, f = -1), 2 (mu2 = 4, f = -4)")

# ---- семинар у доски
# С1: min (x + 1)^2 при x >= c: c = 0 -> x = 0, mu = 2(x + 1) = 2; c = -2 -> x = -1, mu = 0
for c, (xs_, mus) in ((0, (0, 2)), (-2, (-1, 0))):
    xx = max(-1, c)
    assert xx == xs_ and 2 * (xx + 1) == mus
# С2: проекция a = (-1, 2) на x >= 0: x* = (0, 2), x - a = (1, 0) = mu1 e1 + mu2 e2 -> mu = (1, 0)
a2 = np.array([-1.0, 2.0])
assert np.allclose(np.maximum(a2, 0) - a2, [1, 0])
# С3: треугольник x1 >= 0, x2 >= 0, 1 - x1 - x2 >= 0, точка a = (0.2, -1)
a3 = np.array([0.2, -1.0])
g_v = np.array([1.0, 0.0]) - a3                                       # вершина (1, 0): активны x2 >= 0 и x1 + x2 <= 1
mu_v = np.linalg.solve(np.array([[0.0, -1.0], [1.0, -1.0]]), g_v)      # grad f = mu2 (0, 1) + mu3 (-1, -1)
assert np.allclose(mu_v, [0.2, -0.8])                                  # mu3 < 0: ограничение 3 из догадки убрать
x3 = np.array([0.2, 0.0])
assert np.allclose(x3 - a3, [0, 1]) and x3.sum() <= 1                  # mu2 = 1, остальные неактивны
print("   семинар: С1 mu = 0 и 2; С2 x* = (0, 2), mu = (1, 0); С3 в вершине (1, 0) mu = (0.2, -0.8), ответ (0.2, 0), mu2 = 1")

print("картинки:")

# ---------------------------------------------------------------- 00_line_fit
fig, ax = plt.subplots(figsize=(6.4, 4.2))
tt = np.linspace(0, 4.4, 50)
ax.axhline(0, color=INK, lw=0.8)
ax.plot(tt, x_free[0] * tt + x_free[1], color=ORANGE, lw=2, label="без ограничений")
ax.plot(TAXI_T, TAXI_Y, "o", color=BLUE, ms=8, zorder=5, label="четыре точки")
ax.plot(0, x_free[1], "o", color=ORANGE, ms=7, zorder=5)
ax.text(0.12, x_free[1] - 0.05, "$b=-0.60<0$", color=ORANGE, fontsize=11, va="center")
ax.set(xlim=(-0.1, 4.4), ylim=(-0.9, 4.6), xlabel="$t$", ylabel="$y$",
       title="Приближение прямой $y=at+b$")
ax.legend(loc="upper left")
save("00_line_fit.png")

# ---------------------------------------------------------------- 01_wall_sign
# одна стенка: f(x) = (x - 2)^2, ограничение h(x) = x - c >= 0; у стенки x = c условие f'(c) = mu * h'(c), h' = 1
fp = lambda x: 2 * (x - 2)
assert fp(3) == 2 and fp(1) == -2                     # ограничение x >= 3: mu = 2; ограничение x >= 1, точка у стенки: mu = -2
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9))
xx = np.linspace(0, 4.4, 200)
for ax, c, title in ((axes[0], 3, "Ограничение $x\\geq 3$: $\\mu=2$"), (axes[1], 1, "Ограничение $x\\geq 1$: у стенки $\\mu=-2$")):
    ax.axvspan(c, 4.4, color=AQUA, alpha=0.15)                       # допустимая область h >= 0
    ax.axvline(c, color=AQUA, lw=3)                                 # стенка h = 0
    ax.plot(xx, (xx - 2) ** 2, color=GRAY, lw=2)
    ax.plot(c, (c - 2) ** 2, "o", color=INK, ms=7, zorder=7)
    ax.text(c + 0.08, 3.6, "допустимо", color=AQUA, fontsize=11)
    ax.set(xlim=(0, 4.4), ylim=(-0.9, 4.2), xlabel="$x$", title=title)
y0 = -0.45
arrow(axes[0], (3, y0), (2.2, y0), ORANGE)                          # -f'(3) = -2: f уменьшается влево, за стенку
arrow(axes[0], (3, y0 + 0.5), (3.8, y0 + 0.5), BLUE)                # mu h' = 2: стенка толкает внутрь
axes[0].text(2.15, y0 - 0.05, "$-f'=-2$", color=ORANGE, ha="right", va="center", fontsize=12)
axes[0].text(3.85, y0 + 0.5, "$\\mu h'=2$", color=BLUE, va="center", fontsize=12)
axes[0].set_ylabel("$f(x)=(x-2)^2$")
arrow(axes[1], (1, y0), (1.8, y0), ORANGE)                          # -f'(1) = 2: f уменьшается вправо, внутрь
axes[1].add_patch(FancyArrowPatch((1, y0 + 0.5), (0.2, y0 + 0.5), arrowstyle="-|>", mutation_scale=16,
                                  color=BLUE, lw=2.2, ls="--", zorder=6))   # mu h' = -2: стенке пришлось бы тянуть
axes[1].text(1.85, y0, "$-f'=2$", color=ORANGE, va="center", fontsize=12)
axes[1].text(0.15, y0 + 0.85, "$\\mu h'=-2$", color=BLUE, fontsize=12)
axes[1].plot(2, 0, "*", color=INK, ms=13, zorder=7)
axes[1].text(2.1, 0.25, "минимум $x^\\ast=2$, $\\mu=0$", fontsize=11)
save("01_wall_sign.png", min_width=800)

# ---------------------------------------------------------------- 02_clip
fig, ax = plt.subplots(figsize=(6.6, 4.3))
tt = np.linspace(0, 4.4, 50)
for k, (t_, y_) in enumerate(zip(TAXI_T, TAXI_Y)):
    ax.plot([t_, t_], [y_, x_clip[0] * t_], color=ORANGE, lw=1.4, ls=":", zorder=3)      # отклонения «обрезки»
    ax.text(t_ + 0.07, y_ - 0.12, f"{dev_clip[k]:.2f}", color=ORANGE, fontsize=10, va="top")          # под точкой
ax.plot(tt, x_clip[0] * tt, color=ORANGE, lw=2, label="«обрезка» $y=1.18t$: $f=0.724$")
ax.plot(tt, x_taxi[0] * tt, color=INK, lw=2, label="$y=0.98t$: $f=0.124$")
ax.plot(TAXI_T, TAXI_Y, "o", color=BLUE, ms=8, zorder=5, label="четыре точки")
ax.set(xlim=(0, 4.4), ylim=(0, 5.3), xlabel="$t$", ylabel="$y$", title="При $b=0$: какой наклон $a$?")
ax.legend(loc="upper left")
save("02_clip.png")

# ---------------------------------------------------------------- 03_four_guesses
fig, ax = plt.subplots(figsize=(7.6, 5.0))
aa, bb = np.meshgrid(np.linspace(-0.3, 1.6, 300), np.linspace(-1.0, 2.6, 300))
ff = 0.5 * sum((aa * t_ + bb - y_) ** 2 for t_, y_ in zip(TAXI_T, TAXI_Y))
ax.contour(aa, bb, ff, levels=[0.124, 0.724, 2.0, 3.485, 8.0, 14.53], colors=GRAY, linewidths=0.9)
ax.fill_between([0, 1.6], 0, 2.6, color=AQUA, alpha=0.15)                       # допустимо: a >= 0, b >= 0
ax.axhline(0, color=AQUA, lw=2.5)
ax.axvline(0, color=AQUA, lw=2.5)
marks = [(x_free, "x", RED, "без ограничений\n$(1.18,\\ -0.60)$", (0.05, -0.28)),
         (guess[(0, 1)][0], "s", VIOLET, "оба как равенства\n$(0,\\ 0)$, $\\mu<0$", (0.05, -0.42)),
         (guess[(0,)][0], "s", VIOLET, "только $a=0$\n$(0,\\ 2.35)$, $\\mu_1<0$", (0.06, -0.42)),
         (x_clip, "D", ORANGE, "«обрезка»\n$(1.18,\\ 0)$, $f=0.724$", (0.06, 0.12)),
         (x_taxi, "*", INK, "ответ $(0.98,\\ 0)$\n$f=0.124$", (-0.62, 0.22))]
for pt, m, col, label, (dx, dy) in marks:
    ax.plot(*pt, m, color=col, ms=12 if m == "*" else 9, zorder=6)
    ax.text(pt[0] + dx, pt[1] + dy, label, fontsize=10, color=col if col != INK else INK)
ax.text(1.0, 2.25, "допустимо: $a\\geq 0$, $b\\geq 0$", color=AQUA, fontsize=11)
ax.set(xlim=(-0.3, 1.6), ylim=(-1.0, 2.6), xlabel="наклон $a$", ylabel="сдвиг $b$",
       title="Четыре догадки")
save("03_four_guesses.png", min_width=600)

# ---------------------------------------------------------------- 04_complementarity
def path_arrows(ax, pts, color):
    """Стрелки между соседними точками пути; совпадающие точки в конце пропускаются."""
    for p_, q_ in zip(pts[:-1], pts[1:]):
        if np.hypot(q_[0] - p_[0], q_[1] - p_[1]) > 0.04:
            arrow(ax, p_, q_, color, lw=1.8, ms=13)


fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
xx = np.linspace(1.5, 4.1, 300)
for ax in axes:
    ax.axvline(3, color=GRAY, lw=0.9, ls=":")                                  # mu (x - 3) = 0 — обе оси целиком
    ax.axhline(0, color=GRAY, lw=0.9, ls=":")
    ax.plot([3, 3], [0, 3.0], color=AQUA, lw=4)                                  # уголок: x = 3, mu >= 0
    ax.plot([3, 4.1], [0, 0], color=AQUA, lw=4, label="уголок: $h\\geq 0$, $\\mu\\geq 0$, $\\mu h=0$")
    ax.plot(xx, 2 * (xx - 2), color=BLUE, lw=2, label="стационарность $\\mu=2(x-2)$")
    ax.plot([], [], color=VIOLET, lw=1.8, label="шаги Ньютона")
    ax.plot(3, 2, "*", color=INK, ms=15, zorder=8)
    ax.text(2.9, 2.25, "ответ", fontsize=11, ha="right")
    ax.plot(3.5, 0.1, "o", color=INK, ms=7, zorder=8)
    ax.text(3.58, 0.2, "старт", fontsize=11)
    ax.set(xlim=(1.5, 4.1), ylim=(-0.4, 3.0), xlabel="$x$")
axes[0].set_ylabel("$\\mu$")
# слева: mu h = 0, обычный Ньютон — первый шаг за стенку, дальше в лишнее решение (2, 0)
path_arrows(axes[0], plain_path, VIOLET)
axes[0].plot(2, 0, "x", color=RED, ms=12, mew=2.5, zorder=9)
axes[0].text(2.08, -0.3, "лишнее: $x<3$", color=RED, fontsize=11, va="center")
axes[0].set_title("$\\mu h=0$: обычный Ньютон")
axes[0].legend(loc="upper left", fontsize=9)
# справа: mu h = 0.1, шаг делится пополам, пока точка не внутри области
for lo, hi in ((3 + 0.1 / 3.0, 4.1), (1.5, 3 - 0.1 / 0.4)):                   # две ветви гиперболы mu (x - 3) = 0.1
    hx = np.linspace(lo, hi, 200)
    axes[1].plot(hx, 0.1 / (hx - 3), color=ORANGE, lw=1.6, label="$\\mu h=0.1$" if lo > 3 else None)
start_, target_, _ = smooth_rejected[0]
axes[1].add_patch(FancyArrowPatch(start_, target_, arrowstyle="-|>", mutation_scale=13, color=GRAY,
                                  lw=1.5, ls="--", zorder=5))                 # отвергнутый полный шаг
axes[1].text(target_[0], target_[1] + 0.13, "полный шаг\nотвергнут", color=GRAY, fontsize=10, ha="center", va="bottom")
path_arrows(axes[1], smooth_path, VIOLET)
axes[1].plot(x_s, mu_s, "o", color=ORANGE, ms=6, zorder=9)
axes[1].plot(x_minus, 2 * (x_minus - 2), "x", color=RED, ms=12, mew=2.5, zorder=9)
axes[1].text(2.27, -0.32, "второе решение", color=RED, fontsize=10, ha="center", va="center")
axes[1].set_title("$\\mu h=0.1$: шаги внутри области")
axes[1].legend(loc="upper left", fontsize=9)
save("04_complementarity.png", min_width=800)

# ---------------------------------------------------------------- 05_two_walls
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
TAUS = (1, 0.1, 0.01, 0.001)
panels = ((axes[0], 0, "$a\\geq 0$: $\\mu_1\\to 0$, не работает", "$a$", "$\\mu_1$", (0.98, 0)),
          (axes[1], 1, "$b\\geq 0$: $b\\to 0$, работает", "$b$", "$\\mu_2$", (0, 0.4)))
for ax, i, title, xl, yl, limit in panels:
    ax.plot([0, 0], [0, 1.5], color=AQUA, lw=4)                                  # уголок: h = 0, mu >= 0
    ax.plot([0, 1.15], [0, 0], color=AQUA, lw=4, label="уголок")                 # и mu = 0, h >= 0
    for tau, ls in ((1, "--"), (0.1, "-"), (0.01, ":")):
        hh = np.linspace(tau / 1.5, 1.15, 300)
        ax.plot(hh, tau / hh, color=ORANGE, lw=1.4, ls=ls, label=f"$\\mu h={tau}$")
    pts = np.array([FIT_START[[i, i + 2]]] + [fit_rows[t][[i, i + 2]] for t in TAUS])   # пары (h_i, mu_i)
    ax.add_patch(FancyArrowPatch(tuple(pts[0]), tuple(pts[1]), arrowstyle="-|>", mutation_scale=12, color=GRAY,
                                 lw=1.2, ls="--", zorder=5))                     # от старта к точке при tau = 1
    for p_, q_ in zip(pts[1:-1], pts[2:]):
        if np.hypot(*(q_ - p_)) > 0.04:
            arrow(ax, tuple(p_), tuple(q_), INK, lw=1.2, ms=12)                  # tau уменьшается в 10 раз
    ax.plot(*pts[0], "o", color=GRAY, ms=9, zorder=6)
    ax.plot(pts[1:, 0], pts[1:, 1], "o", color=ORANGE, ms=7, zorder=6)
    ax.plot(*limit, "*", color=INK, ms=15, zorder=7)
    ax.set(xlim=(-0.05, 1.15), ylim=(-0.05, 1.5), xlabel=xl, ylabel=yl, title=title)
axes[0].text(0.15, 0.86, "старт", fontsize=11)
axes[0].text(0.79, 1.36, "$\\tau=1$", fontsize=10)
axes[0].text(0.88, 0.2, "$\\tau=0.1$", fontsize=10, ha="right")
axes[0].annotate("ответ", xy=(0.98, 0), xytext=(1.0, 0.33), fontsize=11,
                 arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
axes[0].legend(loc="center", bbox_to_anchor=(0.44, 0.47), fontsize=9)
axes[1].text(0.55, 0.85, "старт", fontsize=11)
axes[1].text(0.77, 1.37, "$\\tau=1$", fontsize=10)
axes[1].text(0.2, 0.6, "$\\tau=0.1$", fontsize=10)
axes[1].text(0.05, 0.3, "ответ", fontsize=11)
save("05_two_walls.png", min_width=800)

print("готово")
