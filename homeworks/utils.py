"""Гонка под дождём. Геометрия, проверки и визуализация для ДЗ 6."""

import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.interpolate import CubicSpline
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

blue, red, green = "#15549a", "#cf4d29", "#008574"
N, V, g = 88, 32.0, 9.81
motor, brake, lateral = 3.0, 6.0, 9.0
knots = np.array(
    [
        [0, 0],
        [150, 0],
        [210, 25],
        [192, 78],
        [112, 66],
        [80, 102],
        [24, 138],
        [-46, 111],
        [-75, 38],
        [0, 0],
    ]
)
u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
curve = CubicSpline(u, knots, bc_type="periodic")
grid = np.linspace(0, u[-1], 5001)
arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve(grid), axis=0), axis=1))]
L = arc[-1]
ds = L / N
s = np.arange(N) * ds
t = np.interp(s, arc, grid)
xy = curve(t)
dx, dy = curve(t, 1).T
ddx, ddy = curve(t, 2).T
k = np.abs(dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5
I = np.eye(N)
D = (np.roll(I, -1, axis=0) - I) / (2 * ds)


def lap(x):
    v = np.sqrt(np.maximum(x, 0))
    return np.sum(2 * ds / (v + np.roll(v, -1)))


def track(ax, values, cmap="viridis", limits=(0, V)):
    edges = np.stack([xy, np.roll(xy, -1, axis=0)], axis=1)
    lc = LineCollection(edges, array=values, cmap=cmap, linewidth=6, clim=limits)
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    for j in [0, N // 4, N // 2, 3 * N // 4]:
        ax.annotate(
            f"{s[j]:.0f} м",
            xy[j],
            xytext=(0, 12 if j else -20),
            textcoords="offset points",
            ha="center",
        )
    return lc


def profile(x, title, other=None):
    f, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    f.colorbar(track(a, np.sqrt(x)), ax=a, label="Скорость, м/с", shrink=0.72)
    if other is not None:
        b.plot(s, np.sqrt(other), "--", color=red, label="Локальный предел")
    b.plot(s, np.sqrt(x), color=blue, label=title)
    b.set(xlabel="Путь s, м", ylabel="Скорость, м/с")
    b.legend(fontsize=9)
    plt.show()


def load_track():
    print(f"Длина круга {L:.1f} м, шаг {ds:.2f} м, точек {N}.")
    return k.copy(), D.copy()


def acceleration_plot(a):
    plt.figure(figsize=(10, 3))
    plt.step(s, a, where="post", color=blue)
    for bound in (motor, -brake):
        plt.axhline(bound, color=red, ls="--")
    plt.xlabel("Начало отрезка, м")
    plt.ylabel("Продольное ускорение, м/с²")
    plt.show()


def check_limits(speed_limit):
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_allclose(
            speed_limit(np.array([0.0, 0.1, 0.5]), 10.0, 5.0),
            [100, 50, 10],
            err_msg="Проверьте прямую и повороты при разных пределах скорости.",
        )
    upper = speed_limit(k, V, lateral)
    if np.shape(upper) != (N,):
        raise ValueError("Нужен одномерный массив из 88 значений.")
    np.testing.assert_allclose(
        speed_limit(np.array([0.01, 0.125, 0.25, 0.0]), 12., 8.),
        [144., 64., 32., 144.], err_msg="Проверьте оба предела скорости."
    )
    profile(upper, "Предел скорости в каждой точке")
    a = D @ upper
    acceleration_plot(a)
    print(f"Минимальное ускорение {a.min():.2f} м/с² на отметке {s[a.argmin()]:.1f} м.")
    return upper


def check_qp(matrices):
    """Проверяем действие матриц на небольшой замкнутой трассе."""
    diff = np.array([[-.25, .25, 0.], [0., -.25, .25], [.25, 0., -.25]])
    problem = matrices(np.array([36., 20., 25.]), diff, 6., 2., 4.)
    for name, value, shape in zip(
        ("H", "q", "A", "b"), problem, [(3, 3), (3,), (12, 3), (12,)]
    ):
        if np.shape(value) != shape:
            raise ValueError(f"Форма {name} на трёх точках должна быть {shape}.")
    H, q, A, b = problem
    for z, grad, slack in [
        ([8, 16, 12], [-28, -20, -24], [8,16,12,28,4,13,0,3,3,6,3,3]),
        ([28, 4, 20], [-8, -32, -16], [28,4,20,8,16,5,8,-2,0,-2,8,6]),
        ([4, 4, 4], [-32,-32,-32], [4,4,4,32,16,21,2,2,2,4,4,4]),
        ([0, 0, 0], [-36,-36,-36], [0,0,0,36,20,25,2,2,2,4,4,4]),
    ]:
        np.testing.assert_allclose(H @ np.array(z) + q, grad, err_msg="Проверьте H и q.")
        np.testing.assert_allclose(A @ np.array(z) - b, slack, atol=1e-9,
                                   err_msg="Проверьте порядок блоков и знаки в A и b.")


def solve(problem, extra=None):
    HH, qq, AA, bb = problem
    x = ca.SX.sym("x", N)
    f = (0.5 * ca.dot(x, ca.DM(HH) @ x) + ca.dot(ca.DM(qq), x)) / V**2
    h = ca.DM(AA) @ x - ca.DM(bb)
    if extra is not None:
        h = ca.vertcat(h, extra(x))
    opts = {
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "print_time": False,
        "ipopt.tol": 1e-10,
        "ipopt.bound_relax_factor": 0.0,
    }
    solver = ca.nlpsol("race", "ipopt", {"x": x, "f": f, "g": h}, opts)
    result = solver(x0=np.full(N, 10.0), lbg=0, ubg=ca.inf)
    if not solver.stats()["success"]:
        raise RuntimeError(solver.stats()["return_status"])
    return result["x"].full().ravel(), -(V**2) * result["lam_g"].full().ravel()


def solve_qp(problem, upper):
    H, q, A, b = problem
    base, lam = solve(problem)
    slack = A @ base - b
    error = max(
        np.max(abs(H @ base + q - A.T @ lam)),
        -slack.min(),
        -lam.min(),
        np.max(abs(slack * lam)),
    )
    if error > 1e-4:
        raise ValueError(f"Проверьте условия ККТ, максимальная невязка {error:.2e}")
    print(f"Условия ККТ выполнены с точностью {error:.2e}.")
    profile(base, "После оптимизации", upper)
    j = k.argmax()
    print(f"Круг {lap(base):.3f} с. Поворот с наибольшей кривизной на {s[j]:.1f} м.")
    print("  s, м    v, м/с    a, м/с²")
    for i in range(j - 6, j + 2):
        print(f"{s[i]:6.1f}  {np.sqrt(base[i]):7.2f}  {(D@base)[i]:8.2f}")
    return base


def plot_active(problem, base):
    _, _, A, b = problem
    active = (abs(A @ base - b) < 1e-4).reshape(4, N)
    fig, ax = plt.subplots(figsize=(10, 2.4), layout="constrained")
    for j, row in enumerate(active):
        ax.scatter(
            s[row],
            np.full(row.sum(), j),
            color=["grey", blue, green, red][j],
            marker="s",
            s=24,
        )
    ax.set_yticks(
        range(4), labels=["Нулевая скорость", "Предел скорости", "Разгон", "Торможение"]
    )
    ax.set_xlabel("Путь, м")
    plt.show()


def compare(speed_limit, matrices, base):
    options = {
        "Двигатель": (1.2 * motor, brake, lateral),
        "Тормоза": (motor, 1.2 * brake, lateral),
        "Шины": (motor, brake, 1.2 * lateral),
    }
    for name, (drive, stop, alat) in options.items():
        upper = speed_limit(k, V, alat)
        problem = matrices(upper, D, V, drive, stop)
        z, _ = solve(problem)
        print(f"{name:12} круг {lap(z):.3f} с   выигрыш {lap(base)-lap(z):.3f} с")


def check_grip(grip_margin):
    diff = np.array([[-.25, .25, 0.], [0., -.25, .25], [.25, 0., -.25]])
    curvature = np.array([.125, 0., .25])
    x = ca.SX.sym("x", 3)
    for mu, expected in [(1., [91.2361, 95.2361, 86.2361]),
                         (.5, [19.059025, 23.059025, 14.059025])]:
        h = grip_margin(x, mu, diff, curvature)
        model = ca.Function("sample", [x], [h])
        np.testing.assert_allclose(model([8.,16.,12.]).full().ravel(), expected,
                                   err_msg="Проверьте знак запаса и обе компоненты ускорения.")


def grip(ax, z, mu, title, reserve):
    theta = np.linspace(0, np.pi, 200)
    ax.plot(mu * g * np.cos(theta), mu * g * np.sin(theta), color="black", lw=1)
    ax.scatter(D @ z, k * z, c=np.where(reserve < -1e-5, red, green), s=16)
    ax.set(
        aspect="equal",
        title=title,
        xlabel="Продольное, м/с²",
        ylabel="Боковое, м/с²",
        xlim=(-10.5, 10.5),
        ylim=(-0.4, 10.5),
    )


def rain(problem, base, grip_margin):
    check_grip(grip_margin)
    X = ca.SX.sym("X", N)
    runs = {}
    for mu in (1.0, 0.6, 0.4):
        h = grip_margin(X, mu, D, k)
        if h.shape != (N, 1):
            raise ValueError("Нужно одно значение запаса на каждый отрезок.")
        model = ca.Function("grip", [X], [h, ca.jacobian(h, X)])
        value, jac = model(base)
        def margin(z):
            return model(z)[0].full().ravel()

        d = np.random.default_rng(42).normal(size=N)
        fd = (margin(base + 1e-4 * d) - margin(base - 1e-4 * d)) / 2e-4
        np.testing.assert_allclose(jac.full() @ d, fd, atol=1e-6)
        z, _ = solve(problem, extra=lambda x: model(x)[0])
        if z.min() <= 0 or margin(z).min() < -1e-5:
            raise ValueError("Профиль нарушает ограничения.")
        runs[mu] = z
        bad = np.sum(value.full() < -1e-5)
        if mu == 0.6:
            before, after = value.full().ravel(), margin(z)
        print(f"μ={mu:.1f}   нарушений у QP {bad}   новый круг {lap(z):.3f} с")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    grip(axs[0], base, 0.6, "Исходный профиль, μ = 0,6", before)
    grip(axs[1], runs[0.6], 0.6, "С учётом сцепления, μ = 0,6", after)
    plt.show()
    plt.figure(figsize=(10, 3))
    for mu, z in runs.items():
        plt.plot(s, np.sqrt(z), label=f"μ={mu}")
    plt.xlabel("Путь, м")
    plt.ylabel("Скорость, м/с")
    plt.legend()
    plt.show()
    return runs


def replay(runs):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    track(ax, np.zeros(N), "Greys", (-1, 2))
    clocks, markers = [], []
    for mu, color in [(1.0, blue), (0.4, red)]:
        v = np.sqrt(runs[mu])
        clocks.append(np.r_[0, np.cumsum(2 * ds / (v + np.roll(v, -1)))])
        markers.append(
            ax.plot([], [], "o", color=color, ms=10, mec="white", label=f"μ={mu}")[0]
        )
    ax.legend(loc="upper right", fontsize=8)

    def draw(time):
        for clock, marker, mu in zip(clocks, markers, [1.0, 0.4]):
            i = min(N - 1, np.searchsorted(clock, time, side="right") - 1)
            dt = min(time, clock[-1]) - clock[i]
            v = np.sqrt(runs[mu])
            distance = v[i] * dt + 0.5 * (v[(i + 1) % N] - v[i]) * dt**2 / (
                clock[i + 1] - clock[i]
            )
            pos = xy[i] + distance / ds * (xy[(i + 1) % N] - xy[i])
            marker.set_data([pos[0]], [pos[1]])
        ax.set_title(f"Время гонки {time:.1f} с")

    movie = FuncAnimation(
        fig, draw, frames=np.linspace(0, clocks[-1][-1], 100), interval=70
    )
    plt.close(fig)
    return HTML(movie.to_jshtml(default_mode="once"))


def overview():
    """Карта и пример профиля для той же трассы."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    v = 13 + 6 * np.cos(2 * np.pi * s / L)
    fig.colorbar(track(a, v, limits=(6, 20)), ax=a, label="Скорость, м/с", shrink=0.8)
    a.set_title("Круг длиной 726 м")
    b.plot(np.r_[s, L], np.r_[v, v[0]], color=blue)
    b.scatter(s[::22], v[::22], color=blue)
    b.set(
        xlabel="Путь от старта, м",
        ylabel="Скорость, м/с",
        title="Пример профиля скорости",
    )
    plt.show()


def braking():
    fig, ax = plt.subplots(figsize=(8, 2.2), layout="constrained")
    t = np.linspace(0, 1.65)
    ax.plot(
        np.r_[-5, 20 + 7 * np.sin(t)],
        np.r_[0, 7 * (1 - np.cos(t))],
        color="#dce6ef",
        lw=20,
        solid_capstyle="round",
    )
    ax.annotate("", (16, 0), (4, 0), arrowprops=dict(arrowstyle="->", color=blue, lw=2))
    for pos, label in [(0, "1   На прямой"), (20, "2   Вход в поворот")]:
        ax.scatter(pos, 0, s=90, color=blue, zorder=3)
        ax.text(pos, 2.1, label, ha="center", weight="bold")
    ax.annotate("", (20, -2), (0, -2), arrowprops=dict(arrowstyle="<->"))
    ax.text(10, -2.5, "20 м", ha="center", va="top")
    ax.set(xlim=(-6, 30), ylim=(-4, 8))
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def curvature_plot():
    fig, ax = plt.subplots(figsize=(9, 2.3), layout="constrained")
    ax.plot(s, k, color=green)
    ax.set(xlabel="Путь от старта, м", ylabel="Кривизна, 1/м", ylim=(0, None))
    plt.show()


def grip_limits():
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.fill(
        [-6, 3, 3, -6], [0, 0, 9, 9], color=blue, alpha=0.14, label="Отдельные пределы"
    )
    t = np.linspace(0, np.pi, 201)
    ax.plot(g * np.cos(t), g * np.sin(t), color=green, lw=2, label="Предел сцепления")
    ax.scatter(-6, 9, color=red, zorder=4)
    ax.annotate("(−6, 9)", (-6, 9), xytext=(-9.5, 10.3), color=red)
    ax.set(
        aspect="equal",
        xlim=(-10, 10),
        ylim=(0, 11.4),
        xlabel="Продольное ускорение, м/с²",
        ylabel="Модуль бокового, м/с²",
    )
    ax.legend(loc="lower center")
    plt.show()
