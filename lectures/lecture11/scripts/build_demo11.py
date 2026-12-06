"""Собирает пошаговый ноутбук demo11.ipynb.

    uv run python lectures/lecture11/scripts/build_demo11.py
    uv run jupyter nbconvert --to notebook --execute --inplace lectures/lecture11/demo11.ipynb

Ноутбук — «урок» по лекции 11. У каждой ячейки с кодом две подписи: «Что делает ячейка» перед ней и «Что видим»
после неё. Методы берутся из make_figures.py дословно (блок между метками «методы» и «числа конспекта»),
поэтому числа ноутбука и картинок совпадают. Вторая ячейка (импорты, палитра, методы) становится
модулем l11helpers.py при сборке конспекта-ноутбука (build_lecture11.py).
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "demo11.ipynb"
cells: list[nbf.NotebookNode] = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text))


def methods_block() -> str:
    """Методы лекции из make_figures.py — один код на лекцию."""
    src = (HERE / "make_figures.py").read_text(encoding="utf-8")
    start = src.index("# ---------------------------------------------------------------- методы")
    stop = src.index("# ---------------------------------------------------------------- числа конспекта")
    return src[start:stop].rstrip() + "\n"


# ============================================================ шапка
md(r"""# Демонстрации к лекции 11: метод активного множества и метод внутренней точки

Ноутбук — для самостоятельной проверки после пары. Всё, что на лекции было формулой или картинкой, здесь считается кодом. У каждой ячейки с кодом две подписи: **«Что делает ячейка»** перед ней и **«Что видим»** после неё. Числа конспекта печатаются рядом с ожидаемыми.

- **(a)** метод активного множества (§2): путь при $z=(2,\ 4)$ по итерациям;
- **(b)** LP и обход вершин (§3): почему точка идёт от вершины к вершине;
- **(c)** метод внутренней точки (§4): центральный путь и 10 шагов Ньютона;
- **(e)** подробности: сколько итераций делают оба метода при разных $z$.

Конспект: [`lecture11.md`](lecture11.md). Нужны только numpy и matplotlib — в Colab ничего ставить не надо.""")

code(r'''%matplotlib inline

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

BLUE, ORANGE, AQUA, YELLOW, RED, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948", "#4a3aa7"
GRAY, INK = "#8a8985", "#0b0b0b"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.2, "legend.frameon": False})


''' + methods_block() + r'''

Z = np.array([2.0, 4.0])                                        # точка z основного примера


def draw_triangle(ax, xlim=(-0.6, 3.4), ylim=(-0.6, 4.4)):
    """Треугольник x1 >= 0, x2 >= 0, x1 + x2 <= 3 и номера сторон."""
    ax.add_patch(Polygon(TRI_VERTICES, closed=True, facecolor=AQUA, alpha=0.13, edgecolor="none"))
    ax.plot([0, 3, 0, 0], [0, 0, 3, 0], color=AQUA, lw=2)
    for text, xy in (("1", (-0.25, 1.4)), ("2", (1.45, -0.4)), ("3", (1.6, 1.55))):
        ax.text(*xy, text, color=GRAY, fontsize=12)
    ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="$x_1$", ylabel="$x_2$")''')

# ============================================================ (a)
md(r"""## (a) Метод активного множества

**Что проверяем.** Ближайшая к $z=(2,\ 4)$ точка треугольника, старт — вершина $(0,\ 0)$ с $\mathcal W=\{1,2\}$. По конспекту метод делает четыре итерации: снимает сторону 2, упирается в сторону 3 при $t=0.75$, снимает сторону 1 и приходит в $(0.5,\ 2.5)$ с $\mu_3=1.5$.""")

md(r"""**Что делает ячейка.** `triangle_qp(z, x0, W0)` — метод активного множества из `make_figures.py`. Он возвращает список итераций: точку $x$, рабочее множество, минимум $\hat x$ при равенствах из него, множители и что сделано. В коде стороны нумеруются с нуля, поэтому при печати к номеру прибавляется 1. Ячейка печатает итерации и рисует путь.""")

code(r'''path = triangle_qp(Z, [0, 0], [0, 1])                            # z = (2, 4), старт (0, 0), W = {1, 2}
for k, s in enumerate(path):
    W = [i + 1 for i in s["W"]]                                   # номера сторон как в конспекте
    if "k" in s:                                                  # x^ = x и есть mu < 0
        what = f"снять сторону {s['k'] + 1}"
    elif "t" in s:                                                # шаг к x^
        what = f"шаг t = {s['t']:.2f}" + (f", добавить сторону {s['j'] + 1}" if s["j"] is not None else ", полный")
    else:
        what = "все mu >= 0 — ответ"
    f = 0.5 * np.sum((s["x"] - Z) ** 2)                           # f = 1/2 |x - z|^2
    print(f"{k}: x = {s['x'].round(3) + 0.0}, W = {W}, x^ = {s['xhat'].round(3) + 0.0}, "
          f"mu = {s['mu'].round(3) + 0.0}, f = {f:.2f} -> {what}")
print("в конспекте: mu = (-2, -4), t = 0.75 в (0, 3), mu = (-1, 1), ответ (0.5, 2.5) с mu3 = 1.5; f: 10, 2.5, 2.25")

fig, ax = plt.subplots(figsize=(4.6, 5))
draw_triangle(ax)
pts = np.array([s["x"] for s in path])
ax.plot(*pts.T, "o-", color=VIOLET, ms=6, label="путь метода")
ax.plot(*path[1]["xhat"], "o", mfc="white", color=GRAY, ms=7, label="$\\hat x=(0,\\ 4)$ — шаг обрезан")
ax.plot(*Z, "x", color=ORANGE, ms=9, mew=2.2)
ax.text(Z[0] + 0.12, Z[1] + 0.05, "$z$", color=ORANGE, fontsize=13)
ax.set_title("Путь при $z=(2,\\ 4)$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14))
plt.show()''')

md(r"""**Что видим.** В $(0,\ 0)$ и в $(0,\ 3)$ метод дважды стоит на месте: $\hat x=x$, и он только снимает сторону с отрицательным множителем. Двигается он дважды: до стороны 3 с $t=0.75$ и полным шагом в ответ. Значение $f$ не растёт: $10$, $2.5$, $2.25$.""")

# ============================================================ (b)
md(r"""## (b) LP: обход вершин

**Что проверяем.** LP $\min\ -2x_1-4x_2$ на том же треугольнике. На прямой $x_1=0$ функция $-4x_2$ убывает без конца, поэтому шаг всегда останавливает следующая сторона. Обход вершин из $(0,\ 0)$ приходит в $(0,\ 3)$ за один переход, множители там $\mu_1=2$, $\mu_3=4$.""")

md(r"""**Что делает ячейка.** Сначала печатает $-4x_2$ при растущем $x_2$: минимума на прямой нет. Затем `lp_vertex_walk(c, A, b, x0, W0)` из `make_figures.py` обходит вершины. В каждой вершине множители находятся из $c=\sum\mu_ia_i$ по двум активным сторонам.""")

code(r'''c = np.array([-2.0, -4.0])                                       # f = c^T x
print("на прямой x1 = 0: f =", [float(c @ [0, x2]) for x2 in (3, 10, 100, 1000)], "— убывает без конца")
walk = lp_vertex_walk(c, TRI_A, TRI_B, [0, 0], [0, 1])          # старт: вершина (0, 0), W = {1, 2}
for s in walk:
    W = [i + 1 for i in s["W"]]
    tail = (f" -> снять сторону {s['k'] + 1}, идти по d = {s['d'] + 0.0} до стороны {s['j'] + 1}, t = {s['t']:.0f}"
            if "k" in s else " -> все mu >= 0, ответ")
    print(f"вершина {s['x'] + 0.0}, W = {W}, mu = {s['mu'] + 0.0}, f = {c @ s['x']:.0f}{tail}")
print("в конспекте: в (0, 0) mu = (-2, -4); в (0, 3) mu1 = 2, mu3 = 4, f = -12")

fig, ax = plt.subplots(figsize=(4.6, 5))
draw_triangle(ax)
for level in (-4, -8, -12):                                     # прямые уровня -2 x1 - 4 x2 = level
    xs = np.array([-0.6, 3.4])
    ax.plot(xs, (-level - 2 * xs) / 4, color=BLUE, lw=0.9, alpha=0.6)
ax.plot(*np.array([s["x"] for s in walk]).T, "o-", color=VIOLET, ms=6)
ax.set_title("LP: $(0,\\ 0)\\to(0,\\ 3)$")
plt.show()''')

md(r"""**Что видим.** На прямой минимума нет, и шаг по стороне 1 длиной $t=3$ кончается в вершине $(0,\ 3)$. Там оба множителя положительны, $f=-12$. Ответ LP — вершина, а ответ QP при том же $z$ лежит внутри стороны 3.""")

# ============================================================ (c)
md(r"""## (c) Метод внутренней точки

**Что проверяем.** Уравнения $x-z=\sum\mu_ia_i$, $\mu_ih_i=\tau$ при $h_i>0$, $\mu_i>0$. При каждом $\tau$ у них одно решение — точка центрального пути. Метод из $(1,\ 1)$ с $\mu=(1,\ 1,\ 1)$ доходит до $\tau=10^{-6}$ за 10 шагов Ньютона, два из них укорочены вдвое.""")

md(r"""**Что делает ячейка.** `central_path(z, taus)` решает уравнения при каждом $\tau$ до машинной точности. `interior_point_qp` — сам метод: при каждом $\tau$ шаги Ньютона, пока $\lVert F\rVert>\tau$, шаг делится пополам, пока все $h_i$ и $\mu_i$ положительны. Ячейка печатает точку пути при $\tau=0.01$ и все 10 шагов, потом рисует путь и шаги.""")

code(r'''x01, mu01 = central_path(Z, [1.0, 0.1, 0.01])[-1]                # точка центрального пути при tau = 0.01
print(f"tau = 0.01: x = {x01.round(3)}, h = {(TRI_A @ x01 - TRI_B).round(3)}, mu = {mu01.round(3)}")
print("в конспекте: (0.505, 2.489), h3 = 0.007, mu3 близок к 1.5")

TAUS = [10.0 ** -k for k in range(7)]                            # tau = 1, 0.1, ..., 1e-6
x_ip, mu_ip, steps = interior_point_qp(np.eye(2), -Z, TRI_A, TRI_B, [1, 1], [1, 1, 1], TAUS)
for k, s in enumerate(steps, 1):
    print(f"шаг {k:2d}: tau = {s['tau']:.0e}, доля шага {s['t']}, x = {s['x'].round(4)}, mu = {s['mu'].round(4) + 0.0}")
print(f"итог: x = {x_ip.round(5)}, mu = {mu_ip.round(5) + 0.0}; в конспекте: 10 шагов, два укорочены вдвое")

fig, ax = plt.subplots(figsize=(4.6, 5))
draw_triangle(ax)
taus = np.geomspace(100, 1e-4, 60)
curve = np.array([x for x, _ in central_path(Z, taus)])          # центральный путь
ax.plot(*curve.T, color=BLUE, lw=1.5, label="центральный путь")
ax.plot(*np.array([[1, 1]] + [s["x"] for s in steps]).T, "o", color=INK, ms=4, label="шаги метода")
ax.plot(*Z, "x", color=ORANGE, ms=9, mew=2.2)
ax.text(Z[0] + 0.12, Z[1] + 0.05, "$z$", color=ORANGE, fontsize=13)
ax.set_title("Внутренняя точка при $z=(2,\\ 4)$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14))
plt.show()''')

md(r"""**Что видим.** При $\tau=0.01$ запас $h_3=0.007$, а $\mu_3=1.515$: сторона 3 становится активной. У сторон 1 и 2 запасы большие, их множители идут к нулю. Укорочены первый и третий шаги — полный шаг сделал бы какой-то $h_i$ или $\mu_i$ отрицательным. Все точки метода лежат строго внутри треугольника.""")

# ============================================================ (e)
md(r"""## (e) Подробности: итерации обоих методов при разных $z$

**Что делает ячейка.** Берёт сетку $15\times15$ точек $z\in[-2,\ 5]^2$. Для каждой запускает метод активного множества из $(0,\ 0)$ с $\mathcal W=\{1,2\}$ и метод внутренней точки из $(1,\ 1)$, как в (c). Печатает, сколько раз встретилось каждое число итераций.""")

code(r'''from collections import Counter

n_as, n_ip = Counter(), Counter()
for z1 in np.linspace(-2, 5, 15):
    for z2 in np.linspace(-2, 5, 15):
        z = np.array([z1, z2])
        n_as[len(triangle_qp(z, [0, 0], [0, 1])) - 1] += 1                                   # итерации до ответа
        n_ip[len(interior_point_qp(np.eye(2), -z, TRI_A, TRI_B, [1, 1], [1, 1, 1], TAUS)[2])] += 1   # шаги Ньютона
print("активное множество, итераций -> сколько z:", dict(sorted(n_as.items())))
print("внутренняя точка, шагов Ньютона -> сколько z:", dict(sorted(n_ip.items())))''')

md(r"""**Что видим.** На этом треугольнике метод активного множества делает от 0 до 5 итераций: 0 — когда ответ сам старт $(0,\ 0)$. Метод внутренней точки делает от 6 до 16 шагов Ньютона. Итерации у методов разные: у первого в системе только ограничения из $\mathcal W$, у второго — все.""")

# ============================================================ шпаргалка
md(r"""## Шпаргалка

| Что | Формула | Где в конспекте |
|---|---|---|
| матрица ККТ | $\begin{pmatrix}H&-A_{\mathcal W}^\top\\ A_{\mathcal W}&0\end{pmatrix}$ | §2.1 |
| длина шага | $t=\min\big(1,\ \min_{a_i^\top p<0}h_i(x)/(-a_i^\top p)\big)$ | §2.2 |
| центральный путь | $\mu_ih_i(x)=\tau$, $h_i>0$, $\mu_i>0$ | §4.1 |
| шаг Ньютона | $\begin{pmatrix}H&-A^\top\\ MA&D\end{pmatrix}$ | §4.2 |

**Три вещи, которые легко перепутать.**

1. Рабочее множество $\mathcal W$ и активное $\mathcal A(x)$: всегда $\mathcal W\subseteq\mathcal A(x)$, но после снятия стороны точка ещё на ней.
2. Отрицательный множитель у стороны из $\mathcal W$ — не ошибка, а знак, что от этой стороны выгодно отойти.
3. Метод внутренней точки не находит $\mathcal A$ заранее: активные ограничения видны по $h_i\to0$ в конце.""")


def main() -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbf.validate(nb)
    nbf.write(nb, OUT)
    print(f"{OUT}: {len(cells)} ячеек")


if __name__ == "__main__":
    main()
