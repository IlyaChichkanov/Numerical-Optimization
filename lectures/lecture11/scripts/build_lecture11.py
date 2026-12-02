"""Собирает конспект-ноутбук lecture11.ipynb: текст из lecture11.md плюс код демонстраций.

    uv run python lectures/lecture11/scripts/build_lecture11.py
    uv run jupyter nbconvert --to notebook --execute --inplace lectures/lecture11/lecture11.ipynb

Текст режется на ячейки так же, как в tools/md2nb.py (по заголовкам ## и ###) и идёт подряд, без кода.
Ячейки демонстраций берутся из build_demo11.py (тот же код, что в demo11.ipynb) и собраны в конце,
в разделе «## Демо», после вопросов для самопроверки:

    (a) обход вершин в задаче 1, сверка с linprog   -> к разделу 2.3
    (b) задача покупателя — двойственная LP          -> к разделу 2.4
    (c) метод активного множества в задаче 2         -> к разделу 3.3

Часть (e) остаётся только в demo11.ipynb. Заголовки частей «## (a) …» становятся
«### Демо (a). …», чтобы не ломать нумерацию разделов конспекта. Вторая ячейка demo11
(импорты, палитра, методы) выносится в модуль l11helpers.py, который импортирует разбор упражнений.
"""

import re
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent            # scripts/
LECTURE = HERE.parent                             # lectures/lecture11/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LECTURE.parent.parent / "tools"))

from md2nb import split_cells  # noqa: E402
import build_demo11  # noqa: E402  (импорт собирает список ячеек, файл не пишет)

MD = LECTURE / "lecture11.md"
OUT = LECTURE / "lecture11.ipynb"

DEMOS = ("a", "b", "c")                           # части демо в конце ноутбука, по порядку разделов
PART_HEAD = re.compile(r"^## \((\w)\) (.*)$", re.M)


def demo_parts() -> tuple[nbf.NotebookNode, dict[str, list[nbf.NotebookNode]]]:
    """Возвращает ячейку с импортами и словарь часть -> её ячейки (без шпаргалки)."""
    cells = build_demo11.cells
    assert cells[0].cell_type == "markdown" and cells[0].source.startswith("# Демонстрации")
    assert cells[1].cell_type == "code" and "def lp_vertex_walk(" in cells[1].source
    parts: dict[str, list[nbf.NotebookNode]] = {}
    current = None
    for cell in cells[2:]:
        if cell.cell_type == "markdown":
            m = PART_HEAD.match(cell.source)
            if m:
                current = m.group(1)
                parts[current] = []
                cell = nbf.v4.new_markdown_cell(
                    PART_HEAD.sub(lambda mm: f"### Демо ({mm.group(1)}). {mm.group(2)}", cell.source, count=1)
                )
            elif cell.source.startswith("## Шпаргалка"):
                current = None
        if current is not None:
            parts[current].append(cell)
    assert set(parts) == {"a", "b", "c", "e"}, sorted(parts)
    return cells[1], parts


def main() -> None:
    setup, parts = demo_parts()
    text_cells = split_cells(MD.read_text(encoding="utf-8"))

    helper_body = setup.source.replace("%matplotlib inline\n\n", "", 1)
    (LECTURE / "l11helpers.py").write_text(
        '"""Вспомогательный код демонстраций лекции 11.\n\n'
        'Ферма: FARM_A, FARM_B (стенки A x >= b, номера 1–4 в тексте — индексы 0–3), FARM_C (доход с гектара), FARM_H (QP),\n'
        '       FARM_VERTICES; farm_income_lp(x), farm_income_qp(x).\n'
        'Методы: lp_vertex_walk(g, A, b, x0, W0) — обход вершин для min g^T x при A x >= b;\n'
        '        active_set_qp(H, q, A, b, x0, W0, E=None, e=None) — метод активного множества для QP.\n'
        '        Оба возвращают список итераций (словари x, W, mu, ...). random_lp(rng, n, m) — случайная LP.\n'
        'Портфель (упражнение 11.4): PF_R, PF_SIGMA. Рисовалка: draw_farm(ax); walls(W) — номера стенок как в тексте.\n\n'
        'Файл генерируется скриптом scripts/build_lecture11.py из scripts/build_demo11.py — не правьте руками.\n"""\n\n'
        + helper_body + "\n",
        encoding="utf-8",
    )

    out: list[nbf.NotebookNode] = []
    for i, src in enumerate(text_cells):
        if i == 1:  # после шапки конспекта — где код
            out.append(nbf.v4.new_markdown_cell(
                "> **Код в этом ноутбуке.** Текст лекции идёт подряд, без кода. Три демо из [`demo11.ipynb`](demo11.ipynb) "
                "собраны в конце, в разделе «Демо»: (a) к §2.3 — обход вершин и `linprog`, (b) к §2.4 — задача покупателя, "
                "(c) к §3.3 — метод активного множества. Подробности — только в `demo11.ipynb`. "
                "Нужны только numpy, scipy и matplotlib — в Colab они уже есть."
            ))
        out.append(nbf.v4.new_markdown_cell(src))

    # все демо — в конце, после вопросов для самопроверки
    out.append(nbf.v4.new_markdown_cell(
        "## Демо\n\nТри демо к разделам лекции: (a) к §2.3, (b) к §2.4, (c) к §3.3. "
        "Ячейка ниже подключает вспомогательный код из [`l11helpers.py`](l11helpers.py): палитру, ферму и оба метода."
    ))
    out.append(nbf.v4.new_code_cell(
        "%matplotlib inline\n\nfrom l11helpers import *  # палитра, ферма, lp_vertex_walk, active_set_qp (см. файл рядом)"
    ))
    for part in DEMOS:
        out.extend(nbf.v4.new_code_cell(c.source) if c.cell_type == "code"
                   else nbf.v4.new_markdown_cell(c.source) for c in parts.pop(part))

    nb = nbf.v4.new_notebook(cells=out)
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbf.validate(nb)
    nbf.write(nb, OUT)
    n_code = sum(c.cell_type == "code" for c in out)
    print(f"{OUT}: {len(out)} ячеек, из них {n_code} с кодом")


if __name__ == "__main__":
    main()
