# Вычислительная оптимизация

Курс для магистрантов 1-го года: как записать прикладную задачу в виде задачи оптимизации, какие методы её решают и почему, и как применять готовые солверы осознанно. Осенний семестр 2026, занятия по средам с 9 сентября по 23 декабря, одна пара в неделю: лекция плюс практика на Python.

За основу взят курс *Numerical Optimization* М. Диля (Университет Фрайбурга, [syscop.de](https://www.syscop.de/teaching/ss2025/numerical-optimization)): основы и выпуклость → безусловная оптимизация и ньютоновские методы → ограничения-равенства → ограничения-неравенства, SQP и методы внутренней точки → приложения (оптимальное управление, MPC, нелинейный МНК).

<p align="center"><img src="lectures/lecture01/img/06_convex_vs_nonconvex.png" width="640" alt="выпуклая и невыпуклая задачи: куда приходят итерации из разных стартов"></p>

## После курса вы сможете

- записать задачу из своей области в стандартной форме NLP и определить её класс (LP, QP, выпуклая, невыпуклая, целочисленная);
- проверить условия оптимальности (ККТ) и объяснить, что означают множители Лагранжа;
- реализовать градиентный спуск, Ньютон, BFGS, SQP и метод внутренней точки самостоятельно и понимать, от чего зависит их сходимость;
- решать реальные задачи солверами SciPy, CasADi/IPOPT, OSQP: выбрать метод под структуру задачи, интерпретировать результат, диагностировать сбои.

## Материалы

| № | Дата | Лекция | Материалы |
|---|------|--------|-----------|
| 1 | 09.09 | Введение: постановка задачи, классы задач, примеры | [конспект](lectures/lecture01/lecture01.md) · [демо-ноутбук](lectures/lecture01/demo01.ipynb) · [разбор упражнений](lectures/lecture01/exercises01.ipynb) · [ДЗ 1](homeworks/hw01.md) (до 23.09) |
| 2 | 16.09 | Выпуклость: множества, функции, задачи, условие оптимальности | [конспект](lectures/lecture02/lecture02.md) · [демо-ноутбук](lectures/lecture02/demo02.ipynb) · [разбор упражнений](lectures/lecture02/exercises02.ipynb) · [ДЗ 2](homeworks/hw02.md) (выдача 23.09, до 07.10) |
| 3 | 23.09 | Как учитывать ограничения: геометрия оптимума и множители Лагранжа | [конспект](lectures/lecture03/lecture03.md) · [демо-ноутбук](lectures/lecture03/demo03.ipynb) · [разбор упражнений](lectures/lecture03/exercises03.ipynb) |
| 4 | 30.09 | Безусловная оптимизация: условия оптимальности, градиентный спуск, число обусловленности | [конспект](lectures/lecture04/lecture04.md) · [конспект-ноутбук с демо](lectures/lecture04/lecture04.ipynb) · [демо-ноутбук](lectures/lecture04/demo04.ipynb) · [семинар (CasADi)](lectures/lecture04/seminar04.ipynb) · [разбор упражнений](lectures/lecture04/exercises04.ipynb) |
| 5 | 07.10 | Метод Ньютона, квази-ньютоновские методы (BFGS, L-BFGS), Гаусс–Ньютон, локальная сходимость | [конспект](lectures/lecture05/lecture05.md) · [конспект-ноутбук с демо](lectures/lecture05/lecture05.ipynb) · [демо-ноутбук](lectures/lecture05/demo05.ipynb) · [семинар](lectures/lecture05/seminar05.ipynb) · [разбор упражнений](lectures/lecture05/exercises05.ipynb) · [ДЗ 3](homeworks/hw03.md) (до 21.10) |
| 6 | 14.10 | Глобализация: линейный поиск (Армихо, Вольфе), доверительная область | [конспект](lectures/lecture06/lecture06.md) · [конспект-ноутбук с демо](lectures/lecture06/lecture06.ipynb) · [демо-ноутбук](lectures/lecture06/demo06.ipynb) · [семинар (CasADi, IPOPT)](lectures/lecture06/seminar06.ipynb) · [разбор упражнений](lectures/lecture06/exercises06.ipynb) · [ДЗ 4](homeworks/hw04.md) (выдача 28.10, до 11.11) |
| 7 | 21.10 | Вычисление производных: конечные разности, алгоритмическое дифференцирование вперёд и назад, CasADi | [конспект](lectures/lecture07/lecture07.md) · [конспект-ноутбук с демо](lectures/lecture07/lecture07.ipynb) · [демо-ноутбук](lectures/lecture07/demo07.ipynb) · [разбор упражнений](lectures/lecture07/exercises07.ipynb) |
| 8 | 04.11 | Ограничения-равенства: множители Лагранжа, LICQ, условия второго порядка | [конспект](lectures/lecture08/lecture08.md) · [конспект-ноутбук с демо](lectures/lecture08/lecture08.ipynb) · [демо-ноутбук](lectures/lecture08/demo08.ipynb) · [семинар](lectures/lecture08/seminar08.ipynb) · [разбор упражнений](lectures/lecture08/exercises08.ipynb) · [ДЗ 5](homeworks/hw05.md) (выдача 21.11, до 05.12) |
| 9 | 19.11 | Алгоритмы для равенств: Ньютон–Лагранж и обобщённый Гаусс–Ньютон | [конспект](lectures/lecture09/lecture09.md) · [конспект-ноутбук с демо](lectures/lecture09/lecture09.ipynb) · [демо-ноутбук](lectures/lecture09/demo09.ipynb) · [семинар](lectures/lecture09/seminar09.ipynb) · [разбор упражнений](lectures/lecture09/exercises09.ipynb) |
| 10 | 03.12 | Неравенства: условия ККТ, активное множество | [конспект](lectures/lecture10/lecture10.md) · [конспект-ноутбук с демо](lectures/lecture10/lecture10.ipynb) · [демо-ноутбук](lectures/lecture10/demo10.ipynb) · [разбор упражнений](lectures/lecture10/exercises10.ipynb) |
| 11 | 10.12 | Неравенства в QP и LP: метод активного множества и метод внутренней точки | [конспект](lectures/lecture11/lecture11.md) |
| 12 | 17.12 | Нелинейные ограничения и SQP | [конспект](lectures/lecture12/lecture12.md) · [демо](lectures/lecture12/demo12.ipynb) · [ДЗ 6](homeworks/hw06.md) |
| 13 | — | Заключительная лекция. От численной оптимизации к управлению с прогнозом (MPC) | [конспект](lectures/lecture13/lecture13.md) · [конспект с кодом](lectures/lecture13/lecture13.ipynb) · [демо](lectures/lecture13/demo13.ipynb) · [практикум](lectures/lecture13/seminar13.ipynb) · [упражнения](lectures/lecture13/exercises13.md) · [разбор](lectures/lecture13/exercises13.ipynb) |

[Программа курса](syllabus.md): цели, календарь, домашние задания, проект, оценивание, литература.

[Как сдавать домашние задания](CONTRIBUTING.md) — с ДЗ 3 в личный закрытый репозиторий `numopt-<логин>` (приглашение приходит на почту), всё делается на сайте github.com; ДЗ 1–2 сдавались pull request'ом.

## Быстрый старт

Нужен Python 3.10+. Через [uv](https://docs.astral.sh/uv/):

```bash
uv sync                  # окружение и зависимости
uv run jupyter lab       # открыть ноутбуки
```

Через pip:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Без установки: откройте любой ноутбук в Google Colab (numpy, scipy и matplotlib там уже есть), например [демо к лекции 1](https://colab.research.google.com/github/IlyaChichkanov/Numerical-Optimization/blob/main/lectures/lecture01/demo01.ipynb) или [ДЗ 1](https://colab.research.google.com/github/IlyaChichkanov/Numerical-Optimization/blob/main/homeworks/hw01.ipynb).

Устройство репозитория, сборка картинок и ноутбуков, PDF — в [docs/tooling.md](docs/tooling.md).
