"""Запуск из любой папки: python lectures/lecture13/scripts/build.py"""
import base64,contextlib,io,json,re,runpy
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
def read(path):
    return (root/path).read_text().strip()
def md(s):return ('markdown',s.strip())
def code(s):return ('code',s.strip())
def section(src,a,b):return src[src.index(a):src.index(b)].strip()
def build(name,blocks):
    ns={}
    cells=[]
    count=0
    original=plt.show
    for i,(kind,source) in enumerate(blocks):
        cell=dict(id=f'step-{i:02}',cell_type=kind,metadata={},source=source.splitlines(True))
        if kind=='code':
            count+=1
            outputs=[]
            buffer=io.StringIO()
            def flush():
                if buffer.tell():
                    outputs.append(dict(output_type='stream',name='stdout',text=buffer.getvalue()))
                    buffer.seek(0)
                    buffer.truncate()
            def show():
                flush()
                for n in plt.get_fignums():
                    raw=io.BytesIO()
                    plt.figure(n).savefig(raw,format='png',dpi=90,bbox_inches='tight')
                    outputs.append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(raw.getvalue()).decode()}))
                plt.close('all')
            plt.show=show
            with contextlib.redirect_stdout(buffer):
                exec(compile(source,name+str(i),'exec'),ns)
            flush()
            cell.update(execution_count=count,outputs=outputs)
        cells.append(cell)
    plt.show=original
    notebook=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
    (root/(name+'13.ipynb')).write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    print(name,count,'code cells')
runpy.run_path(str(root/'scripts/make_figures.py'))
plt.close('all')
src=read('scripts/make_figures.py')
model=src[:src.index('def simulate')]
sim=section(src,'def simulate','def preview')
preview=section(src,'def preview','def two_steps')
first=section(src,'def two_steps','def policy')
law=section(src,'def policy','def compare')
plot=section(src,'def compare','np.testing.assert_allclose(plan')
practice=read('scripts/practice.py')
cas,loop=practice.split('def drive')
loop='def drive'+loop
intro=md('''Для запуска нужны NumPy, SciPy, Matplotlib и CasADi. Выполняйте ячейки сверху вниз. В репозитории курса удобно запустить `uv run --group casadi jupyter lab`. В Colab при необходимости выполните `%pip install casadi`.''')
d1=code(model+'''
u,v = plan(4.,[6.,6.])
print("Ускорения",u.round(3),"Скорости",v.round(3))
np.testing.assert_allclose(u,[1.2,.4],atol=1e-6)''')
d2=code(first+'''
two_steps()
plt.show()''')
d3=code(sim+'\n\n'+preview+'\n\n'+plot+'''
compare("shock")
plt.show()
print("После возмущения", simulate()[0].round(3))''')
d4=code(law+'''
policy()
plt.show()
print("При ошибке 4 команды равны",plan(2,[6,6])[0].round(3))''')
d5=code('''compare("preview")
plt.show()
for n in (1,2,4):
    speeds,commands = preview(n)
    print(f"N={n}, команда в 2 с {commands[2]:.3f}, скорость в 4 с {speeds[4]:.3f}")''')
d6=code('''for weight in (.25,1.,4.):
    u,v = plan(6.,[6.,2.],weight=weight)
    print(f"Вес {weight}, план {u.round(3)}, прогноз {v.round(3)}")
for limit in (1.5,2.,3.):
    print("Предел",limit,"минимальная скорость через две секунды",6-2*limit)''')
runpy.run_path(str(root/'scripts/nmpc.py'),run_name='__main__')
plt.close('all')
nonlinear=code(read('scripts/nmpc.py').split('if __name__')[0]+'''
show_nmpc()
plt.show()''')
build('demo',[md('# MPC. Эксперименты с прогнозом скорости'),intro,md('## 1. Два шага вручную и в SciPy\n\nСравните ответ с системой из §4. Матрицы H и S выведены в приложении А. В решении шаг против градиента с проекцией на границы оставляет команды на месте. Это проверяет последняя строка с assert в функции plan.'),d1,md('## 2. Два плана на один момент\n\nПочему в 2 с прогнозы различаются при точном измерении?'),d2,md('## 3. Возмущение\n\nСравните движение по старому плану и пересчёт по датчику. Измените disturbance в simulate и повторите эксперимент.'),d3,md('## 4. Активные границы\n\nНа какой ошибке наклон синей линии становится нулевым?'),d4,md('## 5. Расписание\n\nСравните команды в момент 2 с для горизонтов 1 и 2.'),d5,md('## 6. Вес ускорения и предел замедления\n\nОдин эксперимент меняет предпочтение, другой — достижимость. Сравните с обязательной скоростью 2 м/с.'),d6,md('## 7. Поворот на дуге. NMPC\n\nСравните движение по дуге радиуса 16 м при точной базе 2,7 м и фактической базе 3,3 м. Измените вторую базу в show_nmpc и сравните ошибки положения.'),nonlinear])
# Пояснения и рисунки берём из конспекта. Код построения графиков
# остаётся в demo13, здесь проверяем только математические шаги.
s=read('lecture13.md')
checks={
    4: code("""import numpy as np

def two_commands(speed, target=6.):
    # Формула §4 верна для постоянной цели при неактивных границах.
    e = target - speed
    commands = np.array([3*e/5, e/5])
    if np.max(np.abs(commands)) > 2:
        raise ValueError("Нужно учесть границы, см. §6")
    return commands

u = two_commands(4.)
v = 4. + np.cumsum(u)
print("План", u, "Прогноз", v)
np.testing.assert_allclose(v, [5.2, 5.6])"""),
    5: code("""# Сдвиг горизонта и три шага после потери скорости
speed = 4.
for t in range(3, 6):
    actions = two_commands(speed)
    print(f"В момент {t} с скорость {speed:.3f}, план {actions.round(3)}")
    speed += actions[0]
print("Скорость в 6 с", round(speed, 3))
np.testing.assert_allclose(speed, 5.872)

# Другая задача. В 2 с будущие цели равны 6 и 2 м/с.
brake = np.linalg.solve([[3, 1], [1, 2]], [-4, -4])
v3 = 6. + brake[0]
v4 = v3 + two_commands(v3, target=2.)[0]
print("Первый прогноз на 4 с", round(6 + brake.sum(), 2), "После пересчёта", round(v4, 2))
np.testing.assert_allclose(v4, 3.28)"""),
    6: code("""# При e = 4 сравним простое обрезание и оптимум с границей.
def cost(u):
    errors = np.cumsum(u) - 4.
    return .5 * (errors @ errors + np.dot(u, u))

print("После обрезания", cost([2., .8]), "Оптимум", cost([2., 1.]))
assert cost([2., 1.]) < cost([2., .8])""")
}
blocks=[]
for chunk in re.split(r'(?=^## (?:[1-9]\.|Дополнительно))',s,flags=re.M):
    if chunk.startswith('# '):
        blocks.extend([md(chunk),md("Выполняйте ячейки сверху вниз. В §§4–6 нужен только NumPy. В приложении В понадобится CasADi (в Colab выполните `%pip install casadi`). При скачивании сохраните папку `img/` рядом с ноутбуком, чтобы видеть рисунки.")])
        continue
    for i,part in enumerate(re.split(r'```python(.*?)```',chunk,flags=re.S)):
        if part.strip():
            blocks.append(code(part) if i%2 else md(part))
    number=re.match(r'## ([1-9])\.',chunk)
    if number and int(number[1]) in checks:
        blocks.append(checks[int(number[1])])
build('lecture',blocks)
build('seminar',[md('# Практикум. Управление скоростью в CasADi · 20 минут\n\nРаботайте в своей копии. Ниже есть рабочий вариант для сверки. Сначала попробуйте написать указанные строки самостоятельно.'),intro,
md('''## 1. Соберите прогноз · 7 минут

Создайте в CasADi N команд и N+1 скоростей с учётом измерения. В копии следующей ячейки удалите и восстановите строки с `subject_to` и `minimize` по формуле из раздела 3. Используйте `ca.sumsqr` для суммы квадратов. Почему сравниваем с заданием именно `v[1:]`? Здесь `v[0]` закреплено равенством и хранит измерение. В приложении В измерение передавалось отдельно. Методы `variable` и `parameter` создают неизвестные и задаваемые извне данные. Метод `set_value` подставляет измерение и расписание перед каждым решением.'''),
code('import numpy as np\nimport matplotlib.pyplot as plt\n'+cas+'''
solve = controller(2)
u,v = solve(4.,[6.,6.])
print(u,v)
np.testing.assert_allclose(u,[1.2,.4],atol=1e-6)'''),
md('''## 2. Замкните цикл · 7 минут

Создайте над готовым примером новую ячейку и напишите цикл самостоятельно. В начальный момент скорость равна 6 м/с. До момента 4 с желаемая скорость равна 6 м/с, далее 2 м/с. Получите N заданий для следующих секунд. Передайте решателю измеренную скорость и возьмите только первую команду. Обновите модель автомобиля, сохраните скорость и повторите. Функция drive возвращает восемь скоростей и семь команд.'''),code(loop),
md('''## 3. Проверьте гипотезу · 6 минут

Выберите одно изменение. Увеличьте вес с 1 до 4, уменьшите предел с 2 до 1,5 или добавьте потерю скорости 1 м/с в момент 3 с. Предскажите результат до запуска. Сравните скорость в 4 с и команду в 3 с. Почему прогноз после неожиданного возмущения приходится пересчитывать?'''),
code('''for change in [{},{"weight":4.},{"limit":1.5},{"shock":-1.}]:
    y,u = drive(2,**change)
    print(change,"u(3) =",round(float(u[3]),3),"v(4) =",round(float(y[4]),3))
np.testing.assert_allclose(drive(2)[0][4],3.28,atol=1e-5)'''),
md('**Для обсуждения.** Можете ли вы гарантировать скорость 2 м/с в 4 с одним лишь подбором веса? Сформулируйте ограничение на прогнозируемую скорость и проверьте его достижимость до вызова решателя.')])
tasks=read('exercises13.md').split('## 13.')
answers=[
('При оставшейся одной секунде минимум половины суммы $(u-0.8)^2+u^2$ даёт 0,4. При двух секундах $u_0=0.6\\cdot0.8=0.48$. Разница возникает из-за дополнительного будущего состояния.',model+'\nfor n in [1,2]: print(plan(5.2,[6.]*n)[0])'),
('До $10/3$ получаем $(0.6e,0.2e)$. Далее до 6 имеем $(2,(e-2)/2)$. При $10/3$ первая граница активна с нулевым множителем, при 6 то же верно для второй.','for e in [0,10/3,4,6]: print(e,plan(6-e,[6,6])[0])'),
('Для малой поправки $d$ имеем $u_0=2+d$, $u_1=1-d/2$. Получаем $J^*(d)=5.0-d+1.25d^2$. Производная равна −1, то есть минус множитель верхнего предела.','''def value(d):
    u=np.array([2+d,1-d/2])
    return .5*(np.sum((np.cumsum(u)-4)**2)+u@u)
print(value(0),(value(1e-6)-value(0))/1e-6)
assert abs(value(0)-5)<1e-8'''),
('Минимальная конечная скорость $6-2a$ равна 2 и 3 м/с. Во втором случае придётся разрешить превышение на 1 м/с или начать тормозить раньше.','for a in [2,1.5]: print(6-2*a,max(0,6-2*a-2))'),
('Приравняв производную к нулю, получаем $u=e/(1+w)$ с последующим ограничением от −2 до 2. Для ошибки 1 получаем 0,5 и 0,2. Остатки ошибки равны 0,5 и 0,8.','for w in [1,4]: print(plan(5,[6],weight=w))'),
('Получаем $e_{k+1}=0.4e_k+0.3$. Неподвижная точка 0,5 м/с. Из нуля ошибка монотонно растёт к ней, поэтому насыщения нет. Модель каждый раз недооценивает постоянное сопротивление. Можно оценить смещение и добавить его в прогноз.','''v=6.
for k in range(25):
    v+=plan(v,[6,6])[0][0]-.3
print(6-v)
assert abs(6-v-.5)<1e-5''')]
blocks=[md('# Разбор упражнений. MPC'),intro]
for t,(answer,check) in zip(tasks[1:],answers):
    blocks.extend([md('## 13.'+t),md('**Решение.** '+answer),code(check)])
build('exercises',blocks)
