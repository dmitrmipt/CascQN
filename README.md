# CascQN

**Symbolic modeling and numerical simulation of cascaded quantum networks in Python.**

CascQN строит уравнения открытых квантовых систем по схеме соединений. Задайте уровни атомов, переходы, накачки и порты. По ним модуль соберёт общую тройку SLH, выведет уравнения движения и выразит сигнал каждого детектора через средние и корреляции. Для расчёта динамики можно передать модель или изменённое управляющее уравнение в QuTiP 5 либо решить замкнутую систему средних в SciPy. Оба пути поддерживают импульсное управление.

[Демонстрационный ноутбук](CascQN_Demo.ipynb) · [Архитектура и формулы](ARCHITECTURE.md) · [Исходный код](cascqn/) · [Тесты](tests/)

## Почему детектор молчит, хотя в системе есть возбуждение?

Рассмотрим два одинаковых кубита в однонаправленном волноводе. Поле первого попадает на второй, и детектор видит сумму амплитуд их излучения.

```text
вакуум ───▶ A ───▶ B ───▶ детектор
```

Пусть скорость распада каждого кубита равна $\gamma$, а потери и фазовый сдвиг между ними равны нулю. Тогда оператор выхода $J=\sqrt{\gamma}(s_A+s_B)$, где $s_j=|g\rangle_j\langle e|$. Начальный поток фотонов равен $F(0)=\langle J^\dagger J\rangle$.

| Начальное состояние | Возбуждение A | Возбуждение B | Поток за B |
|---|---:|---:|---:|
| Симметричная суперпозиция | 1/2 | 1/2 | $2\gamma$ |
| Антисимметричная суперпозиция | 1/2 | 1/2 | $0$ |
| Смесь двух локализованных возбуждений в равных долях | 1/2 | 1/2 | $\gamma$ |

В антисимметричном состоянии две амплитуды гасят друг друга. Чтобы предсказать сигнал по состоянию кубитов, нужны ещё и корреляции. В пункте **5.5** [ноутбука](CascQN_Demo.ipynb) разобраны все три случая. Пример ниже воспроизводит их в нескольких строках.

## Установка

Нужен **Python 3.11 или новее**. Выполните команды из корня репозитория. Пакет устанавливается в режиме разработки, поэтому изменения исходников сразу доступны после перезапуска Python.

**Windows · PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[demo,qutip,test]"
```

**Linux и macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[demo,qutip,test]"
```

В VS Code откройте [CascQN_Demo.ipynb](CascQN_Demo.ipynb) и выберите ядро Python из `.venv`. Можно выполнить **Run All** или начать с первой ячейки импорта интересующего этапа. Результаты уже сохранены, поэтому для чтения ноутбука установка не требуется.

## Первый расчёт

Создадим каскад A → B при $\gamma=1$. Состояния задаём в порядке базиса $|gg\rangle, |ge\rangle, |eg\rangle, |ee\rangle$. Модуль сам находит, какие средние нужны для расчёта выходного потока.

```python
import sympy as sp
from cascqn import Node, SpaceRegistry, cascade, close_moments

sites = SpaceRegistry()
a = sites.add("A", ("g", "e"))
b = sites.add("B", ("g", "e"))

def emitter(site):
    node = Node(site, ports=("line",))
    return node.add_decay("line", source="e", target="g", rate=1)

model = cascade(emitter(a), emitter(b))
system = close_moments(model, outputs="B.line")
flux = system.flux("B.line")

ge, eg = sp.eye(4)[:, 1], sp.eye(4)[:, 2]
plus = (eg + ge) / sp.sqrt(2)
minus = (eg - ge) / sp.sqrt(2)
states = {
    "Симметричное": plus * plus.H,
    "Антисимметричное": minus * minus.H,
    "Смесь": (eg * eg.H + ge * ge.H) / 2,
}

for name, rho in states.items():
    print(name, flux.subs(system.initial_values(rho)))
```

Ожидаемый результат при $t=0$

```text
Симметричное 2
Антисимметричное 0
Смесь 1
```

Для дальнейшего исследования откройте `model.slh.H`, чтобы увидеть гамильтониан каскада, и `system.equations`, чтобы посмотреть уравнения движения. Нулевой начальный поток сам по себе не гарантирует, что состояние останется тёмным.

## От цепочки к многопортовой сети

В примере из пунктов **7.4–7.6** светоделитель X делит поле A между кубитами B и C. После B поле получает фазовый сдвиг $\phi$. Второй светоделитель Y смешивает ветви перед детекторами.

```text
                  ┌──▶ B ──▶ exp(iφ) ──┐
вакуум ──▶ A ──▶ X                     Y ──▶ Y.a
вакуум ────────▶  └──▶ C ──────────────┘ ──▶ Y.b
```

Выполните этот фрагмент после первого расчёта. Порт может принять одно поле и передать одно поле дальше. У каждого светоделителя два доступных входа и два выхода.

```python
from cascqn import Link, QuantumNetwork

c = sites.add("C", ("g", "e"))
phi = sp.Symbol("phi", real=True)
graph = QuantumNetwork(emitter(a), emitter(b), emitter(c))
graph.add_splitter("X").add_splitter("Y")
graph.connect("A.line", "X.a")
graph.connect("X.a", "B.line").connect("X.b", "C.line")
graph.connect("B.line", "Y.a", link=Link(phase=phi))
graph.connect("C.line", "Y.b")

network = graph.compile()
print(network.input_ports)   # ('A.line', 'X.b')
print(network.output_ports)  # ('Y.a', 'Y.b')
```

Если вначале возбуждён только A, то $F_a(0)=\sin^2(\phi/2)$ и $F_b(0)=\cos^2(\phi/2)$. При изменении фазы от 0 до $\pi$ весь начальный поток переключается с одного детектора на другой. Поскольку фазовращатель расположен после взаимодействия с B, динамика самих кубитов сохраняется.

## Три способа рассчитать один эксперимент

Когда собрана сеть, можно выбрать, что именно интегрировать. Во всех случаях `simulate` принимает начальное состояние и моменты времени в секундах. Результат поддерживает один и тот же способ доступа к средним и потокам.

| Что нужно получить | Что передать в `simulate` | Что решаем |
|---|---|---|
| Матрицу плотности, в том числе для последующего анализа | Узел, каскад, скомпилированную сеть или готовый `QuTiPModel` | QuTiP интегрирует управляющее уравнение по $H$ и каналам $L$ |
| Выбранные средние, корреляции и потоки | `close_moments(model, ...)` | SciPy решает замкнутую систему $\dot m=A(t)m+b(t)$ |
| Динамику после ручного изменения уравнения | `master_equation(model)` с внесёнными правками | QuTiP получает непосредственно изменённый генератор |

Начнём с одинаковой физической модели для всех трёх способов. Следующий пример можно выполнить отдельно. Возбуждён только A. Через 2 мкс ожидаем максимум населённости B, равный $4e^{-2}\approx 0{,}5413$.

```python
import numpy as np
import matplotlib.pyplot as plt
from cascqn import Node, SpaceRegistry, cascade, close_moments, master_equation, simulate

sites = SpaceRegistry()
a, b = [sites.add(name, ("g", "e")) for name in ("A", "B")]

def atom(site):
    return Node(site, ports=("line",)).add_decay("line", source=1, target=0, rate=1e6)

pair = cascade(atom(a), atom(b))
n_b = b.projector("e")
moments = close_moments(pair, [n_b], outputs="B.line")
equation = master_equation(pair)
args = dict(initial={"A": "e", "B": "g"}, times=np.linspace(0, 6e-6, 301),
            observables={"B": n_b}, outputs="B.line")
full = simulate(pair, store_states=True, **args)
for source in (moments, equation):
    run = simulate(source, **args)
    np.testing.assert_allclose(run["B"], full["B"], atol=1e-6)
    np.testing.assert_allclose(run.flux("B.line") / 1e6, full.flux("B.line") / 1e6, atol=1e-6)

print(full["B"].max(), full.reduced("B")[100])
full.plot("B", time_unit="us", ylabel="Вероятность возбуждения")
plt.show()
```

**Что можно менять дальше**

- В `initial` передайте `superposition((1, eg), (-1, ge))` или `mixture((0.5, eg), (0.5, ge))`, где `eg` и `ge` — словари уровней. Функции импортируются из `cascqn`. В пункте **9.3** показано, как сравнить сигналы на одном графике.
- Чтобы получить новую наблюдаемую после расчёта, вызовите `full.expect(a.projector("e"))`. Для этого нужна история состояний. Если достаточно заранее выбранных наблюдаемых и конечного состояния, опустите `store_states=True`.
- Чтобы изменить генератор, используйте `equation.add_term(...)` или `equation.with_generator(...)`. В **12.3** убираем гамильтониан каскада и показываем, почему одного общего канала распада недостаточно для однонаправленности.

### Импульс по формуле или по отсчётам

Подадим на изолированный кубит резонансный $\pi$-импульс длительностью 2 мкс. Функцию `omega` можно передать напрямую или заменить таблицей отсчётов. В этом примере начальное состояние и импульс заданы независимо от предыдущих расчётов.

```python
import numpy as np
from cascqn import Node, ParameterRegistry, SpaceRegistry, SampledPulse, simulate

p = ParameterRegistry()
w = p.declare("Omega", "amplitude", time_dependent=True)
q = SpaceRegistry().add("Q", ("g", "e"))
drive = Node(q).add_drive(lower="g", upper="e", amplitude=w)
T = 2e-6

def omega(t):
    return (2*np.pi/T) * np.sin(np.pi*t/T)**2

grid = np.linspace(0, T, 17)
for pulse in (omega, SampledPulse(grid, omega(grid), kind="linear")):
    result = simulate(drive, {"Q": "g"}, np.linspace(0, T, 201),
                      values={w: pulse}, registry=p, observables={"Pe": q.projector(1)},
                      options={"max_step": T/250})
    np.testing.assert_allclose(result["Pe"][[0, 100, 200]], [0, 0.5, 1], atol=1e-5)
```

В `SampledPulse` можно выбрать `linear` или `previous`. За пределами таблицы поле равно нулю. Для произвольной функции выбирайте внутренний шаг `max_step` с учётом самого короткого импульса и проверяйте результат при уменьшении шага. Сетка `times` задаёт моменты записи результатов.

Для расчёта одних средних без QuTiP достаточно `python -m pip install -e ".[moments]"`. Для графиков добавьте `demo`. Полная установка в начале README уже включает все зависимости численных примеров.

## Прямой вызов QuTiP

Уже установленное окружение из предыдущих этапов можно дополнить командой `python -m pip install -e ".[demo,qutip,test]"` в активной среде. Если вы используете `uv` в PowerShell, выполните `uv pip install --python .venv\Scripts\python.exe -r pyproject.toml --extra demo --extra qutip --extra test` и перезапустите ядро.

Следующий пример запускается самостоятельно. Кубит изначально возбуждён. При времени жизни 1 мкс населённость возбуждённого уровня должна убывать по экспоненте. Сравним численный расчёт с аналитическим решением.

```python
import matplotlib.pyplot as plt
import numpy as np
import qutip as qt
from cascqn import Node, SpaceRegistry, to_qutip

site = SpaceRegistry().add("Q", ("g", "e"))
atom = Node(site, ports=("line",)).add_decay("line", source="e", target="g", rate=1e6)
model = to_qutip(atom)
t = np.linspace(0, 5e-6, 501)
result = qt.mesolve(model.H, model.ket({"Q": "e"}), t, c_ops=model.c_ops,
                    e_ops={"Pe": model.operator(site.projector("e"))})

plt.plot(t * 1e6, result.e_data["Pe"], label="QuTiP")
plt.plot(t[::25] * 1e6, np.exp(-1e6 * t[::25]), "o", fillstyle="none", label="Аналитика")
plt.xlabel("Время, мкс")
plt.ylabel("Населённость верхнего уровня")
plt.legend()
plt.show()
```

Четыре графика этапа 8 в [ноутбуке](CascQN_Demo.ipynb) показывают свободный распад, осцилляции Раби, чистую дефазировку и передачу возбуждения между двумя кубитами. Для отдельного запуска начните с пункта **8.1**.

## Путеводитель по ноутбуку

Во введении собраны условия опытов и их результаты. В основной части перед каждой вычислительной ячейкой разобраны физическая задача и ожидаемый результат.

| Этап | Что можно проверить | Основные инструменты |
|---|---|---|
| 1. Алгебра SLH | Почему B чувствует A, а A эволюционирует автономно | [`qnet`](cascqn/qnet/) |
| 2. Параметры и пространства | Как сохранить базис при отключении узла | [`ParameterRegistry`](cascqn/parameters.py), [`SpaceRegistry`](cascqn/spaces.py) |
| 3. Отдельный узел | Как задать многоуровневый атом, дефазировку, накачку и вращающуюся систему отсчёта | [`Node`](cascqn/node.py) |
| 4. Два кубита | Как фаза и потери влияют на выходной поток | [`cascade`](cascqn/cascade.py) |
| 5. Средние и корреляции | Как замкнуть уравнения и проверить аналитическое решение переноса возбуждения | [`close_moments`](cascqn/moments.py) |
| 6. Цепочка из N узлов | Как излучение первого кубита достигает третьего и что меняется при разрыве линии | [`chain`, `Link`](cascqn/cascade.py) |
| 7. Многопортовые сети | Как развести переходы одного атома по разным каналам и наблюдать интерференцию двух ветвей | [`QuantumNetwork`](cascqn/network.py) |
| 8. Динамика в QuTiP | Как отличить распад от дефазировки и сравнить численные кривые с аналитическими решениями | [`to_qutip`](cascqn/qutip_backend.py) |
| 9. Подготовка и анализ | Как отличить смесь от суперпозиции и продолжить расчёт с сохранённого состояния | [`simulate`](cascqn/simulation.py), [`SimulationResult`](cascqn/results.py), [`mixture`, `superposition`](cascqn/states.py) |
| 10. Импульсы и каналы | Как меняются населённость и когерентность при изменении огибающей, фазы и скорости распада | [`SampledPulse`](cascqn/pulses.py), [`QobjEvo`](cascqn/qutip_backend.py) |
| 11. Решение для средних | Сколько уравнений нужно для расчёта населённостей в цепочке и когда результаты совпадают с QuTiP | [`simulate(MomentSystem, ...)`](cascqn/moment_solver.py) |
| 12. Управляющее уравнение | Как изменить отдельный член генератора, проверить его допустимость и сравнить динамику | [`master_equation`](cascqn/master.py), [`QuTiPEquation`](cascqn/qutip_backend.py) |

## Область применимости

- **Модель.** Конечномерные квантовые узлы, марковские каналы, вакуумные и когерентные входы. Сборщик `QuantumNetwork` поддерживает ациклические схемы с мгновенным распространением поля. Петли обратной связи и конечные задержки пока не поддерживаются.
- **Уравнения.** Для одновременных средних и корреляций `close_moments` строит замкнутую систему без факторизации. Для пространства размерности $D$ может потребоваться до $D^2-1$ переменных.
- **Численные расчёты.** Для исследования подсистем и новых наблюдаемых удобно сохранять матрицы плотности. Расчёт средних экономит ресурсы, если замкнутая система мала и её можно использовать повторно. Восстановить произвольное состояние по неполному набору средних нельзя.
- **Ручные правки.** Для явного генератора проверяются сохранение следа, сохранение эрмитовости и условная полная положительность. Для зависящего от времени генератора проверка охватывает только заданные моменты. После изменения каналов отдельно проверьте операторы детекторов.

## Проверка установки

В окружении проекта запустите `python -m pytest -q`. В PowerShell без активации окружения используйте `.\.venv\Scripts\python.exe -m pytest -q`. Для проверки только многопортовых сетей добавьте `tests/test_network.py`.

Тесты необязательных адаптеров QuTiP и PyX могут быть пропущены, если соответствующие пакеты не установлены. Группы зависимостей перечислены в [pyproject.toml](pyproject.toml).

## Математическое ядро

В [`cascqn/qnet`](cascqn/qnet/) включены адаптированные исходники QNET. Устанавливать QNET отдельно не требуется. Для этой части проекта сохранена [лицензия MIT авторов QNET](cascqn/qnet/LICENSE). Происхождение кода, соглашения о фазах и формулах SLH описаны в [ARCHITECTURE.md](ARCHITECTURE.md).
