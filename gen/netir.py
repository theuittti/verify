"""Промежуточное представление сети: ONNX -> нейроны и выражения.

Граф ONNX «исполняется» символически: вместо чисел по тензорам текут
выражения от входов x[0..n-1]. Каждая ReLU и каждый max становятся
отдельным нейроном (вершиной графа G_f со слайдов Кондратьева).

Все константы хранятся точными дробями (Fraction): float32 -> рациональное
число без потерь. Структура вычислений (свёртка, +bias, *s, +beta) не
сворачивается: φ_f повторяет граф ONNX операция в операцию, без алгебраических
преобразований.
"""
from fractions import Fraction
import math

import numpy as np
import onnx
from onnx import helper, numpy_helper


def frac(c):
    if isinstance(c, Fraction):
        return c
    return Fraction(float(c))  # float32 -> float64 -> Fraction: всё точно


class Expr:
    def __add__(self, other):
        if isinstance(other, Expr):
            return Lin([(Fraction(1), self), (Fraction(1), other)])
        return AddC(self, frac(other))

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, Expr):
            raise NotImplementedError("произведение двух тензоров нелинейно")
        return MulC(self, frac(other))

    __rmul__ = __mul__


class Input(Expr):
    def __init__(self, idx):
        self.idx = idx


class Ref(Expr):
    """Выход нейрона (ReLU или max)."""

    def __init__(self, neuron):
        self.neuron = neuron


class Lin(Expr):
    """Σ w·e — свёртка, Dense."""

    def __init__(self, terms):
        self.terms = terms


class AddC(Expr):
    def __init__(self, e, c):
        self.e, self.c = e, c


class MulC(Expr):
    def __init__(self, e, c):
        self.e, self.c = e, c


class Neuron:
    """kind == 'relu': X = ReLU(Y), Y = args[0]  (слайд 12);
    kind == 'max':  X = max(args)               (GlobalMaxPool)."""

    def __init__(self, kind, name, args, layer, pre=None):
        self.kind, self.name, self.args, self.layer, self.pre = kind, name, args, layer, pre


class Net:
    def __init__(self, input_shape, neurons, outputs, dropped):
        self.input_shape = input_shape
        self.n_inputs = int(np.prod(input_shape))
        self.neurons = neurons  # в топологическом порядке
        self.outputs = outputs
        self.dropped = dropped


# ---------------------------------------------------------------- загрузка ONNX
# Учебные комментарии справа: что делает строка + пример на нашей сети (формы — как в model/ARCHITECTURE.md).

def _axes(node, attrs, consts):  # оси у Squeeze/Unsqueeze. node — NodeProto; attrs — {"axes": [1]}; consts — {имя веса: numpy-массив}. Вернёт список int, напр. [1]
    if "axes" in attrs:  # есть ли ключ "axes" в словаре. У нас opset 9 — axes всегда атрибут, работает эта ветка
        return list(attrs["axes"])  # значение по ключу, копией-списком: [1]
    return [int(a) for a in consts[node.input[1]]]  # opset >= 13: axes — вход. node.input[1] — имя тензора осей; consts[...] == array([1]) -> каждый элемент в int -> [1]


def _conv(X, W, B, a):  # свёртка над выражениями. X — [1,C,H,L] (слой 1: [1,9,1,28]); W — [M,C,kH,kW] ([8,9,1,8]); B — bias [M] или None (у нас None); a — атрибуты. Вернёт [1,M,H-kH+1,L-kW+1] = [1,8,1,21]
    if a.get("group", 1) != 1 or any(s != 1 for s in a.get("strides", [1, 1])) \
            or any(d != 1 for d in a.get("dilations", [1, 1])) or any(a.get("pads", [])):  # «простая» ли свёртка. a.get(k, умолч.) — значение или умолчание; any(...) — True, если хоть один элемент истинен: any(s != 1 for s in [1, 2]) -> True; `\` — перенос строки
        raise NotImplementedError(f"Conv с атрибутами {a}")  # аварийно остановиться; f"...{a}" — f-строка, {a} заменится значением a
    _, C, H, L = X.shape  # X.shape == (1, 9, 1, 28) распаковывается в 4 переменные: _ = 1 (батч, не нужен), C = 9, H = 1, L = 28
    M, C2, kH, kW = W.shape  # W.shape == (8, 9, 1, 8): M = 8 фильтров, C2 = 9 входных каналов, kH = 1, kW = 8 (окно 8 дней)
    assert C == C2  # проверка: ложно -> падение. Каналы входа и весов должны совпасть
    out = np.empty((1, M, H - kH + 1, L - kW + 1), dtype=object)  # пустой массив (1, 8, 1, 21); dtype=object — в ячейках Python-объекты (выражения), а не числа
    for m, h, t in np.ndindex(*out.shape[1:]):  # out.shape[1:] == (8, 1, 21); * распаковывает в ndindex(8, 1, 21) -> (0,0,0), (0,0,1), ..., (7,0,20). m — фильтр, h — высота (всегда 0), t — позиция во времени
        e = Lin([(frac(W[m, c, i, j]), X[0, c, h + i, t + j])  # Σ вес·вход: список пар (Fraction веса, выражение входа). Пример m=0, t=0: [(0.0586…, x0), (-0.0430…, x9), (0.0578…, x18), ...]
                 for c in range(C) for i in range(kH) for j in range(kW)])  # три вложенных цикла (внешний — первый): c = 0..8 канал, i = 0 высота, j = 0..7 день окна -> 9·1·8 = 72 пары
        out[0, m, h, t] = e + B[m] if B is not None else e  # «A if усл else B» = (e + B[m]) if B is not None else e. С bias было бы AddC(e, b); у нас B is None -> просто e
    return out  # тензор выражений [1, 8, 1, 21]


def load(path):  # главная функция: ONNX-файл -> Net (нейроны + выражения выходов). path == "model/season_prediction_model.onnx"
    model = onnx.load(path)  # файл -> ModelProto (дерево protobuf-структур)
    g = model.graph  # GraphProto: g.node (операции), g.initializer (веса), g.input, g.output
    consts = {t.name: numpy_helper.to_array(t) for t in g.initializer}  # словарь весов {имя: numpy-массив}. consts["model/dense/BiasAdd/ReadVariableOp:0"] == array([-0.2446, -0.1134, 0.0633, 0.3383])
    inp = next(i for i in g.input if i.name not in consts)  # первый вход, которого нет среди весов; next — взять первый подходящий. inp.name == "input_1:0"
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim][1:]  # без batch // [28,9]. оси входа [unk__59, 28, 9] -> dim_value [0, 28, 9] (у батча числа нет -> 0) -> срез [1:] без первого -> [28, 9]

    X = np.empty([1] + shape, dtype=object)  # склейка списков [1] + [28, 9] == [1, 28, 9] — массив под символьный вход
    for k, idx in enumerate(np.ndindex(*shape)):  # row-major: x[день*9 + признак]. ndindex(28, 9) -> (0,0), (0,1), ..., (27,8); enumerate добавляет номер: (0,(0,0)), (1,(0,1)), ..., (9,(1,0)), ..., (251,(27,8))
        X[(0,) + idx] = Input(k)  # (0,) + (1, 0) == (0, 1, 0) — 0 спереди = батч. Input(k) — символ x_k. Пример: X[0, 1, 0] = Input(9) (день 1, признак 0 -> x9)
    env = {inp.name: X}  # «окружение» {имя тензора: содержимое}, пока {"input_1:0": X}. Узлы берут отсюда входы по именам и кладут сюда выходы

    neurons, dropped = [], []  # два пустых списка сразу: neurons — нейроны по порядку, dropped — выброшенные операции
    n_relu = n_pool = 0  # оба счётчика = 0: номер слоя ReLU и номер слоя max-pool
    for node in g.node:  # узлы по порядку (ONNX уже отсортировал: входы готовы раньше). У нас 20: Unsqueeze, Transpose, Conv, Squeeze, Add, Mul, Add, Relu, ...
        a = {at.name: helper.get_attribute_value(at) for at in node.attribute}  # атрибуты protobuf -> Python. Conv: {"dilations": [1,1], "strides": [1,1], "kernel_shape": [1,8], "group": 1}; Relu: {}
        ins = [env[i] if i in env else consts[i] for i in node.input if i]  # данные входов: посчитанный тензор из env, иначе вес из consts; `if i` пропускает пустые имена "". Conv слоя 1: [выражения [1,9,1,28], веса [8,9,1,8]]
        op = node.op_type  # тип операции, строка: "Conv", "Relu", ...
        if op == "Unsqueeze":  # if / elif / else — выполняется первая подходящая ветка
            out = ins[0]  # начинаем с входного тензора
            for ax in sorted(_axes(node, a, consts)):  # оси по возрастанию, чтобы вставка одной не сдвигала номера следующих. Узел 0: [1]
                out = np.expand_dims(out, ax)  # вставить ось размера 1: (1, 28, 9) -> (1, 1, 28, 9); выражения не меняются
        elif op == "Squeeze":
            out = np.squeeze(ins[0], axis=tuple(_axes(node, a, consts)))  # убрать оси размера 1; tuple([2]) == (2,). Узел 3: (1, 8, 1, 21) -> (1, 8, 21)
        elif op == "Transpose":
            out = np.transpose(ins[0], a["perm"])  # новая ось i = старая perm[i]. Узел 1: perm [0,3,1,2], (1, 1, 28, 9) -> (1, 9, 1, 28) — признаки стали каналами
        elif op == "Conv":
            out = _conv(ins[0], ins[1], ins[2] if len(ins) > 2 else None, a)  # свёртка (выше); bias — третий вход, если он есть (у нас len(ins) == 2 -> None). Узел 2: [1,9,1,28] -> [1,8,1,21]
        elif op == "Add":
            out = ins[0] + ins[1]  # поэлементно с broadcasting: выражения [1,8,21] + числа [1,8,1] — константа канала c во всех 21 позициях; в ячейке Expr.__add__ -> AddC(выражение, число)
        elif op == "Mul":
            out = ins[0] * ins[1]  # так же поэлементно: выражения [1,8,21] * масштаб BatchNorm [1,8,1] -> MulC(выражение, s[c])
        elif op == "MatMul":
            Xm, W = ins  # распаковка списка из двух: Xm — выражения [1, 4], W — веса [4, 4]
            assert Xm.ndim == 2 and W.ndim == 2, "MatMul: только (1, I) x (I, O)"  # ndim — число осей; поддержаны только двумерные
            out = np.empty((1, W.shape[1]), dtype=object)  # результат [1, 4]; W.shape[1] = 4 выхода
            for o in range(W.shape[1]):  # o = 0, 1, 2, 3: spring, summer, autumn, winter
                out[0, o] = Lin([(frac(W[i, o]), Xm[0, i]) for i in range(W.shape[0])])  # Σ_i W[i,o]·Xm[0,i]. o=0: [(0.2618, P1_0), (-0.1714, P1_1), (-0.5394, P1_2), (0.5488, P1_3)]
        elif op == "Relu":
            n_relu += 1  # новый слой ReLU (1-й, потом 2-й); `+= 1` — то же, что n_relu = n_relu + 1
            out = np.empty_like(ins[0])  # пустой массив той же формы и типа, что вход: слой 1 — [1, 8, 21]
            for idx in np.ndindex(*ins[0].shape):  # все индексы входа: (0,0,0), (0,0,1), ..., (0,7,20)
                tag = "_".join(map(str, idx[1:]))  # метка без батча: idx[1:] == (0, 5) -> map(str) -> "0", "5" -> "_".join -> "0_5"
                n = Neuron("relu", f"X{n_relu}_{tag}", [ins[0][idx]], n_relu, pre=f"Y{n_relu}_{tag}")  # нейрон: name "X1_0_5" — выход; args — [вход ReLU]; слой 1; pre "Y1_0_5" — имя входа (в SMT: (assert (= Y1_0_5 ...)))
                neurons.append(n)  # добавить в конец списка
                out[idx] = Ref(n)  # дальше течёт не всё выражение, а ссылка «значение X1_0_5» — поэтому формулы следующих слоёв короткие
        elif op == "GlobalMaxPool":
            n_pool += 1  # новый слой max-pool (у нас один)
            Xp = ins[0]  # вход [1, 4, 20] — ссылки на нейроны X2_c_t
            out = np.empty(Xp.shape[:2] + (1,) * (Xp.ndim - 2), dtype=object)  # Xp.shape[:2] == (1, 4); (1,) * (3 - 2) == (1,) -> склейка (1, 4, 1)
            for c in range(Xp.shape[1]):  # по каналам c = 0..3
                n = Neuron("max", f"P{n_pool}_{c}", list(Xp[0, c].flat), n_pool)  # нейрон max "P1_0"; args — все 20 значений канала: Xp[0, c] — срез [20], .flat — перебор подряд, list — в список
                neurons.append(n)  # добавить в конец списка
                out[(0, c) + (0,) * (Xp.ndim - 2)] = Ref(n)  # индекс (0, c) + (0,) == (0, c, 0) — ссылка на нейрон max
        elif op == "Softmax":
            out = ins[0]  # монотонна, argmax не меняет (слайд 32) — выбрасываем: выход = вход, выходы сети — логиты до softmax
            dropped.append(op)  # запомнить, что выбросили (печатается в заголовке smt/network.smt2)
        else:
            raise NotImplementedError(f"операция ONNX {op} не поддержана")  # любая другая операция — честно падаем, а не пропускаем молча
        env[node.output[0]] = out  # результат узла — в окружение под именем выхода. Узел 0: env["model/conv1d/conv1d/ExpandDims:0"] = массив [1, 1, 28, 9]

    outputs = list(env[g.output[0].name].reshape(-1))  # env["Identity:0"] — массив [1, 4]; reshape(-1) сплющивает в [4]; list — 4 выражения OUT_0..OUT_3
    return Net(shape, neurons, outputs, dropped)  # Net: вход [28, 9], 252 нейрона, 4 выхода, dropped == ["Softmax"]


# ---------------------------------------------------------------- вычисления

def _eval(e, x, vals):  # значение выражения e рекурсивно (вызывает себя для частей). x — числа входа, x[k] = значение x_k; vals — {имя нейрона: значение}
    if isinstance(e, Input):  # isinstance — является ли e объектом класса Input
        return x[e.idx]  # символ -> число входа: Input(9) -> x[9]
    if isinstance(e, Ref):
        return vals[e.neuron.name]  # ссылка -> уже посчитанное значение нейрона: vals["X1_0_5"]
    if isinstance(e, Lin):
        return sum(w * _eval(t, x, vals) for w, t in e.terms)  # Σ w·значение(t); `for w, t in` распаковывает пары. terms [(2, x0), (3, x1)], x = [1, 5] -> 2·1 + 3·5 = 17
    if isinstance(e, AddC):
        return _eval(e.e, x, vals) + e.c  # выражение + константа: AddC(x0, 0.5), x0 = 1 -> 1.5
    return _eval(e.e, x, vals) * e.c  # остался MulC — выражение · константа: MulC(x0, 2), x0 = 1.5 -> 3


def evaluate(net, x):
    """Точное значение выходов (до softmax) на входе x (список Fraction)."""
    vals = {}  # пустой словарь значений нейронов
    for n in net.neurons:  # топологический порядок: всё, на что ссылается нейрон, уже есть в vals
        if n.kind == "relu":
            v = _eval(n.args[0], x, vals)  # вход ReLU (в SMT — Y); args[0] — единственный аргумент
            vals[n.pre] = v  # запомнить и вход: vals["Y1_0_5"] = v
            vals[n.name] = v if v > 0 else Fraction(0)  # выход ReLU, условное выражение: v = -0.639 -> 0
        else:
            vals[n.name] = max(_eval(a, x, vals) for a in n.args)  # нейрон max — максимум аргументов: max(0, 0.82, 0.3) -> 0.82
    return [_eval(o, x, vals) for o in net.outputs]  # список 4 выходов: [z_spring, z_summer, z_autumn, z_winter]


def _iv(e, box, b):  # интервал (lo, hi) значений e, если каждый вход в своём интервале. box — список (lo, hi) по x_k; b — {имя нейрона: (lo, hi)}
    if isinstance(e, Input):
        return box[e.idx]  # интервал входа: box[6] == (-7.9, 26.9) (temp_mean в день 0)
    if isinstance(e, Ref):
        return b[e.neuron.name]  # интервал нейрона, посчитанный раньше
    if isinstance(e, Lin):
        lo = hi = Fraction(0)  # начинаем с [0, 0]; цепочка присваиваний
        for w, t in e.terms:  # пары (вес, слагаемое)
            l, h = _iv(t, box, b)  # интервал слагаемого, распаковка пары: l — низ, h — верх
            if w >= 0:
                lo, hi = lo + w * l, hi + w * h  # вес >= 0: низ к низу, верх к верху (справа считаются оба, потом записываются). w = 2, t ∈ [1, 3] -> +[2, 6]
            else:
                lo, hi = lo + w * h, hi + w * l  # вес < 0 меняет концы местами: w = -2, t ∈ [1, 3] -> +[-6, -2]
        return lo, hi  # пара (lo, hi)
    l, h = _iv(e.e, box, b)  # остались AddC и MulC: у обоих одно подвыражение e.e — сначала его интервал
    if isinstance(e, AddC):
        return l + e.c, h + e.c  # сдвиг на константу: [1, 3] + 0.5 -> [1.5, 3.5]
    return (l * e.c, h * e.c) if e.c >= 0 else (h * e.c, l * e.c)  # умножение: c >= 0 — концы на месте, c < 0 — меняются: [1, 3]·2 -> [2, 6]; [1, 3]·(-2) -> [-6, -2]


def bounds(net, box):
    """Интервальная арифметика: box — список (lo, hi) для каждого входа.
    Возвращает {имя: (lo, hi)} для всех Y (вход ReLU) и X (выход нейрона)."""
    b = {}  # словарь интервалов
    for n in net.neurons:  # по нейронам в топологическом порядке
        if n.kind == "relu":
            l, h = _iv(n.args[0], box, b)  # интервал входа ReLU
            b[n.pre] = (l, h)  # b["Y1_0_5"] = (l, h)
            b[n.name] = (max(l, Fraction(0)), max(h, Fraction(0)))  # ReLU каждого конца: [-2, 3] -> [0, 3]; [-2, -1] -> [0, 0]; [1, 3] -> [1, 3]
        else:
            ivs = [_iv(a, box, b) for a in n.args]  # интервалы всех аргументов max — список пар
            b[n.name] = (max(l for l, _ in ivs), max(h for _, h in ivs))  # низ = max низов, верх = max верхов (_ — выброшенный элемент пары): [(0, 1), (0.5, 2)] -> (0.5, 2)
    return b  # {имя: (lo, hi)}


def affine(e):
    """e как Σ coef·атом + const, где атом — вход x[i] или нейрон."""
    if isinstance(e, Input):  # результат — пара (словарь коэффициентов, константа); ключ — кортеж ("x", 9) или ("n", "P1_0")
        return {("x", e.idx): Fraction(1)}, Fraction(0)  # x9 -> ({("x", 9): 1}, 0)
    if isinstance(e, Ref):
        return {("n", e.neuron.name): Fraction(1)}, Fraction(0)  # P1_0 -> ({("n", "P1_0"): 1}, 0)
    if isinstance(e, Lin):
        co, c0 = {}, Fraction(0)  # пустые коэффициенты и константа 0
        for w, t in e.terms:  # пары (вес, слагаемое)
            tc, t0 = affine(t)  # разложить слагаемое: tc — его коэффициенты, t0 — константа
            for k, v in tc.items():  # items() — пары (ключ, значение) словаря
                co[k] = co.get(k, Fraction(0)) + w * v  # get(k, 0) — текущий коэффициент или 0, если ещё нет; прибавляем w·v
            c0 += w * t0  # `+=` — прибавить к c0
        return co, c0  # Lin([(2, x0), (3, AddC(x1, 5))]) -> ({("x",0): 2, ("x",1): 3}, 15)
    co, c0 = affine(e.e)  # AddC / MulC: сначала разложить подвыражение
    if isinstance(e, AddC):
        return co, c0 + e.c  # константа сдвигается: AddC(x0, 5) -> ({("x",0): 1}, 5)
    return {k: v * e.c for k, v in co.items()}, c0 * e.c  # MulC — все коэффициенты и константа умножаются: MulC(AddC(x0, 5), 2) -> ({("x",0): 2}, 10)


def diff_bounds(net, i, j, box, b):
    """Интервал для OUT_i - OUT_j (точнее, чем разность двух интервалов)."""
    ci, ki = affine(net.outputs[i])  # выход i как Σ коэф·атом + константа (атомы у нас — P1_0..P1_3)
    cj, kj = affine(net.outputs[j])  # то же для выхода j
    lo = hi = ki - kj  # константа разности — начальный интервал [ki - kj, ki - kj]
    for k in set(ci) | set(cj):  # set(словарь) — множество ключей; `|` — объединение: все атомы обоих выходов
        w = ci.get(k, Fraction(0)) - cj.get(k, Fraction(0))  # коэффициент разности (нет атома — 0). winter − spring при P1_0: −0.2087 − 0.2618 = −0.4705
        l, h = box[k[1]] if k[0] == "x" else b[k[1]]  # интервал атома: k[0] — "x"/"n", k[1] — номер входа / имя нейрона
        if w >= 0:
            lo, hi = lo + w * l, hi + w * h  # как в _iv: вес >= 0 — концы на месте
        else:
            lo, hi = lo + w * h, hi + w * l  # вес < 0 — концы меняются
    return lo, hi  # точнее [OUT_i] − [OUT_j]: общий атом с одинаковым весом сокращается в 0, а не даёт разброс


# ---------------------------------------------------------------- печать чисел

def dec(q):
    """Точная десятичная запись дроби со знаменателем 2^a·5^b (все float32 такие)."""
    d, k2, k5 = q.denominator, 0, 0  # знаменатель и два счётчика. Пример q = 1/40: d = 40
    while d % 2 == 0:  # пока d делится на 2 (`%` — остаток)
        d //= 2  # `//=` — целочисленное деление с присваиванием: 40 -> 20 -> 10 -> 5
        k2 += 1  # двоек k2 = 3
    while d % 5 == 0:  # то же для пятёрок
        d //= 5  # 5 -> 1
        k5 += 1  # пятёрок k5 = 1
    if d != 1:  # остались другие множители (например 1/3) — конечной десятичной записи нет
        raise ValueError(f"{q} не записывается конечной десятичной дробью")
    k = max(k2, k5)  # знаков после запятой: max(3, 1) = 3 (1/40 = 0.025)
    n = abs(q.numerator) * 10 ** k // q.denominator  # целое «|q| · 10^k»: 1 · 1000 // 40 = 25 (`**` — степень, abs — модуль)
    s = str(n).rjust(k + 1, "0")  # в строку + нули слева до k+1 символов: "25".rjust(4, "0") == "0025"
    ip, fp = (s[:-k], s[-k:].rstrip("0")) if k else (s, "")  # целая / дробная: s[:-k] без последних k — "0"; s[-k:] последние k — "025"; rstrip("0") убирает нули справа. k == 0 -> (s, "")
    return ("-" if q < 0 else "") + ip + "." + (fp or "0")  # знак + целая + "." + дробная (пусто -> "0"): 1/40 -> "0.025"; -5/2 -> "-2.5"; 7 -> "7.0"


def round_out(lo, hi, digits=6):
    """Округление интервала наружу до digits знаков: границы короче, но всё ещё верны."""
    s = 10 ** digits  # масштаб 10^6; digits=6 — значение по умолчанию
    return Fraction(math.floor(lo * s), s), Fraction(math.ceil(hi * s), s)  # низ вниз (floor), верх вверх (ceil) — интервал только расширяется: (0.12345678, 0.98765432) -> (0.123456, 0.987655)
