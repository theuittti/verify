#!/usr/bin/env python3
"""ONNX -> SMT-LIB 2: формула φ_f всей сети и запросы для свойств.

Пишет (не править руками, перегенерируются):
  smt/network.smt2              φ_f: переменная на каждый вход и нейрон, φ_f = ∧ φ_ν
  smt/prop_<имя>.smt2           один запрос: φ_f ∧ φ_pre ∧ ¬φ_post;  unsat = свойство доказано

Логика QF_LRA: линейная вещественная арифметика + ite (ReLU, max); для евклидова шара
(norm: l2) — QF_NRA (сумма квадратов нормированных отклонений). Округления float32
не моделируются (вещественная модель). Веса — точные десятичные записи float32.

Свойства (JSON-спецификация): input.norm = box | l2, input.region = ball | outside
(outside — «свойство расстояния до центра кластера»: вне шара ∧ argmax = класс),
input.center = mean | medoid.

Запуск из корня проекта:  python3 gen/onnx2smt.py
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import netir  # noqa: E402
import props  # noqa: E402
from netir import AddC, Input, Lin, MulC, Ref, dec  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = "Сгенерировано gen/onnx2smt.py из {model} — не править руками."
TERMS_PER_LINE = 4


# ---------------------------------------------------------------- выражения -> SMT-LIB

def num(q):
    """Точная запись рационального числа: 0.25, (- 0.25)."""
    return dec(q) if q >= 0 else f"(- {dec(-q)})"


def xvar(i):
    return f"x{i}"


def term(e, ind):
    if isinstance(e, Input):
        return xvar(e.idx)
    if isinstance(e, Ref):
        return e.neuron.name
    if isinstance(e, Lin):
        parts = [f"(* {num(w)} {term(t, ind)})" for w, t in e.terms]
        lines = [" ".join(parts[i:i + TERMS_PER_LINE]) for i in range(0, len(parts), TERMS_PER_LINE)]
        return "(+ " + ("\n" + ind + "   ").join(lines) + ")"
    inner = term(e.e, ind)
    if isinstance(e, AddC):
        return f"(+ {inner} {num(e.c)})"
    assert isinstance(e, MulC)
    return f"(* {inner} {num(e.c)})"


def max_chain(args):
    """Левая свёртка max2(max2(a0, a1), a2)... — тот же порядок, что в ACSL и Си."""
    acc = term(args[0], "")
    for a in args[1:]:
        acc = f"(max2 {acc} {term(a, '')})"
    return acc


def comment_block(text):
    return [";; " + s if s else ";;" for s in text.split("\n")]


# ---------------------------------------------------------------- φ_f

def emit_network(net, model_rel):
    nin = net.n_inputs
    L = comment_block(
        f"{HEADER.format(model=model_rel)}\n"
        "\n"
        "φ_f — формула всей сети. Y — вход нейрона, X = relu(Y) — его выход,\n"
        "P = max(...) — GlobalMaxPool, OUT_j — выходы сети до softmax\n"
        f"(выброшен: {', '.join(net.dropped) or '—'}; argmax он не меняет).\n"
        f"Вход: x0..x{nin - 1}, x<день*{net.input_shape[1]} + признак>, признаки:\n"
        "  " + ", ".join(f"{i} {f}" for i, f in enumerate(props.FEATURES)) + ".\n"
        "Выходы: " + ", ".join(f"OUT_{j} {c}" for j, c in enumerate(props.CLASSES)) + ".\n"
        "\n"
        "У каждого нейрона своя переменная, φ_f — конъюнкция формул\n"
        "нейронов φ_ν (assert (= Y ...)), (assert (= X (relu Y))). Значения всех переменных\n"
        "однозначно определяются входом, поэтому φ_f задаёт ровно функцию сети.\n"
        "(Вариант с define-fun-макросами логически тот же, но решатели на нём тонут:\n"
        "каждая проверка тащит раскрытый терм всей сети.)\n"
        "Файл не содержит set-logic/check-sat: его вставляют в запросы (prop_*.smt2).")
    L += [""] + [f"(declare-fun {xvar(i)} () Real)" for i in range(nin)]
    L += ["",
          "(define-fun relu ((v Real)) Real (ite (> v 0.0) v 0.0))",
          "(define-fun max2 ((a Real) (b Real)) Real (ite (>= a b) a b))"]
    title = None
    for n in net.neurons:
        t = layer_title(net, n)
        if t != title:
            L += ["", f";; ---- {t}"]
            title = t
        if n.kind == "relu":
            L += defvar(n.pre, term(n.args[0], "  "))
            L += defvar(n.name, f"(relu {n.pre})")
        else:
            L += defvar(n.name, max_chain(n.args))
    L += ["", ";; ---- выходы"]
    for j, o in enumerate(net.outputs):
        L.append(f";; OUT_{j} — {props.CLASSES[j]}")
        L += defvar(f"OUT_{j}", term(o, "  "))
    return "\n".join(L) + "\n"


def defvar(name, body):
    """φ_ν: переменная нейрона и уравнение, которое её определяет."""
    return [f"(declare-fun {name} () Real)", f"(assert (= {name}\n  {body}))"]


def layer_title(net, n):
    if n.kind == "relu":
        cnt = sum(1 for m in net.neurons if m.kind == "relu" and m.layer == n.layer)
        return f"слой ReLU {n.layer}: {cnt} нейронов"
    cnt = sum(1 for m in net.neurons if m.kind == "max" and m.layer == n.layer)
    return f"GlobalMaxPool {n.layer}: {cnt} нейронов (max по времени)"


# ---------------------------------------------------------------- свойства

def post_term(kind, c, nout):
    """φ_post: wins — выход c строго больше остальных; not_wins — какой-то другой >= него."""
    others = [j for j in range(nout) if j != c]
    if kind == "wins":
        return "(and " + " ".join(f"(> OUT_{c} OUT_{j})" for j in others) + ")"
    return "(or " + " ".join(f"(>= OUT_{j} OUT_{c})" for j in others) + ")"


def logic_of(pre):
    return "QF_NRA" if pre["norm"] == "l2" else "QF_LRA"


def l2_lines(pre):
    """Евклидов шар в нормированных отклонениях: D_i = (x_i − center_i) / range_i,
    затем один assert на Σ D_i² (<= eps² для ball, > eps² для outside).
    Произведения переменных — логика QF_NRA."""
    c, eps, rng = pre["center"], pre["eps"], pre["rng"]
    L = [";; ---- нормированные отклонения D_i = (x_i − center_i) / range_i"]
    for i in range(len(c)):
        L += [f"(declare-fun D{i} () Real)",
              f"(assert (= D{i} (/ (- {xvar(i)} {num(c[i])}) {num(rng[i])})))"]
    sq = " ".join(f"(* D{i} D{i})" for i in range(len(c)))
    op, rel = ("<=", "≤") if pre["region"] == "ball" else (">", ">")
    L += ["", f";; ---- ||D||₂ {rel} eps (евклидова норма, обе части в квадрате)",
          f"(assert ({op} (+ {sq}) {num(eps * eps)}))"]
    return L


def pre_lines(pre):
    if pre["norm"] == "l2":
        return l2_lines(pre)
    box = pre["box"]
    if pre["region"] == "outside":
        atoms = []
        for i, (lo, hi) in enumerate(box):
            atoms += [f"(< {xvar(i)} {num(lo)})", f"(> {xvar(i)} {num(hi)})"]
        return [";; ---- вне коробки: хотя бы один вход за своей границей",
                "(assert (or " + " ".join(atoms) + "))"]
    return [f"(assert (and (<= {num(lo)} {xvar(i)}) (<= {xvar(i)} {num(hi)})))" for i, (lo, hi) in enumerate(box)]


def preamble(name, desc, model_rel, kind, logic="QF_LRA"):
    return comment_block(
        f"{HEADER.format(model=model_rel)}\n"
        f"Свойство {name}: {desc}\n"
        "\n"
        f"{kind}") + ["", f"(set-logic {logic})", "(set-option :produce-models true)", ""]


def emit_query(net, name, desc, pre, post, model_rel, network_text):
    kind, c = post
    L = preamble(name, desc, model_rel,
                 "Запрос: φ_f ∧ φ_pre ∧ ¬φ_post.\n"
                 "  unsat — входов-нарушителей нет: свойство ДОКАЗАНО;\n"
                 "  sat   — контрпример, значения x0..x251 и OUT_j печатает get-value.",
                 logic_of(pre))
    L += [network_text, ";; ---- φ_pre: область входов"] + pre_lines(pre)
    L += ["", ";; ---- ¬φ_post", f"(assert (not {post_term(kind, c, len(net.outputs))}))",
          "(check-sat)",
          "(get-value (" + " ".join(f"OUT_{j}" for j in range(len(net.outputs))) + "))",
          "(get-value (" + " ".join(xvar(i) for i in range(net.n_inputs)) + "))",
          "(exit)", ""]
    return "\n".join(L)


def main_margin(net, vals, post):
    """Минимум по границам P запаса в main: для wins — min_j min(OUT_c − OUT_j); > 0 ⇔ main = unsat.
    (main — линейная задача на коробке P, её минимум и есть интервальная граница разности.)"""
    kind, c = post
    assert kind == "wins", "радиус считается только для wins"
    cc, kc = netir.affine(net.outputs[c])
    worst = None
    for j in range(len(net.outputs)):
        if j == c:
            continue
        cj, kj = netir.affine(net.outputs[j])
        lo = kc - kj
        for k in set(cc) | set(cj):
            w = cc.get(k, 0) - cj.get(k, 0)
            l, h = vals[k[1]]
            lo += w * (l if w >= 0 else h)
        worst = lo if worst is None else min(worst, lo)
    return worst


# ---------------------------------------------------------------- main

def write(rel, text):
    path = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(f"  {rel:32s} {len(text) // 1024:5d} КБ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model/season_prediction_model.onnx")
    ap.add_argument("--data", default="data/weather_prediction_dataset_light.csv")
    ap.add_argument("--props", nargs="*", default=sorted(glob.glob(os.path.join(ROOT, "properties", "*.json"))))
    a = ap.parse_args()
    model = os.path.join(ROOT, a.model)
    data = os.path.join(ROOT, a.data)

    net = netir.load(model)
    print(f"Сеть: {net.n_inputs} входов, {len(net.neurons)} нейронов, {len(net.outputs)} выходов; "
          f"выброшено: {', '.join(net.dropped) or '—'}")
    network_text = emit_network(net, a.model)
    write("smt/network.smt2", network_text)

    for p in a.props:
        name, desc, pre, post = props.load_property(p, data)
        print(f"\nСвойство {name} ({pre['norm']}, {pre['region']}):")
        write(f"smt/prop_{name}.smt2", emit_query(net, name, desc, pre, post, a.model, network_text))


if __name__ == "__main__":
    main()
