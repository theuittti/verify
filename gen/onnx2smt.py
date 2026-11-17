#!/usr/bin/env python3
"""ONNX -> SMT-LIB 2: формула φ_f всей сети.

Пишет (не править руками, перегенерируется):
  smt/network.smt2   φ_f: переменная на каждый вход и нейрон, φ_f = ∧ φ_ν (слайды 12–13)

Логика QF_LRA: линейная вещественная арифметика + ite (ReLU, max). Округления float32
не моделируются: φ_f — сеть в точной вещественной арифметике. Веса — точные десятичные
записи float32.

Запуск из корня проекта:  python3 gen/onnx2smt.py
"""
import argparse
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
    """Левая свёртка max2(max2(a0, a1), a2)..."""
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
        "Как на слайдах: у каждого нейрона своя переменная, φ_f — конъюнкция формул\n"
        "нейронов φ_ν (assert (= Y ...)), (assert (= X (relu Y))). Значения всех переменных\n"
        "однозначно определяются входом, поэтому φ_f задаёт ровно функцию сети.\n"
        "(Вариант с define-fun-макросами логически тот же, но решатели на нём тонут:\n"
        "каждая проверка тащит раскрытый терм всей сети.)\n"
        "Файл не содержит set-logic/check-sat: их добавляет запрос, в который он вставляется\n"
        "(например, test/check_smt.py).")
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
    a = ap.parse_args()
    model = os.path.join(ROOT, a.model)

    net = netir.load(model)
    print(f"Сеть: {net.n_inputs} входов, {len(net.neurons)} нейронов, {len(net.outputs)} выходов; "
          f"выброшено: {', '.join(net.dropped) or '—'}")
    write("smt/network.smt2", emit_network(net, a.model))


if __name__ == "__main__":
    main()
