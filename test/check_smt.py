#!/usr/bin/env python3
"""Проверка транслятора ONNX -> SMT-LIB (smt/network.smt2).

Транслятор — часть доверенной базы: если формула в SMT-LIB считает не то, что сеть,
то любой ответ решателя о ней ничего не значит. Поэтому подставляем конкретные входы
(assert x_i = v_i), просим решатель значения переменных (get-value) и сравниваем:

  1. значение КАЖДОЙ переменной (Y, X, P, OUT) с точной арифметикой netir — должно совпасть
     ДОСЛОВНО (рациональные числа). Сравнивать только выходы мало: ошибка в нейроне, который
     на этом входе выключен ReLU (Y < 0), до выходов не доходит;
  2. выходы OUT_j с onnxruntime (float32) — с допуском TOL.

Запуск из корня проекта:  python3 test/check_smt.py [--solver z3|cvc5]
"""
import argparse
import os
import subprocess
import sys
import tempfile
from fractions import Fraction

import numpy as np
import onnx
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gen"))
import netir  # noqa: E402
import props  # noqa: E402
from onnx2smt import num, xvar  # noqa: E402
from smtio import solver_cmd, value, sexprs  # noqa: E402

NETWORK = os.path.join(ROOT, "smt", "network.smt2")
MODEL = os.path.join(ROOT, "model", "season_prediction_model.onnx")
DATA = os.path.join(ROOT, "data", "weather_prediction_dataset_light.csv")
TOL = 1e-3  # float32 в ONNX против точной арифметики


def onnx_logits():
    """onnxruntime, но с выходом до softmax (добавляем вход Softmax в выходы графа)."""
    m = onnx.load(MODEL)
    sm = next(n for n in m.graph.node if n.op_type == "Softmax")
    vi = next(v for v in onnx.shape_inference.infer_shapes(m).graph.value_info
              if v.name == sm.input[0])
    m.graph.output.append(vi)
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return lambda X: sess.run([sm.input[0]], {name: X.astype(np.float32)})[0]


def exact_values(net, x):
    """Точные значения всех переменных network.smt2 на входе x — как в netir.evaluate."""
    vals = {}
    for n in net.neurons:
        if n.kind == "relu":
            v = netir._eval(n.args[0], x, vals)
            vals[n.pre] = v
            vals[n.name] = v if v > 0 else Fraction(0)
        else:
            vals[n.name] = max(netir._eval(a, x, vals) for a in n.args)
    for j, o in enumerate(net.outputs):
        vals[f"OUT_{j}"] = netir._eval(o, x, vals)
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", default="z3", help="z3, cvc5 или путь к бинарнику z3")
    ap.add_argument("--windows", type=int, default=10, help="окон из датасета")
    ap.add_argument("--random", type=int, default=10, help="случайных точек в диапазонах признаков")
    a = ap.parse_args()
    rng = np.random.default_rng(1)

    windows, _ = props.load_windows(DATA)
    fmin, fmax = props.feature_ranges(DATA)
    X = np.concatenate([windows[:a.windows],
                        rng.uniform(fmin, fmax, (a.random, props.NDAY, len(fmin)))]).astype(np.float32)
    xs = [[Fraction(float(t)) for t in xi.reshape(-1)] for xi in X]  # float32 -> точные дроби

    net = netir.load(MODEL)
    exact = [exact_values(net, x) for x in xs]
    names = list(exact[0])  # Y1_0_0, X1_0_0, ..., P1_3, OUT_0..OUT_3
    outs = [f"OUT_{j}" for j in range(len(net.outputs))]
    assert exact[0][outs[0]] == netir.evaluate(net, xs[0])[0]

    with open(NETWORK) as f:
        network = f.read()
    # по запуску решателя на вход: в инкрементальном режиме (push/pop) z3 отключает
    # предобработку и на этой формуле работает в сотни раз медленнее
    tmp = tempfile.mkdtemp()
    smt = []
    for k, x in enumerate(xs):
        path = os.path.join(tmp, f"eval_{k}.smt2")
        with open(path, "w") as f:
            f.write("\n".join(["(set-logic QF_LRA)", "(set-option :produce-models true)", network]
                              + [f"(assert (= {xvar(i)} {num(v)}))" for i, v in enumerate(x)]
                              + ["(check-sat)", "(get-value (" + " ".join(names) + "))", "(exit)", ""]))
        r = subprocess.run(solver_cmd(a.solver, path), capture_output=True, text=True)
        out = sexprs(r.stdout)
        if r.returncode != 0 or not out or out[0] != "sat" or len(out) != 2:
            print(f"решатель {a.solver} на входе {k} ответил неожиданно (код {r.returncode}):\n"
                  f"{r.stdout[:2000]}\n{r.stderr[:2000]}")
            sys.exit(1)
        smt.append({pair[0]: value(pair[1]) for pair in out[1]})

    bad = [(k, v) for k in range(len(xs)) for v in names if smt[k].get(v) != exact[k][v]]
    ref = onnx_logits()(X)
    err = max(abs(float(s[o]) - float(ref[i][j])) for i, s in enumerate(smt) for j, o in enumerate(outs))
    ok = not bad and err < TOL
    print(f"SMT-LIB ({a.solver}) на {len(xs)} входах ({a.windows} окон + {a.random} случайных):")
    print(f"  1. vs точная арифметика netir: {len(names)} переменных × {len(xs)} входов, "
          f"расхождений {len(bad)}  {'OK' if not bad else 'ОШИБКА'}")
    if bad:
        k, v = bad[0]
        print(f"     первое: вход {k}, {v}: решатель {smt[k].get(v)}, точно {exact[k][v]}")
    print(f"  2. выходы vs onnxruntime: max |разница| = {err:.2e}  {'OK' if err < TOL else 'ОШИБКА'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
