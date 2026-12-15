#!/usr/bin/env python3
"""Проверка транслятора ONNX -> SMT-LIB (smt/network.smt2).

Транслятор — часть доверенной базы: если формула в SMT-LIB считает не то, что сеть,
то unsat в prop_*.smt2 ничего не значит. Поэтому подставляем конкретные входы
(assert x_i = v_i), просим решатель вычислить OUT_j (get-value) и сравниваем:

  1. с точной арифметикой netir.evaluate — должно совпасть ДОСЛОВНО (рациональные числа);
  2. с onnxruntime (float32) — с допуском TOL.

Запуск из корня проекта:  python3 test/check_smt.py [--solver z3|cvc5]
"""
import argparse
import os
import subprocess
import sys
import tempfile
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gen"))
sys.path.insert(0, os.path.join(ROOT, "test"))
import netir  # noqa: E402
import props  # noqa: E402
from check import DATA, MODEL, TOL, onnx_logits  # noqa: E402
from onnx2smt import num, xvar  # noqa: E402
from smtio import solver_cmd, value, sexprs  # noqa: E402

NETWORK = os.path.join(ROOT, "smt", "network.smt2")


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
                              + ["(check-sat)", "(get-value (OUT_0 OUT_1 OUT_2 OUT_3))", "(exit)", ""]))
        r = subprocess.run(solver_cmd(a.solver, path), capture_output=True, text=True)
        out = sexprs(r.stdout)
        if r.returncode != 0 or not out or out[0] != "sat" or len(out) != 2:
            print(f"решатель {a.solver} на входе {k} ответил неожиданно (код {r.returncode}):\n"
                  f"{r.stdout[:2000]}\n{r.stderr[:2000]}")
            sys.exit(1)
        smt.append([value(pair[1]) for pair in out[1]])

    net = netir.load(MODEL)
    exact = [netir.evaluate(net, x) for x in xs]
    same = sum(s == e for s, e in zip(smt, exact))
    ref = onnx_logits()(X)
    err = max(abs(float(s[j]) - float(ref[i][j])) for i, s in enumerate(smt) for j in range(4))
    ok = same == len(xs) and err < TOL
    print(f"SMT-LIB ({a.solver}) на {len(xs)} входах ({a.windows} окон + {a.random} случайных):")
    print(f"  1. vs точная арифметика netir: совпало дословно {same} из {len(xs)}  "
          f"{'OK' if same == len(xs) else 'ОШИБКА'}")
    print(f"  2. vs onnxruntime: max |разница| = {err:.2e}  {'OK' if err < TOL else 'ОШИБКА'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
