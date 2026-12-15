#!/usr/bin/env python3
"""Проверка генератора против настоящего запуска ONNX (onnxruntime).

Генератор — часть доверенной базы: если он ошибся, то φ_f
окажется неправильной, и доказательство пройдёт. Поэтому сверяем
с независимой реализацией:

  1. φ_f из генератора (точные дроби)   == ONNX  на первых окнах датасета;
  2. для каждого свойства — поиск контрпримеров случайными точками из области
     входов (как SAT у Marabou, но без гарантий: не нашли ≠ свойство верно).

Запуск из корня проекта:  python3 test/check.py
"""
import argparse
import glob
import json
import os
import sys
from fractions import Fraction

import numpy as np
import onnx
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gen"))
import netir  # noqa: E402
import props  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", type=int, default=5, help="сколько окон считать точными дробями")
    ap.add_argument("--samples", type=int, default=20000, help="точек на поиск контрпримера")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    ok = True

    windows, labels = props.load_windows(DATA)
    X = windows.astype(np.float32)
    ref_run = onnx_logits()
    ref = ref_run(X)
    acc = (ref[:len(windows)].argmax(1) == labels).mean()
    print(f"ONNX: {len(windows)} окон из датасета, точность на них {acc:.0%} (санити-чек)")

    net = netir.load(MODEL)
    ex = np.array([[float(v) for v in netir.evaluate(net, [Fraction(float(t)) for t in xi.reshape(-1)])]
                   for xi in X[:a.exact]])
    err = np.abs(ex - ref[:a.exact]).max()
    ok &= err < TOL
    print(f"1. φ_f генератора vs ONNX на {a.exact} окнах: max |разница| = {err:.2e}  "
          f"{'OK' if err < TOL else 'ОШИБКА'}")

    print("2. Поиск контрпримеров:")
    for path in sorted(glob.glob(os.path.join(ROOT, "properties", "*.json"))):
        name, _, pre, post = props.load_property(path, DATA)
        if pre["norm"] != "box" or pre["region"] != "ball":
            print(f"   {name}: случайный поиск только для box-области внутри, пропуск")
            continue
        box = pre["box"]
        lo = np.array([float(l) for l, _ in box]).reshape(props.NDAY, -1)
        hi = np.array([float(h) for _, h in box]).reshape(props.NDAY, -1)
        inside = windows[np.all((windows >= lo) & (windows <= hi), axis=(1, 2))]
        S = np.concatenate([inside, rng.uniform(lo, hi, (a.samples,) + lo.shape)]).astype(np.float32)
        # округление во float32 не должно выводить точку за границы box
        lo32, hi32 = lo.astype(np.float32), hi.astype(np.float32)
        lo32 = np.where(lo32 < lo, np.nextafter(lo32, np.float32(np.inf)), lo32)
        hi32 = np.where(hi32 > hi, np.nextafter(hi32, np.float32(-np.inf)), hi32)
        S = np.clip(S, lo32, hi32)
        res = ref_run(S)
        bad = [i for i in range(len(S)) if not props.post_holds(res[i], post)]
        cls = [props.CLASSES[k] for k in np.bincount(res.argmax(1), minlength=4).nonzero()[0]]
        print(f"   {name}: {len(S)} точек ({len(inside)} из датасета), ответы сети: {', '.join(cls)}; ", end="")
        if bad:
            cex = os.path.join(ROOT, "test", f"cex_{name}.json")
            with open(cex, "w") as f:
                json.dump({"x": S[bad[0]].reshape(-1).tolist(), "logits": res[bad[0]].tolist(),
                           "classes": props.CLASSES}, f, indent=1)
            print(f"НАРУШЕНО в {len(bad)} точках — свойство ложно, пример в {os.path.relpath(cex, ROOT)}")
        else:
            print("нарушений не найдено")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
