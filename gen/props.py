"""Данные и свойства для сезонной сети.

Предобработка повторяет ноутбук обучения модели (станция De Bilt,
первые 28 дней каждого месяца, без нормализации).
"""
import csv
import json
import math
from fractions import Fraction

import numpy as np

FEATURES = ["cloud_cover", "humidity", "pressure", "global_radiation", "precipitation",
            "sunshine", "temp_mean", "temp_min", "temp_max"]
CLASSES = ["spring", "summer", "autumn", "winter"]  # индексы выходов 0..3
NDAY = 28


def load_rows(csv_path):
    with open(csv_path) as f:
        r = csv.DictReader(f)
        rows = list(r)
    data = np.array([[float(row["DE_BILT_" + c]) for c in FEATURES] for row in rows])
    month = np.array([int(row["MONTH"]) for row in rows])
    return data, month


def load_windows(csv_path):
    """Окна (n, 28, 9) и метки сезонов — ровно как в ноутбуке (включая то, что окно
    начинается с последнего дня предыдущего месяца)."""
    data, month = load_rows(csv_path)
    idx = np.insert(np.where(np.diff(month) != 0)[0], 0, 0)
    nmonth = len(idx) - 1
    windows = np.array([data[idx[m]:idx[m + 1]][:NDAY] for m in range(nmonth)])
    months = (np.arange(nmonth) + month[0] - 1) % 12 + 1
    labels = np.select([(3 <= months) & (months <= 5), (6 <= months) & (months <= 8),
                        (9 <= months) & (months <= 11)], [0, 1, 2], default=3)
    return windows, labels


def feature_ranges(csv_path):
    data, _ = load_rows(csv_path)
    return data.min(axis=0), data.max(axis=0)


def _q(v):
    return Fraction(f"{v:.6f}")  # границы в ACSL — короткие десятичные числа


def class_center(windows, labels, cls, rng, kind="mean"):
    """Центр кластера класса: среднее окон («среднее зимнего месяца»)
    или медоид — реальное окно с минимальной суммой L2-расстояний до остальных окон
    класса в min-max-нормированном пространстве."""
    W = windows[labels == cls]
    if kind == "mean":
        return W.mean(axis=0)
    X = W / rng  # сдвиг на min не влияет на расстояния, достаточно поделить на размах
    D = np.sqrt(((X[:, None] - X[None, :]) ** 2).sum(axis=(2, 3)))
    return W[int(D.sum(axis=1).argmin())]


def load_property(path, csv_path):
    """JSON-свойство -> (имя, описание, pre, post).

    pre — область входов:
      norm   "box" (L∞, покомпонентно) | "l2" (Евклид, нормированный на размах признака);
      region "ball" (внутри шара) | "outside" (вне шара — свойство расстояния до центра);
      center, eps — для center_of_class (center: "mean" | "medoid");
      rng — размах признака для каждого из 252 входов;
      box — список (lo, hi) для x[день*9 + признак]; для l2 — объемлющая коробка
      (шар ⊆ коробка, |D_i| ≤ ||D||₂), границы l2 округлены наружу.
    post — ("wins", c): выход c строго больше остальных,
           ("not_wins", c): какой-то другой выход >= выхода c.
    """
    with open(path) as f:
        p = json.load(f)
    fmin, fmax = feature_ranges(csv_path)
    rng = fmax - fmin
    spec = p["input"]
    norm = spec.get("norm", "box")
    region = spec.get("region", "ball")
    assert norm in ("box", "l2") and region in ("ball", "outside"), f"{path}: norm/region"
    center = eps = None
    if "center_of_class" in spec:
        windows, labels = load_windows(csv_path)
        center = class_center(windows, labels, CLASSES.index(spec["center_of_class"]),
                              rng, spec.get("center", "mean"))
        eps = Fraction(str(spec["eps"]))
        if norm == "l2":
            # коробка строится от округлённого центра: шар вокруг q6(center) ⊆ коробка
            center = np.array([float(_q(v)) for v in center.reshape(-1)]).reshape(center.shape)
        lo = center - float(eps) * rng
        hi = center + float(eps) * rng
    else:
        assert region == "ball", f"{path}: outside поддерживается только вокруг центра"
        lo = np.tile(fmin, (NDAY, 1))
        hi = np.tile(fmax, (NDAY, 1))
    for name, (l, h) in spec.get("features", {}).items():
        f = FEATURES.index(name)
        if l is not None:
            lo[:, f] = l
        if h is not None:
            hi[:, f] = h

    if norm == "l2":
        box = [(Fraction(math.floor(l * 10 ** 6), 10 ** 6), Fraction(math.ceil(h * 10 ** 6), 10 ** 6))
               for l, h in zip(lo.reshape(-1), hi.reshape(-1))]
    else:
        box = [(_q(l), _q(h)) for l, h in zip(lo.reshape(-1), hi.reshape(-1))]
    assert all(l <= h for l, h in box), f"{path}: пустая область входов"
    nf = len(FEATURES)
    pre = {"norm": norm, "region": region,
           "center": [_q(v) for v in center.reshape(-1)] if center is not None else None,
           "eps": eps, "rng": [_q(rng[i % nf]) for i in range(NDAY * nf)], "box": box}
    (kind, cls), = p["output"].items()
    return p["name"], p.get("description", ""), pre, (kind, CLASSES.index(cls))


def post_holds(out, post):
    kind, c = post
    others = [j for j in range(len(out)) if j != c]
    wins = all(out[c] > out[j] for j in others)
    return wins if kind == "wins" else not wins
