"""Данные сезонной сети: названия признаков и классов, нарезка датасета на окна.

Предобработка повторяет ноутбук, на котором обучали модель:
dianna-exploration/example_data/model_generation/season_prediction/generate_model.ipynb
(станция De Bilt, первые 28 дней каждого месяца, без нормализации).
"""
import csv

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
