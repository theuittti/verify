#!/usr/bin/env python3
"""Серия 4×4: покоординатная схема.

Покоординатные ЛИНЕЙНЫЕ ограничения вместо расстояния (без нормализации):
  устойчивость:   assert -eps_i < x_i - c_i   и   assert x_i - c_i < eps_i   (2×252 assert)
  расстояние:     assert (x_i - c_i < -eps_i  or  x_i - c_i > eps_i)         (252 assert с or)
на каждый из 4 центров кластеров — 4 файла:
  cluster_i_robustness_small_epsilon.smt2   ждём UNSAT
  cluster_i_robustness_big_epsilon.smt2     ждём SAT
  cluster_i_distance_small_epsilon.smt2     ждём SAT
  cluster_i_distance_big_epsilon.smt2       ждём UNSAT (SAT = далёкий вектор в кластере — находка)

eps_i по ВСЕМУ датасету (120 окон, столбец i файла data/training_vectors.csv):
  eps_i_small — наименьшая ПОЛОЖИТЕЛЬНАЯ попарная разность i-х координат
                (буквальный минимум = 0 для всех 252 координат: значения повторяются,
                строгие неравенства с eps=0 дают пустую область — вырождение;
                отступление зафиксировано);
  eps_i_big   — наибольшая попарная разность (max - min по столбцу).
Центр кластера — медоид: реальное окно с минимальной суммой L2-расстояний до остальных
окнов класса в min-max-нормированном пространстве (нормировка только для ВЫБОРА центра).

Запросы: только (check-sat), без produce-models/get-value; --models включает.

Решатель — MathSAT 5, последовательно (одно ядро), таймаут 3600 с.
Результаты: results/experiments_<дата>/ (логи, results.csv, SUMMARY.md, SHA256SUMS).

Запуск из корня:
  python3 gen/cluster_experiments.py --generate-only
  python3 gen/cluster_experiments.py [--resume] [--only cluster_0] [--models]
"""
import argparse
import csv
import gzip
import hashlib
import os
import shutil
import subprocess
import sys
import time
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gen"))
import netir  # noqa: E402
import props  # noqa: E402
from onnx2smt import emit_network, num, post_term  # noqa: E402
from smtio import solver_cmd  # noqa: E402

MODEL = os.path.join(ROOT, "model", "season_prediction_model.onnx")
MODEL_REL = "model/season_prediction_model.onnx"
TRAIN = os.path.join(ROOT, "data", "training_vectors.csv")
MATHSAT = os.path.join(ROOT, "tools", "mathsat5", "mathsat-5.6.20-linux-x86_64", "bin", "mathsat")
NF = len(props.FEATURES)
NIN = props.NDAY * NF
EXPS = [("robustness_small", "small", "unsat"), ("robustness_big", "big", "sat"),
        ("distance_small", "small", "sat"), ("distance_big", "big", "unsat")]


def load_training():
    """(clusters, X): X — матрица Fraction 120×252 из файла системы верификации."""
    with open(TRAIN) as f:
        rows = list(csv.DictReader(f))
    clusters = [int(r["cluster"]) for r in rows]
    X = [[Fraction(r[f"x{i}"]) for i in range(NIN)] for r in rows]
    return clusters, X


def eps_columns(X):
    """eps_i_small/big по столбцу i (все 120 векторов): наименьшая положительная
    попарная разность и наибольшая разность. Точно, в дробях."""
    small, big = [], []
    for i in range(NIN):
        v = sorted(row[i] for row in X)
        diffs = [b - a for a, b in zip(v, v[1:])]
        pos = [d for d in diffs if d > 0]
        assert pos, f"столбец {i}: все значения одинаковы"
        small.append(min(pos))
        big.append(v[-1] - v[0])
    return small, big


def medoids(clusters, X):
    """Медоид каждого кластера: min сумма L2-расстояний в нормированном пространстве.
    Возвращает {кластер: (номер строки, центр как список Fraction)}."""
    W = np.array([[float(v) for v in row] for row in X]).reshape(-1, props.NDAY, NF)
    lo = W.reshape(-1, NF).min(axis=0)
    hi = W.reshape(-1, NF).max(axis=0)
    rng = hi - lo
    res = {}
    for k in range(4):
        idx = np.array([j for j, c in enumerate(clusters) if c == k])
        V = W[idx] / rng
        D = np.sqrt(((V[:, None] - V[None, :]) ** 2).sum(axis=(2, 3)))
        j = idx[int(D.sum(axis=1).argmin())]
        res[k] = (int(j), X[j])
    return res


def pre_lines(center, eps, kind):
    """Покоординатные ограничения разности, строгие неравенства."""
    L = []
    for i in range(NIN):
        d = f"(- x{i} {num(center[i])})"
        if kind == "robustness":
            L += [f"(assert (< {num(-eps[i])} {d}))", f"(assert (< {d} {num(eps[i])}))"]
        else:
            L += [f"(assert (or (< {d} {num(-eps[i])}) (> {d} {num(eps[i])})))"]
    return L


def emit_query_full(net, name, desc, center, eps, kind, post, network_text, models):
    c = post[1]
    L = [";; " + s for s in desc.split("\n")]
    L += ["", "(set-logic QF_LRA)"]
    if models:
        L += ["(set-option :produce-models true)"]
    L += [network_text, ";; ---- предусловие: покоординатные ограничения разности"]
    L += pre_lines(center, eps, kind)
    L += ["", ";; ---- условие на выход (argmax через сравнения логитов)"]
    if kind == "robustness":
        L += [f"(assert (not {post_term('wins', c, len(net.outputs))}))"]
    else:
        L += [f"(assert {post_term('wins', c, len(net.outputs))})"]
    L += ["", "(check-sat)"]
    if models:
        L += ["(get-value (" + " ".join(f"OUT_{j}" for j in range(len(net.outputs))) + "))",
              "(get-value (" + " ".join(f"x{i}" for i in range(NIN)) + "))"]
    L += ["(exit)", ""]
    return "\n".join(L)


def run_solver(solver, path, timeout):
    t = time.time()
    try:
        r = subprocess.run(solver_cmd(solver, path), capture_output=True, text=True, timeout=timeout)
        out = r.stdout + (("\n[stderr]\n" + r.stderr) if r.stderr.strip() else "")
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        out += "\ntimeout\n"
    return out, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", default=MATHSAT)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--models", action="store_true", help="produce-models + get-value")
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="пропускать эксперименты с готовым sat/unsat в results.csv")
    ap.add_argument("--only", default=None, help="фильтр по подстроке имени, напр. cluster_0 или distance")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, a.out or os.path.join("results", "experiments_" + time.strftime("%Y-%m-%d")))
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "smt"), exist_ok=True)

    clusters, X = load_training()
    eps_small, eps_big = eps_columns(X)
    meds = medoids(clusters, X)
    net = netir.load(MODEL)
    network_text = emit_network(net, MODEL_REL)

    with open(os.path.join(out_dir, "eps_vectors.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["i", "day", "feature", "eps_small", "eps_big"])
        for i in range(NIN):
            wr.writerow([i, i // NF, props.FEATURES[i % NF], netir.dec(eps_small[i]), netir.dec(eps_big[i])])

    centers_info, jobs = {}, []
    for k, cls in enumerate(props.CLASSES):
        j, center = meds[k]
        out = netir.evaluate(net, center)
        pred = max(range(4), key=lambda t: out[t])
        srt = sorted(out)
        margin = srt[-1] - srt[-2]
        win = f"{2000 + j // 12}-{j % 12 + 1:02d}"
        centers_info[k] = {"class": cls, "window": win, "pred": props.CLASSES[pred],
                           "margin": float(margin)}
        if pred != k:
            print(f"ВНИМАНИЕ: медоид {cls} классифицирован как {props.CLASSES[pred]}")
        post = ("wins", pred)
        for exp, size, expected in EXPS:
            name = f"cluster_{k}_{exp}_epsilon"
            if a.only and a.only not in name:
                continue
            eps = eps_small if size == "small" else eps_big
            kind = "robustness" if exp.startswith("robustness") else "distance"
            desc = (f"Свойство {'устойчивости' if kind == 'robustness' else 'расстояния до центра кластера'} "
                    f"для кластера {k} ({cls}), {size} epsilon.\n"
                    f"Центр — медоид класса, окно {win} (строка {j} training_vectors.csv), "
                    f"ответ сети {props.CLASSES[pred]}, запас {float(margin):.4f}.\n"
                    f"eps_i — по столбцу i файла обучающих данных (120 векторов): "
                    f"{'наименьшая положительная' if size == 'small' else 'наибольшая'} попарная разность.\n"
                    f"Ожидание: {expected.upper()}"
                    + (" (sat = неограниченная решающая область — находка)." if exp == "distance_big" else "."))
            text = emit_query_full(net, name, desc, center, eps, kind, post, network_text, a.models)
            path = os.path.join(ROOT, "smt", name + ".smt2")
            with open(path, "w") as f:
                f.write(text)
            jobs.append({"name": name, "cluster": k, "exp": exp, "expected": expected,
                         "path": path, "center": center, "eps": eps, "post": post})
    print(f"Кластеров: 4, запросов: {len(jobs)}, решатель {os.path.basename(a.solver)}, "
          f"таймаут {a.timeout} с, models={'вкл' if a.models else 'выкл'}")
    for k, info in centers_info.items():
        print(f"  кластер {k} {info['class']:7s} медоид {info['window']} → {info['pred']:7s} запас {info['margin']:.4f}")
    if a.generate_only:
        print("Только генерация (--generate-only), решатель не запускался.")
        return

    done = {}
    csv_path = os.path.join(out_dir, "results.csv")
    fields = ["cluster", "class", "center_window", "experiment", "expected", "answer",
              "seconds", "log"]
    if a.resume and os.path.exists(csv_path):
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                if r["answer"] in ("sat", "unsat"):
                    done[r["experiment"]] = r
    rows = list(done.values())
    for job in jobs:
        name = job["name"]
        if name in done:
            print(f"  {name}: пропуск (resume: {done[name]['answer']})")
            continue
        info = centers_info[job["cluster"]]
        shutil.copy(job["path"], os.path.join(out_dir, os.path.basename(job["path"])))
        outp, dt = run_solver(a.solver, job["path"], a.timeout)
        with open(os.path.join(out_dir, "logs", name + ".log"), "w") as f:
            f.write(outp)
        answer = next((s for s in outp.split() if s in ("sat", "unsat", "unknown")),
                      "timeout" if "timeout" in outp else "?")
        row = {"cluster": job["cluster"], "class": info["class"], "center_window": info["window"],
               "experiment": name, "expected": job["expected"], "answer": answer,
               "seconds": f"{dt:.1f}",
               "log": f"logs/{name}.log"}
        rows.append(row)
        with open(csv_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        mark = "OK" if answer == job["expected"] else ("НАХОДКА" if name.endswith("distance_big_epsilon") and answer == "sat" else "!!")
        print(f"  {name}: ждали {job['expected']:5s} → {answer:7s} {mark} ({dt:.1f} с)", flush=True)
    write_summary(out_dir, rows, centers_info, eps_small, eps_big, a)
    write_hashes(out_dir)
    print(f"\nГотово: {os.path.relpath(out_dir, ROOT)}", flush=True)


def write_summary(out_dir, rows, centers_info, eps_small, eps_big, a):
    L = ["# Серия 4×4: покоординатная схема", "",
         f"Сгенерировано `gen/cluster_experiments.py` ({time.strftime('%d.%m.%Y')}), "
         f"решатель {os.path.basename(a.solver)}, таймаут {a.timeout} с, "
         f"модели {'включены' if a.models else 'выключены (только check-sat)'}. "
         "Вещественная модель (округления float32 не учитываются).", "",
         "Свойства: устойчивость — 504 строгих линейных assert на разность координат;",
         "расстояние до центра — 252 assert (or (< x_i-c_i -eps_i) (> x_i-c_i eps_i)).",
         "eps_i по всему датасету (120 векторов): small — наименьшая ПОЛОЖИТЕЛЬНАЯ попарная",
         "разность (буквальный минимум = 0 для всех координат — вырождение, отступление",
         "зафиксировано), big — наибольшая разность (max-min столбца).",
         "Центры — медоиды (реальные окна, L2 в нормированном пространстве).", "",
         "## Центры кластеров", "",
         "| кластер | класс | медоид (окно) | ответ сети | запас |", "|---|---|---|---|---|"]
    for k, info in centers_info.items():
        L.append(f"| {k} | {info['class']} | {info['window']} | {info['pred']} | {info['margin']:.4f} |")
    L += ["", "## eps по признакам (шаг квантования / размах по 120 окнам)", "",
          "| признак | eps_small | eps_big min | eps_big медиана | eps_big max |", "|---|---|---|---|---|"]
    es = np.array([float(v) for v in eps_small]).reshape(props.NDAY, NF)
    eb = np.array([float(v) for v in eps_big]).reshape(props.NDAY, NF)
    for j, f in enumerate(props.FEATURES):
        L.append(f"| {f} | {es[0, j]:.4g} | {eb[:, j].min():.4g} | {np.median(eb[:, j]):.4g} | {eb[:, j].max():.4g} |")
    L += ["", "## Результаты", "",
          "| эксперимент | ждали | ответ | время |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['experiment']} | {r['expected']} | {r['answer']} | {r['seconds']} с |")
    ok = sum(1 for r in rows if r["answer"] == r["expected"])
    finds = [r for r in rows if r["experiment"].endswith("distance_big_epsilon") and r["answer"] == "sat"]
    L += ["", f"* совпало с ожиданием: {ok}/{len(rows)}; находок (distance_big = sat): {len(finds)}", ""]
    if finds:
        L += ["## Неограниченные решающие области (distance_big = sat)", ""]
        for r in finds:
            L.append(f"* кластер {r['cluster']} ({r['class']}): существует вход, у которого КАЖДАЯ координата "
                     f"отличается от центра больше eps_i_big, но сеть относит его к кластеру. "
                     f"Включить --models для извлечения контрпримера.")
        L += [""]
    L += ["Перепроверить: `tools/mathsat5/mathsat-5.6.20-linux-x86_64/bin/mathsat -model_generation=true <файл>.smt2`",
          "Данные: data/training_vectors.csv (120×253).", ""]
    with open(os.path.join(out_dir, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L))


def write_hashes(out_dir):
    lines = []
    for root, _, files in os.walk(out_dir):
        for fn in sorted(files):
            if fn == "SHA256SUMS":
                continue
            p = os.path.join(root, fn)
            with open(p, "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()
            lines.append(f"{h}  {os.path.relpath(p, out_dir)}")
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sorted(lines)) + "\n")


if __name__ == "__main__":
    main()
