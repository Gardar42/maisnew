"""Проверка масштаба: анализ прогонов spread N=4, 5 (15 млн) и tag N=3 (20 млн), сид 0.

    python results/stage3g/analyze.py

Читает ``runs/*/eval_metrics.csv`` (колбэк оценки: 100 эпизодов, каждые 60 тыс. кадров) и
``baselines.csv``. Пишет ``curves.csv``, ``table.csv`` (точки ≈ каждые 2 млн), ``curves.png`` и
печатает решение по заранее заданному правилу.

Правило spread (задано пользователем до запуска): «учится» = покрытие к 15 млн ≥ 0.6 у обоих
алгоритмов. Покрытие «к 15 млн» — последняя оценка (15 млн); для справки печатается и среднее
последних 5 оценок (300 тыс. кадров).

tag: точка ~95% итогового уровня catches — первая точка, где сглаженная кривая (скользящее
среднее 5 точек) прошла 95% пути от уровня случайной политики до итогового (среднее последних
10 точек), отдельно для IPPO и MAPPO, максимум округляется вверх до 2 млн.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
METRICS = {
    "spread": ["mean_min_dist", "coverage", "collisions", "team_return"],
    "tag": ["catches", "predator_return", "prey_return", "mean_dist_to_prey"],
}
SMOOTH, TAIL, STEP = 5, 10, 2_000_000
COLORS = {"ippo": "#1f77b4", "mappo": "#d62728"}


def load() -> dict[str, pd.DataFrame]:
    """Средние по эпизодам метрики каждой точки оценки, отдельно по задачам."""
    out: dict[str, list[pd.DataFrame]] = {"spread": [], "tag": []}
    for f in sorted((OUT / "runs").glob("*/eval_metrics.csv")):
        task, algo, n, _, _ = f.parent.name.split("_")
        g = pd.read_csv(f).groupby("frames")[METRICS[task]].mean().reset_index()
        g.insert(0, "n", int(n[1:]))
        g.insert(0, "algo", algo)
        out[task].append(g)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items() if v}


def table_2m(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Ближайшие к 2, 4, ... млн точки оценки каждого прогона."""
    rows = []
    for (algo, n), g in df.groupby(["algo", "n"]):
        for target in range(STEP, int(g.frames.max()) + STEP, STEP):
            r = g.iloc[(g.frames - target).abs().argmin()]
            rows.append({"n": n, "algo": algo, "target_M": target // 10**6,
                         **{c: r[c] for c in ["frames", *cols]}})  # fmt: skip
    return pd.DataFrame(rows).drop_duplicates(["n", "algo", "frames"])


def reach_95(g: pd.DataFrame, col: str, start: float) -> tuple[int, float]:
    """Кадры до 95% прироста от ``start`` до итога и доля прироста за последние 4 млн."""
    s = g[col].rolling(SMOOTH, min_periods=1).mean().to_numpy()
    final = s[-TAIL:].mean()
    gain = final - start
    frames = g.frames.to_numpy()
    idx = next(i for i, v in enumerate(s) if v - start >= 0.95 * gain)
    late_i = abs(frames - (frames[-1] - 4_000_000)).argmin()
    return int(frames[idx]), float((s[-1] - s[late_i]) / gain)


def main() -> None:
    """Точка входа."""
    data = load()
    base = pd.read_csv(OUT / "baselines.csv").set_index(["task", "policy"])
    pd.concat([d.assign(task=t) for t, d in data.items()]).to_csv(OUT / "curves.csv", index=False)
    tables = [table_2m(d, METRICS[t]).assign(task=t) for t, d in data.items()]
    pd.concat(tables).to_csv(OUT / "table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        for t, tab in zip(data, tables, strict=True):
            print(f"\n=== {t}\n{tab.drop(columns='task').round(3).to_string(index=False)}")

    # spread: правило решения.
    sp = data["spread"]
    print("\nspread: покрытие к 15 млн (последняя оценка; среднее последних 5 оценок)")
    learns = {}
    for n in sorted(sp.n.unique()):
        ok = []
        for algo, g in sp[sp.n == n].groupby("algo"):
            last, tail = g.iloc[-1], g.iloc[-SMOOTH:].coverage.mean()
            ok.append(last.coverage >= 0.6)
            print(f"  N={n} {algo}: кадры {last.frames:.0f}, coverage={last.coverage:.2f} "
                  f"(ср. 5 точек {tail:.2f}), mmd={last.mean_min_dist:.3f}, "
                  f"collisions={last.collisions:.1f}")  # fmt: skip
        learns[n] = all(ok)
        print(f"  N={n}: {'учится' if learns[n] else 'НЕ учится'} (порог 0.6 у обоих)")
    if learns.get(5):
        print("Решение: предложить сетку N = 3, 4, 5")
    elif learns.get(4):
        print("Решение: предложить сетку N = 2, 3, 4")
    else:
        print("Решение: ни N=4, ни N=5 не учатся — сетку не предлагаю")

    # tag: рост catches и точка 95%.
    tg = data["tag"]
    rnd = base.loc[("tag_n3", "random")]
    print(f"\ntag N=3: случайная политика catches={rnd.catches:.2f}")
    need = []
    for algo, g in tg.groupby("algo"):
        g = g.reset_index(drop=True)
        final = g.catches.iloc[-TAIL:].mean()
        f95, late = reach_95(g, "catches", rnd.catches)
        need.append(f95)
        print(f"  {algo}: итог (ср. последних 10 точек) catches={final:.2f} "
              f"(x{final / rnd.catches:.1f} к случайной); 95% к {f95 / 1e6:.2f} млн; "
              f"изменение за последние 4 млн = {late:.1%} прироста")  # fmt: skip
    point = math.ceil(max(need) / STEP) * STEP
    print(f"  Точка 95% (макс., вверх до 2 млн): {point / 1e6:.0f} млн")

    # Кривые.
    fig, axes = plt.subplots(3, 4, figsize=(19, 12))
    for row, n in enumerate((4, 5)):
        b = base.loc[f"spread_n{n}"]
        for ax, col in zip(axes[row], METRICS["spread"], strict=True):
            for algo, g in sp[sp.n == n].groupby("algo"):
                sm = g[col].rolling(SMOOTH, min_periods=1).mean()
                ax.plot(g.frames / 1e6, sm, color=COLORS[algo], label=algo.upper())
            for pol, ls, lab in (("heuristic", ":", "эвристика"), ("random", "-.", "случайная")):
                ax.axhline(b.loc[pol, col], color="gray", ls=ls, lw=1, label=lab)
            if col == "coverage":
                ax.axhline(0.6, color="k", lw=0.8, ls=(0, (1, 3)), label="порог 0.6")
            if col == "mean_min_dist":
                ax.set_ylim(0, b.loc["random", col] * 1.3)
            if col == "team_return":
                ax.set_ylim(b.loc["random", col] * 1.5, 0)
            ax.set_title(f"spread N={n}: {col}")
    for ax, col in zip(axes[2], METRICS["tag"], strict=True):
        for algo, g in tg.groupby("algo"):
            sm = g[col].rolling(SMOOTH, min_periods=1).mean()
            ax.plot(g.frames / 1e6, sm, color=COLORS[algo], label=algo.upper())
        ax.axhline(rnd[col], color="gray", ls="-.", lw=1, label="случайная")
        ax.set_title(f"tag N=3: {col}")
    for ax in axes.flat:
        ax.set_xlabel("кадры, млн")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Сид 0; сглаживание — скользящее среднее 5 оценок (300 тыс. кадров)")
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=150)


if __name__ == "__main__":
    main()
