"""Шаг 2 перед сеткой: анализ прогонов spread (N=3 сиды 1–2, N=7 сид 0) и бюджет кадров.

Читает ``runs/*/eval_metrics.csv`` (колбэк оценки: 100 эпизодов каждые 60 тыс. кадров), пишет
``curves.csv`` (среднее по эпизодам в каждой точке), ``table.csv`` (точки ≈ каждые 2 млн),
``curves.png`` и печатает критерий N=3 и бюджет по N=7.

Бюджет: первая точка, где сглаженная кривая (скользящее среднее по 5 точкам = 300 тыс. кадров)
прошла 95% пути от начального до итогового уровня (среднее последних 10 точек), отдельно для
IPPO и MAPPO; берётся максимум, округлённый вверх до 2 млн. Кривая «ещё растёт», если за
последние 4 млн кадров сглаженная метрика улучшилась больше чем на 5% всего прироста.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
METRICS = ["mean_min_dist", "coverage", "collisions", "team_return"]
SMOOTH, TAIL, STEP = 5, 10, 2_000_000


def load() -> pd.DataFrame:
    """Средние по эпизодам метрики каждой точки оценки всех прогонов."""
    rows = []
    for f in sorted((OUT / "runs").glob("*/eval_metrics.csv")):
        _, algo, n, _, seed = f.parent.name.split("_")
        df = pd.read_csv(f)
        g = df.groupby("frames")[METRICS].mean().reset_index()
        g.insert(0, "seed", int(seed[1:]))
        g.insert(0, "n", int(n[1:]))
        g.insert(0, "algo", algo)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def reach_95(
    g: pd.DataFrame, col: str, lower_is_better: bool, start: float | None = None
) -> tuple[int, float, bool]:
    """Кадры до 95% итогового прироста, доля прироста за последние 4 млн, флаг «растёт».

    ``start`` — начальный уровень (по умолчанию первая точка кривой; иначе, например,
    уровень случайной политики: первая оценка — необученная детерминированная политика,
    она хуже случайной, и прирост от неё завышен).
    """
    s = g[col].rolling(SMOOTH, min_periods=1).mean().to_numpy()
    sign = -1.0 if lower_is_better else 1.0
    s = sign * s
    start = s[0] if start is None else sign * start
    final = s[-TAIL:].mean()
    gain = final - start
    frames = g.frames.to_numpy()
    idx = next(i for i, v in enumerate(s) if v - start >= 0.95 * gain)
    late_i = abs(frames - (frames[-1] - 4_000_000)).argmin()
    late = (s[-1] - s[late_i]) / gain
    return int(frames[idx]), float(late), bool(late > 0.05)


def main() -> None:
    """Точка входа."""
    df = load()
    df.to_csv(OUT / "curves.csv", index=False)
    base = pd.read_csv(ROOT / "results" / "sanity" / "baselines.csv")

    # Таблица: ближайшие точки к 2, 4, ... млн.
    table = []
    for (algo, n, seed), g in df.groupby(["algo", "n", "seed"]):
        for target in range(STEP, int(g.frames.max()) + STEP, STEP):
            r = g.iloc[(g.frames - target).abs().argmin()]
            table.append({"n": n, "seed": seed, "algo": algo, "target_M": target // 10**6,
                          **{c: r[c] for c in ["frames", *METRICS]}})  # fmt: skip
    table = pd.DataFrame(table).drop_duplicates(["n", "seed", "algo", "frames"])
    table.to_csv(OUT / "table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(table.round(3).to_string(index=False))

    # Критерий N=3: итог (среднее последних 5 точек ≈ 300 тыс. кадров и сама последняя точка).
    print("\nN=3, критерий: mean_min_dist ≤ 0.8 или coverage ≥ 0.6 к 12 млн")
    for (algo, seed), g in df[df.n == 3].groupby(["algo", "seed"]):
        last, tail = g.iloc[-1], g.iloc[-SMOOTH:][METRICS].mean()
        ok = last.mean_min_dist <= 0.8 or last.coverage >= 0.6
        print(f"  {algo} s{seed}: последняя точка mmd={last.mean_min_dist:.3f} "
              f"cov={last.coverage:.2f}; среднее 5 точек mmd={tail.mean_min_dist:.3f} "
              f"cov={tail.coverage:.2f} -> {'OK' if ok else 'НЕ ВЫПОЛНЕН'}")  # fmt: skip

    # Бюджет по N=7.
    print("\nN=7: 95% итогового уровня (сглаживание 5 точек, итог = последние 10 точек)")
    need = []
    rnd = base[base.task == "spread_n7"].set_index("policy").loc["random"]
    for algo, g in df[df.n == 7].groupby("algo"):
        g = g.reset_index(drop=True)
        for col, low in (("mean_min_dist", True), ("team_return", False), ("coverage", False)):
            for name, start in (("от 1-й точки", None), ("от случайной", rnd[col])):
                f95, late, rising = reach_95(g, col, low, start)
                print(f"  {algo} {col} ({name}): 95% к {f95 / 1e6:.2f} млн; прирост за "
                      f"последние 4 млн = {late:.1%} всего{' -> ЕЩЁ РАСТЁТ' if rising else ''}")  # fmt: skip
                if col == "mean_min_dist":
                    need.append((f95, rising))
    if any(r for _, r in need):
        print("  Кривые N=7 ещё растут: бюджет не выбираю.")
    else:
        budget = math.ceil(max(f for f, _ in need) / STEP) * STEP
        print(f"  Предложенный бюджет spread: {budget / 1e6:.0f} млн кадров")

    # Кривые.
    colors = {"ippo": "#1f77b4", "mappo": "#d62728"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row, n in enumerate((3, 7)):
        b = base[base.task == f"spread_n{n}"].set_index("policy")
        for ax, col in zip(axes[row], ("mean_min_dist", "coverage", "collisions"), strict=True):
            for (algo, seed), g in df[df.n == n].groupby(["algo", "seed"]):
                sm = g[col].rolling(SMOOTH, min_periods=1).mean()
                ax.plot(g.frames / 1e6, sm, color=colors[algo],
                        ls="-" if seed != 2 else "--", label=f"{algo} сид {seed}")  # fmt: skip
            for pol, ls in (("heuristic", ":"), ("random", "-.")):
                ax.axhline(b.loc[pol, col], color="gray", ls=ls, lw=1,
                           label="эвристика" if pol == "heuristic" else "случайная")  # fmt: skip
            if n == 3 and col == "mean_min_dist":
                ax.axhline(0.8, color="k", lw=0.8, ls=(0, (1, 3)), label="порог 0.8")
            if n == 3 and col == "coverage":
                ax.axhline(0.6, color="k", lw=0.8, ls=(0, (1, 3)), label="порог 0.6")
            if col == "mean_min_dist":
                ax.set_ylim(0, b.loc["random", col] * 1.3)
            ax.set_title(f"spread N={n}: {col}")
            ax.set_xlabel("кадры, млн")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=150)


if __name__ == "__main__":
    main()
