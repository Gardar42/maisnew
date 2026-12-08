"""Агрегирование результатов запусков в ``results/summary/``.

* ``summary.csv`` — для каждой конфигурации (задача, алгоритм, N, связь) и режима оценки
  ``eval_comm``: среднее по сидам (сначала среднее по 100 эпизодам внутри сида), std,
  95% ДИ по t-распределению, число сидов. Метрики обучения ``sample_efficiency`` и
  ``wall_time_s`` — там же (``eval_comm = intact``).
* ``tests.csv`` — тест Манна–Уитни (двусторонний) по сидам: IPPO vs MAPPO и none vs learned.
* ``learning_curves.csv`` — кривые по оценкам во время обучения (``phase=train``) на общей
  сетке кадров: среднее и std по сидам.

Пример::

    python experiments/aggregate.py [--runs results/runs] [--out results/summary]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from marl.metrics import METRIC_NAMES
from marl.utils import RESULTS_DIR

KEYS = ["task", "algo", "n", "comm"]
# Награда, по которой считается кривая обучения и sample_efficiency.
REWARD_METRIC = {"spread": "team_return", "tag": "predator_return",
                 "speaker_listener": "team_return", "reference": "team_return"}  # fmt: skip
CURVE_POINTS = 50
SMOOTH_WINDOW = 5


def load_runs(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читает все запуски: строки ``eval_metrics.csv`` (с ключами) и ``run_info.json``."""
    frames, infos = [], []
    for info_path in sorted(Path(runs_dir).glob("*/run_info.json")):
        info = json.loads(info_path.read_text(encoding="utf-8"))
        csv = info_path.parent / "eval_metrics.csv"
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        for k in [*KEYS, "seed"]:
            df[k] = info[k]
        frames.append(df)
        infos.append({k: info[k] for k in [*KEYS, "seed", "wall_time_s"]})
    if not frames:
        raise FileNotFoundError(f"В {runs_dir} нет запусков с eval_metrics.csv")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(infos)


def ci95(values: np.ndarray) -> float:
    """Полуширина 95% доверительного интервала среднего по t-распределению."""
    n = len(values)
    if n < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n))


def per_seed_final(rows: pd.DataFrame) -> pd.DataFrame:
    """Итоговая оценка: среднее по эпизодам внутри сида, длинный формат ``metric, value``."""
    final = rows[rows["phase"] == "final"]
    out = []
    for task, g in final.groupby("task"):
        metrics = [m for m in METRIC_NAMES[task] if m in g]
        seed_means = g.groupby([*KEYS, "eval_comm", "seed"])[metrics].mean().reset_index()
        out.append(seed_means.melt([*KEYS, "eval_comm", "seed"], metrics, "metric", "value"))
    return pd.concat(out, ignore_index=True)


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Среднее, std, 95% ДИ и число сидов по каждой конфигурации, режиму и метрике."""
    group = per_seed.groupby([*KEYS, "eval_comm", "metric"])["value"]
    return group.agg(
        mean="mean",
        std=lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
        ci95=lambda v: ci95(v.to_numpy()),
        n_seeds="count",
    ).reset_index()


def smooth(y: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Скользящее среднее (по прошлым точкам) для кривой награды."""
    return pd.Series(y).rolling(window, min_periods=1).mean().to_numpy()


def sample_efficiency(frames: np.ndarray, reward: np.ndarray) -> float:
    """Кадры до 90% итогового прироста сглаженной награды."""
    s = smooth(reward)
    gain = s[-1] - s[0]
    if gain <= 0:
        return float("nan")
    return float(frames[np.argmax(s >= s[0] + 0.9 * gain)])


def train_curves(rows: pd.DataFrame) -> pd.DataFrame:
    """Кривые обучения по сидам: средние по эпизодам метрики на каждой оценке."""
    train = rows[rows["phase"] == "train"]
    out = []
    for task, g in train.groupby("task"):
        metrics = [m for m in METRIC_NAMES[task] if m in g]
        means = g.groupby([*KEYS, "seed", "frames"])[metrics].mean().reset_index()
        out.append(means.melt([*KEYS, "seed", "frames"], metrics, "metric", "value"))
    return pd.concat(out, ignore_index=True)


def learning_curves(curves: pd.DataFrame, points: int = CURVE_POINTS) -> pd.DataFrame:
    """Интерполяция кривых сидов на общую сетку кадров, среднее и std по сидам."""
    out = []
    for key, g in curves.groupby([*KEYS, "metric"]):
        max_common = g.groupby("seed")["frames"].max().min()
        grid = np.linspace(g["frames"].min(), max_common, points)
        ys = np.stack([np.interp(grid, s["frames"], s["value"])
                       for _, s in g.sort_values("frames").groupby("seed")])  # fmt: skip
        sd = ys.std(0, ddof=1) if len(ys) > 1 else np.full(points, np.nan)
        out.append(pd.DataFrame({**dict(zip([*KEYS, "metric"], key, strict=True)),
                                 "frames": grid, "mean": ys.mean(0), "std": sd,
                                 "n_seeds": len(ys)}))  # fmt: skip
    return pd.concat(out, ignore_index=True)


def training_metrics(curves: pd.DataFrame, infos: pd.DataFrame) -> pd.DataFrame:
    """``sample_efficiency`` и ``wall_time_s`` по сидам (длинный формат, ``eval_comm=intact``)."""
    rows = []
    for key, g in curves.groupby([*KEYS, "seed"]):
        task = key[0]
        r = g[g["metric"] == REWARD_METRIC[task]].sort_values("frames")
        value = sample_efficiency(r["frames"].to_numpy(), r["value"].to_numpy())
        keys = dict(zip([*KEYS, "seed"], key, strict=True))
        rows.append({**keys, "metric": "sample_efficiency", "value": value})
    wall = infos.rename(columns={"wall_time_s": "value"}).assign(metric="wall_time_s")
    out = pd.concat([pd.DataFrame(rows), wall], ignore_index=True)
    return out.assign(eval_comm="intact")


def mann_whitney(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Сравнения IPPO vs MAPPO (в каждой точке) и none vs learned (spread)."""
    rows = []

    def test(a: pd.Series, b: pd.Series, **info: object) -> None:
        if len(a) < 2 or len(b) < 2:
            return
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        rows.append({**info, "mean_a": a.mean(), "mean_b": b.mean(), "n_a": len(a),
                     "n_b": len(b), "p_value": float(p)})  # fmt: skip

    for (task, n, comm, mode, metric), g in per_seed.groupby(
        ["task", "n", "comm", "eval_comm", "metric"]
    ):
        a, b = g[g["algo"] == "ippo"]["value"], g[g["algo"] == "mappo"]["value"]
        test(a, b, comparison="ippo_vs_mappo", task=task, n=n, group=comm,
             eval_comm=mode, metric=metric)  # fmt: skip
    spread = per_seed[(per_seed["task"] == "spread") & (per_seed["eval_comm"] == "intact")]
    for (algo, n, metric), g in spread.groupby(["algo", "n", "metric"]):
        a, b = g[g["comm"] == "none"]["value"], g[g["comm"] == "learned"]["value"]
        test(a, b, comparison="none_vs_learned", task="spread", n=n, group=algo,
             eval_comm="intact", metric=metric)  # fmt: skip
    return pd.DataFrame(rows)


def aggregate(runs_dir: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    """Строит все сводные таблицы и пишет их в ``out_dir``."""
    rows, infos = load_runs(runs_dir)
    per_seed = per_seed_final(rows)
    curves = train_curves(rows)
    per_seed_all = pd.concat([per_seed, training_metrics(curves, infos)], ignore_index=True)
    result = {
        "summary": summarize(per_seed_all),
        "tests": mann_whitney(per_seed_all),
        "learning_curves": learning_curves(curves),
        "per_seed": per_seed_all,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in result.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    return result


def main(argv: list[str] | None = None) -> None:
    """Точка входа CLI."""
    p = argparse.ArgumentParser(description="Агрегирование результатов в results/summary/")
    p.add_argument("--runs", type=Path, default=RESULTS_DIR / "runs")
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "summary")
    args = p.parse_args(argv)
    res = aggregate(args.runs, args.out)
    print(f"Готово: {args.out} (строк сводки: {len(res['summary'])}, "
          f"тестов: {len(res['tests'])})")  # fmt: skip


if __name__ == "__main__":
    main()
