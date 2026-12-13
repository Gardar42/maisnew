"""Этап 3i: spread N=5 (30 млн) и speaker_listener (20 млн), сид 0, IPPO и MAPPO.

Кривые — оценка при обучении (100 эпизодов каждые 2.004 млн, ``eval_metrics.csv``,
``phase=train``). Итоговая оценка — финальный чекпоинт, 100 эпизодов, батч VMAS с сидом 10000,
детерминированные действия.
speaker_listener: абляция ``intact`` / ``random`` (символ говорящего заменяется случайным), матрица
«цель × символ» (режим ``intact``), число используемых символов (доля > 1%), взаимная информация.
Точка 95%: первая точка кривой, начиная с которой до конца держится ≥ 95% прироста от первой точки
(6 тыс. кадров) до итогового уровня (среднее трёх последних точек); для справки — первая такая
точка.

    python results/stage3i/analyze.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_comm import mutual_information, symbol_target_counts  # noqa: E402

from marl.config import load_thresholds  # noqa: E402
from marl.evaluate import load_experiment, rollout, task_with_mode  # noqa: E402
from marl.metrics import episode_metrics  # noqa: E402

D = Path(__file__).resolve().parent
SEED = 10_000
ALGOS = ["ippo", "mappo"]
COLOR = {"ippo": "#257de0", "mappo": "#f47230"}
RUNS = {
    "spread": "spread_{a}_n5_none_s0",
    "speaker_listener": "speaker_listener_{a}_n2_builtin_s0",
}
CENTER = 0.605  # speaker_listener: «слушающий стоит в центре», final_dist (dev_notes § 11)


def run_dir(task: str, algo: str) -> Path:
    """Папка запуска."""
    return D / "runs" / RUNS[task].format(a=algo)


def curve(task: str, algo: str) -> pd.DataFrame:
    """Кривая оценки при обучении: среднее по 100 эпизодам в каждой точке."""
    e = pd.read_csv(run_dir(task, algo) / "eval_metrics.csv")
    e = e[(e.phase == "train") & (e.eval_comm == "intact")]
    if task == "spread":
        e = e.assign(all_covered=(e.coverage >= 1.0 - 1e-6).astype(float))
    return e.drop(columns=["eval_comm", "phase", "episode"]).groupby("frames").mean().reset_index()


def point95(c: pd.DataFrame, m: str, sustained: bool = True) -> float:
    """Кадры, где достигнуто 95% прироста от первой точки (6 тыс. кадров) до итогового уровня.

    ``sustained=False`` — первая такая точка; ``True`` — первая, начиная с которой уровень держится
    до конца обучения (основное определение: шумные кривые иначе дают ранний ложный выход).
    """
    start, final = c[m].iloc[0], c[m].iloc[-3:].mean()
    reached = ((c[m] - start) / (final - start) >= 0.95).to_numpy()
    if sustained:
        reached = np.flip(np.logical_and.accumulate(np.flip(reached)))
    return float(c.frames.iloc[reached.argmax()]) if reached.any() else float("nan")


def final_eval(task: str, algo: str) -> list[dict]:
    """Итоговая оценка финального чекпоинта (speaker_listener — intact и random)."""
    exp = load_experiment(run_dir(task, algo))
    th = load_thresholds(task)
    rows = []
    for mode in ["intact", "random"] if task == "speaker_listener" else ["intact"]:
        td = rollout(task_with_mode(exp.task, mode), exp.policy, 100, SEED)
        met = episode_metrics(task, td, **th)
        row = {"task": task, "algo": algo, "mode": mode, "frames": int(exp.total_frames)}
        row |= {k: float(v.float().mean()) for k, v in met.items()}
        if task == "spread":
            row["all_covered"] = float((met["coverage"] >= 1.0 - 1e-6).float().mean())
        if task == "speaker_listener" and mode == "intact":
            cnt = symbol_target_counts(task, td, 3)
            row["mi_bits"] = mutual_information(cnt)
            row["symbols_used"] = int((cnt.sum(0) > 0.01 * cnt.sum()).sum())
            row["matrix_goal_x_symbol"] = cnt.astype(int).tolist()
        rows.append(row)
        print(row, flush=True)
    return rows


def plot(curves: dict[tuple[str, str], pd.DataFrame]) -> None:
    """Кривые spread N=5 (4 метрики) и speaker_listener (2 метрики)."""
    panels = [("spread", "mean_min_dist", "spread N=5: сумма расстояний\nориентир → агент"),
              ("spread", "coverage", "spread N=5: покрытие"),
              ("spread", "all_covered", "spread N=5: доля «все покрыты»"),
              ("spread", "collisions", "spread N=5: столкновений за эпизод"),
              ("speaker_listener", "final_dist", "speaker_listener: final_dist"),
              ("speaker_listener", "success", "speaker_listener: успех")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (task, m, title) in zip(axes.flat, panels, strict=True):
        for a in ALGOS:
            c = curves[(task, a)]
            ax.plot(c.frames / 1e6, c[m], "o-", ms=3, color=COLOR[a], label=a.upper())
        if m == "final_dist":
            ax.axhline(CENTER, color="gray", ls=":", label="«в центре» 0.605")
        if m in ("coverage", "all_covered", "success"):
            ax.set_ylim(-0.03, 1.03)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("кадры, млн")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.text(0.99, 0.005, "сид 0; оценка 100 эпизодов каждые 2.004 млн кадров", ha="right",
             fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(D / "curves.png", dpi=150)


def main() -> None:
    """Кривые, точки 95%, итоговая оценка."""
    torch.set_num_threads(4)
    curves = {(t, a): curve(t, a) for t in RUNS for a in ALGOS}
    pd.concat([c.assign(task=t, algo=a) for (t, a), c in curves.items()]).to_csv(
        D / "curves.csv", index=False)
    plot(curves)
    for (t, a), c in curves.items():
        cols = (["mean_min_dist", "coverage", "all_covered", "collisions"] if t == "spread"
                else ["final_dist", "success", "team_return"])
        print(f"\n== {t} {a}\n" + c[["frames", *cols]].round(3).to_string(index=False))
        print("точка 95% (устойчиво), млн:", {m: point95(c, m) / 1e6 for m in cols})
        print("точка 95% (впервые), млн:", {m: point95(c, m, False) / 1e6 for m in cols})
    rows = [r for t in RUNS for a in ALGOS for r in final_eval(t, a)]
    pd.DataFrame(rows).to_csv(D / "final_eval.csv", index=False)
    np.set_printoptions(suppress=True)


if __name__ == "__main__":
    main()
