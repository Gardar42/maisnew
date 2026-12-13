"""Анализ выработанного языка: матрица «символ × цель» и взаимная информация (биты).

* speaker_listener: символ говорящего × целевой ориентир;
* spread (learned, N = 3): символ агента × ближайший к нему ориентир.

Для каждого запуска (сида) — 100 эпизодов детерминированной политики. Результат:
``results/summary/comm_mi.csv`` (MI и число используемых символов по сидам) и тепловые
карты ``results/figures/comm_<task>_<algo>.png`` (матрица, суммированная по сидам).

Пример::

    python experiments/analyze_comm.py [--runs results/runs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from marl.metrics import spread_positions  # noqa: E402
from marl.utils import RESULTS_DIR  # noqa: E402

# Анализируется spread learned. speaker_listener вернулся в сетку (dev_notes § 23), но в этот
# сводный анализ пока не включён: его разбор (symbol_target_counts) есть, цели задаются в TARGETS.
TARGETS = {"spread": "learned"}


def mutual_information(counts: np.ndarray) -> float:
    """Взаимная информация (биты) по матрице совместных частот."""
    p = counts / counts.sum()
    outer = p.sum(1, keepdims=True) @ p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / outer[nz])).sum())


def symbol_target_counts(task: str, td, vocab: int) -> np.ndarray:
    """Матрица частот ``[цель, символ]`` по роллауту ``[envs, steps]``."""
    if task == "speaker_listener":
        from marl.metrics import SPEAKER_LISTENER_COLORS, goal_from_color

        color = td.get(("speaker", "observation"))[..., 0, :]
        target = goal_from_color(color, SPEAKER_LISTENER_COLORS)  # [E, T]
        symbol = td.get(("speaker", "action"))[..., 0] % vocab
    else:
        obs = td.get(("agents", "observation"))  # до шага: позиция, в которой выбран символ
        agents, landmarks = spread_positions(obs)
        target = torch.cdist(agents, landmarks).argmin(-1)  # [E, T, N]
        symbol = td.get(("agents", "action")) % vocab
    counts = np.zeros((3 if task == "speaker_listener" else agents.shape[-2], vocab))
    np.add.at(counts, (target.flatten().numpy(), symbol.flatten().numpy()), 1)
    return counts


def analyze(runs_dir: Path, summary_dir: Path, fig_dir: Path) -> pd.DataFrame:
    """Считает MI по всем подходящим запускам и строит тепловые карты."""
    from marl.evaluate import load_experiment, rollout

    rows, pooled = [], {}
    for info_path in sorted(Path(runs_dir).glob("*/run_info.json")):
        info = json.loads(info_path.read_text(encoding="utf-8"))
        task = info["task"]
        if TARGETS.get(task) != info["comm"] or (task == "spread" and info["n"] != 3):
            continue
        exp = load_experiment(info_path.parent)
        vocab = 3 if task == "speaker_listener" else int(exp.task.config["comm_vocab"])
        counts = symbol_target_counts(task, rollout(exp.task, exp.policy), vocab)
        rows.append({"task": task, "algo": info["algo"], "n": info["n"], "seed": info["seed"],
                     "mi_bits": mutual_information(counts),
                     "max_bits": float(np.log2(min(counts.shape))),
                     "symbols_used": int((counts.sum(0) > 0.01 * counts.sum()).sum()),
                     })  # fmt: skip
        key = (task, info["algo"])
        pooled[key] = pooled.get(key, 0) + counts
    df = pd.DataFrame(rows)
    summary_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_dir / "comm_mi.csv", index=False)
    for (task, algo), counts in pooled.items():
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        freq = counts / counts.sum(1, keepdims=True).clip(min=1)
        im = ax.imshow(freq, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(freq):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else "#191919")  # fmt: skip
        ax.set_xlabel("символ")
        ax.set_ylabel("целевой ориентир" if task == "speaker_listener" else "ближайший ориентир")
        mi = df[(df.task == task) & (df.algo == algo)].mi_bits.mean()
        ax.set_title(
            f"{task}, {algo.upper()}: P(символ | цель)\nMI = {mi:.2f} бит (среднее по сидам)"
        )
        ax.set_xticks(range(counts.shape[1]))
        ax.set_yticks(range(counts.shape[0]))
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(fig_dir / f"comm_{task}_{algo}.png", dpi=150)
        plt.close(fig)
    return df


def main(argv: list[str] | None = None) -> None:
    """Точка входа CLI."""
    p = argparse.ArgumentParser(description="MI «символ × цель» для каналов связи")
    p.add_argument("--runs", type=Path, default=RESULTS_DIR / "runs")
    p.add_argument("--summary", type=Path, default=RESULTS_DIR / "summary")
    p.add_argument("--figures", type=Path, default=RESULTS_DIR / "figures")
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    df = analyze(args.runs, args.summary, args.figures)
    print(df.to_string(index=False) if not df.empty else "Нет подходящих запусков")


if __name__ == "__main__":
    main()
