"""Графики из ``results/summary/*.csv`` → ``results/figures/*.png`` (150 dpi, подписи на русском).

Цвет — алгоритм (единый во всех графиках), стиль линии — режим связи.

Пример::

    python experiments/plots.py [--summary results/summary] [--out results/figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from marl.utils import RESULTS_DIR  # noqa: E402

ALGO_COLOR = {"ippo": "#257de0", "mappo": "#f47230"}
ALGO_LABEL = {"ippo": "IPPO", "mappo": "MAPPO"}
COMM_STYLE = {"none": "-", "learned": "--", "builtin": "-"}
COMM_LABEL = {"none": "без связи", "learned": "со связью", "builtin": ""}
MODE_LABEL = {"intact": "как при обучении", "random": "случайные", "zero": "нули"}
MODE_ALPHA = {"intact": 1.0, "random": 0.55, "zero": 0.25}
METRIC_LABEL = {
    "team_return": "награда команды за эпизод",
    "mean_min_dist": "сумма расстояний ориентир → агент",
    "coverage": "доля покрытых ориентиров",
    "collisions": "столкновений за эпизод",
    "catches": "поимок за эпизод",
    "predator_return": "награда хищников за эпизод",
    "prey_return": "награда жертвы за эпизод",
    "mean_dist_to_prey": "расстояние до жертвы",
    "final_dist": "итоговое расстояние до цели",
    "success": "доля успешных эпизодов",
    "sample_efficiency": "кадров до 90% прироста",
    "wall_time_s": "время обучения, с",
}
TASK_LABEL = {"spread": "spread", "tag": "tag", "speaker_listener": "speaker_listener",
              "reference": "reference"}  # fmt: skip
DPI = 150

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 2,
})  # fmt: skip


def _label(algo: str, comm: str) -> str:
    extra = COMM_LABEL.get(comm, "")
    return f"{ALGO_LABEL.get(algo, algo)}{', ' + extra if extra else ''}"


def _vs_n(ax: plt.Axes, s: pd.DataFrame, task: str, metric: str, mode: str = "intact") -> None:
    """Метрика от N: линия на (алгоритм, связь), полоса — 95% ДИ."""
    d = s[(s.task == task) & (s.metric == metric) & (s.eval_comm == mode)]
    for (algo, comm), g in d.groupby(["algo", "comm"]):
        g = g.sort_values("n")
        color = ALGO_COLOR.get(algo, "gray")
        ax.plot(g.n, g["mean"], COMM_STYLE.get(comm, "-"), color=color, marker="o",
                markersize=5, label=_label(algo, comm))  # fmt: skip
        ci = g["ci95"].fillna(0)
        ax.fill_between(g.n, g["mean"] - ci, g["mean"] + ci, color=color, alpha=0.15, lw=0)
    ax.set_xlabel("число агентов N" if task == "spread" else "число хищников N")
    ax.set_ylabel(METRIC_LABEL.get(metric, metric))
    ax.set_xticks(sorted(d.n.unique()))


def _save(fig: plt.Figure, out: Path, name: str) -> Path:
    fig.tight_layout()
    path = out / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_vs_n(s: pd.DataFrame, out: Path, task: str, metrics: list[str], name: str) -> Path:
    """Графики 1–2: метрики задачи от N."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6), squeeze=False)
    for ax, metric in zip(axes[0], metrics, strict=True):
        _vs_n(ax, s, task, metric)
        ax.set_title(f"{task}: {METRIC_LABEL.get(metric, metric)}")
    axes[0, 0].legend()
    return _save(fig, out, name)


def plot_learning_curves(lc: pd.DataFrame, out: Path) -> Path:
    """График 3: кривые обучения spread и tag при N = 3 и 7 (среднее ± std по сидам)."""
    panels = [("spread", "team_return"), ("tag", "predator_return")]
    ns = [3, 7]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
    for row, (task, metric) in enumerate(panels):
        for col, n in enumerate(ns):
            ax = axes[row, col]
            d = lc[(lc.task == task) & (lc.metric == metric) & (lc.n == n)]
            for (algo, comm), g in d.groupby(["algo", "comm"]):
                color = ALGO_COLOR.get(algo, "gray")
                x = g.frames / 1e6
                ax.plot(x, g["mean"], COMM_STYLE.get(comm, "-"), color=color,
                        label=_label(algo, comm))  # fmt: skip
                sd = g["std"].fillna(0)
                ax.fill_between(x, g["mean"] - sd, g["mean"] + sd, color=color, alpha=0.12, lw=0)
            ax.set_title(f"{task}, N = {n}")
            ax.set_xlabel("кадры, млн")
            ax.set_ylabel(METRIC_LABEL[metric])
            if d.empty:
                ax.text(0.5, 0.5, "нет данных", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.legend()
    return _save(fig, out, "learning_curves.png")


def _ablation_bars(ax: plt.Axes, d: pd.DataFrame, modes: list[str], xs: list) -> None:
    """Столбцы: группа = x (N), внутри — алгоритм × режим абляции; планки — 95% ДИ."""
    algos = [a for a in ALGO_COLOR if a in set(d.algo)]
    width = 0.8 / max(1, len(algos) * len(modes))
    for i, algo in enumerate(algos):
        for j, mode in enumerate(modes):
            g = d[(d.algo == algo) & (d.eval_comm == mode)].set_index("n").reindex(xs)
            pos = np.arange(len(xs)) - 0.4 + width * (i * len(modes) + j + 0.5)
            ax.bar(pos, g["mean"], width * 0.92, yerr=g["ci95"].fillna(0),
                   color=ALGO_COLOR[algo], alpha=MODE_ALPHA[mode], capsize=2,
                   edgecolor=ALGO_COLOR[algo], hatch="//" if mode == "zero" else None,
                   label=f"{ALGO_LABEL[algo]}: {MODE_LABEL[mode]}")  # fmt: skip
    ax.set_xticks(np.arange(len(xs)), [str(x) for x in xs])


def plot_ablation(s: pd.DataFrame, out: Path) -> Path:
    """График 4: абляция связи (spread learned). speaker_listener и reference в отчёт не входят."""
    panels = [("spread", "mean_min_dist", ["intact", "random", "zero"])]
    fig, axes = plt.subplots(1, 1, figsize=(6, 5), squeeze=False)
    for ax, (task, metric, modes) in zip(axes[0], panels, strict=True):
        comm = "learned" if task == "spread" else "builtin"
        d = s[(s.task == task) & (s.metric == metric) & (s.comm == comm)]
        xs = sorted(d.n.unique())
        _ablation_bars(ax, d, modes, xs)
        ax.set_xlabel("число агентов N")
        ax.set_ylabel(METRIC_LABEL[metric] + " (меньше — лучше)")
        ax.set_title(f"{task}: сообщения при оценке")
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    return _save(fig, out, "comm_ablation.png")


def plot_efficiency(s: pd.DataFrame, out: Path) -> Path:
    """График 5: ``sample_efficiency`` и ``wall_time_s`` от N (spread и tag)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
    for row, task in enumerate(["spread", "tag"]):
        for col, metric in enumerate(["sample_efficiency", "wall_time_s"]):
            _vs_n(axes[row, col], s, task, metric)
            axes[row, col].set_title(f"{task}: {METRIC_LABEL[metric]}")
        axes[row, 0].legend()
    return _save(fig, out, "efficiency_vs_n.png")


def make_plots(summary_dir: Path, out: Path) -> list[Path]:
    """Строит все графики из сводных таблиц."""
    s = pd.read_csv(summary_dir / "summary.csv")
    lc = pd.read_csv(summary_dir / "learning_curves.csv")
    out.mkdir(parents=True, exist_ok=True)
    return [
        plot_vs_n(s, out, "spread", ["mean_min_dist", "team_return", "coverage", "collisions"],
                  "spread_vs_n.png"),
        plot_vs_n(s, out, "tag", ["catches", "predator_return"], "tag_vs_n.png"),
        plot_learning_curves(lc, out),
        plot_ablation(s, out),
        plot_efficiency(s, out),
    ]  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    """Точка входа CLI."""
    p = argparse.ArgumentParser(description="Графики из results/summary/")
    p.add_argument("--summary", type=Path, default=RESULTS_DIR / "summary")
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "figures")
    args = p.parse_args(argv)
    for path in make_plots(args.summary, args.out):
        print(path)


if __name__ == "__main__":
    main()
