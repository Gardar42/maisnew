"""Этап 3e: оценка чекпоинтов вариантов (100 эпизодов, сиды 10000+) и сравнение с базой.

База — сид 0 без изменений (``results/stage3b``, оценки чекпоинтов из ``results/stage3d/
spread_checkpoints.csv`` той же функцией ``sanity.spread_eval``). Варианты встроенной задачи
оцениваются на нашей задаче spread (тот же сценарий ``simple_spread`` и та же раскладка
наблюдений; ключ ``state`` политика не читает).
Выход: ``checkpoints.csv``, ``curves.png``; правило решения печатается в конце.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
OUT = Path(__file__).resolve().parent
VARIANTS = {"builtin_mappo": "mappo", "rnorm_mappo": "mappo", "rnorm_ippo": "ippo"}
BASE_LIMIT = 12_000_000


def eval_ckpt(run_dir: str, ckpt: str) -> dict:
    """Метрики spread одного чекпоинта на нашей задаче spread N=3."""
    import torch
    from sanity import spread_eval

    from marl.evaluate import load_experiment
    from marl.tasks import make_task

    torch.set_num_threads(1)
    exp = load_experiment(Path(run_dir), Path(ckpt))
    return spread_eval(make_task("spread", n=3), exp.policy)


def main() -> None:
    """Точка входа."""
    jobs = []
    for v in VARIANTS:
        for ck in (OUT / v).rglob("checkpoint_*.pt"):
            jobs.append((v, int(ck.stem.split("_")[1]), str(OUT / v), str(ck)))
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        futs = [(j, pool.submit(eval_ckpt, j[2], j[3])) for j in jobs]
        rows = [{"variant": j[0], "algo": VARIANTS[j[0]], "frames": j[1], **f.result()}
                for j, f in futs]  # fmt: skip
    base = pd.read_csv(ROOT / "results" / "stage3d" / "spread_checkpoints.csv")
    base = base[(base.seed == 0) & base.algo.isin(["ippo", "mappo"])]
    base = base[base.frames <= BASE_LIMIT].drop(columns="seed")
    base.insert(0, "variant", "base_" + base.algo)
    df = pd.concat([pd.DataFrame(rows), base]).sort_values(["variant", "frames"])
    df.to_csv(OUT / "checkpoints.csv", index=False)

    import matplotlib.pyplot as plt

    style = {"base_mappo": ("#d62728", "-"), "builtin_mappo": ("#ff7f0e", "--"),
             "rnorm_mappo": ("#9467bd", "-."), "base_ippo": ("#1f77b4", "-"),
             "rnorm_ippo": ("#17becf", "-.")}  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for v, g in df.groupby("variant"):
        c, ls = style[v]
        for ax, col in zip(axes, ("mean_min_dist", "coverage"), strict=True):
            ax.plot(g.frames / 1e6, g[col], ls, color=c, marker=".", label=v)
    axes[0].axhline(0.8, color="k", lw=0.8, ls=":", label="порог 0.8")
    axes[1].axhline(0.6, color="k", lw=0.8, ls=":", label="порог 0.6")
    for ax, col in zip(axes, ("mean_min_dist (↓)", "coverage (↑)"), strict=True):
        ax.set_xlabel("кадры, млн")
        ax.set_title(f"spread N=3, сид 0: {col}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=150)

    last = df[df.frames == df.groupby("variant").frames.transform("max")]
    with pd.option_context("display.width", 200):
        print(last.round(3).to_string(index=False))
    for _, r in last[last.algo == "mappo"].iterrows():
        ok = r.mean_min_dist <= 0.8 or r.coverage >= 0.6
        print(f"{r.variant}: {'ВЫШЕЛ из тупика' if ok else 'не вышел'} "
              f"(mean_min_dist={r.mean_min_dist:.3f}, coverage={r.coverage:.2f})")  # fmt: skip


if __name__ == "__main__":
    main()
