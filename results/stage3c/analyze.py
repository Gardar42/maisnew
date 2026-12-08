"""Этап 3c: анализ пробы entropy_coef (0.01 — stage3b, 0.03 и 0.05 — stage3c).

spread N=3: каждый чекпоинт оценивается на 100 эпизодах (mean_min_dist, coverage, ...).
speaker_listener: финальный чекпоинт — final_dist, success, матрица «цель × символ», MI,
энтропия говорящего и слушающего из логов обучения.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
OUT = Path(__file__).resolve().parent
SOURCES = {
    0.01: ROOT / "results" / "stage3b",
    0.03: OUT / "ent0.03",
    0.05: OUT / "ent0.05",
}


def eval_spread(run_dir: str, ckpt: str) -> dict:
    """Метрики spread для одного чекпоинта."""
    torch.set_num_threads(1)
    from sanity import spread_eval

    from marl.evaluate import load_experiment

    exp = load_experiment(Path(run_dir), Path(ckpt))
    return spread_eval(exp.task, exp.policy)


def eval_sl(run_dir: str) -> dict:
    """Метрики speaker_listener и матрица «цель × символ» (первые 50 шагов)."""
    torch.set_num_threads(1)
    from sanity import listener_eval

    from marl.evaluate import load_experiment, run_episodes, scenario_of

    exp = load_experiment(Path(run_dir))
    m = listener_eval(exp.task, exp.policy)
    mat = np.zeros((3, 3))

    def on_step(t: int, env, td) -> None:
        if t >= 50:
            return
        sc = scenario_of(env)
        sym = (td["speaker", "action"][:, 0] % 3).numpy()
        for g, s in zip(sc.goal_idx.numpy(), sym, strict=True):
            mat[int(g), int(s)] += 1

    run_episodes(exp.task, exp.policy, 100, 10000, on_step)
    p = mat / mat.sum()
    pg, ps = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = float((p[nz] * np.log2(p[nz] / (pg @ ps)[nz])).sum())
    m["mi_bits"] = mi
    m["symbols_used"] = int((mat.sum(0) > 0.01 * mat.sum()).sum())
    m["matrix"] = mat.astype(int).tolist()
    return m


def last_scalar(run_dir: Path, name: str) -> float:
    """Последнее значение скаляра из CSV-логов BenchMARL."""
    f = next(run_dir.rglob(name))
    return float(pd.read_csv(f, header=None).iloc[-1, 1])


def main() -> None:
    """Точка входа."""
    jobs, sl_jobs = [], []
    for ent, src in SOURCES.items():
        for algo in ("ippo", "mappo"):
            rd = src / f"spread_{algo}_n3_none_s0"
            for ck in rd.rglob("checkpoint_*.pt"):
                frames = int(ck.stem.split("_")[1])
                jobs.append((ent, algo, frames, str(rd), str(ck)))
            sl_jobs.append((ent, algo, str(src / f"speaker_listener_{algo}_n2_builtin_s0")))

    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        sp = [(j, pool.submit(eval_spread, j[3], j[4])) for j in jobs]
        sl = [(j, pool.submit(eval_sl, j[2])) for j in sl_jobs]
        rows = [
            {"entropy_coef": j[0], "algo": j[1], "frames": j[2], **f.result()} for j, f in sp
        ]
        sl_rows = []
        for (ent, algo, rd), f in sl:
            m = f.result()
            m["speaker_entropy"] = last_scalar(Path(rd), "train_speaker_entropy.csv")
            m["listener_entropy"] = last_scalar(Path(rd), "train_listener_entropy.csv")
            sl_rows.append({"entropy_coef": ent, "algo": algo, **m})

    df = pd.DataFrame(rows).sort_values(["entropy_coef", "algo", "frames"])
    df.to_csv(OUT / "spread_checkpoints.csv", index=False)
    sl_df = pd.DataFrame(sl_rows)
    sl_df.to_csv(OUT / "speaker_listener.csv", index=False)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for (ent, algo), g in df.groupby(["entropy_coef", "algo"]):
        ls = "-" if algo == "mappo" else "--"
        for ax, col in zip(axes, ("mean_min_dist", "coverage"), strict=True):
            ax.plot(g["frames"] / 1e6, g[col], ls, marker=".", label=f"{algo.upper()} ent={ent}")
    for ax, col in zip(axes, ("mean_min_dist", "coverage"), strict=True):
        ax.set_xlabel("кадры, млн")
        ax.set_title(f"spread N=3: {col}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "spread_entropy.png", dpi=150)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))
        print(sl_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
