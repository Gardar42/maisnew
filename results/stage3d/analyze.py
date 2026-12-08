"""Этап 3d: spread N=3 (IPPO, MAPPO, MAPPO-AS × сиды 0–2, 30 млн) и speaker_listener (20 млн).

spread: каждый чекпоинт оценивается на 100 эпизодах (сид 0 IPPO/MAPPO — из ``results/stage3b``).
speaker_listener: финальный чекпоинт — final_dist, success, матрица «цель × символ», MI.
Выход: ``spread_checkpoints.csv``, ``speaker_listener.csv``, ``spread_curves.png``,
``speaker_listener_curves.png``.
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
ALGOS = ("ippo", "mappo", "mappo_as")


def eval_spread(run_dir: str, ckpt: str) -> dict:
    """Метрики spread одного чекпоинта (100 эпизодов, ``sanity.spread_eval``)."""
    import torch
    from sanity import spread_eval

    from marl.evaluate import load_experiment

    torch.set_num_threads(1)
    exp = load_experiment(Path(run_dir), Path(ckpt))
    return spread_eval(exp.task, exp.policy)


def eval_sl(run_dir: str) -> dict:
    """speaker_listener: метрики финального чекпоинта и матрица «цель × символ» (первые 50 шагов)."""
    import numpy as np
    import torch
    from sanity import listener_eval

    from marl.evaluate import load_experiment, run_episodes, scenario_of

    torch.set_num_threads(1)
    exp = load_experiment(Path(run_dir))
    m = listener_eval(exp.task, exp.policy)
    mat = np.zeros((3, 3))

    def on_step(t: int, env, td) -> None:
        if t < 50:
            sym = (td["speaker", "action"][:, 0] % 3).numpy()
            for g, s in zip(scenario_of(env).goal_idx.numpy(), sym, strict=True):
                mat[int(g), int(s)] += 1

    run_episodes(exp.task, exp.policy, 100, 10000, on_step)
    p = mat / mat.sum()
    pg, ps = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    m["mi_bits"] = float((p[nz] * np.log2(p[nz] / (pg @ ps)[nz])).sum())
    m["symbols_used"] = int((mat.sum(0) > 0.01 * mat.sum()).sum())
    m["matrix"] = mat.astype(int).tolist()
    return m


def last_scalar(run_dir: Path, name: str) -> float:
    """Последнее значение скаляра из CSV-логов BenchMARL."""
    return float(pd.read_csv(next(run_dir.rglob(name)), header=None).iloc[-1, 1])


def spread_runs() -> list[tuple[str, int, Path]]:
    """(алгоритм, сид, папка) всех прогонов spread N=3 на 30 млн."""
    runs = [(a, 0, ROOT / "results" / "stage3b" / f"spread_{a}_n3_none_s0") for a in ALGOS[:2]]
    for a in ALGOS:
        for s in (0, 1, 2):
            rd = OUT / f"spread_{a}_n3_none_s{s}"
            if rd.exists():
                runs.append((a, s, rd))
    return runs


def eval_reward_curve(run_dir: Path) -> pd.DataFrame:
    """Средняя награда оценки BenchMARL по кадрам (повторы после перезапуска — последнее значение)."""
    reward = next(run_dir.rglob("eval_reward_episode_reward_mean.csv"))
    frames = reward.parent / "counters_total_frames.csv"
    r = pd.read_csv(reward, header=None, names=["step", "reward"])
    f = pd.read_csv(frames, header=None, names=["step", "frames"])
    df = r.merge(f.drop_duplicates("step", keep="last"), on="step", how="left")
    return df.drop_duplicates("frames", keep="last").sort_values("frames")


def main() -> None:
    """Точка входа."""
    jobs = []
    for algo, seed, rd in spread_runs():
        for ck in rd.rglob("checkpoint_*.pt"):
            jobs.append((algo, seed, int(ck.stem.split("_")[1]), str(rd), str(ck)))
    sl_runs = [(a, OUT / f"speaker_listener_{a}_n2_builtin_s0") for a in ALGOS[:2]]

    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        sp = [(j, pool.submit(eval_spread, j[3], j[4])) for j in jobs]
        sl = [(a, rd, pool.submit(eval_sl, str(rd))) for a, rd in sl_runs]
        rows = [{"algo": j[0], "seed": j[1], "frames": j[2], **f.result()} for j, f in sp]
        sl_rows = []
        for algo, rd, f in sl:
            m = f.result()
            m["speaker_entropy"] = last_scalar(rd, "train_speaker_entropy.csv")
            m["listener_entropy"] = last_scalar(rd, "train_listener_entropy.csv")
            sl_rows.append({"algo": algo, **m})

    df = pd.DataFrame(rows).sort_values(["algo", "seed", "frames"])
    df.to_csv(OUT / "spread_checkpoints.csv", index=False)
    sl_df = pd.DataFrame(sl_rows)
    sl_df.to_csv(OUT / "speaker_listener.csv", index=False)

    import matplotlib.pyplot as plt

    colors = {"ippo": "#1f77b4", "mappo": "#d62728", "mappo_as": "#2ca02c"}
    styles = {0: "-", 1: "--", 2: ":"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for (algo, seed), g in df.groupby(["algo", "seed"]):
        kw = {"color": colors[algo], "ls": styles[seed], "label": f"{algo.upper()} сид {seed}"}
        axes[0].plot(g["frames"] / 1e6, g["mean_min_dist"], marker=".", **kw)
        axes[1].plot(g["frames"] / 1e6, g["coverage"], marker=".", **kw)
    for algo, seed, rd in spread_runs():
        c = eval_reward_curve(rd)
        axes[2].plot(c["frames"] / 1e6, c["reward"], color=colors[algo], ls=styles[seed], lw=1)
    axes[0].axhline(0.341, color="k", lw=0.8, ls="-.", label="эвристика")
    axes[0].axhline(1.929, color="gray", lw=0.8, ls="-.", label="случайная")
    titles = ("mean_min_dist (↓)", "coverage (↑)", "награда оценки BenchMARL")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_xlabel("кадры, млн")
        ax.set_title(f"spread N=3: {title}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "spread_curves.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    for algo, rd in sl_runs:
        c = eval_reward_curve(rd)
        ax.plot(c["frames"] / 1e6, c["reward"], color=colors[algo], label=algo.upper())
    ax.axhline(-121.0, color="k", lw=0.8, ls="-.", label="слушающий в центре")
    ax.axhline(-41.1, color="gray", lw=0.8, ls="-.", label="оракул")
    ax.set_xlabel("кадры, млн")
    ax.set_title("speaker_listener: награда оценки BenchMARL")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "speaker_listener_curves.png", dpi=150)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        last = df[df["frames"] == df.groupby(["algo", "seed"])["frames"].transform("max")]
        print(last.round(3).to_string(index=False))
        print(sl_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
