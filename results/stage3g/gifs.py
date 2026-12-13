"""GIF (среда 0, весь эпизод) и мозаика финальных кадров (6 сред, шаг 100) прогонов spread и tag.

    python results/stage3g/gifs.py

Финальные чекпоинты из ``runs/``; детерминированные действия, сид батча 20000 (как в демо).
Выход: ``<run_id>.gif`` и ``<run_id>_final.png``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

OUT = Path(__file__).resolve().parent
ENVS, SEED = 6, 20_000


def make(run_dir: str) -> str:
    """GIF и мозаика одного прогона (отдельный процесс)."""
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np
    import torch

    from marl.demo import render_frame
    from marl.evaluate import load_experiment, run_episodes, scenario_of
    from marl.tasks import make_task

    torch.set_num_threads(1)
    run = Path(run_dir)
    task, _, n_str, _, _ = run.name.split("_")
    n = int(n_str[1:])
    exp = load_experiment(run)
    frames: list[np.ndarray] = []
    final: list[np.ndarray] = []

    def on_step(t: int, env, td) -> None:  # noqa: ANN001
        world = scenario_of(env).world
        frames.append(render_frame(world, 0, title=f"{run.name}  шаг {t + 1}"))
        if t == 99:
            final.extend(render_frame(world, i, title=f"среда {i}, шаг 100") for i in range(ENVS))

    run_episodes(make_task(task, n=n), exp.policy, ENVS, SEED, on_step)
    imageio.mimsave(OUT / f"{run.name}.gif", frames, duration=0.1, loop=0)
    rows = [np.concatenate(final[i : i + 3], axis=1) for i in (0, 3)]
    imageio.imwrite(OUT / f"{run.name}_final.png", np.concatenate(rows, axis=0))
    return run.name


if __name__ == "__main__":
    runs = sorted(
        str(p)
        for p in (OUT / "runs").iterdir()
        if (p / "run_info.json").exists() and not (OUT / f"{p.name}.gif").exists()
    )
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for name in pool.map(make, runs):
            print("готово:", name)
