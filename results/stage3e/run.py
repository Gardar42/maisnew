"""Этап 3e: один вариант пробы spread N=3, сид 0, 12 млн кадров, чекпоинты каждые 1.98 млн.

    python results/stage3e/run.py builtin_mappo | rnorm_mappo | rnorm_ippo [кадры папка]

(кадры и папка — только для короткой проверки).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import torch
from benchmarl.experiment import Experiment

from marl.config import (
    RunSpec,
    build_algorithm_config,
    build_experiment_config,
    build_model_config,
)
from marl.probes import builtin_spread_task, reward_norm_task

OUT = Path(__file__).resolve().parent
FRAMES = 12_000_000
OVERRIDES = {"checkpoint_interval": 1_980_000, "keep_checkpoints_num": 20}
VARIANTS = {
    "builtin_mappo": ("mappo", builtin_spread_task),
    "rnorm_mappo": ("mappo", lambda: reward_norm_task("spread", n=3)),
    "rnorm_ippo": ("ippo", lambda: reward_norm_task("spread", n=3)),
}

if __name__ == "__main__":
    variant = sys.argv[1]
    algo, make = VARIANTS[variant]
    torch.set_num_threads(1)
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else FRAMES
    run_dir = (Path(sys.argv[3]) if len(sys.argv) > 3 else OUT) / variant
    if run_dir.exists():
        raise FileExistsError(run_dir)
    spec = RunSpec("spread", algo, 3, "none", 0, frames, {"n": 3})
    cfg = build_experiment_config(spec, run_dir)
    cfg = dataclasses.replace(cfg, **OVERRIDES)
    model = build_model_config()
    exp = Experiment(
        task=make(),
        algorithm_config=build_algorithm_config(algo),
        model_config=model,
        critic_model_config=model,
        seed=0,
        config=cfg,
    )
    print(f"{variant}: max_n_frames={cfg.max_n_frames}, train_device={cfg.train_device}")
    exp.run()
    print("DONE")
