"""CLI обучения одного запуска через Python API BenchMARL.

Пример::

    python -m marl.train --task spread --algo mappo --n 5 --seed 3 [--frames 2000000]

Результат пишется в ``results/runs/<run_id>/``: папка эксперимента BenchMARL
(CSV-логи, ``config.pkl``, финальный чекпоинт) и ``run_info.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from benchmarl.experiment import Experiment
from benchmarl.experiment.callback import Callback

from marl.config import (
    ALGORITHMS,
    RunSpec,
    build_algorithm_config,
    build_experiment_config,
    build_model_config,
    build_run_spec,
    build_task,
    load_thresholds,
    parse_overrides,
    split_overrides,
)
from marl.metrics import EVAL_METRICS_FILE, EvalMetricsCallback
from marl.tasks import TASK_NAMES
from marl.utils import RUNS_DIR, find_benchmarl_folder, find_checkpoint


def build_experiment(
    spec: RunSpec,
    run_dir: Path,
    overrides: dict[str, Any] | None = None,
    callbacks: list[Callback] | None = None,
) -> Experiment:
    """Собирает ``Experiment`` BenchMARL: задача + алгоритм + модель + сид + конфиг.

    Args:
        spec: описание запуска.
        run_dir: папка запуска (``save_folder`` BenchMARL).
        overrides: переопределения (``key`` — эксперимент, ``algo.key`` — алгоритм).
        callbacks: колбэки BenchMARL.

    Returns:
        Готовый к ``run()`` эксперимент.
    """
    exp_over, algo_over = split_overrides(overrides or {})
    model = build_model_config()
    return Experiment(
        task=build_task(spec),
        algorithm_config=build_algorithm_config(spec.algo, algo_over),
        model_config=model,
        critic_model_config=model,
        seed=spec.seed,
        config=build_experiment_config(spec, run_dir, exp_over),
        callbacks=callbacks,
    )


def train(
    spec: RunSpec,
    runs_dir: Path = RUNS_DIR,
    overrides: dict[str, Any] | None = None,
    force: bool = False,
) -> Path:
    """Обучает один запуск и сохраняет ``run_info.json``.

    Args:
        spec: описание запуска.
        runs_dir: корневая папка запусков.
        overrides: переопределения конфигов.
        force: удалить существующую папку запуска и обучить заново.

    Returns:
        Папка запуска.
    """
    run_dir = Path(runs_dir).resolve() / spec.run_id
    if run_dir.exists():
        if not force:
            raise FileExistsError(f"{run_dir} уже существует (используйте --force)")
        shutil.rmtree(run_dir)
    callback = EvalMetricsCallback(
        spec.task, run_dir / EVAL_METRICS_FILE, load_thresholds(spec.task)
    )
    experiment = build_experiment(spec, run_dir, overrides, callbacks=[callback])
    threads = torch.get_num_threads()
    start = time.time()
    experiment.run()
    wall_time = time.time() - start
    info = {
        **dataclasses.asdict(spec),
        "run_id": spec.run_id,
        "frames_effective": experiment.config.max_n_frames,
        "overrides": overrides or {},
        "wall_time_s": wall_time,
        "experiment_folder": find_benchmarl_folder(run_dir).name,
        "checkpoint": str(find_checkpoint(run_dir).relative_to(run_dir)),
        "torch_threads": threads,
    }
    (run_dir / "run_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов CLI."""
    p = argparse.ArgumentParser(description="Обучение одного запуска (BenchMARL)")
    p.add_argument("--task", required=True, choices=TASK_NAMES)
    p.add_argument("--algo", required=True, choices=list(ALGORITHMS))
    p.add_argument("--n", type=int, default=None, help="число агентов/хищников")
    p.add_argument("--comm", default=None, help="none | learned | builtin (по умолчанию из YAML)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=None, help="бюджет кадров (иначе из YAML)")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="переопределения")
    p.add_argument("--threads", type=int, default=1, help="torch.set_num_threads")
    p.add_argument("--force", action="store_true", help="перезаписать существующий запуск")
    return p


def main(argv: list[str] | None = None) -> None:
    """Точка входа CLI."""
    args = build_parser().parse_args(argv)
    torch.set_num_threads(args.threads)
    spec = build_run_spec(args.task, args.algo, args.seed, args.n, args.comm, args.frames)
    run_dir = train(spec, args.runs_dir, parse_overrides(args.set), force=args.force)
    print(f"Готово: {run_dir}")


if __name__ == "__main__":
    main()
