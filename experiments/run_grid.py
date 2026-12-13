"""Прогон сетки экспериментов: обучение + итоговая оценка (с абляциями) в параллельных процессах.

Пример::

    python experiments/run_grid.py --grid configs/grid.yaml --profile smoke --workers 2
    python experiments/run_grid.py --profile full --shard 0/3 --dry-run

Готовые запуски (в ``eval_metrics.csv`` есть итоговые строки для всех режимов оценки)
пропускаются; недоученный запуск (нет ``run_info.json``) обучается заново. Ошибка одного
запуска пишется в ``results/failed.csv`` и не останавливает прогон.
"""

from __future__ import annotations

import argparse
import csv
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pandas as pd

from marl.config import load_yaml
from marl.tasks import TWO_AGENT_TASKS
from marl.utils import CONFIG_DIR, PROJECT_ROOT, RESULTS_DIR, make_run_id

FAILED_CSV = RESULTS_DIR / "failed.csv"


@dataclass(frozen=True)
class Job:
    """Один запуск сетки."""

    experiment: str
    task: str
    algo: str
    n: int
    comm: str
    seed: int
    frames: int | None
    eval_modes: tuple[str, ...]

    @property
    def run_id(self) -> str:
        """Идентификатор запуска."""
        return make_run_id(self.task, self.algo, self.n, self.comm, self.seed)


def build_jobs(grid: dict[str, Any], profile: str) -> list[Job]:
    """Список запусков профиля в детерминированном порядке."""
    prof = grid["profiles"][profile]
    jobs = []
    for name, exp in grid["experiments"].items():
        ns = exp["n"]
        frames = prof["frames"] if prof.get("frames") is not None else exp.get("frames")
        if "n" in prof and exp["task"] not in TWO_AGENT_TASKS:
            ns = [n for n in ns if n in prof["n"]]
        for algo in exp["algos"]:
            for n in ns:
                for comm in exp["comm"]:
                    for seed in prof["seeds"]:
                        modes = tuple(grid["eval_modes"][comm])
                        jobs.append(Job(name, exp["task"], algo, n, comm, seed, frames, modes))
    return jobs


def shard(jobs: list[Job], spec: str | None) -> list[Job]:
    """Часть ``i/k`` списка (каждый k-й, начиная с i): шарды не пересекаются."""
    if not spec:
        return jobs
    i, k = (int(x) for x in spec.split("/"))
    if not 0 <= i < k:
        raise ValueError(f"Некорректный шард {spec!r}")
    return jobs[i::k]


def done_modes(run_dir: Path) -> set[str]:
    """Режимы, для которых уже есть итоговая оценка."""
    path = run_dir / "eval_metrics.csv"
    if not (run_dir / "run_info.json").exists() or not path.exists():
        return set()
    df = pd.read_csv(path, usecols=["eval_comm", "phase"])
    return set(df.loc[df["phase"] == "final", "eval_comm"])


def run_job(job: Job, runs_dir: str, overrides: list[str], threads: int) -> str:
    """Обучает (если нужно) и оценивает один запуск; выполняется в отдельном процессе."""
    import torch

    from marl.config import build_run_spec, parse_overrides
    from marl.evaluate import evaluate_run
    from marl.train import train

    torch.set_num_threads(threads)
    run_dir = Path(runs_dir) / job.run_id
    if not (run_dir / "run_info.json").exists():
        n = None if job.task in TWO_AGENT_TASKS else job.n
        spec = build_run_spec(job.task, job.algo, job.seed, n, job.comm, job.frames)
        train(spec, Path(runs_dir), parse_overrides(overrides), force=True)
    for mode in job.eval_modes:
        if mode not in done_modes(run_dir):
            evaluate_run(run_dir, mode)
    return job.run_id


def record_failure(job: Job, error: str) -> None:
    """Дописывает ошибку в ``results/failed.csv``."""
    FAILED_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not FAILED_CSV.exists()
    with FAILED_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "run_id", "error"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), job.run_id, error])


def main(argv: list[str] | None = None) -> None:
    """Точка входа CLI."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--grid", type=Path, default=CONFIG_DIR / "grid.yaml")
    p.add_argument("--profile", default="full", choices=["full", "smoke"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=1, help="torch-потоков на процесс")
    p.add_argument("--shard", default=None, help="i/k — часть сетки для одного ПК")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    grid = load_yaml(args.grid)
    prof = grid["profiles"][args.profile]
    runs_dir = (PROJECT_ROOT / prof["runs_dir"]).resolve()
    jobs = shard(build_jobs(grid, args.profile), args.shard)
    todo = [j for j in jobs if done_modes(runs_dir / j.run_id) != set(j.eval_modes)]
    print(f"Профиль {args.profile}, шард {args.shard or 'все'}: запусков {len(jobs)}, "
          f"осталось {len(todo)}, папка {runs_dir}")  # fmt: skip
    if args.dry_run:
        for j in jobs:
            print(f"  {j.experiment} {j.run_id}{'' if j in todo else '  [готов]'}")
        return

    runs_dir.mkdir(parents=True, exist_ok=True)
    overrides = list(prof.get("overrides") or [])
    start = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = {
            pool.submit(run_job, j, str(runs_dir), overrides, args.threads): j for j in todo
        }
        for i, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                fut.result()
                status = "готов"
            except Exception:  # noqa: BLE001 — падение одного запуска не роняет прогон
                record_failure(job, traceback.format_exc(limit=3).replace("\n", " | "))
                status = "ОШИБКА (results/failed.csv)"
            print(f"[{i}/{len(todo)}] {job.run_id}: {status}, {time.time() - start:.0f} с",
                  flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
