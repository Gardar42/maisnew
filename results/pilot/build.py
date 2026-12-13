"""Пилотные графики на запусках этапов 3f и 3g (без изменения исходных папок).

Копирует в ``results/pilot/runs`` из каждого запуска ``run_info.json``, ``eval_metrics.csv``,
``config.pkl`` и финальный чекпоинт, делает итоговую оценку (100 эпизодов, ``intact``, CPU)
на копии и строит ``summary/`` и ``figures/`` штатными ``aggregate.py`` и ``plots.py``.

Запуски этапа 3e (``results/stage3e``) не входят: у них нет ``run_info.json`` и
``eval_metrics.csv`` (пробный скрипт ``stage3e/run.py``), их результаты — ``docs/dev_notes.md``, §18.

    CUDA_VISIBLE_DEVICES= python results/pilot/build.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

import aggregate  # noqa: E402
import plots  # noqa: E402

from marl.evaluate import evaluate_run  # noqa: E402
from marl.utils import find_benchmarl_folder, find_checkpoint  # noqa: E402

PILOT = ROOT / "results" / "pilot"
SOURCES = [ROOT / "results" / "stage3f" / "runs", ROOT / "results" / "stage3g" / "runs"]


def copy_run(src: Path, dst: Path) -> None:
    """Копия запуска: метаданные, кривые оценки, config.pkl и финальный чекпоинт."""
    if dst.exists():
        shutil.rmtree(dst)
    exp_dir, ckpt = find_benchmarl_folder(src), find_checkpoint(src)
    (dst / exp_dir.name / "checkpoints").mkdir(parents=True)
    for name in ("run_info.json", "eval_metrics.csv"):
        shutil.copy2(src / name, dst / name)
    shutil.copy2(exp_dir / "config.pkl", dst / exp_dir.name / "config.pkl")
    shutil.copy2(ckpt, dst / exp_dir.name / "checkpoints" / ckpt.name)


def main() -> None:
    """Копирует запуски, оценивает их и строит сводки и графики."""
    torch.set_num_threads(4)
    runs = PILOT / "runs"
    for source in SOURCES:
        for src in sorted(p for p in source.iterdir() if (p / "run_info.json").exists()):
            copy_run(src, runs / src.name)
            result = evaluate_run(runs / src.name, "intact")
            print(src.name, {k: round(v, 3) for k, v in result.items()}, flush=True)
    aggregate.aggregate(runs, PILOT / "summary")
    for path in plots.make_plots(PILOT / "summary", PILOT / "figures"):
        print(path)


if __name__ == "__main__":
    main()
