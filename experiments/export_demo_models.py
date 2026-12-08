"""Копирует в ``results/demo_models/`` модель сида с медианным качеством для каждой конфигурации.

Конфигурация — ``{task}_{algo}_n{N}_{comm}`` (запуски, отличающиеся только сидом). Качество —
основная метрика итоговой оценки (``eval_metrics.csv``, ``phase=final``, ``eval_comm=intact``;
если её нет — последняя оценка при обучении), среднее по эпизодам. Сиды упорядочиваются от
лучшего к худшему, берётся средний (при чётном числе — ближний к лучшему).

Копируются только ``config.pkl`` и финальный чекпоинт эксперимента BenchMARL (этого достаточно
для ``Experiment.reload_from_file``) и ``demo_model.json`` с описанием выбора::

    python experiments/export_demo_models.py [--runs-dir results/runs] [--dest results/demo_models]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from marl.metrics import EVAL_METRICS_FILE
from marl.utils import DEMO_MODELS_DIR, RUNS_DIR, find_benchmarl_folder, find_checkpoint

# Основная метрика задачи и направление: True — чем меньше, тем лучше.
PRIMARY_METRIC: dict[str, tuple[str, bool]] = {
    "spread": ("mean_min_dist", True),
    "tag": ("catches", False),
    "speaker_listener": ("final_dist", True),
    "reference": ("final_dist", True),
}
RUN_ID = re.compile(
    r"^(?P<config>(?P<task>spread|tag|speaker_listener|reference)_[a-z_]+_n\d+_[a-z]+)_s(?P<seed>\d+)$"
)


def run_score(run_dir: Path, task: str) -> float | None:
    """Основная метрика запуска (среднее по эпизодам) или ``None``, если оценки нет."""
    path = run_dir / EVAL_METRICS_FILE
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["eval_comm"] == "intact"]
    final = df[df["phase"] == "final"]
    rows = final if not final.empty else df[df["frames"] == df["frames"].max()]
    return float(rows[PRIMARY_METRIC[task][0]].mean()) if not rows.empty else None


def median_seed(scores: dict[int, float], lower_is_better: bool) -> int:
    """Сид с медианным качеством (при чётном числе сидов — ближний к лучшему)."""
    order = sorted(scores, key=lambda s: scores[s], reverse=not lower_is_better)
    return order[(len(order) - 1) // 2]


def collect(runs_dir: Path) -> dict[str, dict[int, tuple[Path, float]]]:
    """Готовые запуски с оценкой: ``конфигурация -> сид -> (папка, метрика)``."""
    found: dict[str, dict[int, tuple[Path, float]]] = {}
    for run_dir in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):
        m = RUN_ID.match(run_dir.name)
        if m is None or m["task"] not in PRIMARY_METRIC:
            continue
        score = run_score(run_dir, m["task"])
        if score is None:
            print(f"пропуск {run_dir.name}: нет {EVAL_METRICS_FILE}")
            continue
        found.setdefault(m["config"], {})[int(m["seed"])] = (run_dir, score)
    return found


def export(config_id: str, runs: dict[int, tuple[Path, float]], dest: Path) -> Path:
    """Копирует модель медианного сида конфигурации в ``dest/<config_id>``."""
    task = RUN_ID.match(f"{config_id}_s0")["task"]
    metric, lower = PRIMARY_METRIC[task]
    seed = median_seed({s: v for s, (_, v) in runs.items()}, lower)
    run_dir = runs[seed][0]
    exp_dir, ckpt = find_benchmarl_folder(run_dir), find_checkpoint(run_dir)
    target = dest / config_id
    if target.exists():
        shutil.rmtree(target)
    (target / exp_dir.name / "checkpoints").mkdir(parents=True)
    shutil.copy2(exp_dir / "config.pkl", target / exp_dir.name / "config.pkl")
    shutil.copy2(ckpt, target / exp_dir.name / "checkpoints" / ckpt.name)
    info = {
        "config": config_id,
        "seed": seed,
        "source_run": str(run_dir),
        "checkpoint": ckpt.name,
        "metric": metric,
        "lower_is_better": lower,
        "scores_by_seed": {str(s): v for s, (_, v) in sorted(runs.items())},
    }
    (target / "demo_model.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                            encoding="utf-8")  # fmt: skip
    return target


def main() -> None:
    """Точка входа CLI."""
    p = argparse.ArgumentParser(description="Экспорт демо-моделей (медианный сид)")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--dest", type=Path, default=DEMO_MODELS_DIR)
    args = p.parse_args()
    found = collect(args.runs_dir)
    if not found:
        print(f"В {args.runs_dir} нет оценённых запусков")
        return
    for config_id, runs in sorted(found.items()):
        target = export(config_id, runs, args.dest)
        seed = json.loads((target / "demo_model.json").read_text(encoding="utf-8"))["seed"]
        print(f"{config_id}: сид {seed} из {len(runs)} -> {target}")


if __name__ == "__main__":
    main()
