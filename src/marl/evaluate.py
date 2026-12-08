"""Повторная оценка сохранённого запуска: загрузка политики и прогон эпизодов батчем VMAS.

Итоговая оценка (в т. ч. абляция связи) дописывает строки ``phase=final`` в
``results/runs/<run_id>/eval_metrics.csv``::

    python -m marl.evaluate --run results/runs/<run_id> --eval-comm intact|random|zero
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from benchmarl.experiment import Experiment
from tensordict import TensorDictBase
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp

from marl.metrics import EVAL_METRICS_FILE, append_rows, episode_metrics, metric_rows
from marl.tasks import MarlVmasTask, make_vmas_env
from marl.utils import find_checkpoint

EVAL_EPISODES = 100
EVAL_SEED = 10_000  # сиды оценки не пересекаются с сидами обучения 0–9

StepCallback = Callable[[int, EnvBase, TensorDictBase], None]


def load_experiment(run_dir: Path, checkpoint: Path | None = None) -> Experiment:
    """Восстанавливает эксперимент BenchMARL из чекпоинта запуска (по умолчанию финального).

    Логгеры отключаются, чтобы не дописывать в логи исходного обучения. Модель загружается
    на CPU (``restore_map_location``), даже если обучение шло на GPU: оценка и демо идут
    на CPU и работают на ПК без видеокарты.

    Args:
        run_dir: папка запуска ``results/runs/<run_id>``.
        checkpoint: конкретный чекпоинт; ``None`` — последний.

    Returns:
        Эксперимент с загруженными весами (``experiment.policy``, ``experiment.task``).
    """
    patch = {
        "loggers": [],
        "create_json": False,
        "render": False,
        "train_device": "cpu",
        "sampling_device": "cpu",
        "buffer_device": "cpu",
        "restore_map_location": {"cuda:0": "cpu"},
    }
    ckpt = checkpoint if checkpoint is not None else find_checkpoint(run_dir)
    return Experiment.reload_from_file(str(ckpt), experiment_patch=patch)


def scenario_of(env: EnvBase) -> Any:
    """Возвращает сценарий VMAS (с ``world``) из среды, созданной ``make_vmas_env``."""
    return env.base_env._env.scenario


def run_episodes(
    task: MarlVmasTask,
    policy: Callable[[TensorDictBase], TensorDictBase] | None,
    episodes: int,
    seed: int,
    on_step: StepCallback | None = None,
    on_reset: Callable[[EnvBase], None] | None = None,
    deterministic: bool = True,
) -> dict[str, torch.Tensor]:
    """Прогоняет ``episodes`` эпизодов одновременно — батчем из ``episodes`` сред VMAS.

    Args:
        task: задача (параметры сценария берутся из ``task.config``).
        policy: политика BenchMARL (``experiment.policy``); ``None`` — случайные действия.
        episodes: число эпизодов (= сред в батче).
        seed: сид батча.
        on_step: вызывается после каждого шага: ``(t, env, td_after_step)``.
        on_reset: вызывается после сброса: ``(env)``.
        deterministic: детерминированные действия (мода распределения).

    Returns:
        Для каждой группы — сумма наград за эпизод, средняя по агентам, тензор ``[episodes]``.
    """
    env = make_vmas_env(task.task, dict(task.config), num_envs=episodes, seed=seed)
    groups = list(task.group_map(env))
    mode = ExplorationType.DETERMINISTIC if deterministic else ExplorationType.RANDOM
    returns = {g: torch.zeros(episodes) for g in groups}
    with torch.no_grad(), set_exploration_type(mode):
        td = env.reset()
        if on_reset is not None:
            on_reset(env)
        for t in range(task.max_steps(env)):
            td = policy(td) if policy is not None else env.rand_action(td)
            td = env.step(td)
            for g in groups:
                returns[g] += td["next", g, "reward"].squeeze(-1).mean(-1)
            if on_step is not None:
                on_step(t, env, td)
            td = step_mdp(td)
    env.close()
    return returns


def task_with_mode(task: MarlVmasTask, mode: str) -> MarlVmasTask:
    """Копия задачи с режимом абляции ``comm_eval_mode`` (для задач без связи — ``intact``)."""
    config = dict(task.config)
    if "comm_eval_mode" in config:
        config["comm_eval_mode"] = mode
    elif mode != "intact":
        raise ValueError(f"У задачи {task.task} нет канала связи, абляция {mode!r} невозможна")
    return MarlVmasTask(name=task.name, config=config)


def rollout(
    task: MarlVmasTask, policy: Any, episodes: int = EVAL_EPISODES, seed: int = EVAL_SEED
) -> TensorDictBase:
    """Роллаут ``[episodes, steps]`` детерминированной политики на батче сред."""
    env = make_vmas_env(task.task, dict(task.config), num_envs=episodes, seed=seed)
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        td = env.rollout(task.max_steps(env), policy, break_when_any_done=False)
    env.close()
    return td


def evaluate_run(
    run_dir: Path, mode: str = "intact", episodes: int = EVAL_EPISODES, write: bool = True
) -> dict[str, float]:
    """Итоговая оценка финального чекпоинта с абляцией ``mode``.

    Args:
        run_dir: папка запуска.
        mode: ``intact`` | ``random`` | ``zero``.
        episodes: число эпизодов (сред в батче).
        write: дописать строки ``phase=final`` в ``eval_metrics.csv``.

    Returns:
        Средние по эпизодам метрики.
    """
    from marl.config import load_thresholds

    run_dir = Path(run_dir)
    exp = load_experiment(run_dir)
    task = task_with_mode(exp.task, mode)
    metrics = episode_metrics(task.task, rollout(task, exp.policy, episodes),
                              **load_thresholds(task.task))  # fmt: skip
    if write:
        rows = metric_rows(metrics, int(exp.total_frames), mode, "final")
        append_rows(run_dir / EVAL_METRICS_FILE, rows)
    return {k: float(v.mean()) for k, v in metrics.items()}


def main(argv: list[str] | None = None) -> None:
    """Точка входа CLI."""
    import argparse

    p = argparse.ArgumentParser(description="Итоговая оценка запуска (100 эпизодов)")
    p.add_argument("--run", type=Path, required=True, help="results/runs/<run_id>")
    p.add_argument("--eval-comm", default="intact", choices=["intact", "random", "zero"])
    p.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    result = evaluate_run(args.run, args.eval_comm, args.episodes)
    print(", ".join(f"{k}={v:.4f}" for k, v in result.items()))


if __name__ == "__main__":
    main()
