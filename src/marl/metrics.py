"""Метрики эпизодов по роллаутам оценки и Callback BenchMARL, пишущий ``eval_metrics.csv``.

Метрики восстанавливаются из наблюдений (``("next", group, "observation")`` — состояние после
шага t) и наград роллаута батча сред VMAS ``[envs, steps, ...]``. Раскладки наблюдений —
из кода сценариев VMAS 1.5.2 (``docs/dev_notes.md``, раздел 9):

* spread: ``[pos(2), vel(2), landmark_rel(2N), other_rel(2(N-1)), сообщения]``;
* tag, хищник: ``[vel(2), pos(2), landmark_rel(2L), other_rel(2N), prey_vel(2)]``,
  жертва — последняя в ``other_rel``; жертва: ``[vel(2), pos(2), ...]``;
* speaker_listener: говорящий — ``цвет цели(3)``,
  слушающий — ``[vel(2), landmark_rel(6), comm(3)]``;
* reference: ``[vel(2), landmark_rel(6), цвет цели другого агента(3), comm(10)]``.

Контакт — расстояние меньше суммы радиусов (как ``World.is_overlapping`` и ``is_collision``).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from benchmarl.experiment.callback import Callback
from tensordict import TensorDictBase

from marl.scenarios.goals import REFERENCE_COLORS, SPEAKER_LISTENER_COLORS
from marl.tasks import RAW_REWARD_KEY

# Радиусы из сценариев VMAS (simple_spread, simple_tag, simple_speaker_listener).
SPREAD_AGENT_RADIUS = 0.15
TAG_ADVERSARY_RADIUS = 0.075
TAG_PREY_RADIUS = 0.05
# Пороги (параметры configs/tasks/*.yaml, раздел metrics): порядка радиуса агента.
DEFAULT_THRESHOLDS: dict[str, float] = {"cover_threshold": 0.15, "success_threshold": 0.075}

EVAL_METRICS_FILE = "eval_metrics.csv"
METRIC_NAMES: dict[str, tuple[str, ...]] = {
    "spread": ("team_return", "coverage", "mean_min_dist", "collisions"),
    "tag": ("catches", "predator_return", "prey_return", "mean_dist_to_prey"),
    "speaker_listener": ("team_return", "final_dist", "success"),
    "reference": ("team_return", "final_dist"),
}


def _obs(td: TensorDictBase, group: str) -> torch.Tensor:
    return td.get(("next", group, "observation"))


def _return(td: TensorDictBase, group: str) -> torch.Tensor:
    """Сумма исходных наград за эпизод, средняя по агентам группы: ``[envs]``.

    При нормировке награды (``MarlVmasTask.reward_norm``) берётся сохранённая исходная
    награда ``(group, RAW_REWARD_KEY)``, иначе — ``(group, "reward")``.
    """
    group_td = td.get(("next", group))
    key = RAW_REWARD_KEY if RAW_REWARD_KEY in group_td.keys() else "reward"
    return group_td.get(key).squeeze(-1).sum(1).mean(-1)


def _pairs_in_contact(pos: torch.Tensor, radius: float) -> torch.Tensor:
    """Число пар агентов в контакте ``[..., ]`` по позициям ``[..., N, 2]``."""
    n = pos.shape[-2]
    close = torch.cdist(pos, pos) < 2 * radius
    upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=pos.device), diagonal=1)
    return (close & upper).sum((-1, -2)).float()


def spread_positions(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Позиции агентов ``[..., N, 2]`` и ориентиров ``[..., N, 2]`` из наблюдений spread."""
    n = obs.shape[-2]
    agents = obs[..., 0:2]
    landmarks = agents[..., :1, :] + obs[..., :1, 4 : 4 + 2 * n].unflatten(-1, (n, 2)).squeeze(-3)
    return agents, landmarks


def spread_metrics(td: TensorDictBase, cover_threshold: float) -> dict[str, torch.Tensor]:
    """Метрики spread по роллауту ``[envs, steps]``."""
    agents, landmarks = spread_positions(_obs(td, "agents"))
    min_d = torch.cdist(landmarks, agents).min(-1).values  # [E, T, L]
    return {
        "team_return": _return(td, "agents"),
        "coverage": (min_d[:, -1] < cover_threshold).float().mean(-1),
        "mean_min_dist": min_d.sum(-1).mean(-1),
        "collisions": _pairs_in_contact(agents, SPREAD_AGENT_RADIUS).sum(-1),
    }


def tag_positions(td: TensorDictBase) -> tuple[torch.Tensor, torch.Tensor]:
    """Позиции хищников ``[E, T, N, 2]`` и жертвы ``[E, T, 2]``."""
    return _obs(td, "adversary")[..., 2:4], _obs(td, "agent")[..., 0, 2:4]


def tag_metrics(td: TensorDictBase) -> dict[str, torch.Tensor]:
    """Метрики tag (одна жертва) по роллауту ``[envs, steps]``."""
    predators, prey = tag_positions(td)
    dist = torch.linalg.vector_norm(predators - prey.unsqueeze(-2), dim=-1)  # [E, T, N]
    return {
        "catches": (dist < TAG_ADVERSARY_RADIUS + TAG_PREY_RADIUS).float().sum((-1, -2)),
        "predator_return": _return(td, "adversary"),
        "prey_return": _return(td, "agent"),
        "mean_dist_to_prey": dist.mean((-1, -2)),
    }


def goal_from_color(color: torch.Tensor, palette: list[list[float]]) -> torch.Tensor:
    """Номер ориентира по наблюдаемому цвету цели ``[..., P, 3]`` (ближайший цвет палитры)."""
    table = torch.tensor(palette, device=color.device)
    return torch.cdist(color, table.expand(*color.shape[:-2], *table.shape)).argmin(-1)


def _landmark_dist(obs: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Расстояние до ориентира ``goal`` по ``landmark_rel`` в ``obs[..., 2:8]``."""
    rel = obs[..., 2:8].unflatten(-1, (3, 2))
    index = goal[..., None, None].expand(*goal.shape, 1, 2)
    return torch.linalg.vector_norm(rel.gather(-2, index), dim=-1)[..., 0]


def speaker_listener_metrics(td: TensorDictBase, success_threshold: float) -> dict:
    """Метрики speaker_listener по роллауту ``[envs, steps]``."""
    goal = goal_from_color(_obs(td, "speaker")[..., 0, :], SPEAKER_LISTENER_COLORS)
    dist = _landmark_dist(_obs(td, "listener")[..., 0, :], goal)  # [E, T]
    final = dist[:, -1]
    return {
        "team_return": _return(td, "listener"),
        "final_dist": final,
        "success": (final < success_threshold).float(),
    }


def reference_metrics(td: TensorDictBase) -> dict[str, torch.Tensor]:
    """Метрики reference: ``final_dist`` — среднее по агентам расстояние до своей цели."""
    obs = _obs(td, "agents")  # [E, T, 2, 21]
    goal_of_other = goal_from_color(obs[..., 8:11], REFERENCE_COLORS)  # [E, T, 2]
    goal = goal_of_other.flip(-1)  # цель агента i знает агент 1 - i
    dist = _landmark_dist(obs, goal)  # [E, T, 2]
    return {"team_return": _return(td, "agents"), "final_dist": dist[:, -1].mean(-1)}


def episode_metrics(
    task: str, rollout: TensorDictBase | list[TensorDictBase], **thresholds: float
) -> dict[str, torch.Tensor]:
    """Метрики эпизодов задачи (каждая — тензор ``[envs]``).

    Args:
        task: имя задачи.
        rollout: роллаут батча ``[envs, steps]`` или список роллаутов сред ``[steps]``.
        **thresholds: ``cover_threshold``, ``success_threshold`` (иначе по умолчанию).

    Returns:
        Словарь ``метрика -> [envs]``.
    """
    td = torch.stack(rollout) if isinstance(rollout, list) else rollout
    th = {**DEFAULT_THRESHOLDS, **thresholds}
    if task == "spread":
        return spread_metrics(td, th["cover_threshold"])
    if task == "tag":
        return tag_metrics(td)
    if task == "speaker_listener":
        return speaker_listener_metrics(td, th["success_threshold"])
    if task == "reference":
        return reference_metrics(td)
    raise ValueError(f"Неизвестная задача {task!r}")


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Дописывает строки в CSV (заголовок — при создании файла)."""
    path = Path(path)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def metric_rows(
    metrics: dict[str, torch.Tensor], frames: int, eval_comm: str, phase: str
) -> list[dict[str, Any]]:
    """Строки CSV: одна на эпизод (среду батча)."""
    n = len(next(iter(metrics.values())))
    return [
        {"frames": frames, "eval_comm": eval_comm, "phase": phase, "episode": i,
         **{k: float(v[i]) for k, v in metrics.items()}}
        for i in range(n)
    ]  # fmt: skip


class EvalMetricsCallback(Callback):
    """Пишет метрики каждой оценки BenchMARL в ``eval_metrics.csv`` (``phase=train``).

    Args:
        task: имя задачи.
        path: путь к ``eval_metrics.csv``.
        thresholds: пороги метрик.
    """

    def __init__(self, task: str, path: Path, thresholds: dict[str, float] | None = None) -> None:
        """Сохраняет параметры."""
        super().__init__()
        self.task, self.path, self.thresholds = task, Path(path), thresholds or {}

    def on_evaluation_end(self, rollouts: list[TensorDictBase]) -> None:
        """Считает метрики по роллаутам оценки и дописывает строки в CSV."""
        rollouts = [r.cpu() for r in rollouts]
        metrics = episode_metrics(self.task, rollouts, **self.thresholds)
        frames = int(self.experiment.total_frames)
        append_rows(self.path, metric_rows(metrics, frames, "intact", "train"))
