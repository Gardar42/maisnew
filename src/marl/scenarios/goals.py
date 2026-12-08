"""Сценарии speaker_listener и reference с целью, выбираемой отдельно в каждой среде батча.

В VMAS 1.5.2 оба сценария выбирают целевой ориентир одним ``torch.randint(...).item()``
на весь батч и только при полном сбросе, поэтому все среды батча имеют одну цель
(см. ``docs/dev_notes.md``, раздел 9). Здесь цель хранится тензором индексов ``[batch]``
и выбирается независимо для каждой среды при любом сбросе — как в исходных MPE.

Награды, наблюдения и физика совпадают с VMAS: меняется только выбор цели. Параметр
``comm_eval_mode`` (``intact``/``random``) — абляция встроенного канала при оценке: в режиме
``random`` символ каждого говорящего агента заменяется случайным в ``process_action``, то есть
до того, как ``World.step`` скопирует его в ``state.c``.
"""

from __future__ import annotations

import torch
from torch import Tensor
from vmas.scenarios.mpe import simple_reference, simple_speaker_listener
from vmas.simulator.core import Agent, World

from marl.comm import BUILTIN_EVAL_MODES, check_mode, random_one_hot

# Базовые цвета ориентиров — те же, что задаёт VMAS в reset_world_at (наблюдаются как «цвет цели»).
SPEAKER_LISTENER_COLORS = [[0.65, 0.15, 0.15], [0.15, 0.65, 0.15], [0.15, 0.15, 0.65]]
REFERENCE_COLORS = [[0.75, 0.25, 0.25], [0.25, 0.75, 0.25], [0.25, 0.25, 0.75]]


def _sample_goals(current: Tensor, n_landmarks: int, env_index: int | None) -> Tensor:
    """Выбирает новые индексы целей для всех сред (``env_index is None``) или для одной среды."""
    if env_index is None:
        return torch.randint(0, n_landmarks, current.shape, device=current.device)
    current[env_index] = torch.randint(0, n_landmarks, current.shape[1:], device=current.device)
    return current


def _landmark_positions(world: World) -> Tensor:
    """Позиции ориентиров тензором ``[batch, n_landmarks, 2]``."""
    return torch.stack([lm.state.pos for lm in world.landmarks], dim=1)


class BuiltinCommAblation:
    """Примесь к сценарию: абляция встроенного канала (символ говорящего → случайный)."""

    comm_eval_mode: str = "intact"

    def _pop_comm_mode(self, kwargs: dict) -> None:
        mode = kwargs.pop("comm_eval_mode", "intact")
        self.comm_eval_mode = check_mode(mode, BUILTIN_EVAL_MODES)

    def process_action(self, agent: Agent) -> None:
        """В режиме ``random`` подменяет символ говорящего агента случайным one-hot."""
        if self.comm_eval_mode == "random" and not agent.silent:
            c = agent.action.c
            agent.action.c = random_one_hot((c.shape[0],), c.shape[-1], c.device)


def _gather(positions: Tensor, idx: Tensor) -> Tensor:
    """Выбирает для каждой среды позицию ориентира с индексом ``idx[b]``."""
    return positions[torch.arange(positions.shape[0], device=positions.device), idx]


class SpeakerListenerScenario(BuiltinCommAblation, simple_speaker_listener.Scenario):
    """speaker_listener: цель слушающего выбирается независимо в каждой среде.

    Attributes:
        goal_idx: индекс целевого ориентира, тензор ``[batch]``.
    """

    def make_world(self, batch_dim: int, device: torch.device, **kwargs) -> World:
        """Создаёт мир VMAS и тензоры целей."""
        self._pop_comm_mode(kwargs)
        world = super().make_world(batch_dim, device, **kwargs)
        self.colors = torch.tensor(SPEAKER_LISTENER_COLORS, device=device)
        self.goal_idx = torch.zeros(batch_dim, dtype=torch.long, device=device)
        return world

    def reset_world_at(self, env_index: int | None = None) -> None:
        """Сбрасывает позиции (как VMAS) и выбирает новые цели."""
        super().reset_world_at(env_index)
        self.goal_idx = _sample_goals(self.goal_idx, len(self.world.landmarks), env_index)

    def goal_pos(self) -> Tensor:
        """Позиция цели слушающего в каждой среде, ``[batch, 2]``."""
        return _gather(_landmark_positions(self.world), self.goal_idx)

    def reward(self, agent: Agent) -> Tensor:
        """Награда VMAS: ``-len(agents) * dist(слушающий, цель)``, общая для обоих агентов."""
        if agent == self.world.agents[0]:
            listener = self.world.agents[1]
            dist = torch.linalg.vector_norm(listener.state.pos - self.goal_pos(), dim=-1)
            self.rew = -len(self.world.agents) * dist
        return self.rew

    def observation(self, agent: Agent) -> Tensor:
        """Говорящий видит цвет цели своей среды; слушающий — как в VMAS."""
        if not agent.movable:
            return self.colors[self.goal_idx]
        return super().observation(agent)


class ReferenceScenario(BuiltinCommAblation, simple_reference.Scenario):
    """reference: цели обоих агентов выбираются независимо в каждой среде.

    Agent i знает (видит цвет) цель ``goal_idx[:, i]``, к которой должен прийти *другой* агент.

    Attributes:
        goal_idx: индексы целевых ориентиров, тензор ``[batch, 2]``.
    """

    def make_world(self, batch_dim: int, device: torch.device, **kwargs) -> World:
        """Создаёт мир VMAS и тензоры целей."""
        self._pop_comm_mode(kwargs)
        world = super().make_world(batch_dim, device, **kwargs)
        self.colors = torch.tensor(REFERENCE_COLORS, device=device)
        self.goal_idx = torch.zeros(batch_dim, 2, dtype=torch.long, device=device)
        return world

    def reset_world_at(self, env_index: int | None = None) -> None:
        """Сбрасывает позиции (как VMAS) и выбирает новые цели."""
        super().reset_world_at(env_index)
        self.goal_idx = _sample_goals(self.goal_idx, len(self.world.landmarks), env_index)

    def goal_pos(self, i: int) -> Tensor:
        """Позиция ориентира, о котором знает агент i (цель другого агента), ``[batch, 2]``."""
        return _gather(_landmark_positions(self.world), self.goal_idx[:, i])

    def reward(self, agent: Agent) -> Tensor:
        """Награда VMAS: ``-Σ_i dist(другой агент, цель_i)``, общая для обоих агентов."""
        if agent == self.world.agents[0]:
            a0, a1 = self.world.agents
            d0 = torch.linalg.vector_norm(a1.state.pos - self.goal_pos(0), dim=-1)
            d1 = torch.linalg.vector_norm(a0.state.pos - self.goal_pos(1), dim=-1)
            self.rew = -(d0 + d1)
        return self.rew

    def observation(self, agent: Agent) -> Tensor:
        """Наблюдение как в VMAS, но цвет цели своей среды: ``[vel, landmarks, color, comm]``."""
        i = self.world.agents.index(agent)
        landmark_rel = [lm.state.pos - agent.state.pos for lm in self.world.landmarks]
        comm = [other.state.c for other in self.world.agents if other is not agent]
        goal_color = self.colors[self.goal_idx[:, i]]
        return torch.cat([agent.state.vel, *landmark_rel, goal_color, *comm], dim=-1)
